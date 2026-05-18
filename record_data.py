from pathlib import Path

import numpy as np
import pandas as pd

from configs import RAW_INPUT_COLUMNS


PROCESS_COLUMNS = RAW_INPUT_COLUMNS[-4:]
DEFAULT_ELEMENT_COLUMNS = [col for col in RAW_INPUT_COLUMNS if col not in PROCESS_COLUMNS]
DEFAULT_RECODE_SHEETS = ["YS_TS_EL", "IP", "JS", "Sheet4", "Sheet1", "Sheet2"]


def align_raw_input_columns(raw_df, expected_columns=RAW_INPUT_COLUMNS):
    aligned = raw_df.copy()
    for col in expected_columns:
        if col not in aligned.columns:
            aligned[col] = 0.0
    aligned = aligned.loc[:, expected_columns].copy()
    for col in expected_columns:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    return aligned.fillna(0.0)


def load_descriptor_tables(path_param):
    source_data_deltaH = pd.read_excel(path_param, sheet_name="deltaH")
    source_data_deltaH.index = source_data_deltaH["H"]
    source_data_deltaH = source_data_deltaH.drop(columns=["H"])
    source_data_R_VEC = pd.read_excel(path_param, sheet_name="Material descriptors")
    return source_data_deltaH, source_data_R_VEC


def _resolve_active_element_columns(raw_df, source_data_deltaH, source_data_R_VEC):
    descriptor_columns = set(source_data_deltaH.columns).intersection(source_data_R_VEC.columns)
    raw_columns = [
        col
        for col in raw_df.columns
        if col in descriptor_columns and col not in PROCESS_COLUMNS
    ]
    preferred_order = [col for col in DEFAULT_ELEMENT_COLUMNS if col in raw_columns]
    remaining = [col for col in raw_columns if col not in preferred_order]
    active_columns = preferred_order + remaining
    if not active_columns:
        raise ValueError("No valid composition columns were found for re-encoding.")
    return active_columns


def _resolve_process_frame(raw_df):
    process = raw_df.copy()
    for col in PROCESS_COLUMNS:
        if col not in process.columns:
            process[col] = 0.0
    process = process.loc[:, PROCESS_COLUMNS].copy()
    for col in PROCESS_COLUMNS:
        process[col] = pd.to_numeric(process[col], errors="coerce")
    return process.fillna(0.0)


def record(data, source_data_deltaH, source_data_R_VEC):
    raw_df = data.copy()
    active_element_columns = _resolve_active_element_columns(raw_df, source_data_deltaH, source_data_R_VEC)

    elements = raw_df.loc[:, active_element_columns].copy()
    for col in active_element_columns:
        elements[col] = pd.to_numeric(elements[col], errors="coerce")
    elements = elements.fillna(0.0)

    process = _resolve_process_frame(raw_df)
    element_cols = elements.columns.tolist()

    elements_np = elements.to_numpy(dtype=float, copy=False)
    process_np = process.to_numpy(dtype=float, copy=False)
    concentration = elements_np / 100.0

    deltaH_matrix = source_data_deltaH.loc[element_cols, element_cols].to_numpy(dtype=float, copy=False)
    deltaH_offdiag = deltaH_matrix.copy()
    np.fill_diagonal(deltaH_offdiag, 0.0)
    deltaH_mix = 4.0 * np.sum((concentration @ deltaH_offdiag.T) * concentration, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_concentration = np.where(concentration > 0, np.log(concentration), 0.0)
    deltaS_mix = -8.314 * np.sum(np.where(concentration > 0, concentration * log_concentration, 0.0), axis=1)

    descriptor_data = source_data_R_VEC.loc[:, element_cols].to_numpy(dtype=float, copy=False)
    r_desc = descriptor_data[0]
    vec_desc = descriptor_data[1]
    x_desc = descriptor_data[2]
    anum_desc = descriptor_data[3]
    density_desc = descriptor_data[4]
    mass_desc = descriptor_data[5]
    tm_desc = descriptor_data[6]
    ym_desc = descriptor_data[7]
    ebe_desc = descriptor_data[8]

    VEC_mix = concentration @ vec_desc
    anum_mix = concentration @ anum_desc
    mass_mix = concentration @ mass_desc
    Density_mix = concentration @ density_desc
    Tm_mix = concentration @ tm_desc
    EBE_mix = concentration @ ebe_desc
    YM_mix = concentration @ ym_desc

    c_VEC_mix = np.divide(VEC_mix, anum_mix, out=np.zeros_like(VEC_mix), where=anum_mix != 0)
    c_mass_mix = np.divide(mass_mix, anum_mix, out=np.zeros_like(mass_mix), where=anum_mix != 0)
    c_Density_mix = np.divide(Density_mix, anum_mix, out=np.zeros_like(Density_mix), where=anum_mix != 0)
    c_Tm_mix = np.divide(Tm_mix, anum_mix, out=np.zeros_like(Tm_mix), where=anum_mix != 0)
    c_EBE_mix = np.divide(EBE_mix, anum_mix, out=np.zeros_like(EBE_mix), where=anum_mix != 0)
    c_YM_mix = np.divide(YM_mix, anum_mix, out=np.zeros_like(YM_mix), where=anum_mix != 0)

    r_mix = concentration @ r_desc
    radius_diff = np.abs(r_desc[:, None] - r_desc[None, :])
    np.fill_diagonal(radius_diff, 0.0)
    Mismatch_r_mix = np.sum((concentration @ radius_diff) * concentration, axis=1)
    vec_over_r = np.divide(vec_desc, r_mix[:, None], out=np.zeros_like(concentration), where=r_mix[:, None] != 0)
    miu_r_mix = np.sqrt(np.sum(concentration * (1.0 - vec_over_r) ** 2, axis=1))

    x_mix = concentration @ x_desc
    x_diff = np.abs(x_desc[:, None] - x_desc[None, :])
    np.fill_diagonal(x_diff, 0.0)
    Mismatch_x_mix = np.sum((concentration @ x_diff) * concentration, axis=1)
    anum_over_x = np.divide(anum_desc, x_mix[:, None], out=np.zeros_like(concentration), where=x_mix[:, None] != 0)
    miu_x_mix = np.sqrt(np.sum(concentration * (1.0 - anum_over_x) ** 2, axis=1))

    R = 8.314  # J/(mol K)

    # Annealing / recrystallization reference parameters.
    # The reference point is the experimentally used alloy:
    # Fe82.285-Cr14.85-C0.016-N0.005-O0.001-S0.005-P0.005-Nb0.12
    # Al0-Si0-Ni0-Cu1.34-Mo1.36-Mn0-Zr0-Y0.013-Co0-V0-La0.0048,
    # annealed at 950 C for 5 min.
    # Composition factors below are normalized to this reference alloy, so this
    # alloy gives anneal_completion_index ~= 1 at 950 C / 5 min.
    Q_rex_base = 238000  # J/mol
    T_rex_ref = 950 + 273.15  # K
    t_rex_ref = 5  # min

    # Aging / precipitation parameters.
    Q_prec = 238000  # J/mol
    D0 = 7.8e-5  # m^2/s
    Cm = 0.95
    precipitate_r = 5e-9

    element_index_map = {name: idx for idx, name in enumerate(element_cols)}

    def get_element_wt(name):
        idx = element_index_map.get(name)
        if idx is None:
            return np.zeros(elements_np.shape[0], dtype=float)
        return elements_np[:, idx]

    cr_wt = get_element_wt("Cr")
    c_wt = get_element_wt("C")
    si_wt = get_element_wt("Si")
    ni_wt = get_element_wt("Ni")
    cu_wt = get_element_wt("Cu")
    mo_wt = get_element_wt("Mo")
    nb_wt = get_element_wt("Nb")
    mn_wt = get_element_wt("Mn")
    v_wt = get_element_wt("V")

    # Ignore ultra-low carbon in the annealing recoding.
    # 50 ppm corresponds to 0.005 wt.% in the current composition unit.
    carbon_ignore_threshold = 0.005
    c_eff = np.where(c_wt >= carbon_ignore_threshold, c_wt, 0.0)

    # Reference composition for the annealing recoding.
    ref_cr = 14.85
    ref_cu = 1.34
    ref_mo = 1.36
    ref_nb = 0.12
    ref_c_eff = 0.016
    ref_si = 0.0
    ref_ni = 0.0
    ref_mn = 0.0
    ref_v = 0.0
    ref_nb_c_pinning = ref_nb * (ref_c_eff + 1e-6)
    ref_v_c_pinning = ref_v * (ref_c_eff + 1e-6)

    # For the reduced alloy system, the annealing recoding is centered on:
    # 1) ferrite stability and solute drag (Cr / Mo / Si),
    # 2) carbide / microalloy pinning (Nb / V / C),
    # 3) recovery-promoting terms (Cu, partially Ni).
    nb_c_pinning = nb_wt * (c_eff + 1e-6)
    v_c_pinning = v_wt * (c_eff + 1e-6)
    ferrite_stability = (
        cr_wt
        + 1.5 * mo_wt
        + 1.2 * si_wt
        + 0.4 * nb_wt
        + 0.3 * v_wt
        - 0.5 * ni_wt
        - 0.15 * mn_wt
    )

    # A phenomenological resistance term for ferritic stainless steel:
    # Cr / Mo / Si primarily contribute to ferrite stability and solute drag;
    # Nb / V / C raise recrystallization resistance through carbide pinning;
    # Cu and Ni are treated as weak recovery-promoting terms.
    raw_recrystallization_resistance = (
        1.0
        + 0.012 * cr_wt
        + 0.045 * mo_wt
        + 0.018 * si_wt
        + 0.18 * nb_wt
        + 0.06 * v_wt
        + 2.5 * c_eff
        + 30.0 * nb_c_pinning
        + 10.0 * v_c_pinning
        + 0.01 * mn_wt
        - 0.008 * cu_wt
        - 0.005 * ni_wt
    )
    ref_recrystallization_resistance = (
        1.0
        + 0.012 * ref_cr
        + 0.045 * ref_mo
        + 0.018 * ref_si
        + 0.18 * ref_nb
        + 0.06 * ref_v
        + 2.5 * ref_c_eff
        + 30.0 * ref_nb_c_pinning
        + 10.0 * ref_v_c_pinning
        + 0.01 * ref_mn
        - 0.008 * ref_cu
        - 0.005 * ref_ni
    )
    recrystallization_resistance = np.clip(
        raw_recrystallization_resistance / ref_recrystallization_resistance,
        0.25,
        None,
    )
    Q_rex_eff = Q_rex_base * recrystallization_resistance

    raw_ref_time_factor = (
        1.0
        + 2.0 * nb_wt
        + 0.35 * mo_wt
        + 0.20 * si_wt
        + 0.50 * v_wt
        + 8.0 * c_eff
        + 10.0 * nb_c_pinning
        + 3.0 * v_c_pinning
    )
    reference_time_factor = (
        1.0
        + 2.0 * ref_nb
        + 0.35 * ref_mo
        + 0.20 * ref_si
        + 0.50 * ref_v
        + 8.0 * ref_c_eff
        + 10.0 * ref_nb_c_pinning
        + 3.0 * ref_v_c_pinning
    )
    t_rex_ref_eff = t_rex_ref * raw_ref_time_factor / reference_time_factor

    anneal_temp = process_np[:, 0]
    anneal_time = process_np[:, 1]
    homologous_anneal_temp = np.zeros(process_np.shape[0], dtype=float)
    anneal_completion_index = np.zeros(process_np.shape[0], dtype=float)
    recrystallization_fraction = np.zeros(process_np.shape[0], dtype=float)
    over_annealing_index = np.zeros(process_np.shape[0], dtype=float)
    grain_growth_index = np.zeros(process_np.shape[0], dtype=float)
    anneal_mask = anneal_temp != 0
    if np.any(anneal_mask):
        anneal_kelvin = anneal_temp[anneal_mask] + 273.15
        homologous_anneal_temp[anneal_mask] = np.divide(
            anneal_kelvin,
            Tm_mix[anneal_mask],
            out=np.zeros_like(anneal_kelvin),
            where=np.abs(Tm_mix[anneal_mask]) > 1e-12,
        )
        t_rex = t_rex_ref_eff[anneal_mask] * np.exp(
            -Q_rex_eff[anneal_mask] / R * (1.0 / T_rex_ref - 1.0 / anneal_kelvin)
        )
        raw_anneal_completion_index = np.divide(
            anneal_time[anneal_mask],
            t_rex,
            out=np.zeros_like(anneal_time[anneal_mask], dtype=float),
            where=np.isfinite(t_rex) & (np.abs(t_rex) > 1e-12),
        )
        # Once recrystallization is complete, additional holding time should
        # not keep increasing the encoded completion feature.
        anneal_completion_index[anneal_mask] = np.clip(raw_anneal_completion_index, 0.0, 1.0)
        over_annealing_index[anneal_mask] = np.log1p(
            np.clip(raw_anneal_completion_index - 1.0, 0.0, None)
        )
        grain_growth_index[anneal_mask] = (
            over_annealing_index[anneal_mask] * homologous_anneal_temp[anneal_mask]
        )
        # Normalize the Avrami-type fraction so the reference condition
        # anneal_completion_index = 1 maps to recrystallization_fraction = 1.
        raw_recrystallization_fraction = 1.0 - np.exp(
            -(np.clip(anneal_completion_index[anneal_mask], 0.0, None) ** 1.5)
        )
        reference_fraction = 1.0 - np.exp(-1.0)
        recrystallization_fraction[anneal_mask] = np.clip(
            raw_recrystallization_fraction / reference_fraction,
            0.0,
            1.0,
        )

    aging_temp = process_np[:, 2]
    aging_time = process_np[:, 3]
    homologous_aging_temp = np.zeros(process_np.shape[0], dtype=float)
    precipitation_rate = np.zeros(process_np.shape[0], dtype=float)
    precipitation_fraction = np.zeros(process_np.shape[0], dtype=float)
    over_aging_index = np.zeros(process_np.shape[0], dtype=float)
    aging_mask = aging_temp != 0
    if np.any(aging_mask):
        aging_kelvin = aging_temp[aging_mask] + 273.15
        homologous_aging_temp[aging_mask] = np.divide(
            aging_kelvin,
            Tm_mix[aging_mask],
            out=np.zeros_like(aging_kelvin),
            where=np.abs(Tm_mix[aging_mask]) > 1e-12,
        )
        DT = D0 * np.exp(-Q_prec / (R * aging_kelvin))
        Ce = 0.15 * np.exp(-35000 / (R * aging_kelvin))
        deltaC = np.clip(cu_wt[aging_mask] - Ce, 0.0, None)
        valid_mask = np.abs(deltaC) > 1e-12
        if np.any(valid_mask):
            local_t = np.full(deltaC.shape, np.nan, dtype=float)
            local_t[valid_mask] = Cm * precipitate_r**2 / (2.0 * DT[valid_mask] * deltaC[valid_mask])
            precipitation_rate[aging_mask] = np.divide(
                aging_time[aging_mask],
                local_t,
                out=np.zeros_like(aging_time[aging_mask], dtype=float),
                where=np.isfinite(local_t) & (np.abs(local_t) > 1e-12),
            )
        raw_precipitation_fraction = 1.0 - np.exp(
            -np.clip(precipitation_rate[aging_mask], 0.0, None)
        )
        precipitation_reference_fraction = 1.0 - np.exp(-1.0)
        precipitation_fraction[aging_mask] = np.clip(
            raw_precipitation_fraction / precipitation_reference_fraction,
            0.0,
            1.0,
        )
        over_aging_index[aging_mask] = np.log1p(
            np.clip(precipitation_rate[aging_mask] - 1.0, 0.0, None)
        )

    return pd.DataFrame(
        {
            "deltaH": deltaH_mix,
            "deltaS": deltaS_mix,
            "VEC": VEC_mix,
            "c_VEC": c_VEC_mix,
            "anum": anum_mix,
            "mass": mass_mix,
            "c_mass": c_mass_mix,
            "Density": Density_mix,
            "c_Density": c_Density_mix,
            "Tm": Tm_mix,
            "c_Tm": c_Tm_mix,
            "EBE": EBE_mix,
            "c_EBE": c_EBE_mix,
            "YM": YM_mix,
            "c_YM": c_YM_mix,
            "r": r_mix,
            "miu_r": miu_r_mix,
            "Mismatch_r": Mismatch_r_mix,
            "x": x_mix,
            "miu_x": miu_x_mix,
            "Mismatch_x": Mismatch_x_mix,
            "homologous_anneal_temp": homologous_anneal_temp,
            "recrulinity": anneal_completion_index,
            "recrystallization_fraction": recrystallization_fraction,
            "over_annealing_index": over_annealing_index,
            "grain_growth_index": grain_growth_index,
            "homologous_aging_temp": homologous_aging_temp,
            "Precipitation_rate": precipitation_rate,
            "precipitation_fraction": precipitation_fraction,
            "over_aging_index": over_aging_index,
        }
    )


def split_raw_and_target_columns(df, raw_columns=RAW_INPUT_COLUMNS):
    raw_present_cols = [col for col in df.columns if col in raw_columns]
    target_cols = [col for col in df.columns if col not in raw_columns]
    raw_df = df.loc[:, raw_present_cols].copy()
    target_df = df.loc[:, target_cols].copy()
    return raw_df, target_df


def reencode_sheet(path_xlsx, sheet_name, source_data_deltaH, source_data_R_VEC):
    df = pd.read_excel(path_xlsx, sheet_name=sheet_name)
    raw_df, target_df = split_raw_and_target_columns(df)
    encoded_df = record(raw_df, source_data_deltaH, source_data_R_VEC)
    if target_df.empty:
        return encoded_df
    return pd.concat([encoded_df.reset_index(drop=True), target_df.reset_index(drop=True)], axis=1)


def reencode_workbook(
    path_xlsx="rc_data_all.xlsx",
    output_workbook="rc_data_all_recode.xlsx",
    sheet_names=None,
):
    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_xlsx)
    xls = pd.ExcelFile(path_xlsx)
    sheet_names = DEFAULT_RECODE_SHEETS if sheet_names is None else list(sheet_names)
    available_sheet_names = [name for name in sheet_names if name in xls.sheet_names]

    if not available_sheet_names:
        raise ValueError("None of the requested sheets were found in the workbook.")

    output_path = Path(output_workbook)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name in available_sheet_names:
            recoded_df = reencode_sheet(
                path_xlsx=path_xlsx,
                sheet_name=sheet_name,
                source_data_deltaH=source_data_deltaH,
                source_data_R_VEC=source_data_R_VEC,
            )
            recoded_df.to_excel(writer, sheet_name=sheet_name, index=False)
    return output_path, available_sheet_names


def reencode_virtual_csv(
    input_csv="alloy_combinations.csv",
    output_csv="data_virtual_record.csv",
    path_param="rc_data_all.xlsx",
):
    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)
    raw_df = pd.read_csv(input_csv)
    encoded_df = record(raw_df, source_data_deltaH, source_data_R_VEC)
    encoded_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return Path(output_csv), len(encoded_df)


if __name__ == "__main__":
    workbook_path = "rc_data_all.xlsx"
    output_workbook = "rc_data_all_recode.xlsx"

    recode_path, exported_sheets = reencode_workbook(
        path_xlsx=workbook_path,
        output_workbook=output_workbook,
    )
    print(f"Saved recoded workbook to: {recode_path}")
    print(f"Exported sheets: {exported_sheets}")

    virtual_csv_path = Path("alloy_combinations.csv")
    if virtual_csv_path.exists():
        output_csv, row_count = reencode_virtual_csv(
            input_csv=str(virtual_csv_path),
            output_csv="data_virtual_record.csv",
            path_param=workbook_path,
        )
        print(f"Saved encoded virtual data to: {output_csv} ({row_count} rows)")
