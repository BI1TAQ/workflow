import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import qmc

from configs import RAW_INPUT_COLUMNS

RAW_COLUMNS = list(RAW_INPUT_COLUMNS)
PROCESS_COLUMNS = ["Annealing_TEMP", "Annealing_TIME", "Aging_TEMP", "Aging_TIME"]

# Roll back to the earlier generation logic:
# Cr and Cu are always sampled, and at most two of the following optional elements are active.
OPTIONAL_ELEMENT_NAMES = ["Ni", "Mn", "Nb", "Zr", "Mo", "V", "Si"]
FIXED_ZERO_ELEMENT_NAMES = ["C", "N", "O", "S", "P", "Al", "Y", "Co", "La"]

VARIABLE_STEP_MAP = {
    "Cr": 0.1,
    "Nb": 0.01,
    "Si": 0.1,
    "Ni": 0.1,
    "Cu": 0.01,
    "Mo": 0.1,
    "Mn": 0.10,
    "Zr": 0.1,
    "V": 0.1,
}

ANNEALING_TEMP_VALUES = [850, 900 , 950, 1000 , 1050]
ANNEALING_TIME_VALUES = [5, 10, 30, 45, 60]
AGING_TEMP_VALUES = [600, 650, 700, 750]
AGING_TIME_VALUES = [10, 30, 60, 100, 1000]


def build_numeric_grid(lower, upper, step):
    lower = float(lower)
    upper = float(upper)
    step = float(step)
    if upper <= lower:
        return np.array([round(lower, 6)], dtype=float)
    n_steps = int(np.floor((upper - lower) / step + 1e-12))
    grid = lower + np.arange(n_steps + 1, dtype=float) * step
    if grid[-1] < upper - 1e-12:
        grid = np.append(grid, upper)
    return np.round(grid, 6)


def build_feature_ranges(path="rc_data_all.xlsx", sheet_name="Sheet4"):
    data = pd.read_excel(path, sheet_name=sheet_name)

    feature_ranges = {
        "Cr_feature": build_numeric_grid(data["Cr"].min(), data["Cr"].max(), VARIABLE_STEP_MAP["Cr"]),
        "Nb_feature": build_numeric_grid(0.0, data["Nb"].max(), VARIABLE_STEP_MAP["Nb"]),
        "Si_feature": build_numeric_grid(0.0, data["Si"].max(), VARIABLE_STEP_MAP["Si"]),
        "Ni_feature": build_numeric_grid(0.0, data["Ni"].max(), VARIABLE_STEP_MAP["Ni"]),
        "Cu_feature": build_numeric_grid(0.0, data["Cu"].max(), VARIABLE_STEP_MAP["Cu"]),
        "Mo_feature": build_numeric_grid(0.0, data["Mo"].max(), VARIABLE_STEP_MAP["Mo"]),
        "Mn_feature": build_numeric_grid(0.0, data["Mn"].max(), VARIABLE_STEP_MAP["Mn"]),
        "Zr_feature": build_numeric_grid(0.0, data["Zr"].max(), VARIABLE_STEP_MAP["Zr"]),
        "V_feature": build_numeric_grid(0.0, data["V"].max(), VARIABLE_STEP_MAP["V"]),
        "Annealing_TEMP_feature": ANNEALING_TEMP_VALUES,
        "Annealing_TIME_feature": ANNEALING_TIME_VALUES,
        "Aging_TEMP_feature": AGING_TEMP_VALUES,
        "Aging_TIME_feature": AGING_TIME_VALUES,
    }
    for element_name in FIXED_ZERO_ELEMENT_NAMES:
        feature_ranges[f"{element_name}_feature"] = 0.0

    return feature_ranges


def generate_heat_treatment(feature_ranges):
    annealing = []
    for temp, time in product(
        feature_ranges["Annealing_TEMP_feature"],
        feature_ranges["Annealing_TIME_feature"],
    ):
        if (temp == 0 and time == 0) or (temp != 0 and time != 0):
            annealing.append((temp, time))

    aging = []
    for temp, time in product(
        feature_ranges["Aging_TEMP_feature"],
        feature_ranges["Aging_TIME_feature"],
    ):
        if (temp == 0 and time == 0) or (temp != 0 and time != 0):
            aging.append((temp, time))

    heat_treat = []
    for ann, ag in product(annealing, aging):
        if (ann[0] == 0 and ag[0] == 0) or (ann[0] != 0):
            heat_treat.append(ann + ag)

    return heat_treat


def map_feature(x, feature):
    idx = int(x * len(feature))
    if idx >= len(feature):
        idx = len(feature) - 1
    return float(feature[idx])


def map_positive_feature(x, feature):
    positive_feature = np.asarray(feature, dtype=float)
    positive_feature = positive_feature[positive_feature > 1e-12]
    if len(positive_feature) == 0:
        raise ValueError("A positive-valued feature grid is required for active optional elements.")
    return map_feature(x, positive_feature)


def choose_active_indices(score_count, selector_scores, max_active_count=2):
    selector_scores = np.asarray(selector_scores, dtype=float)
    active_count = min(int(score_count * (max_active_count + 1)), max_active_count)
    if active_count == 0:
        return []
    order = np.argsort(selector_scores)[::-1]
    return order[:active_count].tolist()


def generate_alloy_combinations(
    path="rc_data_all.xlsx",
    sheet_name="Sheet4",
    output_file="alloy_combinations.csv",
    target=2_000_000,
    batch=2**15,
    chunk_size=100_000,
    seed=42,
    feature_ranges=None,
):
    rng = np.random.default_rng(seed)

    if feature_ranges is None:
        feature_ranges = build_feature_ranges(path=path, sheet_name=sheet_name)
    heat_treat_grid = generate_heat_treatment(feature_ranges)
    if not heat_treat_grid:
        raise ValueError("The heat-treatment grid is empty. Check the source sheet values.")

    # 2 main element dimensions + 7 optional element dimensions
    # + 1 dimension for active-count selection + 7 selector dimensions.
    dimension = 17
    sampler = qmc.Sobol(d=dimension, scramble=True, seed=seed)

    pd.DataFrame(columns=RAW_COLUMNS).to_csv(output_file, index=False)

    chunk = []
    count = 0

    while count < target:
        sobol_points = sampler.random(batch)

        for p in sobol_points:
            cr = map_feature(p[0], feature_ranges["Cr_feature"])
            cu = map_feature(p[1], feature_ranges["Cu_feature"])

            optional_values = {
                "Ni": map_positive_feature(p[2], feature_ranges["Ni_feature"]),
                "Mn": map_positive_feature(p[3], feature_ranges["Mn_feature"]),
                "Nb": map_positive_feature(p[4], feature_ranges["Nb_feature"]),
                "Zr": map_positive_feature(p[5], feature_ranges["Zr_feature"]),
                "Mo": map_positive_feature(p[6], feature_ranges["Mo_feature"]),
                "V": map_positive_feature(p[7], feature_ranges["V_feature"]),
                "Si": map_positive_feature(p[8], feature_ranges["Si_feature"]),
            }

            active_indices = choose_active_indices(p[9], p[10:17], max_active_count=2)
            active_names = {OPTIONAL_ELEMENT_NAMES[idx] for idx in active_indices}
            for name in OPTIONAL_ELEMENT_NAMES:
                if name not in active_names:
                    optional_values[name] = 0.0

            row_dict = {
                "Cr": cr,
                "C": feature_ranges["C_feature"],
                "N": feature_ranges["N_feature"],
                "O": feature_ranges["O_feature"],
                "S": feature_ranges["S_feature"],
                "P": feature_ranges["P_feature"],
                "Nb": optional_values["Nb"],
                "Al": feature_ranges["Al_feature"],
                "Si": optional_values["Si"],
                "Ni": optional_values["Ni"],
                "Cu": cu,
                "Mo": optional_values["Mo"],
                "Mn": optional_values["Mn"],
                "Zr": optional_values["Zr"],
                "Y": feature_ranges["Y_feature"],
                "Co": feature_ranges["Co_feature"],
                "V": optional_values["V"],
                "La": feature_ranges["La_feature"],
            }

            total_without_fe = sum(row_dict.values())
            fe = 100.0 - total_without_fe
            if fe < -1e-9:
                continue
            row_dict["Fe"] = max(fe, 0.0)

            ht = heat_treat_grid[rng.integers(len(heat_treat_grid))]
            row_dict["Annealing_TEMP"] = ht[0]
            row_dict["Annealing_TIME"] = ht[1]
            row_dict["Aging_TEMP"] = ht[2]
            row_dict["Aging_TIME"] = ht[3]

            row = [row_dict[col] for col in RAW_COLUMNS]
            chunk.append(row)
            count += 1

            if len(chunk) >= chunk_size:
                pd.DataFrame(chunk, columns=RAW_COLUMNS).to_csv(
                    output_file,
                    mode="a",
                    header=False,
                    index=False,
                )
                chunk = []
                print("generated:", count)

            if count >= target:
                break

    if chunk:
        pd.DataFrame(chunk, columns=RAW_COLUMNS).to_csv(
            output_file,
            mode="a",
            header=False,
            index=False,
        )

    print("Generated", count, "rows")


if __name__ == "__main__":
    generate_alloy_combinations()
