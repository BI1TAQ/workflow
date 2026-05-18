import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import record_data
from configs import DEFAULT_TARGET_CONFIGS, RAW_INPUT_COLUMNS, TARGET_COLUMN_ALIASES, seed_everything


def load_descriptor_tables(path_param):
    source_data_deltaH = pd.read_excel(path_param, sheet_name="deltaH")
    source_data_deltaH.index = source_data_deltaH["H"]
    source_data_deltaH = source_data_deltaH.drop(columns=["H"])
    source_data_R_VEC = pd.read_excel(path_param, sheet_name="Material descriptors")
    return source_data_deltaH, source_data_R_VEC


def align_raw_input_columns(raw_df, expected_columns=RAW_INPUT_COLUMNS):
    aligned = raw_df.copy()
    for col in expected_columns:
        if col not in aligned.columns:
            aligned[col] = 0.0
    return aligned.loc[:, expected_columns]


def extract_raw_input_columns(raw_df, raw_columns=RAW_INPUT_COLUMNS):
    present_columns = [col for col in raw_df.columns if col in raw_columns]
    return raw_df.loc[:, present_columns].copy()


def resolve_target_column_name(raw_df, y_col):
    if isinstance(y_col, str):
        candidate_names = TARGET_COLUMN_ALIASES.get(y_col, [y_col])
        for candidate in candidate_names:
            if candidate in raw_df.columns:
                return candidate
        raise KeyError(f"None of the target aliases for '{y_col}' were found in sheet columns: {list(raw_df.columns)}")
    return raw_df.columns[y_col]


def load_original_raw_inputs(path_xlsx):
    raw_df = pd.read_excel(path_xlsx, sheet_name="YS_TS_EL")
    return align_raw_input_columns(extract_raw_input_columns(raw_df))


def load_virtual_raw_inputs(path_virtual_csv):
    return align_raw_input_columns(pd.read_csv(path_virtual_csv))


def build_source_classification_datasets(path_xlsx, path_virtual_csv, path_param):
    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)
    original_raw = load_original_raw_inputs(path_xlsx).reset_index(drop=True)
    virtual_raw = load_virtual_raw_inputs(path_virtual_csv).reset_index(drop=True)

    original_raw_labeled = original_raw.copy()
    original_raw_labeled["data_source"] = "original"
    original_raw_labeled["source_label"] = 1

    virtual_raw_labeled = virtual_raw.copy()
    virtual_raw_labeled["data_source"] = "virtual"
    virtual_raw_labeled["source_label"] = 0

    original_encoded = record_data.record(original_raw, source_data_deltaH, source_data_R_VEC).reset_index(drop=True)
    virtual_encoded = record_data.record(virtual_raw, source_data_deltaH, source_data_R_VEC).reset_index(drop=True)
    original_encoded["data_source"] = "original"
    original_encoded["source_label"] = 1
    virtual_encoded["data_source"] = "virtual"
    virtual_encoded["source_label"] = 0

    return {
        "raw_original": original_raw_labeled,
        "raw_virtual": virtual_raw_labeled,
        "raw_combined": pd.concat([original_raw_labeled, virtual_raw_labeled], ignore_index=True),
        "encoded_original": original_encoded,
        "encoded_virtual": virtual_encoded,
        "encoded_combined": pd.concat([original_encoded, virtual_encoded], ignore_index=True),
    }


def evaluate_source_classification(feature_df, label_col="source_label", cv_splits=5, random_state=42):
    seed_everything(random_state)
    X = feature_df.drop(columns=["data_source", label_col], errors="ignore").copy()
    y = feature_df[label_col].to_numpy()
    X_scaled = StandardScaler().fit_transform(X)

    splitter = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    fold_records = []
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X_scaled, y), start=1):
        clf = LogisticRegression(max_iter=2000, random_state=random_state)
        clf.fit(X_scaled[train_idx], y[train_idx])
        pred = clf.predict(X_scaled[test_idx])
        fold_records.append({"fold": fold_id, "accuracy": accuracy_score(y[test_idx], pred), "f1": f1_score(y[test_idx], pred)})

    results = pd.DataFrame(fold_records)
    return results, results.agg({"accuracy": ["mean", "std"], "f1": ["mean", "std"]})


def build_engineered_dataset(path_xlsx, sheet_name, x_slice, y_col, source_data_deltaH, source_data_R_VEC):
    raw_df = pd.read_excel(path_xlsx, sheet_name=sheet_name)
    slice_mode = x_slice[0]
    if slice_mode == "iloc":
        _, start, stop = x_slice
        x_raw_full = raw_df.iloc[:, start:stop].copy()
    elif slice_mode == "raw_columns":
        x_raw_full = extract_raw_input_columns(raw_df)
    else:
        raise ValueError(f"Unsupported x_slice mode: {slice_mode}")

    target_col_name = resolve_target_column_name(raw_df, y_col)
    y_full = pd.to_numeric(raw_df[target_col_name], errors="coerce").copy()

    x_missing_by_col = x_raw_full.isna().sum()
    x_raw_full = x_raw_full.fillna(0.0)
    valid_mask = y_full.notna()
    x_raw = x_raw_full.loc[valid_mask].reset_index(drop=True)
    y = y_full.loc[valid_mask].reset_index(drop=True)

    encoded_x = record_data.record(x_raw, source_data_deltaH, source_data_R_VEC)
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_scaled = pd.DataFrame(scaler_x.fit_transform(encoded_x), columns=encoded_x.columns, index=encoded_x.index)
    y_scaled = scaler_y.fit_transform(y.to_numpy().reshape(-1, 1)).ravel()

    return {
        "sheet": sheet_name,
        "target_col": target_col_name,
        "x_raw": x_raw,
        "x_encoded": encoded_x,
        "x_scaled": x_scaled,
        "y_raw": y.reset_index(drop=True),
        "y_scaled": y_scaled,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "missing_report": {
            "sheet": sheet_name,
            "target_col": target_col_name,
            "x_missing_total_before_fill": int(x_raw_full.isna().sum().sum()),
            "y_missing_total_before_drop": int(y_full.isna().sum()),
            "rows_before_y_drop": len(raw_df),
            "rows_after_y_drop": len(y),
            "x_missing_by_col_before_fill": x_missing_by_col[x_missing_by_col > 0].to_dict(),
        },
    }


def tree_based_feature_selection(X_train, y_train, random_state=42, cv_splits=5, top_k=10, use_rfecv=False):
    y_train = np.asarray(y_train).ravel()
    models = {
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=random_state),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=1),
    }
    feature_importances = pd.DataFrame(index=X_train.columns, columns=models.keys(), data=0.0)
    for name, model in models.items():
        model.fit(X_train, y_train)
        feature_importances[name] = model.feature_importances_
    feature_importances["Mean_Importance"] = feature_importances.mean(axis=1)
    feature_importances = feature_importances.sort_values("Mean_Importance", ascending=False)
    feature_importances.insert(0, "Rank", np.arange(1, len(feature_importances) + 1))
    selected_features = feature_importances.head(min(top_k, len(feature_importances))).index.tolist()

    if not use_rfecv:
        return selected_features, feature_importances

    rfecv = RFECV(
        estimator=RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", random_state=random_state, n_jobs=-1),
        step=1,
        cv=KFold(n_splits=cv_splits, shuffle=True, random_state=random_state),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    rfecv.fit(X_train.loc[:, selected_features], y_train)
    return X_train.loc[:, selected_features].columns[rfecv.support_].tolist(), feature_importances


def engineer_target_features(
    path_xlsx,
    path_param,
    target_name,
    target_configs=None,
    top_k=10,
    use_rfecv=False,
    manual_features=None,
    random_state=42,
):
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    if target_name not in target_configs:
        raise ValueError(f"Unknown target_name: {target_name}")

    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)
    cfg = target_configs[target_name]
    dataset = build_engineered_dataset(
        path_xlsx=path_xlsx,
        sheet_name=cfg["sheet"],
        x_slice=cfg["x_slice"],
        y_col=cfg["y_col"],
        source_data_deltaH=source_data_deltaH,
        source_data_R_VEC=source_data_R_VEC,
    )

    if manual_features is not None:
        selected_columns = [col for col in manual_features if col in dataset["x_scaled"].columns]
        if not selected_columns:
            raise ValueError(f"manual_features for {target_name} do not match any encoded features.")
        feature_importances = pd.DataFrame(index=dataset["x_scaled"].columns)
        feature_importances["Manual_Selected"] = feature_importances.index.isin(selected_columns).astype(int)
        feature_importances["Rank"] = np.arange(1, len(feature_importances) + 1)
    else:
        selected_columns, feature_importances = tree_based_feature_selection(
            dataset["x_scaled"],
            dataset["y_raw"].values,
            random_state=random_state,
            cv_splits=5,
            top_k=top_k,
            use_rfecv=use_rfecv,
        )

    dataset["selected_columns"] = selected_columns
    dataset["feature_importances"] = feature_importances
    dataset["feature_importance_ranking"] = feature_importances.reset_index().rename(columns={"index": "feature"})
    dataset["target"] = target_name
    return dataset


def engineer_all_targets(
    path_xlsx,
    path_param,
    target_names=None,
    target_configs=None,
    top_k_map=None,
    use_rfecv=False,
    manual_feature_map=None,
    random_state=42,
):
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    target_names = ["TS", "IP", "JS", "YS", "EL"] if target_names is None else target_names
    top_k_map = {} if top_k_map is None else top_k_map
    manual_feature_map = {} if manual_feature_map is None else manual_feature_map

    datasets = {}
    summary_records = []
    importance_tables = {}
    for target_name in target_names:
        dataset = engineer_target_features(
            path_xlsx=path_xlsx,
            path_param=path_param,
            target_name=target_name,
            target_configs=target_configs,
            top_k=top_k_map.get(target_name, 10),
            use_rfecv=False if target_name in manual_feature_map else use_rfecv,
            manual_features=manual_feature_map.get(target_name),
            random_state=random_state,
        )
        datasets[target_name] = dataset
        importance_tables[target_name] = dataset["feature_importances"]
        summary_records.append(
            {
                "target": target_name,
                "sheet": dataset["sheet"],
                "target_col": dataset["target_col"],
                "n_samples": len(dataset["y_raw"]),
                "n_encoded_features": dataset["x_scaled"].shape[1],
                "n_selected_features": len(dataset["selected_columns"]),
                "selected_features": dataset["selected_columns"],
            }
        )

    return datasets, pd.DataFrame(summary_records), importance_tables
