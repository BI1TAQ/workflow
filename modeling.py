import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from xgboost import XGBRegressor

from configs import DEFAULT_TARGET_CONFIGS, seed_everything
from feature_engineering import build_engineered_dataset, load_descriptor_tables, tree_based_feature_selection


DEFAULT_COMPOSITION_COLUMNS = [
    "Fe",
    "Cr",
    "C",
    "N",
    "O",
    "S",
    "P",
    "Nb",
    "Al",
    "Si",
    "Ni",
    "Cu",
    "Mo",
    "Mn",
    "Zr",
    "Y",
    "Co",
    "V",
    "La",
]


class XGBOnlyModel:
    def __init__(self, x_train, y_train, x_test, y_test, xgb_para, random_state=42):
        defaults = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 3,
            "min_child_weight": 1,
            "gamma": 0.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
        }
        config = {**defaults, "random_state": random_state, "n_jobs": 1, **xgb_para}
        self.x_train = x_train
        self.y_train = np.asarray(y_train).ravel()
        self.x_test = x_test
        self.y_test = np.asarray(y_test).ravel()
        self.model = XGBRegressor(**config)

    def fit(self):
        self.model.fit(self.x_train, self.y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)


class TreeEnsembleModel:
    def __init__(self, x_train, y_train, x_test, y_test, model_name, model_para=None, random_state=42):
        self.model_name = model_name
        self.x_train = x_train
        self.y_train = np.asarray(y_train).ravel()
        self.x_test = x_test
        self.y_test = np.asarray(y_test).ravel()
        model_para = {} if model_para is None else model_para

        if model_name == "RandomForest":
            defaults = {
                "n_estimators": 300,
                "max_depth": 3,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "random_state": random_state,
                "n_jobs": -1,
            }
            self.model = RandomForestRegressor(**{**defaults, **model_para})
        elif model_name == "ExtraTrees":
            defaults = {
                "n_estimators": 300,
                "max_depth": 3,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "random_state": random_state,
                "n_jobs": -1,
            }
            self.model = ExtraTreesRegressor(**{**defaults, **model_para})
        elif model_name == "GradientBoosting":
            defaults = {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 3,
                "subsample": 0.8,
                "random_state": random_state,
            }
            self.model = GradientBoostingRegressor(**{**defaults, **model_para})
        else:
            raise ValueError(f"Unsupported tree model name: {model_name}")

    def fit(self):
        self.model.fit(self.x_train, self.y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)


class GPRResidualModel:
    def __init__(self, x_train, y_train, x_test, y_test, kernel, alpha, random_state=42, normalize_y=True):
        self.x_train = x_train
        self.y_train = np.asarray(y_train).ravel()
        self.x_test = x_test
        self.y_test = np.asarray(y_test).ravel()
        self.model = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=normalize_y, random_state=random_state)

    def fit(self, X=None, y=None):
        fit_x = self.x_train if X is None else X
        fit_y = self.y_train if y is None else np.asarray(y).ravel()
        self.model.fit(fit_x, fit_y)
        return self

    def predict(self, X):
        return self.model.predict(X, return_std=True)


class XGBGPRPipelineModel:
    def __init__(self, x_train, y_train, x_test, y_test, xgb_para, kernel, alpha, cv=5, random_state=42, normalize_y=True):
        self.x_train = x_train
        self.y_train = np.asarray(y_train).ravel()
        self.x_test = x_test
        self.y_test = np.asarray(y_test).ravel()
        self.cv = cv
        self.random_state = random_state
        self.xgb_model = XGBOnlyModel(x_train, y_train, x_test, y_test, xgb_para, random_state=random_state)
        self.gpr_model = GPRResidualModel(x_train, y_train, x_test, y_test, kernel=kernel, alpha=alpha, random_state=random_state, normalize_y=normalize_y)

    def fit(self, use_oof_residuals=True):
        self.xgb_model.fit()
        if use_oof_residuals:
            splitter = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            oof_pred = np.full(len(self.y_train), np.nan)
            for train_idx, valid_idx in splitter.split(self.x_train, self.y_train):
                fold_model = clone(self.xgb_model.model)
                fold_model.fit(self.x_train.iloc[train_idx], self.y_train[train_idx])
                oof_pred[valid_idx] = fold_model.predict(self.x_train.iloc[valid_idx])
            residuals = self.y_train - oof_pred
            self.gpr_model.fit(self.x_train, residuals)
        else:
            self.gpr_model.fit(self.x_train, self.y_train - self.xgb_model.predict(self.x_train))
        return self

    def predict(self, X):
        xgb_pred = self.xgb_model.predict(X)
        residual_pred, std = self.gpr_model.predict(X)
        return xgb_pred + residual_pred, std


def default_kernel_builder(n_features):
    return 1.0 * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-5)


def fit_supported_model(
    model_name,
    x_train,
    y_train,
    x_test,
    y_test,
    xgb_para=None,
    tree_model_para_map=None,
    kernel_builder=default_kernel_builder,
    alpha=1e-6,
    cv_splits=5,
    random_state=42,
):
    xgb_para = {} if xgb_para is None else xgb_para
    tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
    tree_model_para = tree_model_para_map.get(model_name, tree_model_para_map) if isinstance(tree_model_para_map, dict) else {}
    if model_name == "XGB":
        return XGBOnlyModel(x_train, y_train, x_test, y_test, xgb_para=xgb_para, random_state=random_state).fit()
    if model_name in {"RandomForest", "ExtraTrees", "GradientBoosting"}:
        return TreeEnsembleModel(
            x_train,
            y_train,
            x_test,
            y_test,
            model_name=model_name,
            model_para=tree_model_para,
            random_state=random_state,
        ).fit()
    if model_name == "GPR":
        return GPRResidualModel(
            x_train,
            y_train,
            x_test,
            y_test,
            kernel=kernel_builder(x_train.shape[1]),
            alpha=alpha,
            random_state=random_state,
        ).fit()
    if model_name == "XGB+GPR":
        return XGBGPRPipelineModel(
            x_train,
            y_train,
            x_test,
            y_test,
            xgb_para=xgb_para,
            kernel=kernel_builder(x_train.shape[1]),
            alpha=alpha,
            cv=cv_splits,
            random_state=random_state,
        ).fit(use_oof_residuals=True)
    raise ValueError(f"Unsupported model name: {model_name}")


def predict_supported_model(model_name, model, X):
    y_pred = model.predict(X)
    if model_name in {"GPR", "XGB+GPR"}:
        y_pred = y_pred[0]
    return np.asarray(y_pred).ravel()


def evaluate_models_cv(
    X,
    y,
    xgb_para,
    tree_model_para_map=None,
    kernel_builder=default_kernel_builder,
    alpha=1e-6,
    cv_splits=5,
    n_repeats=1,
    top_k=10,
    random_state=42,
    use_rfecv=False,
    candidate_models=None,
):
    y = np.asarray(y).ravel()
    candidate_models = ["XGB", "RandomForest", "ExtraTrees", "GradientBoosting", "GPR"] if candidate_models is None else list(candidate_models)
    splitter = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state) if n_repeats == 1 else RepeatedKFold(n_splits=cv_splits, n_repeats=n_repeats, random_state=random_state)

    fold_records = []
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        x_train_raw = X.iloc[train_idx].copy()
        x_test_raw = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        selected_columns, _ = tree_based_feature_selection(x_train_raw, y_train, random_state=random_state + fold_id, cv_splits=cv_splits, top_k=top_k, use_rfecv=use_rfecv)
        x_train = x_train_raw.loc[:, selected_columns]
        x_test = x_test_raw.loc[:, selected_columns]

        model_predictions = {}
        for model_name in candidate_models:
            model = fit_supported_model(
                model_name=model_name,
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                xgb_para=xgb_para,
                tree_model_para_map=tree_model_para_map,
                kernel_builder=kernel_builder,
                alpha=alpha,
                cv_splits=cv_splits,
                random_state=random_state,
            )
            model_predictions[model_name] = predict_supported_model(model_name, model, x_test)

        for model_name, y_pred in model_predictions.items():
            fold_records.append({"fold": fold_id, "model": model_name, "r2": r2_score(y_test, y_pred), "rmse": np.sqrt(mean_squared_error(y_test, y_pred))})

    cv_results = pd.DataFrame(fold_records)
    cv_summary = cv_results.groupby("model", as_index=False).agg(r2_mean=("r2", "mean"), r2_std=("r2", "std"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std")).sort_values("r2_mean", ascending=False).reset_index(drop=True)
    return cv_results, cv_summary


def _build_cv_splitter(cv_splits=5, n_repeats=1, random_state=42):
    if n_repeats == 1:
        return KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    return RepeatedKFold(n_splits=cv_splits, n_repeats=n_repeats, random_state=random_state)


def _select_columns_for_single_target(
    dataset,
    target_name,
    manual_feature_map,
    top_k_map,
    cv_splits,
    use_rfecv,
    random_state,
):
    selected_columns = manual_feature_map.get(target_name)
    if selected_columns is not None:
        selected_columns = [col for col in selected_columns if col in dataset["x_scaled"].columns]
        if not selected_columns:
            raise ValueError(f"manual_feature_map['{target_name}'] does not match any encoded features.")
        return selected_columns
    selected_columns, _ = tree_based_feature_selection(
        dataset["x_scaled"],
        dataset["y_raw"].values,
        random_state=random_state,
        cv_splits=cv_splits,
        top_k=top_k_map.get(target_name, 10),
        use_rfecv=use_rfecv,
    )
    return selected_columns


def evaluate_all_targets(path_xlsx, path_param, target_configs=None, xgb_para_map=None, tree_model_para_map=None, top_k_map=None, alpha_map=None, manual_feature_map=None, cv_splits=5, n_repeats=3, use_rfecv=False, random_state=42, candidate_models=None):
    seed_everything(random_state)
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    xgb_para_map = {} if xgb_para_map is None else xgb_para_map
    tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
    top_k_map = {} if top_k_map is None else top_k_map
    alpha_map = {} if alpha_map is None else alpha_map
    manual_feature_map = {} if manual_feature_map is None else manual_feature_map
    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)

    datasets = {}
    summaries = []
    missing_reports = []
    for target_name, cfg in target_configs.items():
        dataset = build_engineered_dataset(path_xlsx=path_xlsx, sheet_name=cfg["sheet"], x_slice=cfg["x_slice"], y_col=cfg["y_col"], source_data_deltaH=source_data_deltaH, source_data_R_VEC=source_data_R_VEC)
        datasets[target_name] = dataset
        missing_report = dataset["missing_report"].copy()
        missing_report["target"] = target_name
        missing_reports.append(missing_report)

        selected_columns = manual_feature_map.get(target_name)
        if selected_columns is not None:
            selected_columns = [col for col in selected_columns if col in dataset["x_scaled"].columns]
            if not selected_columns:
                raise ValueError(f"manual_feature_map['{target_name}'] does not match any encoded features.")
            dataset["manual_selected_columns"] = selected_columns
            dataset["selected_columns"] = selected_columns

        _, summary = evaluate_models_cv(
            X=dataset["x_scaled"] if selected_columns is None else dataset["x_scaled"].loc[:, selected_columns],
            y=dataset["y_raw"].values,
            xgb_para=xgb_para_map.get(target_name, {}),
            tree_model_para_map=tree_model_para_map.get(target_name, {}),
            kernel_builder=default_kernel_builder,
            alpha=alpha_map.get(target_name, 1e-6),
            cv_splits=cv_splits,
            n_repeats=n_repeats,
            top_k=len(selected_columns) if selected_columns is not None else top_k_map.get(target_name, 10),
            random_state=random_state,
            use_rfecv=False if selected_columns is not None else use_rfecv,
            candidate_models=candidate_models,
        )

        if selected_columns is None:
            dataset["selected_columns"], _ = tree_based_feature_selection(dataset["x_scaled"], dataset["y_raw"].values, random_state=random_state, cv_splits=cv_splits, top_k=top_k_map.get(target_name, 10), use_rfecv=use_rfecv)

        summary.insert(0, "target", target_name)
        summary.insert(1, "sheet", cfg["sheet"])
        summary.insert(2, "target_col", dataset["target_col"])
        summaries.append(summary)

    return datasets, pd.concat(summaries, ignore_index=True), pd.DataFrame(missing_reports)


def select_best_models(performance_summary):
    best_models = (
        performance_summary.sort_values(["target", "r2_mean", "rmse_mean"], ascending=[True, False, True])
        .groupby("target", as_index=False)
        .first()[["target", "model", "r2_mean", "rmse_mean"]]
    )
    return best_models


def evaluate_selected_model_map(
    path_xlsx,
    path_param,
    target_model_map,
    target_configs=None,
    xgb_para_map=None,
    tree_model_para_map=None,
    top_k_map=None,
    alpha_map=None,
    manual_feature_map=None,
    cv_splits=5,
    n_repeats=2,
    use_rfecv=False,
    random_state=42,
):
    seed_everything(random_state)
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    xgb_para_map = {} if xgb_para_map is None else xgb_para_map
    tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
    top_k_map = {} if top_k_map is None else top_k_map
    alpha_map = {} if alpha_map is None else alpha_map
    manual_feature_map = {} if manual_feature_map is None else manual_feature_map

    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)

    fold_results = []
    summary_records = []
    for target_name, model_name in target_model_map.items():
        cfg = target_configs[target_name]
        dataset = build_engineered_dataset(
            path_xlsx=path_xlsx,
            sheet_name=cfg["sheet"],
            x_slice=cfg["x_slice"],
            y_col=cfg["y_col"],
            source_data_deltaH=source_data_deltaH,
            source_data_R_VEC=source_data_R_VEC,
        )

        selected_columns = manual_feature_map.get(target_name)
        if selected_columns is not None:
            selected_columns = [col for col in selected_columns if col in dataset["x_scaled"].columns]
            if not selected_columns:
                raise ValueError(f"manual_feature_map['{target_name}'] does not match any encoded features.")
        else:
            selected_columns, _ = tree_based_feature_selection(
                dataset["x_scaled"],
                dataset["y_raw"].values,
                random_state=random_state,
                cv_splits=cv_splits,
                top_k=top_k_map.get(target_name, 10),
                use_rfecv=use_rfecv,
            )

        cv_results, cv_summary = evaluate_models_cv(
            X=dataset["x_scaled"].loc[:, selected_columns],
            y=dataset["y_raw"].values,
            xgb_para=xgb_para_map.get(target_name, {}),
            tree_model_para_map=tree_model_para_map.get(target_name, {}),
            kernel_builder=default_kernel_builder,
            alpha=alpha_map.get(target_name, 1e-6),
            cv_splits=cv_splits,
            n_repeats=n_repeats,
            top_k=len(selected_columns),
            random_state=random_state,
            use_rfecv=False,
            candidate_models=[model_name],
        )
        cv_results.insert(0, "target", target_name)
        fold_results.append(cv_results)

        row = cv_summary.iloc[0].to_dict()
        row["target"] = target_name
        row["target_col"] = dataset["target_col"]
        row["n_features_selected"] = len(selected_columns)
        row["selected_features"] = selected_columns
        summary_records.append(row)

    return pd.concat(fold_results, ignore_index=True), pd.DataFrame(summary_records)


def fit_selected_targets_on_full_data(
    path_xlsx,
    path_param,
    target_model_map,
    target_configs=None,
    xgb_para_map=None,
    tree_model_para_map=None,
    top_k_map=None,
    alpha_map=None,
    manual_feature_map=None,
    cv_splits=5,
    use_rfecv=False,
    random_state=42,
):
    seed_everything(random_state)
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    xgb_para_map = {} if xgb_para_map is None else xgb_para_map
    tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
    top_k_map = {} if top_k_map is None else top_k_map
    alpha_map = {} if alpha_map is None else alpha_map
    manual_feature_map = {} if manual_feature_map is None else manual_feature_map

    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)

    datasets = {}
    selected_columns_map = {}
    models = {}
    summary_records = []

    for target_name, model_name in target_model_map.items():
        cfg = target_configs[target_name]
        dataset = build_engineered_dataset(
            path_xlsx=path_xlsx,
            sheet_name=cfg["sheet"],
            x_slice=cfg["x_slice"],
            y_col=cfg["y_col"],
            source_data_deltaH=source_data_deltaH,
            source_data_R_VEC=source_data_R_VEC,
        )
        datasets[target_name] = dataset

        selected_columns = manual_feature_map.get(target_name)
        if selected_columns is not None:
            selected_columns = [col for col in selected_columns if col in dataset["x_scaled"].columns]
            if not selected_columns:
                raise ValueError(f"manual_feature_map['{target_name}'] does not match any encoded features.")
        else:
            selected_columns, _ = tree_based_feature_selection(
                dataset["x_scaled"],
                dataset["y_raw"].values,
                random_state=random_state,
                cv_splits=cv_splits,
                top_k=top_k_map.get(target_name, 10),
                use_rfecv=use_rfecv,
            )
        dataset["selected_columns"] = selected_columns
        selected_columns_map[target_name] = selected_columns

        x_train = dataset["x_scaled"].loc[:, selected_columns]
        y_train = dataset["y_raw"].values
        model = fit_supported_model(
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_test=x_train,
            y_test=y_train,
            xgb_para=xgb_para_map.get(target_name, {}),
            tree_model_para_map=tree_model_para_map.get(target_name, {}),
            kernel_builder=default_kernel_builder,
            alpha=alpha_map.get(target_name, 1e-6),
            cv_splits=cv_splits,
            random_state=random_state,
        )

        models[target_name] = model
        summary_records.append(
            {
                "target": target_name,
                "model": model_name,
                "n_samples": len(y_train),
                "n_features_selected": len(selected_columns),
                "selected_features": selected_columns,
                "sheet": dataset["sheet"],
                "target_col": dataset["target_col"],
            }
        )

    return {
        "datasets": datasets,
        "selected_columns": selected_columns_map,
        "models": models,
        "training_summary": pd.DataFrame(summary_records),
    }


def fit_selected_targets_on_best_cv_fold(
    path_xlsx,
    path_param,
    target_model_map,
    target_configs=None,
    xgb_para_map=None,
    tree_model_para_map=None,
    top_k_map=None,
    alpha_map=None,
    manual_feature_map=None,
    cv_splits=5,
    n_repeats=2,
    use_rfecv=False,
    random_state=42,
):
    seed_everything(random_state)
    target_configs = DEFAULT_TARGET_CONFIGS if target_configs is None else target_configs
    xgb_para_map = {} if xgb_para_map is None else xgb_para_map
    tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
    top_k_map = {} if top_k_map is None else top_k_map
    alpha_map = {} if alpha_map is None else alpha_map
    manual_feature_map = {} if manual_feature_map is None else manual_feature_map

    source_data_deltaH, source_data_R_VEC = load_descriptor_tables(path_param)

    datasets = {}
    selected_columns_map = {}
    models = {}
    best_fold_predictions = {}
    best_fold_train_predictions = {}
    summary_records = []

    for target_name, model_name in target_model_map.items():
        cfg = target_configs[target_name]
        dataset = build_engineered_dataset(
            path_xlsx=path_xlsx,
            sheet_name=cfg["sheet"],
            x_slice=cfg["x_slice"],
            y_col=cfg["y_col"],
            source_data_deltaH=source_data_deltaH,
            source_data_R_VEC=source_data_R_VEC,
        )
        datasets[target_name] = dataset

        global_selected_columns = _select_columns_for_single_target(
            dataset=dataset,
            target_name=target_name,
            manual_feature_map=manual_feature_map,
            top_k_map=top_k_map,
            cv_splits=cv_splits,
            use_rfecv=use_rfecv,
            random_state=random_state,
        )

        X_model = dataset["x_scaled"].loc[:, global_selected_columns].copy()
        y_model = np.asarray(dataset["y_raw"]).ravel()

        cv_results, _ = evaluate_models_cv(
            X=X_model,
            y=y_model,
            xgb_para=xgb_para_map.get(target_name, {}),
            tree_model_para_map=tree_model_para_map.get(target_name, {}),
            kernel_builder=default_kernel_builder,
            alpha=alpha_map.get(target_name, 1e-6),
            cv_splits=cv_splits,
            n_repeats=n_repeats,
            top_k=len(global_selected_columns),
            random_state=random_state,
            use_rfecv=False,
            candidate_models=[model_name],
        )
        best_fold_row = (
            cv_results.sort_values(["r2", "rmse"], ascending=[False, True]).iloc[0]
        )
        best_fold_id = int(best_fold_row["fold"])

        splitter = _build_cv_splitter(cv_splits=cv_splits, n_repeats=n_repeats, random_state=random_state)
        train_idx = test_idx = None
        for fold_id, (fold_train_idx, fold_test_idx) in enumerate(splitter.split(X_model, y_model), start=1):
            if fold_id == best_fold_id:
                train_idx = fold_train_idx
                test_idx = fold_test_idx
                break
        if train_idx is None or test_idx is None:
            raise ValueError(f"Unable to reconstruct best fold {best_fold_id} for target '{target_name}'.")

        x_train_raw = X_model.iloc[train_idx].copy()
        x_test_raw = X_model.iloc[test_idx].copy()
        y_train = y_model[train_idx]
        y_test = y_model[test_idx]

        fold_selected_columns, _ = tree_based_feature_selection(
            x_train_raw,
            y_train,
            random_state=random_state + best_fold_id,
            cv_splits=cv_splits,
            top_k=len(global_selected_columns),
            use_rfecv=False,
        )

        x_train = x_train_raw.loc[:, fold_selected_columns]
        x_test = x_test_raw.loc[:, fold_selected_columns]

        model = fit_supported_model(
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            xgb_para=xgb_para_map.get(target_name, {}),
            tree_model_para_map=tree_model_para_map.get(target_name, {}),
            kernel_builder=default_kernel_builder,
            alpha=alpha_map.get(target_name, 1e-6),
            cv_splits=cv_splits,
            random_state=random_state,
        )

        y_pred_train = predict_supported_model(model_name, model, x_train)
        y_pred_test = predict_supported_model(model_name, model, x_test)
        selected_columns_map[target_name] = fold_selected_columns
        models[target_name] = model
        dataset["selected_columns"] = fold_selected_columns

        best_fold_train_predictions[target_name] = pd.DataFrame(
            {
                "row_index": train_idx,
                "y_true": y_train,
                "y_pred": y_pred_train,
            }
        ).reset_index(drop=True)
        best_fold_predictions[target_name] = pd.DataFrame(
            {
                "row_index": test_idx,
                "y_true": y_test,
                "y_pred": y_pred_test,
            }
        ).reset_index(drop=True)

        summary_records.append(
            {
                "target": target_name,
                "model": model_name,
                "sheet": dataset["sheet"],
                "target_col": dataset["target_col"],
                "best_fold": best_fold_id,
                "best_fold_r2": float(best_fold_row["r2"]),
                "best_fold_rmse": float(best_fold_row["rmse"]),
                "n_train_samples": len(train_idx),
                "n_valid_samples": len(test_idx),
                "n_features_selected": len(fold_selected_columns),
                "selected_features": fold_selected_columns,
            }
        )

    return {
        "datasets": datasets,
        "selected_columns": selected_columns_map,
        "models": models,
        "training_summary": pd.DataFrame(summary_records),
        "best_fold_train_predictions": best_fold_train_predictions,
        "best_fold_predictions": best_fold_predictions,
        "fit_scope": "best_cv_fold_train_split",
    }


def predict_selected_targets_on_full_data(final_fit_result):
    prediction_tables = {}
    for target_name, model in final_fit_result["models"].items():
        dataset = final_fit_result["datasets"][target_name]
        selected_columns = final_fit_result["selected_columns"][target_name]
        x_full = dataset["x_scaled"].loc[:, selected_columns]
        y_true = np.asarray(dataset["y_raw"]).ravel()

        if hasattr(model, "predict"):
            y_pred = model.predict(x_full)
            if isinstance(y_pred, tuple):
                y_pred = y_pred[0]
        else:
            raise ValueError(f"Model for {target_name} does not support predict().")

        prediction_tables[target_name] = pd.DataFrame(
            {
                "y_true": y_true,
                "y_pred": np.asarray(y_pred).ravel(),
            }
        )
    return prediction_tables


def plot_selected_target_predictions(final_fit_result, targets=None, ncols=2, figsize_per_panel=(6, 5)):
    import math
    import matplotlib.pyplot as plt

    prediction_tables = predict_selected_targets_on_full_data(final_fit_result)
    targets = list(prediction_tables.keys()) if targets is None else targets
    targets = [target for target in targets if target in prediction_tables]
    if not targets:
        raise ValueError("No valid targets available for plotting.")

    ncols = min(ncols, len(targets))
    nrows = math.ceil(len(targets) / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, target_name in zip(axes, targets):
        pred_df = prediction_tables[target_name]
        y_true = pred_df["y_true"].to_numpy()
        y_pred = pred_df["y_pred"].to_numpy()
        min_v = min(y_true.min(), y_pred.min())
        max_v = max(y_true.max(), y_pred.max())
        ax.scatter(y_true, y_pred, alpha=0.7)
        ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1)
        ax.set_title(f"{target_name} Prediction")
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")

    for ax in axes[len(targets):]:
        ax.axis("off")

    fig.tight_layout()
    return fig, axes[: len(targets)], prediction_tables


def plot_composition_radar(
    data,
    row=0,
    composition_columns=None,
    drop_zero_columns=False,
    max_value=None,
    title=None,
    fill_alpha=0.25,
    line_color="#f28e2b",
    fill_color="#f6c27a",
    figsize=(6, 6),
):
    import matplotlib.pyplot as plt

    if isinstance(data, pd.Series):
        sample = data.copy()
        source_df = pd.DataFrame([sample])
    elif isinstance(data, pd.DataFrame):
        if len(data) == 0:
            raise ValueError("The input DataFrame is empty.")
        source_df = data.copy()
        sample = source_df.iloc[row].copy()
    else:
        raise TypeError("data must be a pandas Series or DataFrame.")

    if composition_columns is None:
        composition_columns = [col for col in DEFAULT_COMPOSITION_COLUMNS if col in source_df.columns]
    else:
        composition_columns = [col for col in composition_columns if col in source_df.columns]

    if not composition_columns:
        raise ValueError("No composition columns were found in the input data.")

    values = sample.loc[composition_columns].astype(float)
    if drop_zero_columns:
        non_zero_mask = values.abs() > 1e-12
        composition_columns = values.index[non_zero_mask].tolist()
        values = values.loc[composition_columns]
        if not composition_columns:
            raise ValueError("All selected composition columns are zero.")

    angles = np.linspace(0, 2 * np.pi, len(composition_columns), endpoint=False)
    values_closed = np.concatenate([values.to_numpy(), [values.iloc[0]]])
    angles_closed = np.concatenate([angles, [angles[0]]])

    if max_value is None:
        max_value = float(np.ceil(values.max() / 5.0) * 5.0)
        max_value = 5.0 if max_value <= 0 else max_value

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    ax.plot(angles_closed, values_closed, color=line_color, linewidth=1.5)
    ax.fill(angles_closed, values_closed, color=fill_color, alpha=fill_alpha)
    ax.set_xticks(angles)
    ax.set_xticklabels(composition_columns, fontsize=11)
    ax.set_ylim(0, max_value)
    ax.set_title(title or f"Composition Radar (row {row})", pad=20)
    ax.grid(True, linestyle="-", linewidth=0.6, alpha=0.7)
    return fig, ax, values
