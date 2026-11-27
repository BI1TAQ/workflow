import numpy as np
import pandas as pd
import record_data

from configs import DEFAULT_TARGET_CONFIGS, RAW_INPUT_COLUMNS, seed_everything
from feature_engineering import align_raw_input_columns, build_engineered_dataset, load_descriptor_tables, tree_based_feature_selection
from modeling import default_kernel_builder, fit_supported_model, predict_supported_model


class ThreeObjectiveParetoPipeline:
    def __init__(self, path_xlsx, path_param, target_model_map=None, top_k_map=None, xgb_para_map=None, tree_model_para_map=None, alpha_map=None, manual_feature_map=None, cv_splits=5, use_rfecv=False, random_state=42):
        self.path_xlsx = path_xlsx
        self.path_param = path_param
        self.target_model_map = {"TS": "XGB", "IP": "XGB", "JS": "RandomForest"} if target_model_map is None else target_model_map
        self.top_k_map = {} if top_k_map is None else top_k_map
        self.xgb_para_map = {} if xgb_para_map is None else xgb_para_map
        self.tree_model_para_map = {} if tree_model_para_map is None else tree_model_para_map
        self.alpha_map = {} if alpha_map is None else alpha_map
        self.manual_feature_map = {} if manual_feature_map is None else manual_feature_map
        self.cv_splits = cv_splits
        self.use_rfecv = use_rfecv
        self.random_state = random_state
        self.source_data_deltaH = None
        self.source_data_R_VEC = None
        self.datasets = {}
        self.selected_columns = {}
        self.models = {}
        self.training_summary = None

    def fit(self):
        seed_everything(self.random_state)
        self.source_data_deltaH, self.source_data_R_VEC = load_descriptor_tables(self.path_param)
        summary_records = []
        for target_name, model_name in self.target_model_map.items():
            cfg = DEFAULT_TARGET_CONFIGS[target_name]
            dataset = build_engineered_dataset(self.path_xlsx, cfg["sheet"], cfg["x_slice"], cfg["y_col"], self.source_data_deltaH, self.source_data_R_VEC)
            self.datasets[target_name] = dataset
            selected_columns = self.manual_feature_map.get(target_name)
            if selected_columns is not None:
                selected_columns = [col for col in selected_columns if col in dataset["x_scaled"].columns]
                if not selected_columns:
                    raise ValueError(f"manual_feature_map['{target_name}'] does not match any encoded features.")
            else:
                selected_columns, _ = tree_based_feature_selection(dataset["x_scaled"], dataset["y_raw"].values, random_state=self.random_state, cv_splits=self.cv_splits, top_k=self.top_k_map.get(target_name, 10), use_rfecv=self.use_rfecv)
            self.selected_columns[target_name] = selected_columns
            x_train = dataset["x_scaled"].loc[:, selected_columns]
            y_train = dataset["y_raw"].values
            model = fit_supported_model(
                model_name=model_name,
                x_train=x_train,
                y_train=y_train,
                x_test=x_train,
                y_test=y_train,
                xgb_para=self.xgb_para_map.get(target_name, {}),
                tree_model_para_map=self.tree_model_para_map.get(target_name, {}),
                kernel_builder=default_kernel_builder,
                alpha=self.alpha_map.get(target_name, 1e-6),
                cv_splits=self.cv_splits,
                random_state=self.random_state,
            )
            self.models[target_name] = model
            summary_records.append({"target": target_name, "model": model_name, "n_samples": len(y_train), "n_features_selected": len(selected_columns), "target_col": dataset["target_col"], "sheet": dataset["sheet"]})
        self.training_summary = pd.DataFrame(summary_records)
        return self

    def _predict_single_target(self, target_name, encoded_x):
        dataset = self.datasets[target_name]
        scaled_x = pd.DataFrame(dataset["scaler_x"].transform(encoded_x), columns=encoded_x.columns, index=encoded_x.index)
        selected_x = scaled_x.loc[:, self.selected_columns[target_name]]
        model = self.models[target_name]
        model_name = self.target_model_map[target_name]
        return predict_supported_model(model_name, model, selected_x)

    def predict_from_raw(self, raw_x):
        aligned_raw = raw_x.copy()
        encoded_x = record_data.record(aligned_raw, self.source_data_deltaH, self.source_data_R_VEC)
        encoded_x.index = aligned_raw.index
        prediction_df = pd.DataFrame({target_name: self._predict_single_target(target_name, encoded_x) for target_name in self.target_model_map}, index=aligned_raw.index)
        return pd.concat([aligned_raw.reset_index(drop=True), prediction_df.reset_index(drop=True)], axis=1)

    def predict_from_encoded(self, encoded_x, raw_x=None):
        encoded_df = encoded_x.copy().reset_index(drop=True)
        raw_df = None if raw_x is None else raw_x.copy().reset_index(drop=True)
        if raw_df is not None and len(raw_df) != len(encoded_df):
            raise ValueError("raw_x and encoded_x must have the same number of rows.")
        prediction_df = pd.DataFrame({target_name: self._predict_single_target(target_name, encoded_df) for target_name in self.target_model_map}, index=encoded_df.index)
        if raw_df is None:
            return pd.concat([encoded_df.reset_index(drop=True), prediction_df.reset_index(drop=True)], axis=1)
        return pd.concat([raw_df.reset_index(drop=True), encoded_df.reset_index(drop=True), prediction_df.reset_index(drop=True)], axis=1)

    def analyze_pareto(self, candidate_raw_x, maximize_targets=None):
        import torch
        from botorch.utils.multi_objective.pareto import is_non_dominated
        maximize_targets = list(self.target_model_map.keys()) if maximize_targets is None else maximize_targets
        prediction_df = self.predict_from_raw(candidate_raw_x)
        objective_df = prediction_df.loc[:, maximize_targets].copy()
        pareto_mask = is_non_dominated(torch.tensor(objective_df.values, dtype=torch.double)).cpu().numpy()
        return {"all_predictions": prediction_df, "objective_df": objective_df, "pareto_mask": pareto_mask, "pareto_results": prediction_df.loc[pareto_mask].reset_index(drop=True), "pareto_count": int(pareto_mask.sum()), "correlation": objective_df.corr()}

    def analyze_pareto_encoded(self, candidate_encoded_x, candidate_raw_x=None, maximize_targets=None):
        import torch
        from botorch.utils.multi_objective.pareto import is_non_dominated
        maximize_targets = list(self.target_model_map.keys()) if maximize_targets is None else maximize_targets
        prediction_df = self.predict_from_encoded(candidate_encoded_x, raw_x=candidate_raw_x)
        objective_df = prediction_df.loc[:, maximize_targets].copy()
        pareto_mask = is_non_dominated(torch.tensor(objective_df.values, dtype=torch.double)).cpu().numpy()
        return {"all_predictions": prediction_df, "objective_df": objective_df, "pareto_mask": pareto_mask, "pareto_results": prediction_df.loc[pareto_mask].reset_index(drop=True), "pareto_count": int(pareto_mask.sum()), "correlation": objective_df.corr()}

    def extract_common_initial_points(self, target_names=None):
        target_names = list(self.target_model_map.keys()) if target_names is None else list(target_names)
        if not target_names:
            raise ValueError("target_names must contain at least one target.")

        def _normalize_raw_keys(raw_df):
            normalized = align_raw_input_columns(raw_df).copy()
            for col in RAW_INPUT_COLUMNS:
                normalized[col] = pd.to_numeric(normalized[col], errors="coerce").astype(float).round(10)
            return normalized

        merged_df = None
        report_records = []
        for target_name in target_names:
            if target_name not in self.datasets:
                raise ValueError(f"Target '{target_name}' has not been fitted in the current pipeline.")

            dataset = self.datasets[target_name]
            raw_aligned = _normalize_raw_keys(dataset["x_raw"]).reset_index(drop=True)
            target_frame = raw_aligned.copy()
            target_frame[target_name] = dataset["y_raw"].to_numpy()

            # If the same composition/process appears multiple times for one target,
            # average the measured property before building the overlap set.
            grouped = target_frame.groupby(RAW_INPUT_COLUMNS, as_index=False)[target_name].mean()
            report_records.append(
                {
                    "target": target_name,
                    "raw_rows": len(dataset["x_raw"]),
                    "unique_points": len(grouped),
                }
            )

            if merged_df is None:
                merged_df = grouped
            else:
                merged_df = merged_df.merge(grouped, on=RAW_INPUT_COLUMNS, how="inner")

        if merged_df is None or merged_df.empty:
            raise ValueError("No common raw points were found across the requested targets.")

        observed_raw_x = merged_df.loc[:, RAW_INPUT_COLUMNS].reset_index(drop=True)
        observed_objectives = merged_df.loc[:, target_names].reset_index(drop=True)
        observed_encoded_x = record_data.record(observed_raw_x, self.source_data_deltaH, self.source_data_R_VEC).reset_index(drop=True)

        overlap_report = pd.DataFrame(report_records)
        overlap_report = pd.concat(
            [
                overlap_report,
                pd.DataFrame(
                    [
                        {
                            "target": "common_overlap",
                            "raw_rows": np.nan,
                            "unique_points": len(observed_raw_x),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        return {
            "observed_raw_x": observed_raw_x,
            "observed_encoded_x": observed_encoded_x,
            "observed_objectives": observed_objectives,
            "overlap_report": overlap_report,
        }


class ThreeObjectiveDiscreteBO:
    def __init__(
        self,
        pareto_pipeline,
        candidate_raw_x,
        candidate_encoded_x,
        observed_raw_x=None,
        observed_encoded_x=None,
        observed_objectives=None,
        objective_names=None,
        objective_constraints=None,
        random_state=42,
    ):
        self.pareto_pipeline = pareto_pipeline
        self.candidate_raw_x = candidate_raw_x.reset_index(drop=True).copy()
        self.candidate_encoded_x = candidate_encoded_x.reset_index(drop=True).copy()
        self.observed_raw_x = None if observed_raw_x is None else observed_raw_x.reset_index(drop=True).copy()
        self.observed_encoded_x = None if observed_encoded_x is None else observed_encoded_x.reset_index(drop=True).copy()
        self.observed_objectives = None if observed_objectives is None else observed_objectives.reset_index(drop=True).copy()
        self.objective_names = ["TS", "IP", "JS"] if objective_names is None else objective_names
        self.objective_constraints = {} if objective_constraints is None else dict(objective_constraints)
        self.random_state = random_state
        self.pool_predictions = None
        self.pool_x = None
        self.pool_y = None
        self.observed_predictions = None
        self.observed_x = None
        self.observed_y = None
        self.selected_indices = None
        self.history = None
        if len(self.candidate_raw_x) != len(self.candidate_encoded_x):
            raise ValueError("candidate_raw_x and candidate_encoded_x must have the same number of rows.")
        if self.observed_raw_x is not None and self.observed_encoded_x is not None and len(self.observed_raw_x) != len(self.observed_encoded_x):
            raise ValueError("observed_raw_x and observed_encoded_x must have the same number of rows.")
        if self.observed_objectives is not None:
            if self.observed_raw_x is None or self.observed_encoded_x is None:
                raise ValueError("observed_objectives requires observed_raw_x and observed_encoded_x.")
            if len(self.observed_objectives) != len(self.observed_raw_x):
                raise ValueError("observed_objectives must have the same number of rows as observed_raw_x.")

    def _build_constraint_mask(self, prediction_df):
        if not self.objective_constraints:
            return np.ones(len(prediction_df), dtype=bool)
        feasible_mask = np.ones(len(prediction_df), dtype=bool)
        for objective_name, min_value in self.objective_constraints.items():
            if objective_name not in prediction_df.columns:
                raise ValueError(f"Constraint objective '{objective_name}' not found in prediction table.")
            feasible_mask &= prediction_df[objective_name] > min_value
        return feasible_mask

    def prepare_pool(self):
        import torch
        from sklearn.preprocessing import StandardScaler
        seed_everything(self.random_state)
        self.pool_predictions = self.pareto_pipeline.predict_from_encoded(self.candidate_encoded_x, raw_x=self.candidate_raw_x).reset_index(drop=True)
        feasible_pool_mask = self._build_constraint_mask(self.pool_predictions)
        if not feasible_pool_mask.any():
            raise ValueError("No virtual candidates satisfy the hard objective constraints.")
        self.candidate_raw_x = self.candidate_raw_x.loc[feasible_pool_mask].reset_index(drop=True)
        self.candidate_encoded_x = self.candidate_encoded_x.loc[feasible_pool_mask].reset_index(drop=True)
        self.pool_predictions = self.pool_predictions.loc[feasible_pool_mask].reset_index(drop=True)
        scaler_x = StandardScaler()
        self.pool_x = torch.tensor(scaler_x.fit_transform(self.candidate_encoded_x), dtype=torch.double)
        self.pool_y = torch.tensor(self.pool_predictions.loc[:, self.objective_names].to_numpy(), dtype=torch.double)
        if self.observed_raw_x is not None and self.observed_encoded_x is not None and len(self.observed_raw_x) > 0:
            if self.observed_objectives is not None:
                missing_objectives = [name for name in self.objective_names if name not in self.observed_objectives.columns]
                if missing_objectives:
                    raise ValueError(f"observed_objectives is missing columns: {missing_objectives}")
                observed_objective_df = self.observed_objectives.loc[:, self.objective_names].reset_index(drop=True)
                feasible_observed_mask = self._build_constraint_mask(observed_objective_df)
                self.observed_raw_x = self.observed_raw_x.loc[feasible_observed_mask].reset_index(drop=True)
                self.observed_encoded_x = self.observed_encoded_x.loc[feasible_observed_mask].reset_index(drop=True)
                self.observed_objectives = observed_objective_df.loc[feasible_observed_mask].reset_index(drop=True)
                self.observed_predictions = pd.concat(
                    [
                        self.observed_raw_x.reset_index(drop=True),
                        self.observed_encoded_x.reset_index(drop=True),
                        self.observed_objectives.reset_index(drop=True),
                    ],
                    axis=1,
                )
                self.observed_x = torch.tensor(scaler_x.transform(self.observed_encoded_x), dtype=torch.double)
                self.observed_y = torch.tensor(self.observed_objectives.to_numpy(), dtype=torch.double)
                return self

            self.observed_predictions = self.pareto_pipeline.predict_from_encoded(self.observed_encoded_x, raw_x=self.observed_raw_x).reset_index(drop=True)
            feasible_observed_mask = self._build_constraint_mask(self.observed_predictions)
            self.observed_raw_x = self.observed_raw_x.loc[feasible_observed_mask].reset_index(drop=True)
            self.observed_encoded_x = self.observed_encoded_x.loc[feasible_observed_mask].reset_index(drop=True)
            self.observed_predictions = self.observed_predictions.loc[feasible_observed_mask].reset_index(drop=True)
            self.observed_x = torch.tensor(scaler_x.transform(self.observed_encoded_x), dtype=torch.double)
            self.observed_y = torch.tensor(self.observed_predictions.loc[:, self.objective_names].to_numpy(), dtype=torch.double)
        return self

    @staticmethod
    def _build_model(train_x, train_y):
        from botorch.models.gp_regression import SingleTaskGP
        from botorch.models.model_list_gp_regression import ModelListGP
        from botorch.models.transforms import Normalize
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
        models = [SingleTaskGP(train_x, train_y[..., i : i + 1], input_transform=Normalize(d=train_x.shape[-1]), outcome_transform=Standardize(m=1)) for i in range(train_y.shape[-1])]
        model = ModelListGP(*models)
        return SumMarginalLogLikelihood(model.likelihood, model), model

    def _match_initial_raw_indices(self, initial_raw_x, initial_match_columns=None):
        if initial_raw_x is None:
            return None

        initial_raw_x = initial_raw_x.reset_index(drop=True).copy()
        if initial_match_columns is None:
            initial_match_columns = [col for col in initial_raw_x.columns if col in self.candidate_raw_x.columns]
        else:
            initial_match_columns = [col for col in initial_match_columns if col in initial_raw_x.columns and col in self.candidate_raw_x.columns]
        if not initial_match_columns:
            raise ValueError("No common columns are available to match explicit initial BO points.")

        def make_key_frame(df):
            key_df = df.loc[:, initial_match_columns].copy()
            for col in initial_match_columns:
                key_df[col] = pd.to_numeric(key_df[col], errors="ignore")
                if pd.api.types.is_numeric_dtype(key_df[col]):
                    key_df[col] = key_df[col].round(10)
                else:
                    key_df[col] = key_df[col].astype(str)
            return key_df

        candidate_key_df = make_key_frame(self.candidate_raw_x)
        initial_key_df = make_key_frame(initial_raw_x)

        candidate_lookup = {}
        for candidate_idx, key_values in candidate_key_df.iterrows():
            candidate_lookup.setdefault(tuple(key_values.tolist()), []).append(candidate_idx)

        matched_indices = []
        missing_keys = []
        for _, key_values in initial_key_df.iterrows():
            key = tuple(key_values.tolist())
            available_indices = candidate_lookup.get(key, [])
            if not available_indices:
                missing_keys.append(key)
                continue
            matched_indices.append(int(available_indices.pop(0)))

        if missing_keys:
            raise ValueError(
                "Some explicit initial BO points were not found in the candidate pool "
                f"after filtering. Missing count: {len(missing_keys)}."
            )
        if len(set(matched_indices)) != len(matched_indices):
            raise ValueError("Explicit initial BO points matched duplicate candidate-pool indices.")
        return np.array(matched_indices, dtype=int)

    def run(
        self,
        init_points=32,
        batch_size=4,
        n_batches=10,
        mc_samples=128,
        acquisition_name="qEHVI",
        initial_raw_x=None,
        initial_match_columns=None,
        target_objectives=None,
        stop_on_target=False,
        target_tolerance=0.0,
        discrete_acqf_max_batch_size=2048,
    ):
        import torch
        from botorch import fit_gpytorch_mll
        from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
        from botorch.optim.optimize import optimize_acqf_discrete
        from botorch.sampling.normal import SobolQMCNormalSampler
        from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
        from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning

        seed_everything(self.random_state)
        if self.pool_x is None or self.pool_y is None:
            self.prepare_pool()
        n_candidates = self.pool_x.shape[0]
        if init_points >= n_candidates:
            raise ValueError("init_points must be smaller than the candidate pool size.")

        acquisition_aliases = {
            "qEHVI": "qEHVI",
            "qExpectedHypervolumeImprovement": "qEHVI",
        }
        acquisition_name = acquisition_aliases.get(acquisition_name, acquisition_name)
        if acquisition_name != "qEHVI":
            raise ValueError("Only qEHVI is supported in the current BO workflow.")

        if target_objectives is not None:
            target_objectives = {name: float(target_objectives[name]) for name in self.objective_names if name in target_objectives}
            missing_targets = [name for name in self.objective_names if name not in target_objectives]
            if missing_targets:
                raise ValueError(f"target_objectives is missing objective columns: {missing_targets}")

        rng = np.random.default_rng(self.random_state)
        initial_idx = self._match_initial_raw_indices(initial_raw_x, initial_match_columns=initial_match_columns)
        if initial_idx is None:
            initial_idx = rng.choice(n_candidates, size=init_points, replace=False)
        else:
            if len(initial_idx) >= n_candidates:
                raise ValueError("The explicit initial BO points must be fewer than the candidate pool size.")
            init_points = len(initial_idx)
        selected_idx = list(initial_idx.tolist())
        selection_records = [
            {
                "selection_order": order,
                "pool_index": int(pool_idx),
                "batch": 0,
                "batch_position": order,
                "stage": "initial",
            }
            for order, pool_idx in enumerate(selected_idx, start=1)
        ]

        def build_target_hit_info(current_selected_idx, current_selection_records):
            if target_objectives is None:
                return {}
            current_selected_df = self.pool_predictions.iloc[current_selected_idx].reset_index(drop=True)
            target_values = pd.Series(target_objectives).loc[self.objective_names]
            target_mask = (
                current_selected_df.loc[:, self.objective_names].astype(float)
                > (target_values.astype(float) - target_tolerance)
            ).all(axis=1)
            if not target_mask.any():
                return {
                    "target_achieved": False,
                    "target_hit_batch": np.nan,
                    "target_hit_selection_order": np.nan,
                    "target_hit_pool_index": np.nan,
                    "target_hit_min_margin": np.nan,
                }

            first_hit_position = int(np.where(target_mask.to_numpy())[0][0])
            first_hit_record = current_selection_records[first_hit_position]
            first_hit_objectives = current_selected_df.loc[first_hit_position, self.objective_names].astype(float)
            first_hit_margins = first_hit_objectives - target_values.astype(float)
            return {
                "target_achieved": True,
                "target_hit_batch": int(first_hit_record["batch"]),
                "target_hit_selection_order": int(first_hit_record["selection_order"]),
                "target_hit_pool_index": int(first_hit_record["pool_index"]),
                "target_hit_min_margin": float(first_hit_margins.min()),
            }

        available_mask = np.ones(n_candidates, dtype=bool)
        available_mask[initial_idx] = False

        selected_x = self.pool_x[selected_idx]
        selected_y = self.pool_y[selected_idx]
        train_x = torch.cat([self.observed_x, selected_x], dim=0) if self.observed_x is not None and self.observed_y is not None else selected_x
        train_y = torch.cat([self.observed_y, selected_y], dim=0) if self.observed_x is not None and self.observed_y is not None else selected_y

        history = []
        ref_point = train_y.min(dim=0).values - 0.1
        initial_history_record = {
            "batch": 0,
            "n_selected": len(selected_idx),
            "hypervolume": float(__import__("botorch").utils.multi_objective.box_decompositions.dominated.DominatedPartitioning(ref_point=ref_point, Y=train_y).compute_hypervolume().item()),
        }
        initial_history_record.update(build_target_hit_info(selected_idx, selection_records))
        history.append(initial_history_record)

        for batch_id in range(1, n_batches + 1):
            if stop_on_target and history[-1].get("target_achieved", False):
                break
            mll, model = self._build_model(train_x, train_y)
            fit_gpytorch_mll(mll)
            ref_point = train_y.min(dim=0).values - 0.1
            with torch.no_grad():
                posterior_mean = model.posterior(train_x).mean
            partitioning = FastNondominatedPartitioning(ref_point=ref_point, Y=posterior_mean)
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]))
            acq_func = qExpectedHypervolumeImprovement(
                model=model,
                ref_point=ref_point.tolist(),
                partitioning=partitioning,
                sampler=sampler,
            )
            available_x = self.pool_x[available_mask]
            available_indices = np.where(available_mask)[0]
            if len(available_indices) == 0:
                break
            new_x, _ = optimize_acqf_discrete(
                acq_function=acq_func,
                q=min(batch_size, len(available_indices)),
                choices=available_x,
                unique=True,
                max_batch_size=discrete_acqf_max_batch_size,
            )
            chosen_pool_indices = []
            for row in new_x:
                match = torch.isclose(available_x, row.unsqueeze(0)).all(dim=1)
                chosen_pool_indices.append(int(available_indices[torch.where(match)[0][0].item()]))
            selected_idx.extend(chosen_pool_indices)
            selection_records.extend(
                [
                    {
                        "selection_order": len(selected_idx) - len(chosen_pool_indices) + pos,
                        "pool_index": int(pool_idx),
                        "batch": batch_id,
                        "batch_position": pos,
                        "stage": "bo_batch",
                    }
                    for pos, pool_idx in enumerate(chosen_pool_indices, start=1)
                ]
            )
            available_mask[chosen_pool_indices] = False
            selected_x = self.pool_x[selected_idx]
            selected_y = self.pool_y[selected_idx]
            train_x = torch.cat([self.observed_x, selected_x], dim=0) if self.observed_x is not None and self.observed_y is not None else selected_x
            train_y = torch.cat([self.observed_y, selected_y], dim=0) if self.observed_x is not None and self.observed_y is not None else selected_y
            history_record = {
                "batch": batch_id,
                "n_selected": len(selected_idx),
                "hypervolume": float(__import__("botorch").utils.multi_objective.box_decompositions.dominated.DominatedPartitioning(ref_point=ref_point, Y=train_y).compute_hypervolume().item()),
            }
            history_record.update(build_target_hit_info(selected_idx, selection_records))
            history.append(history_record)

        self.selected_indices = selected_idx
        self.history = pd.DataFrame(history)
        selection_trace = pd.DataFrame(selection_records)
        selected_candidates = pd.concat(
            [
                selection_trace.reset_index(drop=True),
                self.pool_predictions.iloc[selected_idx].reset_index(drop=True),
            ],
            axis=1,
        )
        selected_candidates["source"] = "virtual_selected"
        target_hit_summary = pd.DataFrame()
        if target_objectives is not None:
            target_values = pd.Series(target_objectives).loc[self.objective_names]
            selected_objective_df = selected_candidates.loc[:, self.objective_names].astype(float)
            selected_candidates["target_achieved"] = (
                selected_objective_df > (target_values.astype(float) - target_tolerance)
            ).all(axis=1)
            selected_candidates["target_min_margin"] = selected_objective_df.subtract(target_values, axis=1).min(axis=1)
            hit_rows = selected_candidates[selected_candidates["target_achieved"]].copy()
            if not hit_rows.empty:
                first_hit = hit_rows.sort_values("selection_order").iloc[0]
                target_hit_summary = pd.DataFrame(
                    [
                        {
                            "target_achieved": True,
                            "target_hit_batch": int(first_hit["batch"]),
                            "target_hit_selection_order": int(first_hit["selection_order"]),
                            "target_hit_pool_index": int(first_hit["pool_index"]),
                            "target_hit_min_margin": float(first_hit["target_min_margin"]),
                            **{f"target_{name}": target_objectives[name] for name in self.objective_names},
                            **{f"hit_{name}": float(first_hit[name]) for name in self.objective_names},
                        }
                    ]
                )
            else:
                target_hit_summary = pd.DataFrame(
                    [
                        {
                            "target_achieved": False,
                            "target_hit_batch": np.nan,
                            "target_hit_selection_order": np.nan,
                            "target_hit_pool_index": np.nan,
                            "target_hit_min_margin": np.nan,
                            **{f"target_{name}": target_objectives[name] for name in self.objective_names},
                        }
                    ]
                )
        if self.observed_predictions is not None:
            observed_frame = self.observed_predictions.copy().reset_index(drop=True)
            observed_frame["selection_order"] = np.nan
            observed_frame["pool_index"] = np.nan
            observed_frame["batch"] = -1
            observed_frame["batch_position"] = np.nan
            observed_frame["stage"] = "observed"
            observed_frame["source"] = "observed"
            combined_selected = pd.concat([observed_frame, selected_candidates], ignore_index=True, sort=False)
        else:
            combined_selected = selected_candidates.copy()
        return {
            "acquisition_name": acquisition_name,
            "history": self.history,
            "selected_indices": selected_idx,
            "selection_trace": selection_trace,
            "objective_constraints": self.objective_constraints,
            "target_objectives": target_objectives,
            "target_hit_summary": target_hit_summary,
            "selected_candidates": selected_candidates,
            "combined_selected_candidates": combined_selected,
            "selected_objectives": pd.DataFrame(self.pool_y[selected_idx].numpy(), columns=self.objective_names),
        }
