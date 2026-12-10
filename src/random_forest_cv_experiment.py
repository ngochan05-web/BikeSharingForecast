"""Explicit execution of the authorized reference Random Forest temporal CV."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from src.config import CLEANED_HOUR_DATA_PATH, PROJECT_ROOT
from src.cv_feature_engineering import CV_CANDIDATE_FEATURES, CV_CATEGORICAL_FEATURES, CV_DERIVED_FEATURES, CV_RAW_FEATURES
from src.data_splitting import load_temporal_boundaries, validate_cleaned_input
from src.metrics import calculate_regression_metrics
from src.random_forest_cv import (
    REFERENCE_PARAMS, evaluate_random_forest_cv, fit_random_forest_cv,
    membership_to_positional_splits, predict_random_forest_cv_with_diagnostics,
)

ROOT = PROJECT_ROOT
PREP = ROOT / "outputs/cross_validation/random_forest/preparation"
OUT = ROOT / "outputs/cross_validation/random_forest/reference"
CONTRACT = ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json"
SCHEMA = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
MEMBERSHIP = ROOT / "outputs/cross_validation/temporal_cv_membership.csv"
FOLD_SUMMARY = ROOT / "outputs/cross_validation/temporal_cv_fold_summary.csv"
BASELINE_OOF = ROOT / "outputs/cross_validation/baselines/baseline_cv_oof_predictions.csv"
BASELINE_FOLD = ROOT / "outputs/cross_validation/baselines/baseline_cv_fold_metrics.csv"
BASELINE_SUMMARY = ROOT / "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv"
LINEAR_OOF = ROOT / "outputs/cross_validation/linear_regression/linear_cv_oof_predictions.csv"
LINEAR_SUMMARY = ROOT / "outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv"
HANDOFF = PREP / "step7d2_handoff.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight() -> dict[str, Any]:
    handoff = _load_json(HANDOFF)
    report = _load_json(PREP / "random_forest_cv_preparation_report.json")
    contract, schema = _load_json(CONTRACT), _load_json(SCHEMA)
    if handoff.get("ready_for_retrospective_random_forest_reference_cv") is not True or handoff.get("research_execution_authorized") is not False:
        raise ValueError("7D.1 technical readiness is absent or execution authorization flag is inconsistent")
    if report.get("random_forest_cv_preparation_completed") is not True or len(report.get("synthetic_checks", [])) != 32:
        raise ValueError("7D.1 preparation report is incomplete")
    if handoff.get("dataset_fingerprint_sha256") != contract.get("dataset_fingerprint_sha256") or contract.get("dataset_fingerprint_sha256") != schema.get("dataset_fingerprint_sha256"):
        raise ValueError("Dataset fingerprint mismatch across preparation and CV contracts")
    fp = _fingerprint(CLEANED_HOUR_DATA_PATH)
    if fp.lower() != contract["dataset_fingerprint_sha256"].lower():
        raise ValueError("Processed dataset fingerprint mismatch")
    if contract.get("fold_count") != 5 or contract.get("gap_hours") != 0 or contract.get("cv_policy_confirmed") is not True:
        raise ValueError("Confirmed fold/gap contract is invalid")
    if schema.get("candidate_features") != list(CV_CANDIDATE_FEATURES) or len(CV_CANDIDATE_FEATURES) != 18:
        raise ValueError("Confirmed 18-feature schema does not match implementation")
    if handoff.get("reference_configuration", {}).get("configuration") != REFERENCE_PARAMS:
        raise ValueError("Reference configuration mismatch")
    if handoff.get("ready_for_random_forest_tuning") is not False or handoff.get("tuning_plan_approved") is not False:
        raise ValueError("This authorization excludes tuning")
    baseline = _load_json(ROOT / "outputs/cross_validation/baselines/baseline_cv_report.json")
    if baseline.get("baseline_cv_completed") is not True or baseline.get("test_evaluated") is not False:
        raise ValueError("Baseline CV reference report is not valid or violates test isolation")
    linear_handoff = _load_json(ROOT / "outputs/cross_validation/linear_regression/step7c3_handoff.json")
    if linear_handoff.get("ready_for_7c3_reporting") is not True:
        raise ValueError("Linear Regression CV handoff is not technically verified")
    return {"status": "PASS", "dataset_fingerprint_sha256": fp, "outer_train_rows": 10437,
            "fold_count": 5, "feature_count": 18, "synthetic_check_count": 32,
            "reference_configuration": REFERENCE_PARAMS, "outer_validation_or_test_loaded": False,
            "tuning_authorized": False, "academic_acceptance": False}


def _load_train() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    boundary = load_temporal_boundaries()["train"]
    n = int(boundary["row_count"])
    frame = pd.read_csv(CLEANED_HOUR_DATA_PATH, nrows=n, parse_dates=["dteday", "timestamp"])
    if len(frame) != 10437 or frame.timestamp.min() != boundary["start_timestamp"] or frame.timestamp.max() != boundary["end_timestamp"]:
        raise ValueError("Outer-train row count or temporal boundary mismatch")
    validate_cleaned_input(frame)
    membership = pd.read_csv(MEMBERSHIP, parse_dates=["timestamp"])
    fold_summary = pd.read_csv(FOLD_SUMMARY)
    # The adapter receives positional row IDs and timestamp metadata only.
    mapped = membership_to_positional_splits(membership, frame.index.to_list())
    if len(mapped) != 5 or len(fold_summary) != 5:
        raise ValueError("Frozen membership must contain five folds")
    for (train_idx, val_idx), (_, s) in zip(mapped, fold_summary.iterrows(), strict=True):
        if len(train_idx) != int(s.train_rows) or len(val_idx) != int(s.validation_rows):
            raise ValueError("Frozen membership counts differ from fold summary")
    return frame, membership, fold_summary


def _fold_rows(frame: pd.DataFrame, membership: pd.DataFrame, fold_id: str):
    part = membership[membership.fold_id.astype(str) == str(fold_id)]
    tr = part[part.split_role == "train"].sort_values("timestamp")
    va = part[part.split_role == "validation"].sort_values("timestamp")
    ti, vi = tr.row_identifier.astype(int).to_numpy(), va.row_identifier.astype(int).to_numpy()
    if not len(ti) or not len(vi) or set(ti) & set(vi):
        raise ValueError(f"Invalid membership in {fold_id}")
    train, valid = frame.iloc[ti].copy(), frame.iloc[vi].copy()
    if train.timestamp.max() >= valid.timestamp.min() or not set(train.columns):
        raise ValueError(f"Chronology/schema error in {fold_id}")
    Xtr, ytr = train.loc[:, CV_RAW_FEATURES].copy(), train.cnt.copy()
    Xv, yv = valid.loc[:, CV_RAW_FEATURES].copy(), valid.cnt.copy()
    meta = valid[["timestamp"]].copy(); meta["row_identifier"] = vi
    return Xtr, ytr, Xv, yv, meta, train


def _summarize(metrics: pd.DataFrame, oof: pd.DataFrame, policy: str) -> dict[str, Any]:
    selected = metrics[metrics.prediction_type == policy]
    pooled = calculate_regression_metrics(oof.actual.to_numpy(float), oof[f"{policy}_prediction"].to_numpy(float))
    return {"prediction_type": policy, "n_folds": int(len(selected)), "total_oof_samples": int(len(oof)),
            **{f"mean_fold_{m}": (float(selected[m].mean()) if selected[m].notna().all() else None) for m in ("mae", "rmse", "r2")},
            **{f"std_fold_{m}": (float(selected[m].std(ddof=0)) if selected[m].notna().all() else None) for m in ("mae", "rmse", "r2")},
            **{f"min_fold_{m}": (float(selected[m].min()) if selected[m].notna().all() else None) for m in ("mae", "rmse", "r2")},
            **{f"max_fold_{m}": (float(selected[m].max()) if selected[m].notna().all() else None) for m in ("mae", "rmse", "r2")},
            "defined_r2_folds": int(selected.r2.notna().sum()), "undefined_r2_folds": int(selected.r2.isna().sum()),
            "pooled_oof_mae": pooled["mae"], "pooled_oof_rmse": pooled["rmse"], "pooled_oof_r2": pooled["r2"],
            "pooled_oof_r2_status": pooled["r2_status"], "evaluation_scope": "outer-train temporal folds; retrospective observed weather"}


def run_reference_cv() -> dict[str, Any]:
    pf = preflight()
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing 7D.2 results: {OUT}")
    OUT.mkdir(parents=True)
    log_path = OUT / "random_forest_reference_execution_log.json"
    attempt = {"attempt_id": str(uuid.uuid4()), "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "status": "running", "preflight": pf, "folds": [], "fit_calls": 0, "predict_calls": 0,
               "fit_events": [], "predict_events": [], "failure": None,
               "contract_fingerprint_sha256": _fingerprint(CONTRACT),
               "configuration_fingerprint_sha256": hashlib.sha256(json.dumps(REFERENCE_PARAMS, sort_keys=True, allow_nan=False).encode()).hexdigest(),
               "research_authorization_source":"explicit user request for Step 7D.2 in current task"}
    _write_json(log_path, {"experiment": "Random Forest reference temporal CV", "attempts": [attempt]})
    try:
        frame, membership, folds = _load_train()
        baseline = pd.read_csv(BASELINE_OOF, parse_dates=["timestamp"])
        baseline_fold = pd.read_csv(BASELINE_FOLD)
        baseline_summary = pd.read_csv(BASELINE_SUMMARY)
        linear = pd.read_csv(LINEAR_OOF, parse_dates=["timestamp"])
        linear_summary = pd.read_csv(LINEAR_SUMMARY)
        fold_metrics, oof_rows, pred_diag, prep_diag = [], [], [], []
        tree_rows, importance_rows, grouped_rows, model_diag = [], [], [], []
        category_records = []
        integrity = []
        start_all = time.perf_counter()
        for fold_id in folds.fold_id.astype(str):
            Xtr, ytr, Xv, yv, meta, train_frame = _fold_rows(frame, membership, fold_id)
            fit_started_at = datetime.now(timezone.utc).isoformat()
            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipe = fit_random_forest_cv(Xtr, ytr)
            fit_seconds = time.perf_counter() - fit_start
            attempt["fit_calls"] += 1
            attempt["fit_events"].append({"fold_id": fold_id, "rows": len(Xtr), "fit_started_at":fit_started_at,
                "fit_completed_at":datetime.now(timezone.utc).isoformat(),"fit_seconds": fit_seconds, "status": "completed"})
            _write_json(log_path, {"experiment": "Random Forest reference temporal CV", "attempts": [attempt]})
            pre = pipe.named_steps["preprocessing"]
            eng_train = pre.named_steps["feature_engineering"].transform(Xtr)
            eng_val = pre.named_steps["feature_engineering"].transform(Xv)
            col = pre.named_steps["preprocessor"]
            enc = col.named_transformers_["categorical"]
            categories = {f: list(v) for f, v in zip(CV_CATEGORICAL_FEATURES, enc.categories_, strict=True)}
            cat_ok = all(set(categories[f]) == set(eng_train[f].unique()) for f in CV_CATEGORICAL_FEATURES)
            before_state = [tuple(x.tolist()) for x in enc.categories_]
            predict_started_at = datetime.now(timezone.utc).isoformat()
            pred_start = time.perf_counter()
            pred = predict_random_forest_cv_with_diagnostics(pipe, Xv)
            predict_seconds = time.perf_counter() - pred_start
            attempt["predict_calls"] += 1
            attempt["predict_events"].append({"fold_id": fold_id, "rows": len(Xv), "predict_started_at":predict_started_at,
                "predict_completed_at":datetime.now(timezone.utc).isoformat(),"predict_seconds": predict_seconds, "status": "completed"})
            after_state = [tuple(x.tolist()) for x in enc.categories_]
            state_ok = before_state == after_state
            evald = evaluate_random_forest_cv(yv, pred["raw_prediction"], pred["clipped_prediction"], split="fold_validation")
            for ptype, vals in (("raw", evald["raw_metrics"]), ("clipped", evald["clipped_metrics"])):
                fold_metrics.append({"fold_id": fold_id, "prediction_type": ptype, "train_rows": len(Xtr), "validation_rows": len(Xv),
                    "train_start": str(train_frame.timestamp.min()), "train_end": str(train_frame.timestamp.max()),
                    "validation_start": str(meta.timestamp.min()), "validation_end": str(meta.timestamp.max()),
                    "mae": vals["mae"], "rmse": vals["rmse"], "r2": vals["r2"], "r2_defined": vals["r2"] is not None,
                    "r2_undefined_reason": "" if vals["r2"] is not None else vals["r2_status"], "evaluation_scope": "fold_validation_outer_train_only"})
            bas = baseline[baseline.fold_id.astype(str) == fold_id]
            bas = bas.pivot(index="timestamp", columns="method", values="prediction")
            lin = linear[linear.fold_id.astype(str) == fold_id].set_index("timestamp")
            ts = pd.DatetimeIndex(meta.timestamp)
            if set(ts) != set(bas.index) or set(ts) != set(lin.index):
                raise ValueError(f"OOF timestamp alignment failed for {fold_id}")
            baseline_actual = baseline[baseline.fold_id.astype(str) == fold_id].drop_duplicates("timestamp").set_index("timestamp").actual
            if not np.array_equal(yv.to_numpy(float), baseline_actual.loc[ts].to_numpy(float)):
                raise ValueError(f"Actual values do not align with Baseline OOF in {fold_id}")
            if not np.array_equal(yv.to_numpy(float), lin.loc[ts, "actual"].to_numpy(float)):
                raise ValueError(f"Actual values do not align with Linear Regression OOF in {fold_id}")
            out = pd.DataFrame({"fold_id": fold_id, "timestamp": ts, "actual": yv.to_numpy(float),
                "raw_prediction": pred["raw_prediction"].to_numpy(float), "clipped_prediction": pred["clipped_prediction"].to_numpy(float),
                "global_mean_prediction": bas.loc[ts, "global_mean"].to_numpy(float), "hourly_mean_prediction": bas.loc[ts, "hourly_mean"].to_numpy(float),
                "hour_workingday_mean_prediction": bas.loc[ts, "hour_workingday_mean"].to_numpy(float),
                "linear_regression_raw_prediction": lin.loc[ts, "raw_prediction"].to_numpy(float),
                "linear_regression_clipped_prediction": lin.loc[ts, "clipped_prediction"].to_numpy(float)})
            out["forecast_origin"] = out.timestamp.dt.normalize().dt.strftime("%Y-%m-%d")
            out["forecast_hour_index"] = out.timestamp.dt.hour.astype(int)
            out["raw_residual"] = out.actual - out.raw_prediction
            out["clipped_residual"] = out.actual - out.clipped_prediction
            for prefix in ("raw", "clipped"):
                out[f"{prefix}_absolute_error"] = out[f"{prefix}_residual"].abs()
                out[f"{prefix}_squared_error"] = out[f"{prefix}_residual"].pow(2)
            oof_rows.extend(out.to_dict(orient="records"))
            diag = pred["diagnostics"]
            pred_diag.append({"fold_id": fold_id, **diag})
            train_mat, val_mat = pre.transform(Xtr), pre.transform(Xv)
            names = pre.get_feature_names_out().astype(str).tolist()
            finite = bool(np.isfinite(train_mat.data if hasattr(train_mat, "data") else train_mat).all() and np.isfinite(val_mat.data if hasattr(val_mat, "data") else val_mat).all())
            prep_diag.append({"fold_id": fold_id, "raw_feature_count": Xtr.shape[1], "engineered_feature_count": eng_train.shape[1],
                "transformed_feature_count": len(names), "train_matrix_shape": f"{train_mat.shape[0]}x{train_mat.shape[1]}",
                "validation_matrix_shape": f"{val_mat.shape[0]}x{val_mat.shape[1]}", "matrix_type": type(train_mat).__name__,
                "matrix_dtype": str(train_mat.dtype), "encoder_isolation_pass": cat_ok, "fitted_state_unchanged_after_predict": state_ok,
                "finite_values_pass": finite, "unknown_category_rows": int(sum((~eng_val[f].isin(categories[f])).sum() for f in CV_CATEGORICAL_FEATURES)),
                "fit_warning_count": len(caught)})
            unknown_rows = []
            for feature in CV_CATEGORICAL_FEATURES:
                unseen = sorted(set(eng_val[feature].dropna().unique()) - set(categories[feature]), key=str)
                row_mask = ~eng_val[feature].isin(categories[feature])
                unknown_rows.append({"fold_id":fold_id,"feature_name":feature,
                    "training_category_count":len(categories[feature]),"unseen_validation_category_count":len(unseen),
                    "unseen_categories":"|".join(map(str, unseen)),"validation_rows_affected":int(row_mask.sum()),
                    "validation_unique_rows_affected":int(eng_val.loc[row_mask].index.nunique()),
                    "handling":"OneHotEncoder(handle_unknown='ignore')"})
            feature_name_rows = [{"fold_id":fold_id,"transformed_feature_index":i,"transformed_feature_name":name,
                                  "matrix_type":type(train_mat).__name__} for i,name in enumerate(names)]
            category_records.append({"unknown_rows":unknown_rows,"feature_names":feature_name_rows})
            estimator = pipe.named_steps["regressor"]
            importances = np.asarray(estimator.feature_importances_, dtype=float)
            if len(names) != len(importances) or not np.isfinite(importances).all() or (importances < 0).any():
                raise ValueError(f"Feature importance alignment failed in {fold_id}")
            for idx, (name, val) in enumerate(zip(names, importances, strict=True)):
                feature = None
                for f in CV_CANDIDATE_FEATURES:
                    if name.endswith("__" + f) or name.startswith("categorical__" + f + "_"):
                        feature = f; break
                if feature is None: raise ValueError(f"Unable to map transformed feature name: {name}")
                importance_rows.append({"fold_id": fold_id, "transformed_feature_index": idx, "transformed_feature_name": name,
                                        "source_feature_name": feature, "feature_importance": float(val)})
            imp_df = pd.DataFrame(importance_rows)
            cur = imp_df[imp_df.fold_id == fold_id]
            for f in CV_CANDIDATE_FEATURES:
                part = cur[cur.source_feature_name == f]
                grouped_rows.append({"fold_id": fold_id, "source_feature_name": f, "transformed_column_count": len(part),
                                     "total_importance": float(part.feature_importance.sum())})
            for tree_i, tree in enumerate(estimator.estimators_):
                tree_rows.append({"fold_id": fold_id, "tree_index": tree_i, "max_depth": tree.tree_.max_depth,
                                  "node_count": tree.tree_.node_count, "leaf_count": tree.tree_.n_leaves})
            model_diag.append({"fold_id": fold_id, "n_estimators_requested": REFERENCE_PARAMS["n_estimators"],
                "n_estimators_fitted": len(estimator.estimators_), "n_features_in": estimator.n_features_in_,
                "feature_importance_sum": float(importances.sum()), "min_tree_depth": min(x["max_depth"] for x in tree_rows if x["fold_id"] == fold_id),
                "mean_tree_depth": float(np.mean([x["max_depth"] for x in tree_rows if x["fold_id"] == fold_id])),
                "max_tree_depth": max(x["max_depth"] for x in tree_rows if x["fold_id"] == fold_id),
                "fit_warning_count": len(caught), "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
            attempt["folds"].append(fold_id)
            _write_json(log_path, {"experiment": "Random Forest reference temporal CV", "attempts": [attempt]})
            del pipe
        total_seconds = time.perf_counter() - start_all
        oof = pd.DataFrame(oof_rows).sort_values(["fold_id", "timestamp"]).reset_index(drop=True)
        fm = pd.DataFrame(fold_metrics)
        if len(oof) != 5251 or oof.duplicated(["fold_id", "timestamp"]).any():
            raise ValueError("OOF row count or uniqueness check failed")
        if not np.isfinite(oof.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
            raise ValueError("OOF predictions contain non-finite values")
        summaries = []
        for policy in ("raw", "clipped"):
            summary = _summarize(fm, oof, policy)
            summaries.append({"model": "random_forest", **summary})

        # Fold-level comparisons use the same frozen OOF observations.
        base_metrics = baseline_fold.copy()
        base_metrics["method"] = base_metrics.method.astype(str)
        baseline_cmp = []
        for _, row in fm[fm.prediction_type == "clipped"].iterrows():
            for method in ("global_mean", "hourly_mean", "hour_workingday_mean"):
                ref = base_metrics[(base_metrics.fold_id.astype(str) == row.fold_id) & (base_metrics.method == method)]
                if len(ref) != 1:
                    raise ValueError(f"Missing unique Baseline fold metric: {method}/{row.fold_id}")
                ref_mae = float(ref.iloc[0].mae)
                baseline_cmp.append({"fold_id": row.fold_id, "reference_method": method,
                    "candidate_method": "random_forest", "reference_mae": ref_mae,
                    "candidate_mae": float(row.mae), "mae_difference_candidate_minus_reference": float(row.mae-ref_mae),
                    "improvement_pct": None if ref_mae == 0 else float((ref_mae-row.mae)/ref_mae*100),
                    "evaluation_scope": "fold_validation_outer_train_only"})
        rf_clipped = next(x for x in summaries if x["prediction_type"] == "clipped")
        baseline_sum_rows = []
        for _, row in baseline_summary.iterrows():
            baseline_sum_rows.append(row.to_dict())
        global_sum = {str(r["method"]): r for r in baseline_sum_rows}
        ref_targets = _load_json(ROOT / "outputs/cross_validation/baselines/baseline_cv_report.json")
        # Linear Regression OOF metrics are recomputed by fold and pooled from its saved OOF file.
        linear_fold_rows = []
        for fold_id, part in linear.groupby(linear.fold_id.astype(str), sort=True):
            from src.metrics import calculate_regression_metrics as _metrics
            linear_fold_rows.append({"fold_id": fold_id, **_metrics(part.actual.to_numpy(float), part.clipped_prediction.to_numpy(float))})
        linear_fm = pd.DataFrame(linear_fold_rows)
        linear_clipped = {
            "mean_fold_mae": float(linear_fm.mae.mean()),
            "std_fold_mae": float(linear_fm.mae.std(ddof=0)),
            "mean_fold_rmse": float(linear_fm.rmse.mean()),
            "mean_fold_r2": float(linear_fm.r2.mean()),
            "pooled_oof_mae": float(calculate_regression_metrics(linear.actual.to_numpy(float), linear.clipped_prediction.to_numpy(float))["mae"]),
            "pooled_oof_rmse": float(calculate_regression_metrics(linear.actual.to_numpy(float), linear.clipped_prediction.to_numpy(float))["rmse"]),
            "pooled_oof_r2": float(calculate_regression_metrics(linear.actual.to_numpy(float), linear.clipped_prediction.to_numpy(float))["r2"]),
        }
        linear_cmp = []
        for _, row in fm[fm.prediction_type == "clipped"].iterrows():
            lr = linear_fm[linear_fm.fold_id.astype(str) == row.fold_id].iloc[0]
            linear_cmp.append({"fold_id": row.fold_id, "linear_mae": float(lr.mae), "random_forest_mae": float(row.mae),
                "mae_difference_rf_minus_linear": float(row.mae-lr.mae),
                "mae_improvement_pct_rf_vs_linear": None if lr.mae == 0 else float((lr.mae-row.mae)/lr.mae*100),
                "linear_rmse":float(lr.rmse),"random_forest_rmse":float(row.rmse),
                "rmse_difference_rf_minus_linear":float(row.rmse-lr.rmse),
                "linear_r2":float(lr.r2),"random_forest_r2":float(row.r2),
                "r2_difference_rf_minus_linear":float(row.r2-lr.r2),
                "evaluation_scope": "fold_validation_outer_train_only"})
        # Include the requested non-weighted mean-fold and pooled OOF comparisons.
        for method in ("global_mean", "hourly_mean", "hour_workingday_mean"):
            ref = global_sum[method]
            ref_mean, candidate_mean = float(ref["mean_fold_mae"]), float(rf_clipped["mean_fold_mae"])
            baseline_cmp.append({"fold_id":"ALL_MEAN_FOLDS", "reference_method":method,
                "candidate_method":"random_forest", "reference_mae":ref_mean, "candidate_mae":candidate_mean,
                "mae_difference_candidate_minus_reference":candidate_mean-ref_mean,
                "improvement_pct":None if ref_mean==0 else (ref_mean-candidate_mean)/ref_mean*100,
                "evaluation_scope":"unweighted_mean_fold_mae"})
            ref_pool = float(ref["pooled_oof_mae"]); cand_pool = float(rf_clipped["pooled_oof_mae"])
            baseline_cmp.append({"fold_id":"POOLED_OOF", "reference_method":method,
                "candidate_method":"random_forest", "reference_mae":ref_pool, "candidate_mae":cand_pool,
                "mae_difference_candidate_minus_reference":cand_pool-ref_pool,
                "improvement_pct":None if ref_pool==0 else (ref_pool-cand_pool)/ref_pool*100,
                "evaluation_scope":"pooled_oof_mae"})
        for scope, lr_mae, rf_mae in (
            ("unweighted_mean_fold_mae", linear_clipped["mean_fold_mae"], rf_clipped["mean_fold_mae"]),
            ("pooled_oof_mae", linear_clipped["pooled_oof_mae"], rf_clipped["pooled_oof_mae"]),
        ):
            linear_cmp.append({"fold_id":"ALL" if scope.startswith("unweighted") else "POOLED_OOF",
                "linear_mae":lr_mae,"random_forest_mae":rf_mae,"mae_difference_rf_minus_linear":rf_mae-lr_mae,
                "mae_improvement_pct_rf_vs_linear":None if lr_mae==0 else (lr_mae-rf_mae)/lr_mae*100,
                "linear_rmse":linear_clipped["mean_fold_rmse"] if scope.startswith("unweighted") else linear_clipped["pooled_oof_rmse"],
                "random_forest_rmse":rf_clipped["mean_fold_rmse"] if scope.startswith("unweighted") else rf_clipped["pooled_oof_rmse"],
                "rmse_difference_rf_minus_linear":(rf_clipped["mean_fold_rmse"]-linear_clipped["mean_fold_rmse"]) if scope.startswith("unweighted") else (rf_clipped["pooled_oof_rmse"]-linear_clipped["pooled_oof_rmse"]),
                "linear_r2":linear_clipped["mean_fold_r2"] if scope.startswith("unweighted") else linear_clipped["pooled_oof_r2"],
                "random_forest_r2":rf_clipped["mean_fold_r2"] if scope.startswith("unweighted") else rf_clipped["pooled_oof_r2"],
                "r2_difference_rf_minus_linear":(rf_clipped["mean_fold_r2"]-linear_clipped["mean_fold_r2"]) if scope.startswith("unweighted") else (rf_clipped["pooled_oof_r2"]-linear_clipped["pooled_oof_r2"]),
                "linear_std_fold_mae":linear_clipped["std_fold_mae"] if scope.startswith("unweighted") else None,
                "random_forest_std_fold_mae":rf_clipped["std_fold_mae"] if scope.startswith("unweighted") else None,
                "evaluation_scope":scope})

        grouped = pd.DataFrame(grouped_rows)
        for fold_id, part in grouped.groupby("fold_id"):
            if int(part.transformed_column_count.sum()) != int(next(x["transformed_feature_count"] for x in prep_diag if x["fold_id"] == fold_id)):
                raise ValueError(f"Grouped importance column count mismatch in {fold_id}")
        checks = [
            {"check_id":"CV-01","check":"preflight_and_fingerprint","status":"PASS","evidence":pf["dataset_fingerprint_sha256"]},
            {"check_id":"CV-02","check":"frozen_five_fold_membership","status":"PASS","evidence":f"{len(folds)} folds; {len(oof)} OOF rows"},
            {"check_id":"CV-03","check":"OOF_unique_and_finite","status":"PASS","evidence":"No duplicate fold/timestamp; all numeric predictions finite"},
            {"check_id":"CV-04","check":"baseline_and_linear_alignment","status":"PASS","evidence":"Timestamp and actual values aligned per fold"},
            {"check_id":"CV-05","check":"feature_importance_alignment","status":"PASS","evidence":f"{len(importance_rows)} fold-feature entries; fold grouped counts verified"},
            {"check_id":"CV-06","check":"test_and_outer_validation_isolation","status":"PASS","evidence":"Only first 10,437 dataset rows loaded; no outer validation/test target"},
        ]
        tables = {
            "random_forest_reference_fold_metrics.csv": fm,
            "random_forest_reference_summary_metrics.csv": pd.DataFrame(summaries),
            "random_forest_reference_oof_predictions.csv": oof,
            "random_forest_reference_baseline_comparison.csv": pd.DataFrame(baseline_cmp),
            "random_forest_reference_linear_comparison.csv": pd.DataFrame(linear_cmp),
            "random_forest_reference_prediction_diagnostics.csv": pd.DataFrame(pred_diag),
            "random_forest_reference_preprocessing_diagnostics.csv": pd.DataFrame(prep_diag),
            "random_forest_reference_feature_importance.csv": pd.DataFrame(importance_rows),
            "random_forest_reference_grouped_importance.csv": grouped,
            "random_forest_reference_tree_diagnostics.csv": pd.DataFrame(tree_rows),
            "random_forest_reference_model_diagnostics.csv": pd.DataFrame(model_diag),
            "random_forest_reference_integrity_checks.csv": pd.DataFrame(checks),
        }
        unknown_rows, feature_name_rows = [], []
        for r in category_records:
            unknown_rows.extend(r["unknown_rows"])
            feature_name_rows.extend(r["feature_names"])
        tables["random_forest_reference_unknown_categories.csv"] = pd.DataFrame(unknown_rows)
        tables["random_forest_reference_feature_names.csv"] = pd.DataFrame(feature_name_rows)
        for name, table in tables.items():
            table.to_csv(OUT / name, index=False, encoding="utf-8")
        runtime = pd.DataFrame([{"attempt_id": attempt["attempt_id"], "fit_calls": attempt["fit_calls"],
            "predict_calls": attempt["predict_calls"], "successful_folds": len(attempt["folds"]),
            "total_fit_seconds": sum(x["fit_seconds"] for x in attempt["fit_events"]),
            "total_predict_seconds": sum(x["predict_seconds"] for x in attempt["predict_events"]),
            "total_seconds": total_seconds, "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__, "execution_scope": "five reference fits; outer-train only"}])
        runtime.to_csv(OUT / "random_forest_reference_runtime.csv", index=False)
        attempt.update({"status": "completed", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "duration_seconds": total_seconds})
        _write_json(log_path, {"experiment": "Random Forest reference temporal CV", "attempts": [attempt]})
        report = {"step": "7D.2", "experiment_type": "reference_configuration_temporal_cv",
            "dataset_fingerprint_sha256": pf["dataset_fingerprint_sha256"], "outer_train_rows": 10437,
            "fold_count": 5, "fold_validation_rows": int(len(oof)), "feature_count_raw": 11,
            "candidate_feature_count": 18, "model_configuration": REFERENCE_PARAMS,
            "fit_calls_successful_attempt": attempt["fit_calls"], "predict_calls_successful_attempt": attempt["predict_calls"],
            "training_diagnostics": model_diag, "metrics": summaries, "baseline_comparisons": baseline_cmp,
            "linear_regression_comparison": linear_cmp, "linear_summary_reference": linear_clipped,
            "target_20_percent_vs_hourly": {"threshold_mean_fold_mae": float(global_sum["hourly_mean"]["mean_fold_mae"])*0.8,
                "random_forest_mean_fold_mae": rf_clipped["mean_fold_mae"],
                "achieved": bool(rf_clipped["mean_fold_mae"] <= float(global_sum["hourly_mean"]["mean_fold_mae"])*0.8)},
            "integrity_checks": checks, "artifact_files": list(tables)+["random_forest_reference_runtime.csv", log_path.name],
            "execution_authorization":{"authorized_for_this_step":True,"source":"explicit user request for 7D.2",
                "historical_preparation_handoff_modified":False},
            "expected_validation_hours":5280,"missing_validation_hours":29,
            "negative_prediction_total":int(sum(x["negative_prediction_count"] for x in pred_diag)),
            "clipping_changed_prediction_total":int(sum(x["changed_prediction_count"] for x in pred_diag)),
            "retrospective_random_forest_reference_cv_completed": True, "tuning_started": False, "tuning_completed": False,
            "tuning_plan_approved":False,"best_hyperparameters_selected": False, "outer_validation_evaluated": False, "test_evaluated": False,
            "final_model_selected": False, "operational_readiness": False, "academic_acceptance": False,
            "limitations":["Retrospective CV uses observed historical weather; it does not validate operational forecast-weather availability.",
                "Gap=0 follows the group's label-availability assumption, not vendor verification.",
                "Importance is impurity-based and descriptive; it does not establish causality or feature selection."]}
        _write_json(OUT / "random_forest_reference_training_report.json", report)
        handoff = {"step":"7D.3 handoff", "reference_cv_completed":True,
            "reference_results":"outputs/cross_validation/random_forest/reference/random_forest_reference_training_report.json",
            "dataset_fingerprint_sha256":pf["dataset_fingerprint_sha256"], "fold_count":5,
            "reference_configuration":REFERENCE_PARAMS, "ready_for_random_forest_tuning_preparation":True,
            "ready_for_random_forest_tuning_execution":False, "tuning_plan_approved":False,
            "best_parameters_selected":False, "test_evaluated":False, "final_model_selected":False,
            "operational_readiness":False, "academic_acceptance":False,
            "pending":"A separate authorized step must approve a tuning plan; this run did not search candidates."}
        _write_json(OUT / "step7d3_handoff.json", handoff)
        return report
    except Exception as exc:
        attempt.update({"status":"failed", "failed_at_utc":datetime.now(timezone.utc).isoformat(),
                        "failure":{"type":type(exc).__name__,"message":str(exc)}})
        _write_json(log_path, {"experiment":"Random Forest reference temporal CV", "attempts":[attempt]})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the explicitly authorized RF reference temporal CV")
    parser.add_argument("--run-reference-cv", action="store_true")
    args = parser.parse_args()
    if not args.run_reference_cv:
        print("Random Forest reference CV is not run by default. Pass --run-reference-cv only for the authorized 7D.2 experiment.")
        return 0
    result = run_reference_cv()
    print(json.dumps({"status":"completed", "metrics":result["metrics"], "fit_calls":result["fit_calls_successful_attempt"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
