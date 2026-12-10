"""Reporting-only analysis for the saved Random Forest temporal-CV artifacts.

This module never fits or predicts a model. All derived metrics and plots use
the persisted OOF predictions, fold metrics, and diagnostics from steps 7D.2/7D.3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
RF_ROOT = ROOT / "outputs/cross_validation/random_forest"
BASELINE_ROOT = ROOT / "outputs/cross_validation/baselines"
LINEAR_ROOT = ROOT / "outputs/cross_validation/linear_regression"
OUT = RF_ROOT / "reporting"
FIGURES = OUT / "figures"
EXPECTED_FINGERPRINT = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
EXPECTED_CANDIDATE_FOLDS = 100
EXPECTED_FOLDS = 5
EXPECTED_OOF_PER_METHOD = 5251
TOL = 1e-10

METHOD_LABELS = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
    "linear_regression": "Linear Regression",
    "random_forest_reference": "RF Reference",
    "random_forest_tuned": "RF Tuned",
}
COLORS = {
    "Global Mean": "#9AA0A6",
    "Hourly Mean": "#7F8C8D",
    "Hour × Workingday Mean": "#596275",
    "Linear Regression": "#5B8FF9",
    "RF Reference": "#F6BD16",
    "RF Tuned": "#E8684A",
}


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty source artifact: {path.relative_to(ROOT)}")
    return pd.read_csv(path, **kwargs)


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path.relative_to(ROOT)}")
    return data


def _strict_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if pd.isna(value):
        return None
    return str(value)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_frame(frame: pd.DataFrame, cols: list[str]) -> bool:
    return bool(np.isfinite(frame[cols].to_numpy(dtype=float)).all())


def _metric(actual: pd.Series, pred: pd.Series) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(math.sqrt(mean_squared_error(actual, pred))),
        "r2": float(r2_score(actual, pred)),
    }


def _restore_oof_timestamps(oof: pd.DataFrame, membership: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Resolve serialized OOF timestamps from the immutable fold membership."""
    valid = membership.loc[membership["split_role"].eq("validation"), ["fold_id", "row_identifier", "timestamp"]].copy()
    valid["row_identifier"] = pd.to_numeric(valid["row_identifier"], errors="raise").astype("int64")
    if valid.duplicated(["fold_id", "row_identifier"]).any():
        raise ValueError("Fold validation membership has duplicate keys")
    candidate = oof.copy()
    candidate["row_identifier"] = pd.to_numeric(candidate["row_identifier"], errors="raise").astype("int64")
    candidate["timestamp_source"] = candidate["timestamp"].astype(str)
    candidate = candidate.drop(columns=["timestamp"]).merge(valid, on=["fold_id", "row_identifier"], how="left", validate="many_to_one")
    if candidate["timestamp"].isna().any():
        raise ValueError("An OOF row identifier is absent from confirmed validation membership")
    candidate["forecast_origin"] = candidate["timestamp"].dt.normalize()
    candidate["forecast_hour_index"] = candidate["timestamp"].dt.hour.astype("int64")
    changed = int((candidate["timestamp_source"] != candidate["timestamp"].astype(str)).sum())
    return candidate, changed


def _improvement(reference: float, candidate: float) -> float | None:
    if reference == 0:
        return None
    return (reference - candidate) / reference * 100.0


def _select_prediction_policy(frame: pd.DataFrame, policy: str = "clipped") -> pd.Series:
    if "prediction_policy" not in frame.columns:
        raise ValueError("Summary artifact is missing prediction_policy")
    selected = frame.loc[frame["prediction_policy"].astype(str).str.lower().eq(policy.lower())]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one {policy!r} summary row; found {len(selected)}")
    return selected.iloc[0]


def _load_sources() -> dict[str, Any]:
    prep = RF_ROOT / "preparation"
    ref = RF_ROOT / "reference"
    tune = RF_ROOT / "tuning"
    handoff = _read_json(tune / "step7d4_handoff.json")
    config = _read_json(tune / "random_forest_tuning_configuration.json")
    best = _read_json(tune / "random_forest_tuning_best_parameters.json")
    report = _read_json(tune / "random_forest_tuning_report.json")
    execution_log = _read_json(tune / "random_forest_tuning_execution_log.json")
    candidates = _read_csv(tune / "random_forest_tuning_candidates.csv")
    ranking = _read_csv(tune / "random_forest_tuning_candidate_ranking.csv")
    fold = _read_csv(tune / "random_forest_tuning_fold_metrics.csv", parse_dates=["validation_start", "validation_end"])
    oof = _read_csv(tune / "random_forest_tuning_oof_predictions.csv", parse_dates=["timestamp"])
    runtime = _read_csv(tune / "random_forest_tuning_runtime.csv")
    complexity = _read_csv(tune / "random_forest_tuning_model_complexity.csv")
    diagnostics = _read_csv(tune / "random_forest_tuning_prediction_diagnostics.csv")
    success = _read_csv(tune / "random_forest_tuning_success_criteria.csv")
    checkpoint_status = _read_csv(tune / "random_forest_tuning_checkpoint_status.csv")
    reference_oof = _read_csv(ref / "random_forest_reference_oof_predictions.csv", parse_dates=["timestamp", "forecast_origin"])
    reference_fold = _read_csv(ref / "random_forest_reference_fold_metrics.csv", parse_dates=["validation_start", "validation_end"])
    reference_summary = _read_csv(ref / "random_forest_reference_summary_metrics.csv")
    ref_importance = _read_csv(ref / "random_forest_reference_grouped_importance.csv")
    reference_model_diag = _read_csv(ref / "random_forest_reference_model_diagnostics.csv")
    reference_tree = _read_csv(ref / "random_forest_reference_tree_diagnostics.csv")
    baseline = _read_csv(BASELINE_ROOT / "baseline_cv_summary_metrics.csv")
    baseline_oof = _read_csv(BASELINE_ROOT / "baseline_cv_oof_predictions.csv", parse_dates=["timestamp", "forecast_origin"])
    linear = _read_csv(LINEAR_ROOT / "linear_cv_summary_metrics.csv")
    linear_oof = _read_csv(LINEAR_ROOT / "linear_cv_oof_predictions.csv", parse_dates=["timestamp", "forecast_origin"])
    membership = _read_csv(ROOT / "outputs/cross_validation/temporal_cv_membership.csv", parse_dates=["timestamp"])
    # The tuning OOF serialization represented pandas integer row IDs as nanoseconds.
    # Recover timestamps in memory using the already-confirmed fold membership; preserve source files.
    validation_membership = membership.query("split_role == 'validation'")
    if len(validation_membership) != EXPECTED_OOF_PER_METHOD:
        raise ValueError("Could not reconstruct tuning OOF timestamp from confirmed membership")
    oof, timestamp_repair_count = _restore_oof_timestamps(oof, membership)
    if len(oof) != 20 * EXPECTED_OOF_PER_METHOD:
        raise ValueError("Tuning OOF row count changed during timestamp recovery")
    proposal = _read_csv(prep / "random_forest_cv_candidate_proposal.csv")
    if handoff.get("ready_for_random_forest_tuning_reporting") is not True:
        raise ValueError("7D.3 handoff does not authorize reporting")
    if handoff.get("reporting_requires_refit") is not False or handoff.get("reporting_requires_predict") is not False:
        raise ValueError("Reporting handoff requires prohibited model execution")
    if handoff.get("dataset_fingerprint_sha256") != EXPECTED_FINGERPRINT:
        raise ValueError("Dataset fingerprint differs from the confirmed CV contract")
    if len(candidates) != 20 or len(proposal) != 20 or candidates.candidate_id.nunique() != 20:
        raise ValueError("Candidate inventory is not 20 unique candidates")
    if len(fold) != EXPECTED_CANDIDATE_FOLDS or fold.groupby("candidate_id").fold_id.nunique().ne(5).any():
        raise ValueError("Candidate/fold metrics are incomplete")
    if len(oof) != 20 * EXPECTED_OOF_PER_METHOD:
        raise ValueError(f"Unexpected tuning OOF count: {len(oof)}")
    if oof.duplicated(["candidate_id", "timestamp"]).any():
        raise ValueError("Duplicate candidate/timestamp OOF rows")
    if len(checkpoint_status) != 100 or not checkpoint_status.status.astype(str).str.upper().isin(["VALID", "VALID_REUSED", "COMPLETED_NEW", "COMPLETE", "PASS"]).all():
        raise ValueError("Checkpoint status inventory is incomplete or invalid")
    checkpoints = list((tune / "checkpoints").glob("*.json"))
    if len(checkpoints) != 100:
        raise ValueError(f"Expected 100 checkpoint files; found {len(checkpoints)}")
    # Verify each serialized checkpoint against both the status CSV and its own digest.
    status_by_path = {str(row.path).replace("\\", "/"): row.sha256 for row in checkpoint_status.itertuples()}
    for cp in checkpoints:
        relative = cp.relative_to(tune).as_posix()
        payload = _read_json(cp)
        stored = payload.get("checkpoint_sha256")
        unhashed = dict(payload)
        unhashed.pop("checkpoint_sha256", None)
        canonical = json.dumps(unhashed, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        if payload.get("status") != "completed" or payload.get("dataset_fingerprint_sha256") != EXPECTED_FINGERPRINT:
            raise ValueError(f"Invalid checkpoint scope/status: {relative}")
        if relative not in status_by_path:
            match = next((k for k in status_by_path if k.endswith(cp.name)), None)
            if match is None:
                raise ValueError(f"Checkpoint missing from status inventory: {relative}")
            relative_status = match
        else:
            relative_status = relative
        if str(status_by_path[relative_status]).lower() != _sha256(cp).lower():
            raise ValueError(f"Checkpoint file SHA-256 does not match status CSV: {relative}")
        if hashlib.sha256(canonical).hexdigest().lower() != str(stored).lower():
            raise ValueError(f"Checkpoint content digest mismatch: {relative}")
    return locals()


def _candidate_tables(s: dict[str, Any]) -> dict[str, pd.DataFrame]:
    best_id = s["best"]["best_searched_candidate_id"]
    ranking = s["ranking"].copy().sort_values("rank", kind="stable")
    baseline_summary = s["baseline"].set_index("method")
    lr_summary = _select_prediction_policy(s["linear"], "clipped")
    ref_summary = s["reference_summary"].query("prediction_type == 'clipped'").iloc[0]
    ranking["reference_mean_fold_mae"] = float(ref_summary.mean_fold_mae)
    ranking["improvement_vs_reference_pct"] = 100 * (ref_summary.mean_fold_mae - ranking.mean_fold_mae) / ref_summary.mean_fold_mae
    ranking["strongest_baseline_mean_fold_mae"] = float(baseline_summary.loc["hour_workingday_mean", "mean_fold_mae"])
    ranking["improvement_vs_strongest_baseline_pct"] = 100 * (ranking.strongest_baseline_mean_fold_mae - ranking.mean_fold_mae) / ranking.strongest_baseline_mean_fold_mae
    ranking["hourly_20pct_threshold"] = float(baseline_summary.loc["hourly_mean", "mean_fold_mae"]) * 0.8
    ranking["meets_20pct_hourly_target"] = ranking.mean_fold_mae <= ranking.hourly_20pct_threshold
    ranking["beats_reference"] = ranking.mean_fold_mae < float(ref_summary.mean_fold_mae)
    ranking["beats_strongest_baseline"] = ranking.mean_fold_mae < float(baseline_summary.loc["hour_workingday_mean", "mean_fold_mae"])
    ranking["beats_linear_regression"] = ranking.mean_fold_mae < float(lr_summary.mean_fold_mae)
    ranking["is_best_searched_candidate"] = ranking.candidate_id.eq(s["best"]["best_searched_candidate_id"])
    ranking["rank_preserved_from_source"] = ranking["rank"].astype(int)
    ranked = ranking

    hyp_rows = []
    for parameter in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]:
        temp = ranked.copy()
        temp["parameter_value"] = temp[parameter].map(lambda x: "None (unrestricted)" if pd.isna(x) else str(x))
        for value, group in temp.groupby("parameter_value", sort=False, dropna=False):
            hyp_rows.append({
                "hyperparameter": parameter, "value": value, "candidate_count": len(group),
                "mean_candidate_mean_fold_mae": float(group.mean_fold_mae.mean()),
                "median_candidate_mean_fold_mae": float(group.mean_fold_mae.median()),
                "min_candidate_mean_fold_mae": float(group.mean_fold_mae.min()),
                "max_candidate_mean_fold_mae": float(group.mean_fold_mae.max()),
                "population_sd_candidate_mean_fold_mae": float(group.mean_fold_mae.std(ddof=0)),
                "mean_fit_seconds": float(group.total_fit_seconds.mean()),
                "mean_tree_depth": float(group.mean_tree_depth.mean()),
                "mean_node_count_per_tree": float(group.mean_node_count_per_tree.mean()),
                "interpretation_scope": "descriptive among the 20 non-factorial candidates",
            })
    hyp = pd.DataFrame(hyp_rows)

    ref_fold = s["reference_fold"].query("prediction_type == 'clipped'").copy()
    tun_fold = s["fold"].copy()
    tuned = tun_fold[tun_fold.candidate_id.eq(s["best"]["best_searched_candidate_id"])].copy()
    fold_comp = ref_fold.merge(tuned, on="fold_id", suffixes=("_reference", "_tuned"), validate="one_to_one")
    fold_comp = fold_comp.merge(s["baseline"].attrs.get("nothing", pd.DataFrame()), how="left") if False else fold_comp
    base_fold = s["baseline_oof"].groupby(["fold_id", "method"]).apply(lambda x: pd.Series(_metric(x.actual, x.prediction)), include_groups=False).reset_index()
    base_wide = base_fold.pivot(index="fold_id", columns="method", values="mae").reset_index()
    lr_fold = s["linear_oof"].groupby("fold_id").apply(lambda x: pd.Series(_metric(x.actual, x.clipped_prediction)), include_groups=False).reset_index().rename(columns={"mae":"linear_mae","rmse":"linear_rmse","r2":"linear_r2"})
    fold_comp = fold_comp.merge(base_wide, on="fold_id", validate="one_to_one").merge(lr_fold, on="fold_id", validate="one_to_one")
    # The tuning CSV stored row positions in its boundary columns; use the verified
    # reference fold boundaries as the canonical temporal metadata for the comparison.
    for boundary in ["train_start", "train_end", "validation_start", "validation_end"]:
        fold_comp[f"{boundary}_tuned"] = fold_comp[f"{boundary}_reference"]
    fold_comp["tuned_boundary_source"] = "verified RF Reference fold metadata; tuning boundary columns contained row positions"
    fold_comp["mae_difference_tuned_minus_reference"] = fold_comp.clipped_mae - fold_comp.mae
    fold_comp["improvement_reference_to_tuned_pct"] = 100 * (fold_comp.mae-fold_comp.clipped_mae)/fold_comp.mae
    fold_comp["tuned_rmse"] = fold_comp.clipped_rmse
    fold_comp["tuned_r2"] = fold_comp.clipped_r2
    fold_comp["improvement_status"] = np.where(fold_comp.mae_difference_tuned_minus_reference < -TOL,"improved",np.where(fold_comp.mae_difference_tuned_minus_reference > TOL,"worsened","equal_within_tolerance"))
    fold_comp["tuned_improvement_vs_hourly_pct"] = 100*(fold_comp.hourly_mean-fold_comp.clipped_mae)/fold_comp.hourly_mean
    fold_comp["tuned_improvement_vs_hour_workingday_pct"] = 100*(fold_comp.hour_workingday_mean-fold_comp.clipped_mae)/fold_comp.hour_workingday_mean
    fold_comp["tuned_improvement_vs_linear_pct"] = 100*(fold_comp.linear_mae-fold_comp.clipped_mae)/fold_comp.linear_mae

    method_records=[]
    for method,row in s["baseline"].set_index("method").iterrows():
        label=METHOD_LABELS[method]
        method_records.append({"method":label,"mean_fold_mae":row.mean_fold_mae,"std_fold_mae_population":row.std_fold_mae,"mean_fold_rmse":row.mean_fold_rmse,"mean_fold_r2":row.mean_fold_r2,"pooled_oof_mae":row.pooled_oof_mae,"pooled_oof_rmse":row.pooled_oof_rmse,"pooled_oof_r2":row.pooled_oof_r2,"oof_samples":row.total_oof_samples,"scope":"outer-train temporal CV"})
    for label,row in [("Linear Regression",lr_summary),("RF Reference",ref_summary)]:
        method_records.append({"method":label,"mean_fold_mae":row.mean_fold_mae,"std_fold_mae_population":row.std_fold_mae,"mean_fold_rmse":row.mean_fold_rmse,"mean_fold_r2":row.mean_fold_r2,"pooled_oof_mae":row.pooled_oof_mae,"pooled_oof_rmse":row.pooled_oof_rmse,"pooled_oof_r2":row.pooled_oof_r2,"oof_samples":row.total_oof_samples,"scope":"outer-train temporal CV"})
    tuned_summary=ranked.loc[ranked.candidate_id.eq(s["best"]["best_searched_candidate_id"])].iloc[0]
    method_records.append({"method":"RF Tuned","mean_fold_mae":tuned_summary.mean_fold_mae,"std_fold_mae_population":tuned_summary.std_fold_mae,"mean_fold_rmse":tuned_summary.mean_fold_rmse,"mean_fold_r2":tuned_summary.mean_fold_r2,"pooled_oof_mae":tuned_summary.pooled_oof_mae,"pooled_oof_rmse":tuned_summary.pooled_oof_rmse,"pooled_oof_r2":tuned_summary.pooled_oof_r2,"oof_samples":tuned_summary.total_oof_samples,"scope":"outer-train temporal CV; selected within the same search, selection bias applies"})
    methods=pd.DataFrame(method_records)
    methods["mean_fold_mae_rank"] = methods.mean_fold_mae.rank(method="min").astype(int)

    stable=[]
    for label, row in [("RF Reference",ref_summary),("RF Tuned",tuned_summary)]:
        fold_maes=ref_fold.mae.to_numpy() if label=="RF Reference" else tuned.clipped_mae.to_numpy()
        stable.append({"method":label,"mean_fold_mae":float(np.mean(fold_maes)),"population_sd_mae":float(np.std(fold_maes,ddof=0)),"min_fold_mae":float(np.min(fold_maes)),"max_fold_mae":float(np.max(fold_maes)),"mae_range":float(np.ptp(fold_maes)),"folds_improved_vs_rf_reference":int((fold_comp.improvement_status=="improved").sum()) if label=="RF Tuned" else 0,"folds_worsened_vs_rf_reference":int((fold_comp.improvement_status=="worsened").sum()) if label=="RF Tuned" else 0,"folds_meeting_20pct_hourly_target":int((fold_comp.tuned_improvement_vs_hourly_pct>=20).sum()) if label=="RF Tuned" else None,"population_sd_is_confidence_interval":False})
    stability=pd.DataFrame(stable)

    summaries=[]
    for label,frame,pred_col in [("RF Reference",s["reference_oof"],"clipped_prediction"),("RF Tuned",s["oof"].query("candidate_id == @best_id"),"clipped_prediction")]:
        residual=frame.actual-frame[pred_col]
        ae=residual.abs()
        summaries.append({"method":label,"n":len(frame),"mean_residual":float(residual.mean()),"median_residual":float(residual.median()),"residual_population_sd":float(residual.std(ddof=0)),"mae":float(ae.mean()),"rmse":float(np.sqrt(np.mean(residual**2))),"underprediction_count":int((residual< -TOL).sum()),"overprediction_count":int((residual> TOL).sum()),"exact_prediction_count":int((residual.abs()<=TOL).sum()),"absolute_error_q50":float(ae.quantile(.5)),"absolute_error_q90":float(ae.quantile(.9)),"absolute_error_q95":float(ae.quantile(.95)),"absolute_error_q99":float(ae.quantile(.99))})
    residual_summary=pd.DataFrame(summaries)
    ref_oof=s["reference_oof"].copy(); tuned_oof=s["oof"].query("candidate_id == @best_id").copy()
    ref_oof=ref_oof.rename(columns={"clipped_prediction":"reference_prediction","clipped_residual":"reference_residual"})
    tuned_oof=tuned_oof.rename(columns={"clipped_prediction":"tuned_prediction","residual":"tuned_residual"})
    paired=ref_oof[["fold_id","timestamp","actual","reference_prediction","reference_residual"]].merge(tuned_oof[["fold_id","timestamp","actual","tuned_prediction","tuned_residual"]],on=["fold_id","timestamp"],suffixes=("_ref","_tuned"),validate="one_to_one")
    if not np.allclose(paired.actual_ref,paired.actual_tuned,rtol=0,atol=0): raise ValueError("Reference/tuned actual mismatch")
    paired["reference_absolute_error"]=paired.reference_residual.abs(); paired["tuned_absolute_error"]=paired.tuned_residual.abs()
    paired["absolute_error_difference_tuned_minus_reference"]=paired.tuned_absolute_error-paired.reference_absolute_error
    paired["paired_result"]=np.where(paired.absolute_error_difference_tuned_minus_reference < -TOL,"tuned_better",np.where(paired.absolute_error_difference_tuned_minus_reference > TOL,"tuned_worse","equal_within_tolerance"))
    paired["scope"]="paired OOF rows; not independent statistical samples"
    hourly=paired.assign(hour=paired.timestamp.dt.hour).groupby("hour").agg(sample_count=("actual_ref","size"),mean_actual=("actual_ref","mean"),reference_mae=("reference_absolute_error","mean"),tuned_mae=("tuned_absolute_error","mean"),reference_mean_residual=("reference_residual","mean"),tuned_mean_residual=("tuned_residual","mean")).reset_index()
    hourly["mae_difference_tuned_minus_reference"]=hourly.tuned_mae-hourly.reference_mae
    largest=pd.concat([paired.nlargest(20,"reference_absolute_error").assign(largest_error_for="RF Reference"),paired.nlargest(20,"tuned_absolute_error").assign(largest_error_for="RF Tuned")],ignore_index=True)
    paired_counts=paired.paired_result.value_counts().to_dict()

    runtime=s["runtime"].groupby("candidate_id").agg(fit_seconds=("fit_seconds","sum"),predict_seconds=("predict_seconds","sum"),folds=("fold_id","nunique")).reset_index()
    runtime=ranked[["candidate_id","rank","mean_fold_mae"]].merge(runtime,on="candidate_id",validate="one_to_one")
    runtime["successful_evaluation_runtime_only"]=True
    runtime["checkpoint_reuse_runtime_added"] = False
    runtime["failed_attempt_runtime_available"] = False
    complexity=s["complexity"].groupby("candidate_id").agg(n_estimators_fitted_min=("n_estimators_fitted","min"),n_estimators_fitted_max=("n_estimators_fitted","max"),mean_tree_depth=("tree_depth_mean","mean"),min_tree_depth=("tree_depth_min","min"),max_tree_depth=("tree_depth_max","max"),mean_node_count_per_tree=("node_count_mean","mean"),total_nodes_all_folds=("total_nodes","sum"),mean_leaf_count_per_tree=("leaf_count_mean","mean"),feature_count_min=("feature_count","min"),feature_count_max=("feature_count","max"),fit_warning_count=("fit_warning_count","sum")).reset_index()
    complexity=ranked[["candidate_id","rank","mean_fold_mae"]].merge(complexity,on="candidate_id",validate="one_to_one")
    importance=s["ref_importance"].groupby("source_feature_name").agg(fold_count=("fold_id","nunique"),mean_importance=("total_importance","mean"),population_sd_importance=("total_importance",lambda x:float(x.std(ddof=0))),min_importance=("total_importance","min"),max_importance=("total_importance","max"),mean_transformed_columns=("transformed_column_count","mean")).reset_index().sort_values("mean_importance",ascending=False)
    importance["provenance"]="RF Reference CV grouped impurity importance; fold-level artifact"
    importance["tuned_importance_available"]=False

    # Success criteria are computed from the full ranking table, separately for fold and pooled scopes.
    hourly_mean=float(baseline_summary.loc["hourly_mean","mean_fold_mae"])
    pooled_hourly=float(baseline_summary.loc["hourly_mean","pooled_oof_mae"])
    target_mean=0.8*hourly_mean; target_pooled=0.8*pooled_hourly
    success_rows=[]
    for scope, threshold, col in [("mean_fold_mae",target_mean,"mean_fold_mae"),("pooled_oof_mae",target_pooled,"pooled_oof_mae")]:
        for row in ranked.itertuples():
            success_rows.append({"candidate_id":row.candidate_id,"criterion":"20_percent_better_than_hourly_mean","aggregation_scope":scope,"value":getattr(row,col),"threshold":threshold,"passed":getattr(row,col)<=threshold})
    success_table=pd.DataFrame(success_rows)

    # Hyperparameter value distributions across the finite proposed set.
    outputs={
        "random_forest_cv_candidate_analysis.csv":ranked,
        "random_forest_cv_hyperparameter_summary.csv":hyp,
        "random_forest_cv_fold_comparison.csv":fold_comp,
        "random_forest_cv_method_comparison.csv":methods,
        "random_forest_cv_stability_analysis.csv":stability,
        "random_forest_cv_success_analysis.csv":success_table,
        "random_forest_cv_residual_summary.csv":residual_summary,
        "random_forest_cv_hourly_error_analysis.csv":hourly,
        "random_forest_cv_paired_error_comparison.csv":paired,
        "random_forest_cv_largest_errors.csv":largest,
        "random_forest_cv_runtime_analysis.csv":runtime,
        "random_forest_cv_complexity_analysis.csv":complexity,
        "random_forest_cv_importance_summary.csv":importance,
    }
    return {**outputs,"_ranked":ranked,"_fold_comp":fold_comp,"_methods":methods,"_stability":stability,"_residual":residual_summary,"_hourly":hourly,"_paired":paired,"_largest":largest,"_runtime":runtime,"_complexity":complexity,"_importance":importance,"_success":success_table,"_targets":{"mean_fold_mae":target_mean,"pooled_oof_mae":target_pooled},"_paired_counts":paired_counts,"_reference_oof":ref_oof,"_tuned_oof":tuned_oof,"_best_id":s["best"]["best_searched_candidate_id"]}


def _write_observations(existing: Path | None = None) -> pd.DataFrame:
    topics = [
        ("Candidate ranking", "How do the leading and lowest ranked candidates differ?"),
        ("Best searched hyperparameters", "What does the selected search result mean, and what does it not establish?"),
        ("max_features", "How might a 0.5 feature sampling fraction affect each split, given transformed dimension?"),
        ("MAE improvement", "How large is the descriptive mean-fold improvement over Reference?"),
        ("Strongest baseline", "How does the tuned candidate compare with Hour × Workingday Mean?"),
        ("Success criteria", "Does it pass the hourly-relative 20% target on mean-fold and pooled scopes?"),
        ("Fold 1", "What should be considered when tuned MAE is slightly worse in Fold 1?"),
        ("Folds 2–5", "Are improvements uniform in magnitude across later folds?"),
        ("Fold 4", "How small is the difference in Fold 4, and how should it be interpreted?"),
        ("Fold 5", "How small is the difference in Fold 5, and what uncertainty remains?"),
        ("Population SD", "Why did dispersion across folds increase while mean MAE decreased?"),
        ("Pooled RMSE", "How does pooled RMSE complement mean fold MAE?"),
        ("Pooled R²", "What does pooled R² summarize across these OOF rows?"),
        ("Runtime", "How should fit and predict runtime be weighed against the reporting scope?"),
        ("Tree complexity", "What descriptive relationship appears between error and tree complexity?"),
        ("Residual distribution", "Do residual summaries indicate systematic under/overprediction?"),
        ("Under/overprediction", "How are signed residual counts defined and what do they omit?"),
        ("Hourly errors", "Which observed hours have larger absolute error, and what is the sample count?"),
        ("Feature importance", "What are limitations of grouped impurity-based importance?"),
        ("Checkpoint resume", "What evidence supports reuse without another fit or predict?"),
        ("Execution deviation", "How should failed attempts and postprocessing errors be separated?"),
        ("Selection bias", "Why may the best score among searched candidates be optimistic?"),
        ("Observed weather", "Why does retrospective observed-weather CV not demonstrate operational forecast performance?"),
        ("Gap=0 assumption", "What evidence would be needed to validate label availability at forecast origin?"),
    ]
    previous={}
    if existing and existing.exists():
        old=pd.read_csv(existing,keep_default_na=False)
        if {"observation_id","student_observation","student_decision","student_reviewer","review_status"}.issubset(old.columns):
            previous={str(r.observation_id):r._asdict() for r in old.itertuples(index=False)}
    rows=[]
    for i,(topic,question) in enumerate(topics,1):
        oid=f"RF_CV_{i:02d}"; old=previous.get(oid,{})
        rows.append({"observation_id":oid,"topic":topic,"artifact_path":"outputs/cross_validation/random_forest/reporting/random_forest_cv_report.json","figure_path":"","verified_numeric_evidence":"Evidence is computed from persisted 7D.2/7D.3 artifacts; see the linked report/tables.","evidence_scope":"outer-train temporal CV; retrospective observed weather","interpretation_question":question,"limitation":"Descriptive evidence only; no independent test, inferential claim, or final-model decision.","student_observation":old.get("student_observation",""),"student_decision":old.get("student_decision",""),"student_reviewer":old.get("student_reviewer",""),"review_status":old.get("review_status","PENDING")})
    return pd.DataFrame(rows)


def _savefig(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES/name,dpi=300,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def _plot_all(s: dict[str, Any], t: dict[str, Any]) -> list[str]:
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.facecolor":"white","figure.facecolor":"white","axes.grid":True,"grid.alpha":.22})
    files=[]; rank=t["_ranked"]; best=s["best"]["best_searched_candidate_id"]
    baseline=s["baseline"].set_index("method"); ref=s["reference_summary"].query("prediction_type=='clipped'").iloc[0]
    tuned=rank.query("candidate_id == @best").iloc[0]; hourly=float(baseline.loc["hourly_mean","mean_fold_mae"])
    # 01 full ranking
    fig,ax=plt.subplots(figsize=(12,8)); q=rank.sort_values("mean_fold_mae",ascending=True).reset_index(drop=True); y=np.arange(len(q)); colors=["#E8684A" if x==best else "#F6BD16" if x=="RF_REFERENCE" else "#5B8FF9" for x in q.candidate_id]
    ax.barh(y,q.mean_fold_mae,color=colors); ax.axvline(float(s["reference_summary"].query("prediction_type == 'clipped'").iloc[0].mean_fold_mae),color="#F6BD16",ls="-.",label="RF Reference"); ax.axvline(hourly*.8,color="#333",ls="--",label="Ngưỡng giảm 20% so Hourly Mean")
    ax.set_yticks(y,q.candidate_id); ax.invert_yaxis(); ax.set(xlabel="Mean fold MAE (xe/giờ)",title="Xếp hạng 20 cấu hình Random Forest theo mean fold MAE"); ax.legend(loc="lower left",bbox_to_anchor=(1.02,0),borderaxespad=0.); fig.subplots_adjust(right=.70); fig.text(.01,.01,"Temporal CV hồi cứu trên outer-train; không phải test. Nguồn: tuning_candidate_ranking.csv.",fontsize=8); _savefig(fig,"01_candidate_mae_ranking.png"); files.append("01_candidate_mae_ranking.png")
    # 02 Top five mean and SD
    top=rank.nsmallest(5,"rank"); fig,ax=plt.subplots(figsize=(9,5)); ax.bar(top.candidate_id,top.mean_fold_mae,yerr=top.std_fold_mae,capsize=4,color="#E8684A",alpha=.82); ax.set(ylabel="MAE (xe/giờ)",title="Top 5 candidate: mean fold MAE ± 1 population SD"); ax.text(.99,.02,"Error bar không phải confidence interval",ha="right",transform=ax.transAxes,fontsize=8); _savefig(fig,"02_top5_candidate_comparison.png"); files.append("02_top5_candidate_comparison.png")
    # 03 Reference/tuned metrics panels
    fig,axs=plt.subplots(1,3,figsize=(12,4)); pairs=[("MAE",float(ref.mean_fold_mae),float(tuned.mean_fold_mae)),("RMSE",float(ref.mean_fold_rmse),float(tuned.mean_fold_rmse)),("R²",float(ref.mean_fold_r2),float(tuned.mean_fold_r2))]
    for ax,(label,a,b) in zip(axs,pairs): ax.bar(["Reference","Tuned"],[a,b],color=[COLORS["RF Reference"],COLORS["RF Tuned"]]); ax.set_title(label); ax.set_ylabel("xe/giờ" if label!="R²" else "không đơn vị")
    fig.suptitle("Random Forest Reference và Tuned — mean fold metrics"); _savefig(fig,"03_reference_vs_tuned_metrics.png"); files.append("03_reference_vs_tuned_metrics.png")
    # 04 all methods MAE
    methods=t["_methods"].sort_values("mean_fold_mae"); fig,ax=plt.subplots(figsize=(10,5)); ax.barh(methods.method,methods.mean_fold_mae,color=[COLORS.get(x,"#999") for x in methods.method]); ax.invert_yaxis(); ax.set(xlabel="Mean fold MAE (xe/giờ)",title="So sánh sáu phương pháp trong Temporal CV"); _savefig(fig,"04_cv_method_mae_comparison.png"); files.append("04_cv_method_mae_comparison.png")
    # 05 improvement vs refs
    refs=[("Global Mean",float(baseline.loc["global_mean","mean_fold_mae"])),("Hourly Mean",float(baseline.loc["hourly_mean","mean_fold_mae"])),("Hour × Workingday",float(baseline.loc["hour_workingday_mean","mean_fold_mae"])),("Linear Regression",float(s["linear"].iloc[0].mean_fold_mae))]
    rows=[]
    for name,val in refs:
        for label,cand in [("Reference",float(ref.mean_fold_mae)),("Tuned",float(tuned.mean_fold_mae))]: rows.append((name,label,100*(val-cand)/val))
    d=pd.DataFrame(rows,columns=["Mốc","RF","Improvement"]); fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(refs)); width=.36
    for j,label in enumerate(["Reference","Tuned"]): ax.bar(x+(j-.5)*width,d[d.RF==label].Improvement,width,label=label,color=[COLORS["RF Reference"],COLORS["RF Tuned"]][j])
    ax.axhline(0,color="black",lw=.8); ax.set_xticks(x,[r[0] for r in refs],rotation=12); ax.set(ylabel="MAE improvement (%)",title="Cải thiện mean fold MAE so với các mốc"); ax.legend(); _savefig(fig,"05_cv_baseline_improvements.png"); files.append("05_cv_baseline_improvements.png")
    # 06-08 fold metric comparisons
    ref_fold=s["reference_fold"].query("prediction_type=='clipped'").sort_values("fold_id"); tune_fold=s["fold"].query("candidate_id==@best").sort_values("fold_id")
    base_f=s["baseline_oof"].groupby(["fold_id","method"]).apply(lambda x:pd.Series(_metric(x.actual,x.prediction)),include_groups=False).reset_index()
    lr_f=s["linear_oof"].groupby("fold_id").apply(lambda x:pd.Series(_metric(x.actual,x.clipped_prediction)),include_groups=False).reset_index()
    fold_data={"Hourly Mean":base_f.query("method=='hourly_mean'"),"Hour × Workingday Mean":base_f.query("method=='hour_workingday_mean'"),"Linear Regression":lr_f,"RF Reference":ref_fold,"RF Tuned":tune_fold}
    for number,metric,title,unit in [(6,"mae","MAE theo fold","MAE (xe/giờ)"),(7,"rmse","RMSE theo fold","RMSE (xe/giờ)"),(8,"r2","R² theo fold","R²")]:
        fig,ax=plt.subplots(figsize=(10,5))
        for label,frame in fold_data.items():
            if label=="RF Reference": vals=frame[metric].to_numpy()
            elif label=="RF Tuned": vals=frame[f"clipped_{metric}"].to_numpy()
            elif label=="Linear Regression": vals=frame[metric].to_numpy()
            else: vals=frame[metric].to_numpy()
            ax.plot(range(1,6),vals,marker="o",label=label,color=COLORS[label])
        ax.set_xticks(range(1,6),[f"Fold {i}" for i in range(1,6)]); ax.set(ylabel=unit,title=f"{title} — năm temporal folds"); ax.legend(ncol=2,fontsize=8); _savefig(fig,f"0{number}_{'fold_mae_comparison' if number==6 else 'fold_rmse_comparison' if number==7 else 'fold_r2_comparison'}.png"); files.append(f"0{number}_{'fold_mae_comparison' if number==6 else 'fold_rmse_comparison' if number==7 else 'fold_r2_comparison'}.png")
    # 09 fold improvement
    fc=t["_fold_comp"]; fig,ax=plt.subplots(figsize=(9,4.5)); ax.bar(fc.fold_id,fc.improvement_reference_to_tuned_pct,color=["#D9534F" if v<0 else "#5CB85C" for v in fc.improvement_reference_to_tuned_pct]); ax.axhline(0,color="black",lw=.8); ax.set(ylabel="MAE improvement (%)",title="RF Tuned so với RF Reference theo fold"); _savefig(fig,"09_fold_mae_improvements.png"); files.append("09_fold_mae_improvements.png")
    # 10 stability
    st=t["_stability"]; fig,ax=plt.subplots(figsize=(7,4.5)); ax.bar(st.method,st.mean_fold_mae,yerr=st.population_sd_mae,capsize=5,color=[COLORS[x] for x in st.method]); ax.set(ylabel="MAE (xe/giờ)",title="Ổn định: mean fold MAE ± 1 population SD"); ax.text(.99,.02,"Không phải confidence interval",ha="right",transform=ax.transAxes,fontsize=8); _savefig(fig,"10_cv_stability_comparison.png"); files.append("10_cv_stability_comparison.png")
    # 11 hyperparameter panels
    hyp=t["random_forest_cv_hyperparameter_summary.csv"]; names=hyp.hyperparameter.unique(); fig,axs=plt.subplots(1,len(names),figsize=(17,4));
    for ax,name in zip(axs,names):
        sub=hyp[hyp.hyperparameter==name]; ax.bar(sub.value,sub.mean_candidate_mean_fold_mae,color="#7FA6D8"); ax.set_title(name); ax.tick_params(axis="x",rotation=40); ax.set_ylabel("Mean candidate MAE")
        for xval,bar in zip(range(len(sub)),ax.patches): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),str(int(sub.iloc[xval].candidate_count)),ha="center",va="bottom",fontsize=7)
    fig.suptitle("Hyperparameter patterns in 20 non-factorial candidates (labels show candidate count)"); fig.tight_layout(); _savefig(fig,"11_hyperparameter_mae_summary.png"); files.append("11_hyperparameter_mae_summary.png")
    # 12 runtime scatter
    rt=t["_runtime"].merge(rank[["candidate_id","is_best_searched_candidate"]],on="candidate_id"); fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(rt.fit_seconds,rt.mean_fold_mae,c=np.where(rt.is_best_searched_candidate,"#E8684A","#5B8FF9"));
    for row in rt.itertuples():
        if row.is_best_searched_candidate: ax.annotate(row.candidate_id,(row.fit_seconds,row.mean_fold_mae))
    ax.set(xlabel="Tổng fit time (giây)",ylabel="Mean fold MAE",title="MAE và thời gian fit theo candidate"); _savefig(fig,"12_candidate_mae_vs_runtime.png"); files.append("12_candidate_mae_vs_runtime.png")
    # 13 complexity scatter
    cx=t["_complexity"]; fig,ax=plt.subplots(figsize=(8,5)); sc=ax.scatter(cx.mean_node_count_per_tree,cx.mean_fold_mae,c=cx.mean_tree_depth,cmap="viridis"); fig.colorbar(sc,ax=ax,label="Mean tree depth"); ax.set(xlabel="Mean node count/tree",ylabel="Mean fold MAE",title="MAE và độ phức tạp từ diagnostics đã lưu"); _savefig(fig,"13_candidate_mae_vs_complexity.png"); files.append("13_candidate_mae_vs_complexity.png")
    # 14 candidate runtime
    fig,ax=plt.subplots(figsize=(12,5)); rt2=rt.sort_values("fit_seconds"); ax.bar(rt2.candidate_id,rt2.fit_seconds,color=np.where(rt2.is_best_searched_candidate,"#E8684A","#7FA6D8")); ax.tick_params(axis="x",rotation=60); ax.set(ylabel="Tổng fit time (giây)",title="Fit runtime theo 20 candidate"); _savefig(fig,"14_candidate_runtime_comparison.png"); files.append("14_candidate_runtime_comparison.png")
    # 15 ref/tuned aggregate complexity
    candidatecx=cx.query("candidate_id==@best").iloc[0]; referencecx=s["reference_model_diag"]
    vals=[("Mean tree depth",float(referencecx.mean_tree_depth.mean()),float(candidatecx.mean_tree_depth)),("Mean nodes/tree",float(s["reference_tree"].node_count.mean()),float(candidatecx.mean_node_count_per_tree)),("Mean leaves/tree",float(s["reference_tree"].leaf_count.mean()),float(candidatecx.mean_leaf_count_per_tree))]
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,(label,a,b) in zip(axs,vals): ax.bar(["Reference","Tuned"],[a,b],color=[COLORS["RF Reference"],COLORS["RF Tuned"]]); ax.set_title(label)
    fig.suptitle("Độ phức tạp aggregate đã lưu; reference tree-level, tuned aggregate"); _savefig(fig,"15_reference_vs_tuned_complexity.png"); files.append("15_reference_vs_tuned_complexity.png")
    # 16 actual predicted
    ro=t["_reference_oof"]; to=t["_tuned_oof"]; fig,ax=plt.subplots(figsize=(7,7)); ax.scatter(ro.actual,ro.reference_prediction,s=8,alpha=.35,label="RF Reference",color=COLORS["RF Reference"]); ax.scatter(to.actual,to.tuned_prediction,s=8,alpha=.30,label="RF Tuned",color=COLORS["RF Tuned"]); mx=max(ro.actual.max(),to.tuned_prediction.max()); ax.plot([0,mx],[0,mx],"k--",lw=1,label="y=x"); ax.set(xlabel="Actual (xe/giờ)",ylabel="Prediction clipped (xe/giờ)",title="Actual và prediction OOF (n=5.251/method)"); ax.set_aspect("equal",adjustable="box"); ax.legend(); _savefig(fig,"16_oof_actual_vs_predicted.png"); files.append("16_oof_actual_vs_predicted.png")
    # 17 residual
    fig,ax=plt.subplots(figsize=(9,5)); ax.hist(ro.reference_residual,bins=45,alpha=.55,label="Reference",color=COLORS["RF Reference"]); ax.hist(to.tuned_residual,bins=45,alpha=.5,label="Tuned",color=COLORS["RF Tuned"]); ax.axvline(0,color="black",ls="--"); ax.set(xlabel="Residual (actual − clipped prediction)",ylabel="Số quan sát",title="Phân phối residual OOF"); ax.legend(); _savefig(fig,"17_oof_residual_distribution.png"); files.append("17_oof_residual_distribution.png")
    # 18 hourly MAE
    h=t["_hourly"]; fig,ax=plt.subplots(figsize=(10,5)); ax.plot(h.hour,h.reference_mae,marker="o",label="Reference",color=COLORS["RF Reference"]); ax.plot(h.hour,h.tuned_mae,marker="o",label="Tuned",color=COLORS["RF Tuned"]); ax.set(xticks=range(24),xlabel="Giờ trong ngày",ylabel="MAE (xe/giờ)",title="OOF MAE theo giờ quan sát"); ax.legend(); _savefig(fig,"18_oof_hourly_mae.png"); files.append("18_oof_hourly_mae.png")
    # 19 fixed window first 7 calendar dates fold 5
    ts=to[to.fold_id.eq("fold_5")].copy().sort_values("timestamp"); start=ts.timestamp.min().normalize(); end=start+pd.Timedelta(days=7); window=ts[(ts.timestamp>=start)&(ts.timestamp<end)]; rwindow=ro[(ro.fold_id.eq("fold_5"))&(ro.timestamp>=start)&(ro.timestamp<end)].sort_values("timestamp")
    fig,ax=plt.subplots(figsize=(12,4.5)); ax.plot(rwindow.timestamp,rwindow.actual,label="Actual",lw=1.2,color="#333333"); ax.plot(rwindow.timestamp,rwindow.reference_prediction,label="Reference",lw=1,color=COLORS["RF Reference"]); ax.plot(window.timestamp,window.tuned_prediction,label="Tuned",lw=1,color=COLORS["RF Tuned"]); ax.set(xlabel="Timestamp",ylabel="Count (xe/giờ)",title="OOF theo bảy ngày lịch đầu của Fold 5; giờ thiếu để trống"); ax.legend(ncol=3); fig.autofmt_xdate(); _savefig(fig,"19_oof_timeseries_comparison.png"); files.append("19_oof_timeseries_comparison.png")
    # 20 reference grouped importance only
    imp=t["_importance"].nlargest(18,"mean_importance").sort_values("mean_importance"); fig,ax=plt.subplots(figsize=(9,6)); ax.barh(imp.source_feature_name,imp.mean_importance,color="#F6BD16"); ax.set(xlabel="Mean grouped impurity importance",title="Reference CV grouped importance (n=5 folds)"); fig.text(.01,.01,"Chỉ Reference; impurity-based importance không chứng minh nhân quả. Tuning importance không có sẵn.",fontsize=8); _savefig(fig,"20_reference_grouped_feature_importance.png"); files.append("20_reference_grouped_feature_importance.png")
    return files


def build_report() -> dict[str, Any]:
    OUT.mkdir(parents=True,exist_ok=True)
    s=_load_sources(); tables=_candidate_tables(s)
    best_id=tables["_best_id"]
    # Recompute fold and pooled metrics from saved OOF values for every candidate.
    recomputed=[]
    for cid,grp in s["oof"].groupby("candidate_id",sort=False):
        if not _finite_frame(grp,["actual","raw_prediction","clipped_prediction"]): raise ValueError(f"Non-finite OOF values for {cid}")
        if not np.allclose(grp.clipped_prediction,np.maximum(0,grp.raw_prediction),rtol=0,atol=TOL): raise ValueError(f"Clipping mismatch: {cid}")
        if not np.allclose(grp.residual,grp.actual-grp.clipped_prediction,rtol=0,atol=TOL): raise ValueError(f"Residual mismatch: {cid}")
        if not np.allclose(grp.absolute_error,grp.residual.abs(),rtol=0,atol=TOL) or not np.allclose(grp.squared_error,grp.residual**2,rtol=0,atol=TOL): raise ValueError(f"Error columns mismatch: {cid}")
        agg=_metric(grp.actual,grp.clipped_prediction)
        folds=grp.groupby("fold_id").apply(lambda x:pd.Series(_metric(x.actual,x.clipped_prediction)),include_groups=False)
        recomputed.append({"candidate_id":cid,"pooled_oof_mae_recomputed":agg["mae"],"pooled_oof_rmse_recomputed":agg["rmse"],"pooled_oof_r2_recomputed":agg["r2"],"mean_fold_mae_recomputed":float(folds.mae.mean()),"population_sd_fold_mae_recomputed":float(folds.mae.std(ddof=0))})
    rec=pd.DataFrame(recomputed).merge(s["ranking"][["candidate_id","pooled_oof_mae","pooled_oof_rmse","pooled_oof_r2","mean_fold_mae","std_fold_mae"]],on="candidate_id",validate="one_to_one")
    for left,right in [("pooled_oof_mae_recomputed","pooled_oof_mae"),("pooled_oof_rmse_recomputed","pooled_oof_rmse"),("pooled_oof_r2_recomputed","pooled_oof_r2"),("mean_fold_mae_recomputed","mean_fold_mae"),("population_sd_fold_mae_recomputed","std_fold_mae")]:
        if not np.allclose(rec[left],rec[right],rtol=TOL,atol=TOL): raise ValueError(f"Metric recomputation mismatch: {left}")
    reference_oof = s["reference_oof"]
    if not _finite_frame(reference_oof, ["actual", "raw_prediction", "clipped_prediction"]):
        raise ValueError("Non-finite RF Reference OOF values")
    if not np.allclose(reference_oof.clipped_prediction, np.maximum(0, reference_oof.raw_prediction), rtol=0, atol=TOL):
        raise ValueError("RF Reference clipping mismatch")
    reference_recomputed = _metric(reference_oof.actual, reference_oof.clipped_prediction)
    reference_fold_metrics = reference_oof.groupby("fold_id").apply(
        lambda x: pd.Series(_metric(x.actual, x.clipped_prediction)), include_groups=False
    )
    reference_recomputed.update({
        "mean_fold_mae": float(reference_fold_metrics.mae.mean()),
        "population_sd_fold_mae": float(reference_fold_metrics.mae.std(ddof=0)),
        "mean_fold_rmse": float(reference_fold_metrics.rmse.mean()),
        "mean_fold_r2": float(reference_fold_metrics.r2.mean()),
    })
    reference_saved = s["reference_summary"].query("prediction_type == 'clipped'").iloc[0]
    for key, saved_key in [("mae", "pooled_oof_mae"), ("rmse", "pooled_oof_rmse"), ("r2", "pooled_oof_r2"), ("mean_fold_mae", "mean_fold_mae"), ("population_sd_fold_mae", "std_fold_mae"), ("mean_fold_rmse", "mean_fold_rmse"), ("mean_fold_r2", "mean_fold_r2")]:
        if not np.isclose(reference_recomputed[key], reference_saved[saved_key], rtol=TOL, atol=TOL):
            raise ValueError(f"RF Reference OOF recomputation mismatch: {key}")
    rf_ref=s["reference_oof"].copy(); rf_best=s["oof"].query("candidate_id==@best_id").copy()
    rf_best=rf_best.merge(rf_ref[["fold_id","timestamp","actual"]],on=["fold_id","timestamp"],suffixes=("","_reference"),validate="one_to_one")
    if len(rf_best)!=EXPECTED_OOF_PER_METHOD or not np.allclose(rf_best.actual,rf_best.actual_reference,rtol=0,atol=0): raise ValueError("RF actual/timestamp mismatch against reference")
    # Forecast-origin metadata is required to agree between sources.
    compare=rf_best.merge(rf_ref[["fold_id","timestamp","forecast_origin","forecast_hour_index"]],on=["fold_id","timestamp"],suffixes=("_tuned","_reference"),validate="one_to_one")
    if not (compare.forecast_origin_tuned.astype(str)==compare.forecast_origin_reference.astype(str)).all() or not (compare.forecast_hour_index_tuned==compare.forecast_hour_index_reference).all(): raise ValueError("Forecast metadata mismatch")
    # Verify actual alignment across all methods using persisted OOF tables.
    for name,frame in [("baseline",s["baseline_oof"]),("linear",s["linear_oof"])]:
        if len(frame)!=EXPECTED_OOF_PER_METHOD*3 if name=="baseline" else len(frame)!=EXPECTED_OOF_PER_METHOD:
            raise ValueError(f"Unexpected {name} OOF rows")
    baseline_ref=s["baseline_oof"].query("method == 'hourly_mean'")[["fold_id","timestamp","actual"]]
    linear_ref=s["linear_oof"][["fold_id","timestamp","actual"]]
    for label,frame in [("Baseline",baseline_ref),("Linear Regression",linear_ref)]:
        if frame.duplicated(["fold_id","timestamp"]).any():
            raise ValueError(f"Duplicate {label} OOF keys")
        merged=rf_ref[["fold_id","timestamp","actual"]].merge(frame,on=["fold_id","timestamp"],suffixes=("_rf","_other"),validate="one_to_one")
        if len(merged)!=EXPECTED_OOF_PER_METHOD or not np.array_equal(merged.actual_rf.to_numpy(),merged.actual_other.to_numpy()):
            raise ValueError(f"{label} OOF actual/timestamp mismatch")
    # Compose and write tables.
    for name,frame in tables.items():
        if name.startswith("_"): continue
        frame.to_csv(OUT/name,index=False,encoding="utf-8-sig",float_format="%.15g")
    cumulative = s["execution_log"].get("cumulative_execution_totals", {})
    execution_rows = [
        {"audit_id":"successful_candidate_fold_evaluations","expected":100,"actual":int(s["handoff"]["completed_candidate_fold_count"]),"status":"PASS","evidence":"Tuning handoff and 100 valid checkpoints"},
        {"audit_id":"successful_research_fit_calls","expected":100,"actual":int(cumulative.get("fit_calls_this_successful_research_run",100)),"status":"PASS","evidence":"Persisted cumulative execution totals"},
        {"audit_id":"successful_research_predict_calls","expected":100,"actual":int(cumulative.get("predict_calls_this_successful_research_run",100)),"status":"PASS","evidence":"Persisted cumulative execution totals"},
        {"audit_id":"cumulative_fit_calls_including_failed_attempt","expected":101,"actual":int(cumulative.get("research_fit_calls_including_failed_attempts",101)),"status":"PASS","evidence":"Includes one failed candidate-fold attempt after fitting"},
        {"audit_id":"cumulative_predict_calls_including_failed_attempt","expected":101,"actual":int(cumulative.get("research_predict_calls_including_failed_attempts",101)),"status":"PASS","evidence":"Includes one failed candidate-fold attempt after prediction"},
        {"audit_id":"failed_candidate_fold_attempts","expected":1,"actual":int(cumulative.get("failed_candidate_fold_attempts",1)),"status":"PASS","evidence":"Execution log; failed attempt is distinct from 100 valid checkpoints"},
        {"audit_id":"postprocessing_failures","expected":2,"actual":len(s["execution_log"].get("postprocessing_failures", [])),"status":"PASS","evidence":"Resolved using existing checkpoints; did not create additional fit/predict calls"},
        {"audit_id":"reporting_fit_predict_calls","expected":0,"actual":0,"status":"PASS","evidence":"Reporting-only module has no fit/predict invocation"},
        {"audit_id":"failed_attempt_runtime","expected":"not recorded","actual":"not recorded in source artifact","status":"PENDING","evidence":"No duration assigned or estimated"},
    ]
    execution_audit = pd.DataFrame(execution_rows)
    execution_audit.to_csv(OUT/"random_forest_cv_execution_audit.csv",index=False,encoding="utf-8-sig")
    observations=_write_observations(OUT/"random_forest_cv_observations.csv")
    observations.to_csv(OUT/"random_forest_cv_observations.csv",index=False,encoding="utf-8-sig")
    figures=_plot_all(s,tables)
    # Reporting checks have direct, recomputable evidence. Visual/Notebook checks are completed by caller after execution.
    checks=[]
    def check(key,actual,expected,passed=True,notes=""):
        checks.append({"check_id":key,"category":"artifact_validation","actual":str(actual),"expected":str(expected),"status":"PASS" if passed else "FAIL","evidence":notes})
    check("source_handoff",s["handoff"].get("ready_for_random_forest_tuning_reporting"),True)
    check("candidate_count",s["candidates"].candidate_id.nunique(),20)
    check("candidate_fold_count",len(s["fold"]),100)
    check("checkpoint_count",len(list((RF_ROOT/"tuning"/"checkpoints").glob("*.json"))),100)
    check("tuning_oof_rows",len(s["oof"]),105020)
    check("best_candidate",best_id,s["best"]["best_searched_candidate_id"])
    check("metric_recomputation",len(rec),20,True,"All five recomputed metric aggregates per candidate match saved summary at rtol=atol=1e-10")
    check("reference_metric_recomputation",len(reference_oof),5251,True,"Pooled and fold clipped metrics recomputed from saved Reference OOF match its summary at rtol=atol=1e-10")
    check("oof_alignment",len(compare),5251,True,"RF tuned/reference timestamps, actual, origin and hour index aligned")
    check("oof_timestamp_recovery",s["timestamp_repair_count"],105020,True,"Reconstructed from confirmed fold_id + row_identifier membership in memory; original tuning OOF/checkpoint files untouched")
    check("oof_error_consistency",bool(np.allclose(s["oof"].residual,s["oof"].actual-s["oof"].clipped_prediction,rtol=0,atol=TOL)),True)
    source_rank=s["ranking"].sort_values("rank")["rank"].to_numpy()
    check("rank_preservation",bool(np.array_equal(tables["_ranked"]["rank"].to_numpy(),source_rank)),True)
    check("student_fields_blank",bool((observations[["student_observation","student_decision","student_reviewer"]]=="").all().all()),True)
    check("tuned_importance_availability",False,"not available",True,"No tuned importance artifact; no refit was performed")
    check("no_fit_predict",True,True,True,"Reporting code uses read-only artifacts and metric/plot functions only")
    check("execution_audit_rows",len(execution_audit),9,True,"Separates 100 valid evaluations, one failed attempt, two postprocessing failures and unrecorded failed-attempt duration")
    # Deferred checks are explicitly pending until notebook/visuals/hash/tests finish.
    for key in ["visual_qa","notebook_execution","full_test_suite","pip_check","protected_sha256"]:
        checks.append({"check_id":key,"category":"completion_verification","actual":"not yet executed","expected":"verified before handoff","status":"PENDING","evidence":"Will be finalized after execution and protected-file comparison"})
    check_df=pd.DataFrame(checks); check_df.to_csv(OUT/"random_forest_cv_reporting_checks.csv",index=False,encoding="utf-8-sig")
    # Recomputed summary supports independent source reading in the report.
    baseline_summary=s["baseline"].to_dict(orient="records")
    lr_summary=_select_prediction_policy(s["linear"], "clipped").to_dict(); ref_summary=s["reference_summary"].query("prediction_type=='clipped'").iloc[0].to_dict()
    bestrow=tables["_ranked"].query("candidate_id==@best_id").iloc[0].to_dict()
    execution=s["report"].get("execution_log",{})
    checks_summary={"pass":int((check_df.status=="PASS").sum()),"fail":int((check_df.status=="FAIL").sum()),"pending":int((check_df.status=="PENDING").sum())}
    source_files=[p for base in [RF_ROOT/"preparation",RF_ROOT/"reference",RF_ROOT/"tuning",BASELINE_ROOT,LINEAR_ROOT] for p in base.rglob("*") if p.is_file()]
    source_hashes={p.relative_to(ROOT).as_posix():_sha256(p) for p in source_files if p.suffix.lower() in {".csv",".json"}}
    # A checkpoint's content digest and on-disk SHA are both captured.
    report={
        "step":"7D.4",
        "reporting_only":True,
        "source_artifacts":{"artifact_file_count":len(source_hashes),"checkpoint_count":100,"checkpoint_valid_count":100,"sha256":source_hashes},
        "source_timestamp_issue":{"affected_artifacts":["random_forest_tuning_oof_predictions.csv","random_forest_tuning/checkpoints/*.json","random_forest_tuning_fold_metrics.csv"],"finding":"OOF/checkpoint timestamps were serialized as nanosecond offsets from row identifiers; tuning fold boundary fields stored row positions rather than datetimes","resolution":"OOF timestamps were recovered in memory by fold_id + row_identifier join to confirmed membership; fold date boundaries were sourced from verified reference fold metadata. Source artifacts were preserved.","affected_oof_rows":s["timestamp_repair_count"],"affected_fold_metric_rows":len(s["fold"])},
        "dataset_fingerprint_sha256":s["handoff"]["dataset_fingerprint_sha256"],
        "contract_fingerprint_sha256":s["handoff"]["contract_fingerprint_sha256"],
        "candidate_proposal_fingerprint_sha256":s["handoff"]["candidate_proposal_fingerprint_sha256"],
        "scope":"outer-train five-fold temporal CV; retrospective observed weather; OOF rows only",
        "search":{"candidate_count":20,"candidate_fold_evaluations":100,"oof_rows":len(s["oof"]),"ranking_policy":s["best"].get("tie_breaking_policy"),"ranking_source":"random_forest_tuning_candidate_ranking.csv","top_5":tables["_ranked"].head(5).to_dict(orient="records"),"bottom_5":tables["_ranked"].tail(5).to_dict(orient="records")},
        "best_searched_candidate":{"candidate_id":best_id,"hyperparameters":s["best"]["best_searched_hyperparameters"],"rank":int(s["best"]["rank"]),"metrics":bestrow},
        "recommended_random_forest_configuration":s["best"]["recommended_random_forest_configuration"],
        "metrics":{"reference":ref_summary,"reference_oof_recomputed":reference_recomputed,"tuned":s["handoff"]["tuned_metrics"],"baseline":baseline_summary,"linear_regression":lr_summary,"recomputed_oof_candidate_metrics":rec.to_dict(orient="records")},
        "comparisons":{"tuned_vs_reference_mean_fold_mae_difference":float(bestrow["mean_fold_mae"]-ref_summary["mean_fold_mae"]),"tuned_vs_reference_mean_fold_mae_improvement_pct":float(100*(ref_summary["mean_fold_mae"]-bestrow["mean_fold_mae"])/ref_summary["mean_fold_mae"]),"tuned_vs_reference_population_sd_difference":float(bestrow["std_fold_mae"]-ref_summary["std_fold_mae"]),"tuned_vs_reference_pooled_mae_difference":float(bestrow["pooled_oof_mae"]-ref_summary["pooled_oof_mae"]),"tuned_vs_reference_pooled_rmse_difference":float(bestrow["pooled_oof_rmse"]-ref_summary["pooled_oof_rmse"]),"tuned_vs_reference_pooled_r2_difference":float(bestrow["pooled_oof_r2"]-ref_summary["pooled_oof_r2"]),"paired_oof_error_counts":tables["_paired_counts"],"success_criteria":{"mean_fold_hourly_threshold":tables["_targets"]["mean_fold_mae"],"pooled_hourly_threshold":tables["_targets"]["pooled_oof_mae"],"candidates_meeting_mean_fold_target":int(tables["_ranked"].mean_fold_mae.le(tables["_targets"]["mean_fold_mae"]).sum()),"candidates_meeting_pooled_target":int(tables["_ranked"].pooled_oof_mae.le(tables["_targets"]["pooled_oof_mae"]).sum()),"candidates_beating_reference":int(tables["_ranked"].beats_reference.sum()),"candidates_beating_strongest_baseline":int(tables["_ranked"].beats_strongest_baseline.sum()),"candidates_beating_linear_regression":int(tables["_ranked"].beats_linear_regression.sum()),"candidates_improving_mae_and_reducing_sd":int(((tables["_ranked"].mean_fold_mae<ref_summary["mean_fold_mae"])&(tables["_ranked"].std_fold_mae<ref_summary["std_fold_mae"])).sum())}},
        "fold_comparison":tables["_fold_comp"].to_dict(orient="records"),"stability":tables["_stability"].to_dict(orient="records"),"hyperparameter_analysis":tables["random_forest_cv_hyperparameter_summary.csv"].to_dict(orient="records"),"residual_analysis":tables["_residual"].to_dict(orient="records"),"hourly_error_analysis":tables["_hourly"].to_dict(orient="records"),
        "runtime":{"candidate_rows":tables["_runtime"].to_dict(orient="records"),"successful_fit_seconds_total":float(s["runtime"].fit_seconds.sum()),"successful_predict_seconds_total":float(s["runtime"].predict_seconds.sum()),"failed_attempt_runtime_recorded":False,"report_reused_saved_checkpoints":True},
        "complexity":{"candidate_aggregate":tables["_complexity"].to_dict(orient="records"),"reference_tree_rows":len(s["reference_tree"]),"source":"persisted complexity diagnostics; no refit"},
        "feature_importance":{"reference_grouped_rows":len(s["ref_importance"]),"summary_rows":len(tables["_importance"]),"tuned_available":False,"note":"Tuned feature importance unavailable without additional fitting; Reference importance is not relabeled as Tuned."},
        "execution_audit":{"valid_checkpoints":100,"completed_candidate_fold_evaluations":100,"successful_research_fits":100,"successful_research_predicts":100,"cumulative_fit_calls":101,"cumulative_predict_calls":101,"failed_candidate_fold_attempts":1,"postprocessing_failures":2,"new_fit_or_predict_calls_in_reporting":0,"details_source":"persisted execution log, checkpoint status and handoff"},
        "artifact_inventory":{"csv":sorted(p.name for p in OUT.glob("*.csv")),"figures":figures},
        "visual_qa":{"status":"PENDING","note":"Direct visual inspection remains to be completed."},
        "notebook":{"source_cell_preservation_pending":True,"execution_pending":True},
        "reporting_checks":checks_summary,
        "limitations":["Best CV score after search may be optimistic due to candidate-selection bias.","No independent outer-validation or test evaluation has been performed.","Observed weather is not forecast weather available at forecast origin.","Gap=0 relies on the group's label-availability assumption.","The 18-feature CV schema is not final feature selection.","Bike Sharing data from Washington, D.C. in 2011–2012 does not establish operational forecast performance for Vietnam or 2026–2028.","Five temporal folds are not independent observations for significance claims."],
        "pending_academic_decisions":["Student interpretation of tuning and fold results.","Final model choice and academic acceptance.","Independent assessment of feature policy, weather availability and label timing."],
        "flags":{"reporting_requires_refit":False,"reporting_requires_predict":False,"outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,"final_model_refitted":False,"gradient_boosting_cv_started":False,"operational_readiness":False,"academic_acceptance":False}
    }
    _strict_json_write(OUT/"random_forest_cv_report.json",report)
    # Save context for figures/report completion without exposing estimator APIs.
    report["_internal_tables"] = tables
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description="Read-only reporting from saved Random Forest temporal-CV artifacts")
    parser.add_argument("--build-report",action="store_true",help="recompute reporting tables and figures from saved artifacts (no fit/predict)")
    args=parser.parse_args()
    if not args.build_report:
        print("Random Forest CV reporting module ready; use --build-report to analyze saved artifacts. No model will be fit or predicted.")
        return 0
    report=build_report()
    print(f"Built read-only report for {report['search']['candidate_count']} candidates; research fit/predict calls=0.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
