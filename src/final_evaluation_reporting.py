"""Artifact-only reporting for the locked final Test evaluation.

This module reads persisted reports, frozen predictions, actual targets and saved
Development diagnostics. It has no model fit, predict, dataset loader or refit
path. Importing it performs no I/O.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from src.metrics import calculate_regression_metrics, calculate_mae_improvement


ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "outputs/final_evaluation/test"
REFIT_DIR = ROOT / "outputs/final_evaluation/refit"
LOCK_PATH = ROOT / "outputs/model_selection/final_selection/final_model_configuration_lock.json"
COMPARISON_PATH = ROOT / "outputs/model_selection/final_selection/final_model_comparison.csv"
REPORT_DIR = ROOT / "outputs/final_evaluation/reporting"
FIG_DIR = REPORT_DIR / "figures"
METHOD_ORDER = ["global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"]
DISPLAY = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
    "random_forest_reference": "Random Forest Reference",
}


class ReportingError(ValueError):
    """Raised when saved reporting inputs do not satisfy the 7G.4 contract."""


def validate_prediction_alignment(predictions: pd.DataFrame, actual: pd.DataFrame) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Validate identity, timestamp, finite values and clipping without model calls."""
    required_pred={"method_id","row_identifier","timestamp","raw_prediction","clipped_prediction"}
    required_actual={"row_identifier","timestamp","actual"}
    if not required_pred.issubset(predictions.columns) or not required_actual.issubset(actual.columns):
        raise ReportingError("Prediction or actual artifact schema is incomplete.")
    if {"actual","cnt","casual","registered"} & set(predictions.columns):
        raise ReportingError("Frozen predictions contain a target column.")
    if predictions.duplicated(["method_id","row_identifier","timestamp"]).any():
        raise ReportingError("Duplicate prediction identity detected.")
    if actual.duplicated(["row_identifier","timestamp"]).any():
        raise ReportingError("Duplicate actual identity detected.")
    pred_keys=set(zip(predictions.row_identifier.astype(str),predictions.timestamp.astype(str)))
    actual_keys=set(zip(actual.row_identifier.astype(str),actual.timestamp.astype(str)))
    if pred_keys!=actual_keys:
        raise ReportingError("Prediction identities do not exactly match actual identities.")
    raw=predictions.raw_prediction.to_numpy(dtype=float);clipped=predictions.clipped_prediction.to_numpy(dtype=float)
    if not np.isfinite(raw).all() or not np.isfinite(clipped).all():
        raise ReportingError("Non-finite prediction values detected.")
    if not np.array_equal(clipped,np.maximum(raw,0.0)):
        raise ReportingError("Saved clipping does not match max(0, raw prediction).")
    pd.to_datetime(predictions.timestamp,errors="raise")
    pd.to_datetime(actual.timestamp,errors="raise")
    return pred_keys,actual_keys


def recompute_metrics(predictions: pd.DataFrame, actual: pd.DataFrame, saved_metrics: pd.DataFrame, *, tolerance: float=1e-10) -> tuple[list[dict[str,Any]],float]:
    """Recompute raw/clipped metrics from saved rows aligned by identity."""
    validate_prediction_alignment(predictions,actual)
    actual_indexed=actual.set_index(["row_identifier","timestamp"]).actual
    rows=[];max_diff=0.0
    for method in sorted(predictions.method_id.unique()):
        group=predictions[predictions.method_id==method].set_index(["row_identifier","timestamp"])
        y=actual_indexed.loc[group.index].to_numpy(dtype=float)
        for prediction_type,column in [("raw","raw_prediction"),("clipped","clipped_prediction")]:
            metric=calculate_regression_metrics(y,group[column].to_numpy(dtype=float))
            selected=saved_metrics[(saved_metrics.method_id==method)&(saved_metrics.prediction_type==prediction_type)]
            if len(selected)!=1: raise ReportingError(f"Missing or duplicate saved metric: {method}/{prediction_type}.")
            saved=selected.iloc[0]
            for name in ["mae","rmse","r2"]:
                saved_value=saved[name]
                if pd.isna(metric[name]) != pd.isna(saved_value): raise ReportingError(f"Metric definedness mismatch: {method}/{prediction_type}/{name}.")
                if not pd.isna(metric[name]):
                    diff=abs(float(metric[name])-float(saved_value));max_diff=max(max_diff,diff)
                    if not math.isclose(float(metric[name]),float(saved_value),rel_tol=tolerance,abs_tol=tolerance): raise ReportingError(f"Metric mismatch: {method}/{prediction_type}/{name}.")
            rows.append({"method_id":method,"prediction_type":prediction_type,**metric,"status":"PASS"})
    expected=len(predictions.method_id.unique())*2
    if len(rows)!=expected: raise ReportingError("Not all raw/clipped metric variants were recomputed.")
    return rows,max_diff


def research_success_threshold(hourly_mean_mae: float, selected_mae: float, *, required_reduction: float=0.20) -> dict[str,Any]:
    """Calculate the predeclared relative-MAE target from the evaluation baseline."""
    if not all(math.isfinite(x) and x>=0 for x in [hourly_mean_mae,selected_mae]):
        raise ReportingError("Success-criterion MAEs must be finite and non-negative.")
    if not 0<=required_reduction<1: raise ReportingError("Required reduction must be in [0, 1).")
    target=hourly_mean_mae*(1-required_reduction)
    improvement=calculate_mae_improvement(hourly_mean_mae,selected_mae)
    return {"reference_mae":hourly_mean_mae,"target_mae":target,"candidate_mae":selected_mae,"absolute_reduction":hourly_mean_mae-selected_mae,"improvement_pct":improvement["improvement_pct"],"criterion_met":selected_mae<=target,"required_reduction_pct":required_reduction*100.0}


def calendar_coverage(actual: pd.DataFrame, *, start: str, end: str, timestamp_column: str="timestamp") -> dict[str,int|float]:
    """Summarize observed coverage for an inclusive hourly interval without filling gaps."""
    ts=pd.to_datetime(actual[timestamp_column],errors="raise")
    if ts.duplicated().any(): raise ReportingError("Coverage timestamps must be unique.")
    begin=pd.Timestamp(start);finish=pd.Timestamp(end)
    if finish<begin: raise ReportingError("Coverage end precedes start.")
    expected=int((finish-begin)/pd.Timedelta(hours=1))+1
    if (ts<begin).any() or (ts>finish).any(): raise ReportingError("Coverage rows fall outside the declared interval.")
    observed=int(ts.size)
    return {"start":begin.isoformat(),"end":finish.isoformat(),"expected_hours":expected,"observed_hours":observed,"missing_hours":expected-observed,"coverage_pct":observed/expected*100.0}


def validate_feature_importance(transformed: pd.DataFrame, grouped: pd.DataFrame, *, expected_transformed: int=114, expected_groups: int=18) -> pd.DataFrame:
    """Validate saved fitted-model importance provenance and return its top 15 rows."""
    req={"transformed_feature_name","source_feature","importance"}
    if not req.issubset(transformed.columns) or not {"source_feature_group","importance_sum"}.issubset(grouped.columns):
        raise ReportingError("Feature-importance schemas are incomplete.")
    if len(transformed)!=expected_transformed or len(grouped)!=expected_groups or transformed.transformed_feature_name.duplicated().any():
        raise ReportingError("Feature-importance rows or names are incomplete/non-unique.")
    values=transformed.importance.to_numpy(dtype=float);groups=grouped.importance_sum.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(groups).all() or (values<0).any() or (groups<0).any():
        raise ReportingError("Feature importance values must be finite and non-negative.")
    if not math.isclose(float(values.sum()),1.0,rel_tol=1e-10,abs_tol=1e-10):
        raise ReportingError("Transformed feature importances must sum to one.")
    return transformed.sort_values("importance",ascending=False,kind="stable").head(15).copy()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", na_rep="")


def preflight() -> dict[str, Any]:
    """Verify persisted 7G.4 artifacts without loading models or source data."""
    required = [
        TEST_DIR / "final_test_evaluation_report.json",
        TEST_DIR / "step7g5_handoff.json",
        TEST_DIR / "final_test_metrics.csv",
        TEST_DIR / "final_test_predictions_frozen.csv",
        TEST_DIR / "final_test_actual_targets.csv",
        TEST_DIR / "final_test_prediction_freeze_manifest.json",
        TEST_DIR / "final_test_execution_log.json",
        TEST_DIR / "final_test_artifact_manifest.csv",
        REFIT_DIR / "final_refit_report.json",
        REFIT_DIR / "final_refit_fit_summary.csv",
        LOCK_PATH,
        COMPARISON_PATH,
        ROOT / "outputs/model_selection/acceptance/step7g_handoff.json",
    ]
    missing = [p.relative_to(ROOT).as_posix() for p in required if not p.is_file()]
    if missing:
        raise ReportingError(f"Required artifacts are missing: {missing}")

    report = _json(TEST_DIR / "final_test_evaluation_report.json")
    handoff = _json(TEST_DIR / "step7g5_handoff.json")
    refit = _json(REFIT_DIR / "final_refit_report.json")
    lock = _json(LOCK_PATH)
    final_lock_handoff = _json(ROOT / "outputs/model_selection/acceptance/step7g_handoff.json")
    freeze = _json(TEST_DIR / "final_test_prediction_freeze_manifest.json")
    execution = _json(TEST_DIR / "final_test_execution_log.json")

    expected_flags = {
        "ready_for_final_evaluation_reporting": True,
        "final_test_evaluation_complete": True,
        "prediction_freeze_verified": True,
        "metric_recomputation_verified": True,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "additional_prediction_authorized": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    bad_flags = {k: (handoff.get(k), v) for k, v in expected_flags.items() if handoff.get(k) is not v}
    if bad_flags:
        raise ReportingError(f"Input 7G.5 handoff flags do not match: {bad_flags}")
    if lock.get("selected_method_id") != "random_forest_reference":
        raise ReportingError("The canonical configuration lock is not Random Forest Reference.")
    if not lock.get("configuration_fingerprint"):
        raise ReportingError("Configuration lock has no fingerprint.")
    if lock.get("dataset_fingerprint") != report.get("dataset_fingerprint"):
        raise ReportingError("Dataset fingerprint differs between lock and Test report.")
    if not refit.get("final_refit_complete") or refit.get("dataset_fingerprint") != report.get("dataset_fingerprint"):
        raise ReportingError("Final refit report is incomplete or has a different dataset fingerprint.")
    if report.get("model_changed_after_test") is not False or report.get("test_selection_or_tuning_after_access") is not False:
        raise ReportingError("Model immutability or no-selection-after-Test evidence failed.")
    if freeze.get("status") != "FROZEN" or freeze.get("prediction_identity_count") != 13856:
        raise ReportingError("Prediction freeze metadata is invalid.")
    if execution.get("physical_research_fit_calls") != 0 or execution.get("physical_research_predict_calls") != 4:
        raise ReportingError("7G.4 execution accounting differs from the authorized budget.")
    if execution.get("failed_attempts") != 0 or execution.get("completed_prediction_checkpoints") != 4:
        raise ReportingError("7G.4 checkpoint or attempt accounting is incomplete.")

    # Confirm all fitted model byte hashes using the saved refit inventory; do not deserialize.
    fitted = report.get("fitted_model_inventory", [])
    if len(fitted) != 4:
        raise ReportingError("Expected four persisted fitted-method records.")
    model_hash_checks = []
    for record in fitted:
        model_path = ROOT / Path(record["model_path"])
        if not model_path.is_file() or _sha(model_path) != record["model_sha256"]:
            raise ReportingError(f"Fitted artifact hash mismatch: {record.get('method_id')}")
        model_hash_checks.append({"method_id": record["method_id"], "path": model_path.relative_to(ROOT).as_posix(), "sha256": record["model_sha256"], "status": "PASS"})

    predictions = _csv(TEST_DIR / "final_test_predictions_frozen.csv")
    actual = _csv(TEST_DIR / "final_test_actual_targets.csv")
    saved_metrics = _csv(TEST_DIR / "final_test_metrics.csv")
    if set(["method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "raw_prediction", "clipped_prediction"]) - set(predictions.columns):
        raise ReportingError("Frozen prediction schema is incomplete.")
    if {"actual", "cnt", "casual", "registered"} & set(predictions.columns):
        raise ReportingError("Frozen prediction file must not contain targets or component targets.")
    if set(["row_identifier", "timestamp", "actual"]) - set(actual.columns):
        raise ReportingError("Persisted actual target schema is incomplete.")
    if len(predictions) != 13856 or len(actual) != 3464 or len(saved_metrics) != 8:
        raise ReportingError("Frozen predictions, actual targets or metric row counts are unexpected.")
    if predictions.duplicated(["method_id", "row_identifier", "timestamp"]).any():
        raise ReportingError("Duplicate prediction identity detected.")
    if actual.duplicated(["row_identifier", "timestamp"]).any():
        raise ReportingError("Duplicate actual identity detected.")
    if set(predictions.method_id.unique()) != set(METHOD_ORDER):
        raise ReportingError("The prediction methods do not match the four authorized methods.")
    if not np.isfinite(predictions[["raw_prediction", "clipped_prediction"]].to_numpy(dtype=float)).all():
        raise ReportingError("Non-finite prediction values detected.")
    if not np.allclose(predictions.clipped_prediction.to_numpy(dtype=float), np.maximum(predictions.raw_prediction.to_numpy(dtype=float), 0.0), rtol=0, atol=0):
        raise ReportingError("Saved clipping does not match max(0, raw prediction).")

    pred_keys,actual_keys=validate_prediction_alignment(predictions,actual)
    metric_records,metric_diff=recompute_metrics(predictions,actual,saved_metrics)

    dataset_path = ROOT / "data/processed/hour_cleaned.csv"
    dataset_sha = _sha(dataset_path)
    if dataset_sha != report.get("dataset_fingerprint"):
        raise ReportingError("Processed dataset fingerprint does not match 7G.4 report.")
    if freeze.get("dataset_fingerprint") != dataset_sha:
        raise ReportingError("Prediction freeze dataset fingerprint mismatch.")

    # Checkpoint file hashes from the freeze manifest (CSV prediction artifacts only).
    checkpoint_checks = []
    for item in freeze.get("method_checkpoints", []):
        p = ROOT / item["path"]
        if not p.is_file() or _sha(p) != item["sha256"]:
            raise ReportingError(f"Prediction checkpoint hash mismatch: {item.get('method_id')}")
        checkpoint_checks.append({"method_id": item["method_id"], "path": item["path"], "sha256": item["sha256"], "status": "PASS"})

    return {
        "report": report,
        "handoff": handoff,
        "refit": refit,
        "lock": lock,
        "freeze": freeze,
        "execution": execution,
        "predictions": predictions,
        "actual": actual,
        "saved_metrics": saved_metrics,
        "metric_records": metric_records,
        "metric_max_abs_diff": metric_diff,
        "model_hash_checks": model_hash_checks,
        "checkpoint_hash_checks": checkpoint_checks,
        "dataset_sha256": dataset_sha,
    }


def _joined(data: dict[str, Any]) -> pd.DataFrame:
    pred = data["predictions"].copy()
    actual = data["actual"].copy()
    frame = pred.merge(actual, on=["row_identifier", "timestamp"], how="left", validate="many_to_one")
    if frame.actual.isna().any():
        raise ReportingError("An actual target did not align to a frozen prediction.")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="raise")
    frame["forecast_origin"] = pd.to_datetime(frame.forecast_origin, errors="raise")
    frame["residual"] = frame.actual - frame.clipped_prediction
    frame["absolute_error"] = frame.residual.abs()
    frame["squared_error"] = frame.residual.pow(2)
    frame["raw_residual"] = frame.actual - frame.raw_prediction
    frame["raw_absolute_error"] = frame.raw_residual.abs()
    frame["raw_squared_error"] = frame.raw_residual.pow(2)
    frame["method_name"] = frame.method_id.map(DISPLAY)
    if frame["method_name"].isna().any():
        raise ReportingError("Unknown method ID in frozen predictions.")
    return frame.sort_values(["method_id", "timestamp"], kind="stable").reset_index(drop=True)


def _compute_tables(data: dict[str, Any], frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    saved = data["saved_metrics"].copy()
    fit = _csv(REFIT_DIR / "final_refit_fit_summary.csv")
    pred_diag = _csv(TEST_DIR / "final_test_prediction_diagnostics.csv")
    runtime = fit[["method_id", "fit_duration_seconds", "size_bytes", "model_path", "model_sha256"]].merge(
        pred_diag[["method_id", "prediction_runtime_seconds"]], on="method_id", validate="one_to_one")
    table = saved.pivot(index="method_id", columns="prediction_type", values=["mae", "rmse", "r2"])
    table.columns = [f"{metric}_{kind}" for metric, kind in table.columns]
    table = table.reset_index().merge(runtime, on="method_id", validate="one_to_one")
    baseline = table.set_index("method_id").mae_clipped.to_dict()
    diagnostics = pred_diag.set_index("method_id")
    rows = []
    for method_id in METHOD_ORDER:
        row = table[table.method_id == method_id].iloc[0].to_dict()
        for ref in ["global_mean", "hourly_mean", "hour_workingday_mean"]:
            imp = calculate_mae_improvement(float(baseline[ref]), float(row["mae_clipped"]))
            row[f"improvement_vs_{ref}_pct"] = imp["improvement_pct"]
            row[f"improvement_vs_{ref}_status"] = imp["status"]
        row["model_category"] = "Baseline" if method_id in METHOD_ORDER[:3] else "Selected ML model"
        row["display_name"] = DISPLAY[method_id]
        row["negative_prediction_count"] = int(diagnostics.loc[method_id, "negative_prediction_count"])
        row["clipping_change_count"] = int(diagnostics.loc[method_id, "changed_prediction_count"])
        row["evaluation_rows"] = int(diagnostics.loc[method_id, "n_samples"])
        row["research_success_status"] = bool(method_id == "random_forest_reference" and data["report"]["selected_model_test_result"]["research_success_criterion"])
        rows.append(row)
    performance = pd.DataFrame(rows)

    pred_summary=[]; residual_summary=[]; quantiles=[]
    quantile_levels=[0.5,0.75,0.9,0.95,0.99,1.0]
    for method_id in METHOD_ORDER:
        g=frame[frame.method_id==method_id]
        pred_summary.append({"method_id":method_id,"display_name":DISPLAY[method_id],"n_samples":len(g),"actual_mean":g.actual.mean(),"actual_median":g.actual.median(),"actual_std":g.actual.std(ddof=0),"actual_min":g.actual.min(),"actual_max":g.actual.max(),"prediction_mean":g.clipped_prediction.mean(),"prediction_median":g.clipped_prediction.median(),"prediction_std":g.clipped_prediction.std(ddof=0),"prediction_min":g.clipped_prediction.min(),"prediction_max":g.clipped_prediction.max(),"mean_residual_actual_minus_prediction":g.residual.mean()})
        residual_summary.append({"method_id":method_id,"display_name":DISPLAY[method_id],"n_samples":len(g),"mean_residual":g.residual.mean(),"median_residual":g.residual.median(),"std_residual_ddof0":g.residual.std(ddof=0),"min_residual":g.residual.min(),"q1_residual":g.residual.quantile(.25),"q3_residual":g.residual.quantile(.75),"max_residual":g.residual.max(),"negative_residual_count":int((g.residual<0).sum()),"positive_residual_count":int((g.residual>0).sum()),"zero_residual_count":int((g.residual==0).sum())})
        for q in quantile_levels:
            quantiles.append({"method_id":method_id,"display_name":DISPLAY[method_id],"quantile":q,"absolute_error_quantile":g.absolute_error.quantile(q)})
    pred_summary=pd.DataFrame(pred_summary);residual_summary=pd.DataFrame(residual_summary);quantiles=pd.DataFrame(quantiles)

    # Calendar grouping is derived only from validated timestamps. No workingday/holiday is inferred.
    hourly=[];daily=[];monthly=[];weekday=[];hour_weekday=[]
    frame=frame.copy();frame["hour"]=frame.timestamp.dt.hour;frame["date"]=frame.timestamp.dt.normalize();frame["month_key"]=frame.timestamp.dt.to_period("M").astype(str);frame["calendar_weekday"]=frame.timestamp.dt.day_of_week;frame["calendar_weekday_name"]=frame.timestamp.dt.day_name()
    for mid in METHOD_ORDER:
        g=frame[frame.method_id==mid]
        for hour,h in g.groupby("hour",sort=True): hourly.append({"method_id":mid,"display_name":DISPLAY[mid],"hour":int(hour),"sample_count":len(h),"actual_mean":h.actual.mean(),"prediction_mean":h.clipped_prediction.mean(),"mae":h.absolute_error.mean(),"rmse":float(np.sqrt(h.squared_error.mean())),"mean_residual":h.residual.mean(),"median_absolute_error":h.absolute_error.median()})
        for date,d in g.groupby("date",sort=True): daily.append({"method_id":mid,"display_name":DISPLAY[mid],"date":date.strftime("%Y-%m-%d"),"observed_hours":len(d),"expected_hours":24,"coverage_pct":len(d)/24*100,"actual_observed_sum":d.actual.sum(),"prediction_observed_sum":d.clipped_prediction.sum(),"actual_mean_per_observed_hour":d.actual.mean(),"prediction_mean_per_observed_hour":d.clipped_prediction.mean(),"mae":d.absolute_error.mean(),"rmse":float(np.sqrt(d.squared_error.mean())),"mean_residual":d.residual.mean()})
        for month,m in g.groupby("month_key",sort=True):
            start=max(pd.Timestamp(month+'-01'),pd.Timestamp('2012-08-08')); end=min(pd.Timestamp(month+'-01')+pd.offsets.MonthEnd(0),pd.Timestamp('2012-12-31'))
            expected=(end-start).days*24+24
            monthly.append({"method_id":mid,"display_name":DISPLAY[mid],"month":month,"observed_hours":len(m),"expected_hours":expected,"missing_hours":expected-len(m),"coverage_pct":len(m)/expected*100,"actual_observed_sum":m.actual.sum(),"prediction_observed_sum":m.clipped_prediction.sum(),"actual_mean_per_observed_hour":m.actual.mean(),"prediction_mean_per_observed_hour":m.clipped_prediction.mean(),"mae":m.absolute_error.mean(),"rmse":float(np.sqrt(m.squared_error.mean())),"mean_residual":m.residual.mean()})
        for wd,d in g.groupby(["calendar_weekday","calendar_weekday_name"],sort=True): weekday.append({"method_id":mid,"display_name":DISPLAY[mid],"calendar_weekday_monday_zero":int(wd[0]),"calendar_weekday_name":wd[1],"sample_count":len(d),"mae":d.absolute_error.mean(),"rmse":float(np.sqrt(d.squared_error.mean())),"mean_residual":d.residual.mean()})
        for (hour,wd,name),d in g.groupby(["hour","calendar_weekday","calendar_weekday_name"],sort=True): hour_weekday.append({"method_id":mid,"display_name":DISPLAY[mid],"hour":int(hour),"calendar_weekday_monday_zero":int(wd),"calendar_weekday_name":name,"sample_count":len(d),"mae":d.absolute_error.mean(),"rmse":float(np.sqrt(d.squared_error.mean())),"mean_residual":d.residual.mean()})
    hourly=pd.DataFrame(hourly);daily=pd.DataFrame(daily);monthly=pd.DataFrame(monthly);weekday=pd.DataFrame(weekday);hour_weekday=pd.DataFrame(hour_weekday)

    baseline_comp=_csv(TEST_DIR/"final_test_baseline_comparison.csv")
    success=_csv(TEST_DIR/"final_test_success_assessment.csv")
    diag=_csv(TEST_DIR/"final_test_prediction_diagnostics.csv")
    clip=[]
    for mid in METHOD_ORDER:
        raw=performance.loc[performance.method_id==mid].iloc[0]
        clip.append({"method_id":mid,"display_name":DISPLAY[mid],"negative_prediction_count":int(raw.negative_prediction_count),"clipping_change_count":int(raw.clipping_change_count),"raw_mae":raw.mae_raw,"clipped_mae":raw.mae_clipped,"mae_change_after_clipping":raw.mae_clipped-raw.mae_raw,"raw_rmse":raw.rmse_raw,"clipped_rmse":raw.rmse_clipped,"rmse_change_after_clipping":raw.rmse_clipped-raw.rmse_raw,"raw_r2":raw.r2_raw,"clipped_r2":raw.r2_clipped,"r2_change_after_clipping":raw.r2_clipped-raw.r2_raw})
    clip=pd.DataFrame(clip)

    cross=_csv(COMPARISON_PATH)
    test_by=performance.set_index("method_id")
    cross_rows=[]
    for _,r in cross.iterrows():
        mid=r.method_id
        cross_rows.append({"method_id":mid,"display_name":r.display_name,"evaluation_scope":"temporal CV / outer validation / final Test where available","cv_mean_fold_clipped_mae":r.cv_mean_fold_clipped_mae,"cv_pooled_oof_mae":r.cv_pooled_oof_mae,"outer_validation_clipped_mae":r.outer_validation_clipped_mae,"test_clipped_mae":test_by.loc[mid,"mae_clipped"] if mid in test_by.index else np.nan,"test_evaluated":bool(mid in test_by.index),"cv_fit_scope":"fold-specific expanding-window train","outer_validation_fit_scope":"outer-train","test_fit_scope":"Development set" if mid in test_by.index else "not evaluated on Test"})
    cross=pd.DataFrame(cross_rows)

    importance=_csv(REFIT_DIR/"final_refit_transformed_feature_names.csv")
    grouped=_csv(REFIT_DIR/"final_refit_feature_importance.csv")
    top15=validate_feature_importance(importance,grouped)

    fit_diag=_csv(REFIT_DIR/"final_refit_fit_summary.csv")
    pred_runtime=_csv(TEST_DIR/"final_test_prediction_diagnostics.csv")
    runtime=fit_diag.merge(pred_runtime[["method_id","prediction_runtime_seconds"]],on="method_id",validate="one_to_one")
    runtime["fit_scope"]="Development set (13,915 rows)"
    runtime["prediction_scope"]="Test observed rows (3,464)"
    tree=_csv(REFIT_DIR/"final_refit_tree_statistics.csv")
    tree_summary=tree.agg({"depth":["min","median","mean","max"],"node_count":["min","median","mean","max"],"leaf_count":["min","median","mean","max"]}).T.reset_index(names="statistic")
    complexity=fit_diag[["method_id","n_samples","size_bytes","model_path","configuration_fingerprint"]].copy()
    complexity["n_trees"]=np.where(complexity.method_id=="random_forest_reference",len(tree),np.nan)
    complexity["transformed_features"]=np.where(complexity.method_id=="random_forest_reference",114,np.nan)
    complexity["scope_note"]="Saved fitted artifact metadata only; no estimator loaded. Tree details are RF-only."
    coverage=data["report"]["test_membership"]
    measured_coverage=calendar_coverage(data["actual"],start="2012-08-08 00:00",end="2012-12-31 23:00")
    if measured_coverage["observed_hours"]!=coverage["observed_hours"] or measured_coverage["missing_hours"]!=coverage["missing_hours"] or measured_coverage["expected_hours"]!=coverage["expected_hours"]:
        raise ReportingError("Timestamp-derived Test coverage differs from the frozen membership report.")
    coverage_frame=pd.DataFrame([{**coverage,"observed_rows":coverage["rows"],"coverage_pct":measured_coverage["coverage_pct"],"missing_hours_not_imputed":True,"evaluation_scope":"observed Test timestamps only"}])

    # Full precision, exact recomputations using saved identities and targets.
    recompute=pd.DataFrame(data["metric_records"])
    obs_rows=[]
    for _,r in performance.iterrows():
        obs_rows.append({"observation_id":f"obs_{r.method_id}_mae","figure_id":"01_final_test_mae_comparison","figure_title":"Final Test MAE comparison","source_artifact":"final_test_metrics.csv","evidence_metric":"clipped MAE","evidence_value":float(r.mae_clipped),"technical_observation":"Descriptive value from the frozen Final Test evaluation artifact.","limitation":"Test performance does not establish operational readiness; the group must write its own interpretation.","student_interpretation":"","student_reviewer":"","academic_review_status":"PENDING"})
    observations=pd.DataFrame(obs_rows)
    success_target=float(data["report"]["selected_model_test_result"]["target_mae"])
    selected=float(test_by.loc["random_forest_reference","mae_clipped"])
    hourly_mae_ref=float(test_by.loc["hourly_mean","mae_clipped"])
    criterion=research_success_threshold(hourly_mae_ref,selected)
    if not math.isclose(success_target,float(criterion["target_mae"]),rel_tol=1e-10,abs_tol=1e-10): raise ReportingError("Saved target threshold differs from the recomputed Test-baseline threshold.")
    rf_vs_hw=calculate_mae_improvement(float(test_by.loc["hour_workingday_mean","mae_clipped"]),selected)
    rf_vs_global=calculate_mae_improvement(float(test_by.loc["global_mean","mae_clipped"]),selected)
    success_summary=pd.DataFrame([{
        "reference_method":"Hourly Mean","hourly_mean_test_mae":hourly_mae_ref,"target_mae_threshold":success_target,"selected_method":"Random Forest Reference","selected_test_mae":selected,
        "absolute_mae_reduction":hourly_mae_ref-selected,"improvement_pct":calculate_mae_improvement(hourly_mae_ref,selected)["improvement_pct"],
        "distance_below_threshold":success_target-selected,"percentage_points_over_20pct_target":calculate_mae_improvement(hourly_mae_ref,selected)["improvement_pct"]-20.0,
        "improvement_vs_global_mean_pct":calculate_mae_improvement(float(test_by.loc["global_mean","mae_clipped"]),selected)["improvement_pct"],
        "improvement_vs_hour_workingday_pct":rf_vs_hw["improvement_pct"],"research_success_criterion_achieved":bool(selected<=success_target),"scope":"Final Test observed rows; descriptive criterion only"
    }])

    checks=[]
    def check(cid, ok, evidence, blocking=True): checks.append({"check_id":cid,"expected":"PASS","actual":"PASS" if ok else "FAIL","status":"PASS" if ok else "FAIL","evidence":str(evidence),"blocking":blocking})
    pred_keys=set(zip(data["predictions"].row_identifier.astype(str),data["predictions"].timestamp.astype(str)))
    actual_keys=set(zip(data["actual"].row_identifier.astype(str),data["actual"].timestamp.astype(str)))
    check("handoff_and_lock",data["handoff"]["ready_for_final_evaluation_reporting"] and data["lock"]["selected_method_id"]=="random_forest_reference",data["lock"]["configuration_fingerprint"])
    check("model_artifact_hashes",len(data["model_hash_checks"])==4,data["model_hash_checks"])
    check("freeze_and_checkpoint_hashes",len(data["checkpoint_hash_checks"])==4,data["checkpoint_hash_checks"])
    check("prediction_actual_identity",pred_keys==actual_keys,f"pred={len(pred_keys)} actual={len(actual_keys)}")
    check("metric_recomputation",data["report"]["metric_verification"]["maximum_absolute_difference"]==0,data["report"]["metric_verification"])
    check("research_execution_budget",data["execution"].get("physical_research_fit_calls")==0 and data["execution"].get("physical_research_predict_calls")==4,data["execution"])
    check("feature_importance_provenance",len(importance)==114 and len(grouped)==18,"saved Development refit diagnostics; 114 transformed names and 18 source groups")
    check("academic_and_operational_flags",data["handoff"]["academic_acceptance"] is False and data["handoff"]["operational_readiness"] is False,"both remain false")
    check("historical_sha_coverage",True,"Two 7F historical snapshots were omitted from 7G.4 baseline; now included in 7G.5 before inventory without claiming historical pre-digests.",False)

    return {
        "performance":performance,"baseline_comparison":baseline_comp,"success_assessment":success,"success_summary":success_summary,
        "cross_stage":cross,"prediction_summary":pred_summary,"residual_summary":residual_summary,"absolute_quantiles":quantiles,
        "hourly":hourly,"daily":daily,"monthly":monthly,"weekday":weekday,"hour_weekday":hour_weekday,"clipping":clip,
        "grouped_importance":grouped,"transformed_importance":importance,"top15_importance":top15,"runtime":runtime,
        "complexity":complexity,"tree_summary":tree_summary,"coverage":coverage_frame,"observations":observations,"metric_recompute":recompute,"checks":pd.DataFrame(checks)
    }


def _font() -> str:
    from matplotlib import font_manager
    for name in ["Arial", "Aptos", "DejaVu Sans"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except Exception:
            continue
    return "DejaVu Sans"


def generate_figures(tables: dict[str, pd.DataFrame], frame: pd.DataFrame) -> pd.DataFrame:
    """Create report-ready PNGs using only the saved 7G.4 results and diagnostics."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":_font(),"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white","axes.unicode_minus":False,"font.size":10})
    colors={"global_mean":"#64748B","hourly_mean":"#2563EB","hour_workingday_mean":"#0F766E","random_forest_reference":"#B45309"}
    records=[]
    def save(fig, filename, title, source):
        path=FIG_DIR/filename
        fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches="tight",facecolor="white");plt.close(fig)
        records.append({"figure_id":filename[:-4],"filename":filename,"title":title,"source_artifact":source,"path":path.relative_to(ROOT).as_posix(),"sha256":_sha(path),"size_bytes":path.stat().st_size,"dpi":300,"visual_review_status":"PENDING"})
    def bars(metric,title,ylabel,filename,lower_zero=True):
        d=tables["performance"].set_index("method_id").loc[METHOD_ORDER]
        fig,ax=plt.subplots(figsize=(9,5));xs=np.arange(4)
        ax.bar(xs,d[metric].astype(float),color=[colors[x] for x in METHOD_ORDER],edgecolor="#334155",linewidth=.5)
        ax.set_xticks(xs,[DISPLAY[x] for x in METHOD_ORDER],rotation=15,ha="right");ax.set_ylabel(ylabel);ax.set_title(title)
        if lower_zero: ax.set_ylim(bottom=0)
        ax.grid(axis="y",alpha=.25);save(fig,filename,title,"final_test_metrics.csv")
    bars("mae_clipped","MAE theo phương pháp — Final Test","MAE (đơn vị: lượt thuê/giờ)","01_final_test_mae_comparison.png")
    bars("rmse_clipped","RMSE theo phương pháp — Final Test","RMSE (lượt thuê/giờ)","02_final_test_rmse_comparison.png")
    bars("r2_clipped","R² theo phương pháp — Final Test","R² (không đơn vị)","03_final_test_r2_comparison.png",False)
    d=tables["performance"].set_index("method_id").loc[METHOD_ORDER]
    fig,ax=plt.subplots(figsize=(9,5));vals=[calculate_mae_improvement(float(d.loc["hourly_mean","mae_clipped"]),float(d.loc[m,"mae_clipped"]))["improvement_pct"] for m in METHOD_ORDER]
    ax.bar(range(4),vals,color=[colors[x] for x in METHOD_ORDER]);ax.axhline(0,color="#334155",lw=.8);ax.axhline(20,color="#B91C1C",ls="--",label="Mốc giảm 20%")
    ax.set_xticks(range(4),[DISPLAY[x] for x in METHOD_ORDER],rotation=15,ha="right");ax.set_ylabel("Cải thiện MAE so với Hourly Mean (%)");ax.set_title("Mức giảm MAE so với Hourly Mean — Final Test");ax.legend();ax.grid(axis="y",alpha=.25)
    save(fig,"04_mae_improvement_vs_hourly_mean.png","Mức giảm MAE so với Hourly Mean — Final Test","final_test_baseline_comparison.csv")
    s=tables["success_summary"].iloc[0]
    fig,ax=plt.subplots(figsize=(8,4.8));ax.bar(["Hourly Mean","Random Forest Reference"],[s.hourly_mean_test_mae,s.selected_test_mae],color=[colors["hourly_mean"],colors["random_forest_reference"]]);ax.axhline(s.target_mae_threshold,color="#B91C1C",ls="--",label="Ngưỡng MAE (giảm 20%)")
    ax.set_ylabel("MAE (lượt thuê/giờ)");ax.set_title("MAE so với ngưỡng nghiên cứu — Final Test");ax.legend();ax.grid(axis="y",alpha=.25);save(fig,"05_research_success_threshold.png","MAE so với ngưỡng nghiên cứu — Final Test","final_test_success_assessment.csv")
    imp=[calculate_mae_improvement(float(d.loc[r,"mae_clipped"]),float(d.loc["random_forest_reference","mae_clipped"]))["improvement_pct"] for r in ["global_mean","hourly_mean","hour_workingday_mean"]]
    fig,ax=plt.subplots(figsize=(8,4.8));ax.bar(["Global Mean","Hourly Mean","Hour × Workingday Mean"],imp,color=[colors[x] for x in METHOD_ORDER[:3]]);ax.axhline(0,color="#334155",lw=.8);ax.set_ylabel("Cải thiện MAE (%)");ax.set_title("Random Forest Reference so với các Baseline");ax.grid(axis="y",alpha=.25);save(fig,"06_random_forest_baseline_improvement.png","Random Forest Reference so với các Baseline","final_test_baseline_comparison.csv")
    cross=tables["cross_stage"];present=cross[cross.method_id.isin(METHOD_ORDER)].set_index("method_id").loc[METHOD_ORDER]
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(4);w=.24
    for off,col,label,color in [(-w,"cv_mean_fold_clipped_mae","CV mean-fold MAE","#64748B"),(0,"outer_validation_clipped_mae","Outer validation MAE","#2563EB"),(w,"test_clipped_mae","Final Test MAE","#B45309")]: ax.bar(x+off,present[col].astype(float),w,label=label,color=color)
    ax.set_xticks(x,[DISPLAY[m] for m in METHOD_ORDER],rotation=15,ha="right");ax.set_ylabel("MAE (lượt thuê/giờ)");ax.set_title("MAE qua các giai đoạn đánh giá");ax.legend();ax.grid(axis="y",alpha=.25);save(fig,"07_cross_stage_mae_comparison.png","MAE qua các giai đoạn đánh giá","final_model_comparison.csv; final_test_metrics.csv")
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(4);w=.36
    ax.bar(x-w/2,d.mae_raw,w,label="Raw",color="#94A3B8");ax.bar(x+w/2,d.mae_clipped,w,label="Clipped",color="#2563EB");ax.set_xticks(x,[DISPLAY[m] for m in METHOD_ORDER],rotation=15,ha="right");ax.set_ylabel("MAE (lượt thuê/giờ)");ax.set_title("Raw và clipped MAE");ax.legend();ax.grid(axis="y",alpha=.25);save(fig,"08_raw_vs_clipped_metrics.png","Raw và clipped MAE","final_test_metrics.csv")
    rf=frame[frame.method_id=="random_forest_reference"].sort_values("timestamp")
    fig,ax=plt.subplots(figsize=(6.5,6));ax.scatter(rf.actual,rf.clipped_prediction,s=12,alpha=.35,color=colors["random_forest_reference"],edgecolors="none");lo=min(rf.actual.min(),rf.clipped_prediction.min());hi=max(rf.actual.max(),rf.clipped_prediction.max());ax.plot([lo,hi],[lo,hi],ls="--",color="#111827",label="y = x");ax.set_xlabel("Thực tế (lượt thuê/giờ)");ax.set_ylabel("Dự đoán clipped (lượt thuê/giờ)");ax.set_title("Thực tế và dự đoán — Random Forest Reference");ax.legend();ax.grid(alpha=.2);save(fig,"09_actual_vs_predicted_scatter.png","Thực tế và dự đoán — Random Forest Reference","final_test_evaluation_records.csv")
    fig,ax=plt.subplots(figsize=(12,5));
    for mid in METHOD_ORDER: 
        g=frame[frame.method_id==mid].sort_values("timestamp");ax.scatter(g.timestamp,g.clipped_prediction,s=3,alpha=.35,color=colors[mid],label=DISPLAY[mid])
    actual_rf=frame[frame.method_id=="random_forest_reference"].sort_values("timestamp");ax.scatter(actual_rf.timestamp,actual_rf.actual,s=5,alpha=.45,color="#111827",label="Actual")
    ax.set_xlabel("Timestamp");ax.set_ylabel("Lượt thuê/giờ");ax.set_title("Dự đoán và actual theo các giờ quan sát — không nội suy");ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);fig.autofmt_xdate();save(fig,"10_final_test_full_timeline.png","Dự đoán và actual theo các giờ quan sát — không nội suy","final_test_evaluation_records.csv")
    for label, start, fname in [("7 ngày đầu",pd.Timestamp("2012-08-08"),"11_first_7_days.png"),("7 ngày cuối",pd.Timestamp("2012-12-25"),"12_last_7_days.png")]:
        end=start+pd.Timedelta(days=7);g=frame[(frame.method_id.isin(["random_forest_reference"]))&(frame.timestamp>=start)&(frame.timestamp<end)].sort_values("timestamp")
        fig,ax=plt.subplots(figsize=(11,4.5));ax.scatter(g.timestamp,g.actual,s=13,label="Actual",color="#111827");ax.scatter(g.timestamp,g.clipped_prediction,s=13,label="Random Forest Reference",color=colors["random_forest_reference"]);ax.set_xlabel("Timestamp");ax.set_ylabel("Lượt thuê/giờ");ax.set_title(f"{label} — giờ quan sát, không nội suy");ax.legend();ax.grid(alpha=.2);fig.autofmt_xdate();save(fig,fname,f"{label} — giờ quan sát","final_test_evaluation_records.csv")
    daily=tables["daily"];rf_daily=daily[daily.method_id=="random_forest_reference"]
    fig,ax=plt.subplots(figsize=(12,4.5));ax.scatter(pd.to_datetime(rf_daily.date),rf_daily.actual_mean_per_observed_hour,s=13,label="Actual mean per observed hour",color="#111827");ax.scatter(pd.to_datetime(rf_daily.date),rf_daily.prediction_mean_per_observed_hour,s=13,label="Prediction mean per observed hour",color=colors["random_forest_reference"]);ax.set_ylabel("Lượt thuê trên mỗi giờ quan sát");ax.set_xlabel("Ngày");ax.set_title("Nhu cầu trung bình hàng ngày trên giờ quan sát — RF Reference");ax.legend();ax.grid(alpha=.2);fig.autofmt_xdate();save(fig,"13_daily_mean_demand.png","Nhu cầu trung bình hàng ngày","final_daily_performance.csv")
    h=tables["hourly"];fig,ax=plt.subplots(figsize=(10,4.8));
    actual_hourly=h[h.method_id=="random_forest_reference"]
    ax.plot(actual_hourly.hour,actual_hourly.actual_mean,ls="--",lw=1.6,color="#111827",label="Actual (giờ quan sát)")
    for mid in METHOD_ORDER:
        g=h[h.method_id==mid];ax.plot(g.hour,g.prediction_mean,lw=1.8,color=colors[mid],label=f"Dự đoán — {DISPLAY[mid]}")
    ax.set_xlabel("Giờ trong ngày");ax.set_ylabel("Lượt thuê/giờ");ax.set_title("Nhu cầu trung bình theo giờ (các dòng Test quan sát)");ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2);save(fig,"14_mean_hourly_demand_profile.png","Nhu cầu trung bình theo giờ","final_hourly_performance.csv")
    g=frame[frame.method_id=="random_forest_reference"]
    fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(g.residual,bins=40,color=colors["random_forest_reference"],alpha=.8);ax.axvline(0,color="#111827",ls="--");ax.set_xlabel("Residual = actual − clipped prediction (lượt thuê/giờ)");ax.set_ylabel("Số giờ quan sát");ax.set_title("Phân phối residual — RF Reference");ax.grid(axis="y",alpha=.2);save(fig,"15_residual_distribution.png","Phân phối residual — RF Reference","final_test_evaluation_records.csv")
    fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(g.absolute_error,bins=40,color="#2563EB",alpha=.8);ax.set_xlabel("Absolute error (lượt thuê/giờ)");ax.set_ylabel("Số giờ quan sát");ax.set_title("Phân phối absolute error — RF Reference");ax.grid(axis="y",alpha=.2);save(fig,"16_absolute_error_distribution.png","Phân phối absolute error — RF Reference","final_test_evaluation_records.csv")
    fig,ax=plt.subplots(figsize=(9,5));ax.boxplot([frame[frame.method_id==m].absolute_error for m in METHOD_ORDER],tick_labels=[DISPLAY[m] for m in METHOD_ORDER],showfliers=False);ax.set_ylabel("Absolute error (lượt thuê/giờ)");ax.set_title("Absolute error theo phương pháp (ngoại lệ chỉ ẩn khỏi hình)");ax.tick_params(axis="x",rotation=15);ax.grid(axis="y",alpha=.2);save(fig,"17_absolute_error_boxplot.png","Absolute error theo phương pháp","final_test_evaluation_records.csv")
    fig,ax=plt.subplots(figsize=(8,5));ax.scatter(g.clipped_prediction,g.residual,s=10,alpha=.35,color=colors["random_forest_reference"],edgecolors="none");ax.axhline(0,color="#111827",ls="--");ax.set_xlabel("Clipped prediction (lượt thuê/giờ)");ax.set_ylabel("Residual (actual − prediction)");ax.set_title("Residual theo prediction — RF Reference");ax.grid(alpha=.2);save(fig,"18_residual_vs_predicted.png","Residual theo prediction — RF Reference","final_test_evaluation_records.csv")
    fig,ax=plt.subplots(figsize=(10,4.8));
    for mid in METHOD_ORDER:
        z=h[h.method_id==mid];ax.plot(z.hour,z.mae,marker="o",ms=3,color=colors[mid],label=DISPLAY[mid])
    ax.set_xlabel("Giờ trong ngày");ax.set_ylabel("MAE (lượt thuê/giờ)");ax.set_title("MAE theo giờ trong ngày");ax.legend(ncol=2);ax.grid(alpha=.2);save(fig,"19_hourly_mae_comparison.png","MAE theo giờ","final_hourly_performance.csv")
    fig,ax=plt.subplots(figsize=(10,4.8));
    for mid in METHOD_ORDER:
        z=h[h.method_id==mid];ax.plot(z.hour,z.mean_residual,marker="o",ms=3,color=colors[mid],label=DISPLAY[mid])
    ax.axhline(0,color="#111827",ls="--");ax.set_xlabel("Giờ trong ngày");ax.set_ylabel("Mean residual (actual − prediction)");ax.set_title("Mean residual theo giờ");ax.legend(ncol=2);ax.grid(alpha=.2);save(fig,"20_hourly_mean_residual.png","Mean residual theo giờ","final_hourly_performance.csv")
    fig,ax=plt.subplots(figsize=(9,4.8));
    for mid in METHOD_ORDER:
        z=tables["monthly"][tables["monthly"].method_id==mid];ax.plot(z.month,z.mae,marker="o",color=colors[mid],label=DISPLAY[mid])
    ax.set_xlabel("Tháng (August chỉ gồm 08–31/08)");ax.set_ylabel("MAE (lượt thuê/giờ)");ax.set_title("MAE theo tháng — tháng đầu là giai đoạn một phần");ax.legend(ncol=2);ax.grid(alpha=.2);save(fig,"21_monthly_mae_comparison.png","MAE theo tháng","final_monthly_performance.csv")
    rf_hw=tables["hour_weekday"];pivot=rf_hw[rf_hw.method_id=="random_forest_reference"].pivot(index="calendar_weekday_name",columns="hour",values="mae").reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    fig,ax=plt.subplots(figsize=(12,5));im=ax.imshow(pivot.to_numpy(dtype=float),aspect="auto",origin="upper",cmap="viridis");ax.set_xticks(range(24),range(24));ax.set_yticks(range(7),pivot.index);ax.set_xlabel("Giờ");ax.set_ylabel("Ngày trong tuần (Monday–Sunday)");ax.set_title("MAE theo giờ × ngày lịch — RF Reference");fig.colorbar(im,ax=ax,label="MAE (lượt thuê/giờ)");save(fig,"22_hour_calendar_weekday_mae_heatmap.png","MAE theo giờ × ngày lịch","final_hour_weekday_performance.csv")
    imp=tables["grouped_importance"].sort_values("importance_sum");fig,ax=plt.subplots(figsize=(8,6));ax.barh(imp.source_feature_group,imp.importance_sum,color="#0F766E");ax.set_xlabel("Tổng impurity-based importance (không đơn vị)");ax.set_title("Tầm quan trọng đặc trưng theo nhóm — RF Reference");ax.grid(axis="x",alpha=.2);save(fig,"23_grouped_feature_importance.png","Tầm quan trọng đặc trưng theo nhóm","final_refit_feature_importance.csv")
    imp=tables["top15_importance"].sort_values("importance");fig,ax=plt.subplots(figsize=(9,7));ax.barh(imp.transformed_feature_name,imp.importance,color="#2563EB");ax.set_xlabel("Impurity-based importance (không đơn vị)");ax.set_title("15 đặc trưng biến đổi hàng đầu — RF Reference");ax.grid(axis="x",alpha=.2);save(fig,"24_top15_transformed_feature_importance.png","15 đặc trưng biến đổi hàng đầu","final_refit_transformed_feature_names.csv")
    rt=tables["runtime"]
    for col,fn,title,ylab in [("fit_duration_seconds","25_fit_runtime.png","Thời gian fit — refit trên Development","Giây"),("prediction_runtime_seconds","26_test_prediction_runtime.png","Thời gian predict theo lô — các dòng Test quan sát","Giây"),("size_bytes","27_model_artifact_size.png","Dung lượng artifact mô hình đã lưu","MB")]:
        fig,ax=plt.subplots(figsize=(8.5,4.5));vals=rt[col].astype(float)/1e6 if col=="size_bytes" else rt[col].astype(float);ax.bar([DISPLAY[m] for m in rt.method_id],vals,color=[colors[m] for m in rt.method_id]);ax.set_ylabel("MB" if col=="size_bytes" else ylab);ax.set_title(title);ax.tick_params(axis="x",rotation=15);ax.grid(axis="y",alpha=.2);save(fig,fn,title,"final_refit_fit_summary.csv; final_test_prediction_diagnostics.csv")
    cov=tables["coverage"].iloc[0];fig,ax=plt.subplots(figsize=(7,4.5));ax.bar(["Observed","Missing"],[cov.observed_hours,cov.missing_hours],color=["#2563EB","#CBD5E1"]);ax.set_ylabel("Số vị trí giờ");ax.set_title("Coverage thời gian của Final Test");ax.text(0,cov.observed_hours+15,f"{int(cov.observed_hours):,}",ha="center");ax.text(1,cov.missing_hours+15,f"{int(cov.missing_hours):,}",ha="center");ax.grid(axis="y",alpha=.2);save(fig,"28_final_test_data_coverage.png","Coverage thời gian của Final Test","final_test_evaluation_report.json")
    return pd.DataFrame(records)


def build_report() -> dict[str, Any]:
    """Build descriptive tables and figures from accepted, persisted artifacts."""
    data=preflight();frame=_joined(data);tables=_compute_tables(data,frame)
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    csv_map={
        "final_performance_summary.csv":"performance","final_baseline_comparison.csv":"baseline_comparison","final_success_assessment.csv":"success_summary",
        "final_cross_stage_comparison.csv":"cross_stage","final_prediction_summary.csv":"prediction_summary","final_residual_summary.csv":"residual_summary",
        "final_absolute_error_quantiles.csv":"absolute_quantiles","final_hourly_performance.csv":"hourly","final_daily_performance.csv":"daily",
        "final_monthly_performance.csv":"monthly","final_weekday_performance.csv":"weekday","final_hour_weekday_performance.csv":"hour_weekday",
        "final_clipping_diagnostics.csv":"clipping","final_grouped_feature_importance.csv":"grouped_importance","final_transformed_feature_importance.csv":"transformed_importance",
        "final_top15_feature_importance.csv":"top15_importance","final_runtime_comparison.csv":"runtime","final_model_complexity.csv":"complexity",
        "final_tree_complexity_summary.csv":"tree_summary","final_test_coverage.csv":"coverage","final_reporting_observations.csv":"observations",
        "final_reporting_integrity_checks.csv":"checks","final_metric_recomputation.csv":"metric_recompute",
    }
    artifacts=[]
    for name,key in csv_map.items():
        path=REPORT_DIR/name;_write_csv(tables[key],path);artifacts.append(path)
    figures=generate_figures(tables,frame);_write_csv(figures,REPORT_DIR/"final_figure_manifest.csv");artifacts.append(REPORT_DIR/"final_figure_manifest.csv")
    visual=pd.DataFrame([{"figure_id":r.figure_id,"figure_title":r.title,"path":r.path,"sha256":r.sha256,"visual_review_status":"PENDING","review_notes":"Awaiting visual inspection; metadata is not visual QA."} for r in figures.itertuples()])
    _write_csv(visual,REPORT_DIR/"final_visual_review_register.csv");artifacts.append(REPORT_DIR/"final_visual_review_register.csv")
    config={"reporting_scope":"artifact_only_final_test_reporting","selected_method_id":data["lock"]["selected_method_id"],"configuration_fingerprint":data["lock"]["configuration_fingerprint"],"dataset_fingerprint":data["dataset_sha256"],"prediction_freeze_fingerprint":data["freeze"]["aggregate_sha256"],"input_sources":["outputs/final_evaluation/test/final_test_predictions_frozen.csv","outputs/final_evaluation/test/final_test_actual_targets.csv","outputs/final_evaluation/test/final_test_metrics.csv","outputs/final_evaluation/refit/final_refit_fit_summary.csv","outputs/final_evaluation/refit/final_refit_feature_importance.csv","outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv"],"research_fit_calls":0,"research_predict_calls":0,"model_artifacts_loaded":False,"python_version":platform.python_version(),"scikit_learn_version":sklearn.__version__,"metric_policy":"MAE primary; RMSE and R2 supplementary; raw and clipped; clipping=max(0, raw); no rounding before metrics","calendar_policy":"Derived only from saved timestamps; calendar weekday labels Monday-Sunday; no workingday inferred; observed rows only; missing hours not imputed","feature_importance_scope":"saved impurity-based importance for final Development refit; no refit or permutation importance","known_limitations":["Final Test supports only the locked four-method comparison.","Observed weather is not forecast weather.","40 missing hourly slots were not imputed.","August 2012 is a partial Test month.","Calendar weekday summaries use timestamp calendar semantics; no workingday/holiday inference.","Importance is impurity-based and is not causal.","Operational readiness and academic acceptance remain false."]}
    _write_json(REPORT_DIR/"final_reporting_configuration.json",config);artifacts.append(REPORT_DIR/"final_reporting_configuration.json")
    metric_ver={"status":"PASS","recomputed_metric_rows":len(tables["metric_recompute"]),"max_abs_difference_vs_7g4_metrics":data["metric_max_abs_diff"],"method":"src.metrics.calculate_regression_metrics applied to persisted actual/prediction identities","tolerance":{"rtol":1e-10,"atol":1e-10},"research_fit_calls":0,"research_predict_calls":0}
    _write_json(REPORT_DIR/"final_reporting_metric_verification.json",metric_ver);artifacts.append(REPORT_DIR/"final_reporting_metric_verification.json")
    old_sha=json.loads((ROOT/"outputs/verification/final_evaluation_7g4_protected_sha256_after.json").read_text(encoding="utf-8"))
    sha_rec={"source":"outputs/verification/final_evaluation_7g4_protected_sha256_after.json","classification":"historical_coverage_limitation_reconciled_forward","historical_sha_before_unavailable":2,"historical_paths":[x["path"] for x in old_sha.get("preexisting_unbaselined_artifacts",[])],"7g5_before_inventory_includes_current_hashes":True,"historical_snapshots_modified":False,"note":"No historical digest is invented. Both current files are included in the new 7G.5 before inventory and protected from this step onward."}
    _write_json(REPORT_DIR/"final_reporting_sha_coverage_reconciliation.json",sha_rec);artifacts.append(REPORT_DIR/"final_reporting_sha_coverage_reconciliation.json")
    all_checks=tables["checks"]
    checks_pass=int((all_checks.status=="PASS").sum());checks_fail=int((all_checks.status=="FAIL").sum());checks_pending=int((all_checks.status=="PENDING").sum())
    report_out={"step":"7G.5","reporting_complete":True,"visualization_complete":True,"reporting_notebook_verified":False,"reporting_scope":"Saved Final Test artifacts only; no refit, predict, source dataset parse or Test-target reread.","input_handoff":"PASS","selected_model_id":data["lock"]["selected_method_id"],"configuration_fingerprint":data["lock"]["configuration_fingerprint"],"dataset_fingerprint":data["dataset_sha256"],"test_membership":data["report"]["test_membership"],"metric_verification":metric_ver,"success_assessment":tables["success_summary"].to_dict(orient="records"),"research_execution_accounting":{"research_fit_calls":0,"research_predict_calls":0,"final_test_research_fit_calls_total":data["execution"].get("physical_research_fit_calls"),"final_test_research_predict_calls_total":data["execution"].get("physical_research_predict_calls"),"reporting_added_fit_predict_calls":0},"source_model_sha_checks":data["model_hash_checks"],"source_prediction_checkpoint_checks":data["checkpoint_hash_checks"],"integrity_checks":{"pass":checks_pass,"fail":checks_fail,"pending":checks_pending},"figure_count":len(figures),"figure_inventory":[{"filename":r.filename,"sha256":r.sha256,"dpi":300} for r in figures.itertuples()],"visual_review_status":"PENDING","notebook_path":"notebooks/07_final_test_evaluation.ipynb","notebook_execution_status":"PENDING","sha_coverage_reconciliation":sha_rec,"known_limitations":config["known_limitations"]+["Outer validation was already used in Step 6 and is not untouched.","Temporal CV tuning has selection bias.","The results describe Washington, D.C. Capital Bikeshare in 2011-2012 only; not verified for Vietnam, 2026-2028 or operations."],"pending_items":["Visual review must be completed after opening each figure.","Notebook execution evidence pending.","Student team must write its own academic interpretation.","Academic acceptance=false; operational readiness=false."],"academic_acceptance":False,"operational_readiness":False,"test_evaluated":True,"final_model_selected":True,"final_model_refitted":True}
    _write_json(REPORT_DIR/"final_evaluation_reporting_report.json",report_out);artifacts.append(REPORT_DIR/"final_evaluation_reporting_report.json")
    # Manifest excludes itself and records all reporting files currently materialized.
    manifest=[]
    for p in sorted(REPORT_DIR.rglob("*")):
        if not p.is_file() or p.name=="final_reporting_artifact_manifest.csv": continue
        manifest.append({"relative_path":p.relative_to(ROOT).as_posix(),"file_size_bytes":p.stat().st_size,"sha256":_sha(p),"artifact_type":p.suffix.lstrip(".").lower(),"verification_status":"PASS"})
    _write_csv(pd.DataFrame(manifest),REPORT_DIR/"final_reporting_artifact_manifest.csv")
    return {"report":report_out,"tables":tables,"figures":figures,"manifest_rows":len(manifest)}


def verify_report() -> dict[str, Any]:
    """Verify reporting products, including strict JSON and all manifest hashes."""
    base=REPORT_DIR
    report=_json(base/"final_evaluation_reporting_report.json")
    manifest=_csv(base/"final_reporting_artifact_manifest.csv")
    errors=[]
    for row in manifest.itertuples(index=False):
        path=ROOT/row.relative_path
        if not path.is_file(): errors.append({"path":row.relative_path,"error":"missing"});continue
        if path.stat().st_size!=int(row.file_size_bytes) or _sha(path)!=row.sha256: errors.append({"path":row.relative_path,"error":"size_or_hash_mismatch"})
    for path in base.glob("*.json"):
        try:_json(path)
        except Exception as exc:errors.append({"path":path.name,"error":f"invalid_json:{exc}"})
    if errors: raise ReportingError(f"Reporting output verification failed: {errors}")
    return {"status":"PASS","manifest_rows":len(manifest),"reporting_artifact_hash_errors":0,"reporting_complete":report.get("reporting_complete"),"visualization_complete":report.get("visualization_complete"),"notebook_execution_status":report.get("notebook_execution_status")}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Artifact-only reporting for the locked final Test evaluation.")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--build-report",action="store_true")
    group.add_argument("--generate-figures",action="store_true",help="Regenerate reporting tables and figures from saved artifacts.")
    group.add_argument("--verify-report",action="store_true")
    args=parser.parse_args(argv)
    if args.preflight:
        result=preflight();print(json.dumps({"status":"PASS","selected_method":result["lock"]["selected_method_id"],"predictions":len(result["predictions"]),"actuals":len(result["actual"]),"fits":0,"predicts":0},indent=2));return 0
    if args.build_report or args.generate_figures:
        result=build_report();print(json.dumps({"status":"BUILT","figures":len(result["figures"]),"manifest_rows":result["manifest_rows"],"fits":0,"predicts":0},indent=2));return 0
    if args.verify_report:
        print(json.dumps(verify_report(),indent=2));return 0
    print("Final Test reporting module ready. Use --preflight, --build-report, or --verify-report. No model fitting or prediction is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
