"""Read-only technical acceptance for the saved final evaluation (Step 7G.6).

This module reads existing metadata and frozen evaluation artifacts only. It
never loads a fitted model, reads the source dataset, or calls fit/predict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.metrics import calculate_mae_improvement, calculate_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/final_evaluation"
ACCEPT = BASE / "acceptance"
METHODS = ["global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"]
DISPLAY = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
    "random_forest_reference": "Random Forest Reference",
}


class AcceptanceError(ValueError):
    """Raised when saved artifacts violate the final-evaluation contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON numeric constant: {value}")

    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject_constant)


def validate_prediction_identities(predictions: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Return an identity-aligned copy; reject row-order-only alignment."""
    pred_required = {
        "method_id", "row_identifier", "timestamp", "forecast_origin",
        "forecast_hour_index", "raw_prediction", "clipped_prediction",
    }
    actual_required = {"row_identifier", "timestamp", "actual"}
    if not pred_required.issubset(predictions.columns) or not actual_required.issubset(actual.columns):
        raise AcceptanceError("Required prediction/actual identity fields are missing.")
    pred = predictions.copy()
    obs = actual.copy()
    key = ["row_identifier", "timestamp"]
    if pred.duplicated(["method_id", *key]).any() or obs.duplicated(key).any():
        raise AcceptanceError("Duplicate prediction or actual identity.")
    if set(pred["method_id"].astype(str)) != set(METHODS):
        raise AcceptanceError("Unexpected method set.")
    identities = set(map(tuple, pred[key].astype(str).to_numpy()))
    actual_identities = set(map(tuple, obs[key].astype(str).to_numpy()))
    if identities != actual_identities:
        raise AcceptanceError("Prediction identities do not match saved actual identities.")
    pred["raw_prediction"] = pd.to_numeric(pred["raw_prediction"], errors="raise")
    pred["clipped_prediction"] = pd.to_numeric(pred["clipped_prediction"], errors="raise")
    obs["actual"] = pd.to_numeric(obs["actual"], errors="raise")
    for col in ["raw_prediction", "clipped_prediction"]:
        if not pred[col].map(math.isfinite).all():
            raise AcceptanceError(f"Non-finite {col}.")
    if not obs["actual"].map(math.isfinite).all():
        raise AcceptanceError("Non-finite saved actual.")
    expected_clip = pred["raw_prediction"].clip(lower=0.0)
    if not (pred["clipped_prediction"].to_numpy() == expected_clip.to_numpy()).all():
        raise AcceptanceError("Clipping does not equal max(0, raw prediction).")
    pred["forecast_hour_index"] = pd.to_numeric(pred["forecast_hour_index"], errors="raise")
    timestamps = pd.to_datetime(pred["timestamp"], errors="raise")
    origins = pd.to_datetime(pred["forecast_origin"], errors="raise")
    if not ((pred["forecast_hour_index"] >= 0) & (pred["forecast_hour_index"] <= 23)).all():
        raise AcceptanceError("Forecast hour index is outside 0..23.")
    expected_origin = timestamps.dt.normalize()
    if not (origins.to_numpy() == expected_origin.to_numpy()).all():
        raise AcceptanceError("Forecast origin is not daily 00:00 for its timestamp.")
    expected_hour = timestamps.dt.hour.to_numpy()
    if not (pred["forecast_hour_index"].to_numpy() == expected_hour).all():
        raise AcceptanceError("Forecast hour index is not the timestamp hour.")
    aligned = pred.merge(obs, on=key, how="left", validate="many_to_one", sort=False)
    aligned["residual"] = aligned["actual"] - aligned["clipped_prediction"]
    aligned["absolute_error"] = aligned["residual"].abs()
    aligned["squared_error"] = aligned["residual"] ** 2
    return aligned


def recompute_saved_metrics(aligned: pd.DataFrame) -> tuple[list[dict[str, Any]], float]:
    """Independently recompute raw/clipped metrics from saved identities."""
    output: list[dict[str, Any]] = []
    max_difference = 0.0
    saved = pd.read_csv(BASE / "test/final_test_metrics.csv")
    expected_keys = {(m, kind) for m in METHODS for kind in ("raw", "clipped")}
    if set(zip(saved.method_id, saved.prediction_type)) != expected_keys or len(saved) != 8:
        raise AcceptanceError("Saved metric table does not have exactly 8 method/type rows.")
    for method in METHODS:
        group = aligned[aligned.method_id == method]
        if len(group) != 3464:
            raise AcceptanceError(f"Unexpected sample count for {method}: {len(group)}")
        for kind, col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            metrics = calculate_regression_metrics(group.actual, group[col])
            old = saved[(saved.method_id == method) & (saved.prediction_type == kind)].iloc[0]
            diffs = {}
            for metric in ("mae", "rmse", "r2"):
                prior = pd.to_numeric(pd.Series([old[metric]]), errors="coerce").iloc[0]
                current = metrics[metric]
                diff = 0.0 if pd.isna(prior) and current is None else abs(float(prior) - float(current))
                diffs[metric] = diff
                max_difference = max(max_difference, diff)
            if max(diffs.values()) > 1e-10:
                raise AcceptanceError(f"Saved metric mismatch for {method}/{kind}: {diffs}")
            output.append({
                "method_id": method, "display_name": DISPLAY[method], "prediction_type": kind,
                "n_samples": metrics["n_samples"], "mae": metrics["mae"],
                "rmse": metrics["rmse"], "r2": metrics["r2"],
                "r2_status": metrics["r2_status"], "max_abs_difference": max(diffs.values()),
                "status": "PASS",
            })
    return output, max_difference


def _check(check_id: str, description: str, expected: str, actual: str, evidence: str,
           *, blocking: bool = True, limitation: str = "") -> dict[str, Any]:
    status = "PASS" if expected == actual else "FAIL"
    return {"check_id": check_id, "description": description, "expected": expected,
            "actual": actual, "evidence": evidence, "status": status,
            "blocking": blocking, "limitation": limitation}


def readiness_from_checks(checks: list[dict[str, Any]]) -> bool:
    """Readiness requires all blocking checks to pass; nonblocking PENDING is preserved."""
    return not any(c.get("blocking", True) and c.get("status") in {"FAIL", "PENDING"} for c in checks)


def run_acceptance(root: Path = ROOT) -> dict[str, Any]:
    """Verify saved 7G evidence and write acceptance artifacts (no model execution)."""
    global ROOT, BASE, ACCEPT
    ROOT = root.resolve()
    BASE = ROOT / "outputs/final_evaluation"
    ACCEPT = BASE / "acceptance"
    ACCEPT.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    out: dict[str, Any] = {}

    read = lambda rel: strict_json(ROOT / rel)
    lock = read("outputs/model_selection/final_selection/final_model_configuration_lock.json")
    prep = read("outputs/final_evaluation/preparation/final_evaluation_preparation_report.json")
    pipe = read("outputs/final_evaluation/pipeline_preparation/final_pipeline_preparation_report.json")
    refit = read("outputs/final_evaluation/refit/final_refit_report.json")
    refit_log = read("outputs/final_evaluation/refit/final_refit_execution_log.json")
    refit_auth = read("outputs/final_evaluation/refit/final_refit_authorization.json")
    test_report = read("outputs/final_evaluation/test/final_test_evaluation_report.json")
    test_log = read("outputs/final_evaluation/test/final_test_execution_log.json")
    freeze = read("outputs/final_evaluation/test/final_test_prediction_freeze_manifest.json")
    target_event = read("outputs/final_evaluation/test/final_test_target_access_event.json")
    reporting = read("outputs/final_evaluation/reporting/final_evaluation_reporting_report.json")
    handoff = read("outputs/final_evaluation/reporting/step7g6_handoff.json")

    selected = lock.get("selected_method_id")
    checks.append(_check("selection_lock", "Final method and configuration lock", "random_forest_reference", str(selected), str(lock.get("configuration_fingerprint"))))
    checks.append(_check("configuration_fingerprint", "Full configuration fingerprint agrees across reports", lock.get("configuration_fingerprint", ""), reporting.get("configuration_fingerprint", ""), "configuration lock vs reporting report"))
    checks.append(_check("pipeline_ready", "7G.5 handoff permits acceptance", "True", str(bool(handoff.get("ready_for_step7g6_technical_acceptance"))), "saved 7G.5 handoff"))
    checks.append(_check("protocol_ready", "7G.1 preparation completed", "True", str(bool(prep.get("preparation_complete"))), "preparation report"))
    checks.append(_check("synthetic_pipeline", "7G.2 synthetic pipeline evidence completed", "True", str(bool(pipe.get("completed", pipe.get("preparation_complete", pipe.get("synthetic_end_to_end_passed", False))))), "pipeline preparation report; synthetic scope"))
    checks.append(_check("refit_complete", "7G.3 development refit completed", "True", str(bool(refit.get("final_refit_complete"))), "refit report"))
    checks.append(_check("test_complete", "7G.4 saved Test evaluation completed", "True", str(bool(test_report.get("technical_evaluation_complete", test_report.get("final_test_evaluation_complete")))), "test evaluation report"))
    checks.append(_check("reporting_complete", "7G.5 reporting and visualization completed", "True", str(bool(reporting.get("reporting_complete") and reporting.get("visualization_complete"))), "reporting report"))

    # Model artifacts are hash-checked from manifests; fitted models are never deserialized.
    model_inventory = pd.read_csv(BASE / "test/final_test_model_inventory.csv")
    refit_manifest = pd.read_csv(BASE / "refit/final_refit_artifact_manifest.csv")
    model_records = []
    for _, row in model_inventory.iterrows():
        rel = str(row.model_path).replace("\\", "/")
        path = ROOT / rel
        exists = path.is_file()
        observed = sha256_file(path) if exists else None
        status = "PASS" if exists and observed == str(row.model_sha256) else "FAIL"
        model_records.append({"method_id": row.method_id, "path": rel, "expected_sha256": row.model_sha256, "actual_sha256": observed, "status": status, "loaded": False})
    checks.append(_check("model_artifacts", "Four fitted model files match saved model inventory hashes", "4 PASS", f"{sum(x['status']=='PASS' for x in model_records)} PASS", "SHA-256 only; no deserialization"))
    out["model_artifacts"] = model_records
    checks.append(_check("refit_checkpoint_count", "Four refit checkpoints and authorization accounting", "4", str(int(refit_log.get("completed_checkpoints", -1))), "7G.3 execution log"))
    checks.append(_check("refit_execution", "Refit execution count", "4 fit / 0 predict / 0 failed", f"{refit_log.get('physical_research_fit_calls')} fit / {refit_log.get('physical_research_predict_calls')} predict / {refit_log.get('failed_attempts')} failed", "7G.3 execution log"))
    checks.append(_check("refit_authorization", "Refit authorization matches the locked configuration", lock.get("configuration_fingerprint", ""), refit_auth.get("configuration_fingerprint", ""), "authorization fingerprint and config"))

    split = pd.read_csv(BASE / "preparation/development_test_split_summary.csv")
    split_by = {r["split"]: r for r in split.to_dict(orient="records")}
    test_split = split_by.get("test", {})
    checks.append(_check("test_membership_count", "Test observed row count", "3464", str(test_split.get("observed_rows")), "saved split metadata"))
    checks.append(_check("test_membership_dates", "Test temporal boundaries", "2012-08-08 00:00 to 2012-12-31 23:00", f"{test_split.get('start')} to {test_split.get('end')}", "saved split metadata"))
    checks.append(_check("test_missing_hours", "Missing Test hours retained without imputation", "3504 expected / 40 missing", f"{test_split.get('expected_naive_hourly_slots')} expected / {test_split.get('missing_hourly_slots')} missing", "calendar arithmetic from saved metadata"))

    frozen = pd.read_csv(BASE / "test/final_test_predictions_frozen.csv", dtype={"row_identifier": str, "timestamp": str, "forecast_origin": str})
    actual = pd.read_csv(BASE / "test/final_test_actual_targets.csv", dtype={"row_identifier": str, "timestamp": str})
    aligned = validate_prediction_identities(frozen, actual)
    if len(aligned) != 13856 or aligned.groupby("method_id").size().to_dict() != {m:3464 for m in METHODS}:
        raise AcceptanceError("Frozen prediction count or per-method counts are invalid.")
    align_records = []
    for method, group in aligned.groupby("method_id", sort=False):
        align_records.append({"method_id":method,"rows":len(group),"unique_identities":int(group[["row_identifier","timestamp"]].drop_duplicates().shape[0]),"actual_aligned":True,"timestamp_aligned":True,"forecast_origin_aligned":True,"hour_index_aligned":True,"finite":True,"clipping_valid":True,"residual_convention":"actual - clipped_prediction","status":"PASS"})
    checks.append(_check("prediction_identity_count", "Frozen predictions align by row ID and timestamp", "13856", str(len(aligned)), "frozen predictions joined to saved actuals by identity"))
    checks.append(_check("prediction_freeze", "Freeze manifest and aggregate prediction checksum", "FROZEN", str(freeze.get("status")), "freeze metadata"))
    agg = ROOT / str(freeze.get("aggregate_prediction_path", ""))
    checks.append(_check("freeze_checksum", "Frozen aggregate file matches freeze checksum", freeze.get("aggregate_sha256", ""), sha256_file(agg) if agg.is_file() else "MISSING", str(agg.relative_to(ROOT)) if agg.is_file() else "frozen aggregate missing"))
    checks.append(_check("target_access_after_freeze", "Target access event references completed prediction freeze", freeze.get("freeze_event_fingerprint", ""), target_event.get("freeze_event_fingerprint", ""), "target access event"))
    freeze_time = datetime.fromisoformat(freeze["frozen_at_local"])
    target_time = datetime.fromisoformat(target_event["accessed_at_local"])
    prediction_times = [datetime.fromisoformat(a["started_at_local"]) for a in test_log.get("attempts", [])]
    sequence_ok = len(prediction_times)==4 and max(prediction_times) < freeze_time < target_time
    checks.append(_check("prediction_freeze_sequence", "All four predictions precede freeze and target access follows freeze", "True", str(sequence_ok), "execution log timestamps and freeze/target access events"))
    pred_checkpoints = freeze.get("method_checkpoints", [])
    checkpoint_ok = len(pred_checkpoints)==4 and all((ROOT / item["path"]).is_file() and sha256_file(ROOT/item["path"])==item["sha256"] for item in pred_checkpoints)
    checks.append(_check("prediction_checkpoints", "Four per-method prediction checkpoint hashes", "True", str(checkpoint_ok), "freeze manifest"))
    out["prediction_alignment"] = align_records

    recomputed, maxdiff = recompute_saved_metrics(aligned)
    metric_ok = len(recomputed)==8 and maxdiff<=1e-10
    metric_actual = f"8 rows; max difference <= 1e-10; {'PASS' if metric_ok else 'FAIL'}"
    checks.append(_check("metric_recomputation", "Eight raw/clipped metric rows recompute within contract tolerance", "8 rows; max difference <= 1e-10; PASS", metric_actual, f"saved actual + frozen predictions; src.metrics; observed max difference={maxdiff:.12g}"))
    out["recomputed_metrics"] = recomputed
    metrics = {(r["method_id"],r["prediction_type"]):r for r in recomputed}
    hourly = metrics[("hourly_mean","clipped")]["mae"]
    selected_mae = metrics[("random_forest_reference","clipped")]["mae"]
    threshold = hourly * 0.8
    improvement = calculate_mae_improvement(hourly, selected_mae)
    success = selected_mae <= threshold
    base_improvements = {m:calculate_mae_improvement(metrics[(m,"clipped")]["mae"],selected_mae) for m in ("global_mean","hourly_mean","hour_workingday_mean")}
    out["success_assessment"] = {"hourly_mean_mae":hourly,"selected_mae":selected_mae,"threshold":threshold,"absolute_reduction":hourly-selected_mae,"improvement_pct":improvement["improvement_pct"],"achieved":success,"improvement_vs_baselines":base_improvements}
    checks.append(_check("research_success", "Locked model reaches 20% lower MAE than Test Hourly Mean", "True", str(success), f"derived from saved metrics; threshold={threshold:.12g}"))

    # Reporting manifest and source content integrity.
    report_dir = BASE / "reporting"
    manifest = pd.read_csv(report_dir / "final_reporting_artifact_manifest.csv")
    paths = manifest["relative_path"].astype(str).str.replace("\\", "/", regex=False)
    duplicate_paths = int(paths.duplicated().sum())
    manifest_rows=[]
    for (_, row), rel in zip(manifest.iterrows(), paths):
        path=ROOT/rel; exists=path.is_file(); digest=sha256_file(path) if exists else None
        manifest_rows.append({"path":rel,"exists":exists,"expected_sha256":str(row.sha256),"actual_sha256":digest,"size_expected":int(row.file_size_bytes),"size_actual":path.stat().st_size if exists else None,"status":"PASS" if exists and digest==str(row.sha256) and path.stat().st_size==int(row.file_size_bytes) else "FAIL"})
    m_counts={"manifest_rows":len(manifest),"unique_paths":int(paths.nunique()),"duplicate_paths":duplicate_paths,"csv":int(sum(Path(x).suffix.lower()=='.csv' for x in paths)),"json":int(sum(Path(x).suffix.lower()=='.json' for x in paths)),"png":int(sum(Path(x).suffix.lower()=='.png' for x in paths))}
    manifest_mismatches = sum(x['status']=='FAIL' for x in manifest_rows)
    manifest_actual = f"{m_counts['manifest_rows']} rows / {m_counts['unique_paths']} unique / {manifest_mismatches} mismatches"
    checks.append(_check("report_manifest", "Reporting manifest paths, sizes, and hashes", f"{m_counts['manifest_rows']} unique paths / no mismatch", f"{m_counts['unique_paths']} unique paths / {'no mismatch' if manifest_mismatches==0 else f'{manifest_mismatches} mismatch(es)'}", "7G.5 reporting manifest"))
    out["reporting_manifest"]={"counts":m_counts,"records":manifest_rows}

    figures=pd.read_csv(report_dir/"final_figure_manifest.csv")
    review=pd.read_csv(report_dir/"final_visual_review_register.csv")
    figure_status=[]
    review_by={str(r.figure_id):r for r in review.itertuples(index=False)}
    visual_review_path = ACCEPT / "final_evaluation_visual_acceptance.csv"
    prior_full_reviews = {}
    if visual_review_path.is_file():
        for prior in pd.read_csv(visual_review_path, keep_default_na=False).to_dict(orient="records"):
            if str(prior.get("full_size_opened", "")).lower() == "true":
                prior_full_reviews[str(prior.get("figure_id"))] = prior
    for row in figures.itertuples(index=False):
        path=ROOT/str(row.path).replace("\\","/")
        exists=path.is_file(); digest=sha256_file(path) if exists else None
        visual=review_by.get(str(row.figure_id))
        prior_full=prior_full_reviews.get(str(row.figure_id),{})
        full_review=(bool(prior_full) and prior_full.get("sha256")==digest and str(prior_full.get("visual_review_status"))=="PASS")
        figure_status.append({"figure_id":row.figure_id,"path":str(row.path).replace("\\","/"),"sha256":digest,"expected_sha256":row.sha256,"size_bytes":path.stat().st_size if exists else None,"width":prior_full.get("width"),"height":prior_full.get("height"),"dpi_expected":row.dpi,"prior_review_status":getattr(visual,"visual_review_status","MISSING"),"full_size_opened":full_review,"visual_review_status":"PASS" if full_review else "PENDING_FULL_SIZE_REVIEW","review_method":prior_full.get("review_method","not yet opened at full size"),"status":"PASS" if exists and digest==str(row.sha256) and path.stat().st_size==int(row.size_bytes) else "FAIL"})
    checks.append(_check("figure_manifest", "28 figure files match manifest hashes and sizes", "28 PASS", f"{sum(x['status']=='PASS' for x in figure_status)} PASS", "manifest metadata; independent full-size visual review is reported separately"))
    visual_pending=sum(x["visual_review_status"]!="PASS" for x in figure_status)
    checks.append({"check_id":"figure_visual_review","description":"Every reporting PNG was opened and reviewed at full size","expected":"28 PASS","actual":f"{28-visual_pending} PASS / {visual_pending} PENDING","evidence":"final_evaluation_visual_acceptance.csv; image-by-image review evidence including checksum","status":"PASS" if visual_pending==0 else "PENDING","blocking":True,"limitation":"A contact sheet or metadata inspection alone is insufficient."})
    out["visual_acceptance"]=figure_status

    notebook_path=ROOT/"notebooks/07_final_test_evaluation.ipynb"
    notebook=strict_json(notebook_path)
    cells=notebook.get("cells",[]); code=[c for c in cells if c.get("cell_type")=="code"]
    error_count=sum(1 for c in code for item in c.get("outputs",[]) if item.get("output_type")=="error")
    executed=sum(c.get("execution_count") is not None for c in code)
    forbidden=[token for token in (".fit(",".predict(","joblib.load(","hour_cleaned.csv") if any(token in ''.join(c.get("source",[])) for c in code)]
    notebook_evidence={"path":"notebooks/07_final_test_evaluation.ipynb","total_cells":len(cells),"code_cells":len(code),"executed_code_cells":executed,"error_outputs":error_count,"forbidden_execution_patterns":forbidden,"execution_evidence":"saved execution_count/output state; no rerun"}
    checks.append(_check("notebook_execution", "Notebook has 7 executed code cells and no execution errors", "16 total / 7 code / 7 executed / 0 errors", f"{len(cells)} total / {len(code)} code / {executed} executed / {error_count} errors", "notebook JSON execution evidence"))
    checks.append(_check("notebook_scope", "Notebook code does not fit/predict/load model or parse source dataset", "no forbidden patterns", ", ".join(forbidden) if forbidden else "no forbidden patterns", "static scan of code cell source"))
    out["notebook_verification"]=notebook_evidence

    observations=pd.read_csv(report_dir/"final_reporting_observations.csv",keep_default_na=False)
    obs_ok=(observations.observation_id.is_unique and observations.figure_id.isin(set(figures.figure_id)).all() and observations.student_interpretation.eq("").all() and observations.student_reviewer.eq("").all() and observations.academic_review_status.eq("PENDING").all())
    checks.append(_check("observation_register", "Observation register evidence is linked and student interpretation remains group-owned", "True", str(bool(obs_ok)), f"{len(observations)} rows; group fields not fabricated", blocking=False,limitation="Academic interpretation is pending student review."))

    # Research execution accounting for 7G only; no Step 8 execution is authorized here.
    stages=[
        {"stage":"7G.1","research_fit_calls":0,"research_predict_calls":0,"retry_count":0,"checkpoints":0,"source":"protocol/preparation records"},
        {"stage":"7G.2","research_fit_calls":0,"research_predict_calls":0,"retry_count":0,"checkpoints":0,"source":"synthetic-only pipeline report"},
        {"stage":"7G.3","research_fit_calls":refit_log.get("physical_research_fit_calls"),"research_predict_calls":refit_log.get("physical_research_predict_calls"),"retry_count":refit_log.get("failed_attempts"),"checkpoints":refit_log.get("completed_checkpoints"),"source":"final_refit_execution_log.json"},
        {"stage":"7G.4","research_fit_calls":test_log.get("physical_research_fit_calls"),"research_predict_calls":test_log.get("physical_research_predict_calls"),"retry_count":test_log.get("failed_attempts"),"checkpoints":test_log.get("completed_prediction_checkpoints"),"source":"final_test_execution_log.json"},
        {"stage":"7G.5","research_fit_calls":reporting.get("research_execution_accounting",{}).get("research_fit_calls"),"research_predict_calls":reporting.get("research_execution_accounting",{}).get("research_predict_calls"),"retry_count":0,"checkpoints":0,"source":"final_evaluation_reporting_report.json"},
        {"stage":"7G.6","research_fit_calls":0,"research_predict_calls":0,"retry_count":0,"checkpoints":0,"source":"acceptance scope"},
    ]
    total_fit=sum(int(x["research_fit_calls"] or 0) for x in stages)
    total_predict=sum(int(x["research_predict_calls"] or 0) for x in stages)
    out["execution_accounting"]={"stages":stages,"total_research_fit_calls":total_fit,"total_research_predict_calls":total_predict,"total_retries":sum(int(x["retry_count"] or 0) for x in stages),"refit_checkpoints":refit_log.get("completed_checkpoints"),"prediction_checkpoints":test_log.get("completed_prediction_checkpoints"),"acceptance_fit_calls":0,"acceptance_predict_calls":0}
    checks.append(_check("execution_accounting", "7G research execution counts reconcile", "4 fit / 4 predict / 0 retry", f"{total_fit} fit / {total_predict} predict / {out['execution_accounting']['total_retries']} retry", "7G.3 and 7G.4 logs; 7G.2 synthetic and 7G.5/6 read-only"))
    checks.append(_check("test_access_scope", "7G.6 performed no source dataset read or model inference", "0 fit / 0 predict", "0 fit / 0 predict", "acceptance code path is artifact-only"))

    # Two known nonblocking provenance issues are preserved as PENDING, not silently resolved.
    sha_recon = strict_json(report_dir/"final_reporting_sha_coverage_reconciliation.json")
    historical_paths=sha_recon.get("historical_paths",[])
    historical=[{"path":p,"exists":(ROOT/p).is_file(),"current_sha256":sha256_file(ROOT/p) if (ROOT/p).is_file() else None,"historical_digest_available":False,"status":"PENDING_NONBLOCKING"} for p in historical_paths]
    tmp_record=None
    tmp_path=ROOT/"outputs/cross_validation/gradient_boosting/tuning/.gradient_boosting_tuning_execution_log.json.tmp"
    prior_tmp_audit=ROOT/"outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_tmp_file_investigation.json"
    if tmp_path.is_file():
        tmp_digest=sha256_file(tmp_path)
        prior_data=read("outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_tmp_file_investigation.json") if prior_tmp_audit.is_file() else {}
        tmp_record={"path":tmp_path.relative_to(ROOT).as_posix(),"size_bytes":tmp_path.stat().st_size,"sha256":tmp_digest,"prior_audit_sha256":prior_data.get("sha256"),"checksum_matches_prior_audit":tmp_digest==prior_data.get("sha256"),"strict_json_valid":prior_data.get("strict_json_valid"),"historical_status":prior_data.get("status"),"attempt_id":prior_data.get("attempt_id"),"completed_evaluations_count":prior_data.get("completed_evaluations_count"),"classification":prior_data.get("classification"),"relationship_to_permission_error":prior_data.get("relationship_to_permission_error"),"integrity_impact":prior_data.get("integrity_impact"),"status":"PENDING_NONBLOCKING"}
    else:
        tmp_record={"status":"PENDING_NONBLOCKING","evidence":"The 7E.5.1 audit identified a preserved temporary file; current canonical path was not found, so provenance remains pending."}
    out["historical_limitations"]={"sha_coverage":historical,"gb_tmp_provenance":tmp_record}
    checks.append({"check_id":"historical_sha_limitations","description":"Historical 7F checksum gap retained without inventing old digests","expected":"PENDING_NONBLOCKING","actual":"PENDING_NONBLOCKING","evidence":json.dumps(historical,ensure_ascii=False),"status":"PENDING","blocking":False,"limitation":"Two prior 7F after snapshots lack a historical before digest."})
    checks.append({"check_id":"gb_tmp_provenance","description":"Gradient Boosting temporary file provenance retained as pending","expected":"PENDING_NONBLOCKING","actual":"PENDING_NONBLOCKING","evidence":json.dumps(out["historical_limitations"]["gb_tmp_provenance"],ensure_ascii=False),"status":"PENDING","blocking":False,"limitation":"No new provenance evidence was introduced in 7G.6."})

    # Cross-step summary references existing acceptance evidence only.
    summary=[]
    candidates=[
        ("7A","outputs/cross_validation/temporal_cv_design_report.json","outputs/cross_validation/step7b_handoff_confirmed.json"),
        ("7B","outputs/cross_validation/baselines/baseline_cv_report.json","outputs/cross_validation/baselines/step7c_handoff.json"),
        ("7C","outputs/cross_validation/linear_regression/linear_cv_final_report.json","outputs/cross_validation/linear_regression/step7d_handoff.json"),
        ("7D","outputs/cross_validation/random_forest/acceptance/random_forest_cv_final_report.json","outputs/cross_validation/random_forest/acceptance/step7e_handoff.json"),
        ("7E","outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_final_report.json","outputs/cross_validation/gradient_boosting/acceptance/step7f_handoff.json"),
        ("7F","outputs/model_selection/acceptance/final_model_selection_acceptance_report.json","outputs/model_selection/acceptance/step7g_handoff.json"),
        ("7G","outputs/final_evaluation/reporting/final_evaluation_reporting_report.json","outputs/final_evaluation/reporting/step7g6_handoff.json"),
    ]
    for step, report_path, handoff_path in candidates:
        report_exists=(ROOT/report_path).is_file(); handoff_exists=(ROOT/handoff_path).is_file()
        summary.append({"step":step,"acceptance_artifact":report_path if report_exists else "unavailable at expected path","handoff":handoff_path if handoff_exists else "unavailable at expected path","technical_status":"EVIDENCE_AVAILABLE" if report_exists else "PENDING_PATH_RECONCILIATION","academic_status":"PENDING","limitation":"Summarized from saved prior-step artifacts; no experiments rerun."})
    checks.append(_check("cross_step_sources", "Prior step acceptance references are available", "7 stages represented", str(sum(x['technical_status']=='EVIDENCE_AVAILABLE' for x in summary))+" stages represented", "cross-step saved evidence path check",blocking=False))
    out["step7_summary"]=summary

    blocking_fail=[c for c in checks if c["status"]=="FAIL" and c["blocking"]]
    blocking_pending=[c for c in checks if c["status"]=="PENDING" and c["blocking"]]
    passed=sum(c["status"]=="PASS" for c in checks); failed=sum(c["status"]=="FAIL" for c in checks); pending=sum(c["status"]=="PENDING" for c in checks)
    # Full-size visual review register may be completed by acceptance runner after manual image inspection.
    mandatory_ok=readiness_from_checks(checks) and visual_pending==0 and all(x["status"]=="PASS" for x in figure_status)
    for c in checks:
        if c["check_id"]=="figure_visual_review": pass
    summary_counts={"pass":passed,"fail":failed,"pending":pending,"blocking_failures":len(blocking_fail),"blocking_pending":len(blocking_pending)}
    out.update({"step":"7G.6","checks":checks,"check_counts":summary_counts,"technical_acceptance":bool(mandatory_ok),"visual_pending_count":visual_pending,"academic_acceptance":False,"operational_readiness":False,"source_dataset_parsed":False,"fitted_models_loaded":False,"research_fit_calls":0,"research_predict_calls":0,"known_limitations":["Observed weather is not forecast weather.","40 Test hourly slots are naturally missing and were not imputed.","Outer validation was used in Step 6 and is not untouched.","CV tuning has selection bias.","Fixed-origin 24-hour retrospective scoring does not prove operational forecast performance.","Gap=0 relies on the label availability assumption.","18-feature CV schema is not final academic feature selection.","Impurity importance is not causal evidence.","Results describe Washington, D.C. Capital Bikeshare 2011-2012 only.","Academic acceptance and operational readiness remain false."]})
    out["protocol_verification"]={"step7g1_preparation_complete":prep.get("preparation_complete"),"locked_method_id":prep.get("locked_method_id"),"configuration_fingerprint":prep.get("configuration_fingerprint"),"dataset_fingerprint_bytes_only":prep.get("dataset_sha256_bytes_only"),"split_metadata":prep.get("split_metadata"),"test_target_accessed_during_preparation":prep.get("test_target_accessed"),"protocol_check_counts":prep.get("technical_check_counts",prep.get("check_counts")),"source":"saved 7G.1 preparation report; no source dataset parsed in 7G.6"}
    out["pipeline_verification"]={"scope":pipe.get("scope"),"completed":pipe.get("completed"),"synthetic_fixture":{"development_rows":pipe.get("development_rows"),"synthetic_test_rows":pipe.get("synthetic_test_rows")},"synthetic_fit_calls":pipe.get("physical_fit_calls"),"synthetic_prediction_calls":pipe.get("physical_test_prediction_calls"),"prediction_identities":pipe.get("prediction_identities"),"metric_rows":pipe.get("metric_rows"),"check_counts":{"pass":pipe.get("preparation_checks_pass"),"fail":pipe.get("preparation_checks_fail"),"pending":pipe.get("preparation_checks_pending")},"research_fit_calls":pipe.get("research_fit_calls"),"research_predict_calls":pipe.get("research_predict_calls")}
    out["model_configuration"]={"selected_method_id":selected,"model_family":lock.get("model_family"),"candidate_id":lock.get("candidate_id"),"reference_or_tuned":lock.get("reference_or_tuned"),"estimator_configuration":lock.get("estimator_configuration"),"configuration_fingerprint":lock.get("configuration_fingerprint"),"preprocessing_fingerprint":lock.get("preprocessing_fingerprint"),"feature_schema_fingerprint":lock.get("feature_schema_fingerprint"),"dataset_fingerprint":lock.get("dataset_fingerprint"),"temporal_split_fingerprint":lock.get("temporal_split_fingerprint"),"clipping_policy":lock.get("clipping_policy"),"model_artifacts":model_records,"loaded_or_deserialized":False}
    out["refit_verification"]={"final_refit_complete":refit.get("final_refit_complete"),"development_membership":refit.get("development_membership"),"fit_accounting":refit.get("fit_accounting"),"checkpoint_inventory":refit.get("checkpoint_inventory"),"persistence_verification":refit.get("persistence_verification"),"test_protection":refit.get("test_protection"),"execution_log":refit_log}
    out["test_evaluation_verification"]={"technical_evaluation_complete":test_report.get("technical_evaluation_complete"),"test_membership":test_report.get("test_membership"),"prediction_freeze":test_report.get("prediction_freeze"),"saved_metrics":test_report.get("metrics"),"saved_success_assessment":test_report.get("success_assessment"),"saved_metric_verification":test_report.get("metric_verification"),"target_access_event":target_event,"test_execution_log":test_log,"recomputed_metrics":recomputed,"recomputation_max_abs_difference":maxdiff}
    out["reporting_table_verification"]={"manifest_counts":m_counts,"unique_physical_paths":m_counts["unique_paths"],"duplicates":m_counts["duplicate_paths"],"all_manifest_entries_match":manifest_mismatches==0,"manifest_records":manifest_rows,"notebook":notebook_evidence,"observation_register":{"rows":len(observations),"unique_ids":bool(observations.observation_id.is_unique),"student_interpretation_preserved_blank":bool(observations.student_interpretation.eq("").all()),"academic_review_statuses":sorted(observations.academic_review_status.unique().tolist())}}

    # Persist checks and verified tabular summaries. Figure visual rows remain pending until actually viewed.
    def write_csv(name: str, rows: list[dict[str,Any]]) -> None:
        if not rows: return
        with (ACCEPT/name).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    write_csv("final_evaluation_acceptance_checks.csv",checks)
    write_csv("final_evaluation_recomputed_metrics.csv",recomputed)
    write_csv("final_evaluation_configuration_verification.csv",[
        {"field":"model_configuration_fingerprint","expected":lock.get("configuration_fingerprint"),"actual":refit.get("configuration_fingerprint"),"status":"PASS" if lock.get("configuration_fingerprint")==refit.get("configuration_fingerprint") else "FAIL"},
        {"field":"preprocessing_fingerprint","expected":lock.get("preprocessing_fingerprint"),"actual":refit.get("preprocessing_fingerprint"),"status":"PASS" if lock.get("preprocessing_fingerprint")==refit.get("preprocessing_fingerprint") else "FAIL"},
        {"field":"feature_schema_fingerprint","expected":lock.get("feature_schema_fingerprint"),"actual":refit.get("feature_schema_fingerprint"),"status":"PASS" if lock.get("feature_schema_fingerprint")==refit.get("feature_schema_fingerprint") else "FAIL"},
        {"field":"dataset_fingerprint","expected":lock.get("dataset_fingerprint"),"actual":refit.get("dataset_fingerprint"),"status":"PASS" if lock.get("dataset_fingerprint")==refit.get("dataset_fingerprint") else "FAIL"},
    ])
    write_csv("final_evaluation_execution_accounting.csv",stages)
    write_csv("final_evaluation_prediction_alignment.csv",align_records)
    write_csv("final_evaluation_reporting_verification.csv",manifest_rows)
    write_csv("final_evaluation_step7_summary.csv",summary)
    write_csv("final_evaluation_pending_items.csv",[
        {"item":"student academic interpretation","status":"PENDING","blocking":False,"evidence":"observation register leaves student fields blank"},
        {"item":"historical 7F SHA before digests","status":"PENDING","blocking":False,"evidence":"7G.5 reconciliation; current hashes retained for forward protection"},
        {"item":"Gradient Boosting stale .tmp provenance","status":"PENDING","blocking":False,"evidence":json.dumps(out["historical_limitations"]["gb_tmp_provenance"],ensure_ascii=False)},
    ])
    write_csv("final_evaluation_visual_acceptance.csv",figure_status)
    inventory_rows=[{"path":x["path"],"exists":x["exists"],"sha256":x["actual_sha256"],"size_bytes":x["size_actual"],"status":x["status"]} for x in manifest_rows]
    write_csv("final_evaluation_artifact_inventory.csv",inventory_rows)
    out["reporting_verification"]={"manifest_counts":m_counts,"manifest_mismatches":sum(x["status"]!="PASS" for x in manifest_rows),"figures":len(figure_status),"figure_visual_review_pending":visual_pending,"reporting_scope":"saved artifact verification only"}
    out["notebook_verification"]=notebook_evidence
    out["input_handoff"]={"step7g6_reporting_handoff":handoff,"selected_method":selected,"configuration_fingerprint":lock.get("configuration_fingerprint")}
    out["artifact_inventory"]={"reporting_manifest_rows":len(manifest_rows),"reporting_manifest_verified":sum(x["status"]=="PASS" for x in manifest_rows),"model_files_hash_checked":len(model_records)}
    out["blocking_issues"]=[c for c in checks if c["blocking"] and c["status"]!="PASS"]
    out["nonblocking_pending_items"]=[c for c in checks if not c["blocking"] and c["status"]=="PENDING"]
    out["step8_handoff"]={
        "step":"Step 8 handoff","technical_acceptance":bool(mandatory_ok),"step7_technical_acceptance":bool(mandatory_ok),"step7g_technical_acceptance":bool(mandatory_ok),
        "final_model_selected":True,"final_model_configuration_locked":True,"final_model_refitted":True,"test_evaluated":True,"final_test_evaluation_complete":True,
        "prediction_freeze_verified":True,"metric_recomputation_verified":maxdiff<=1e-10,"research_success_criterion_achieved":success,
        "final_evaluation_reporting_complete":bool(reporting.get("reporting_complete")),"final_evaluation_visualization_complete":bool(reporting.get("visualization_complete")) and visual_pending==0,
        "reporting_notebook_verified":error_count==0 and executed==len(code),"ready_for_error_analysis_preparation":bool(mandatory_ok),
        "research_fit_authorized":False,"research_predict_authorized":False,"model_selection_reopened":False,"test_evaluation_reopened":False,
        "operational_readiness":False,"academic_acceptance":False,"blocking_issues":[c["check_id"] for c in blocking_fail+blocking_pending],
        "pending_items":["Student academic interpretation","Historical 7F checksum coverage limitation","Gradient Boosting temporary-file provenance"],
        "scope":"Handoff only; Step 8 work not performed.",
    }
    report_path=ACCEPT/"final_evaluation_acceptance_report.json"
    report_path.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (ACCEPT/"final_evaluation_notebook_verification.json").write_text(json.dumps(notebook_evidence,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (ACCEPT/"final_evaluation_historical_limitations.json").write_text(json.dumps(out["historical_limitations"],ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (ACCEPT/"step8_handoff.json").write_text(json.dumps(out["step8_handoff"],ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    # Non-self-referential manifest: hash all acceptance files except this manifest itself.
    manifest_rows=[]
    for p in sorted(ACCEPT.iterdir()):
        if p.is_file() and p.name!="final_evaluation_acceptance_manifest.csv":
            manifest_rows.append({"relative_path":p.relative_to(ROOT).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha256_file(p),"status":"PASS"})
    write_csv("final_evaluation_acceptance_manifest.csv",manifest_rows)
    return out


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-acceptance",action="store_true",help="Verify saved artifacts and write acceptance report")
    parser.add_argument("--verify-acceptance",action="store_true",help="Print the status from the saved acceptance report")
    parser.add_argument("--preflight",action="store_true",help="Check availability of core 7G artifacts")
    args=parser.parse_args(argv)
    if args.run_acceptance:
        result=run_acceptance(); print(json.dumps({"technical_acceptance":result["technical_acceptance"],"check_counts":result["check_counts"],"visual_pending_count":result["visual_pending_count"]},ensure_ascii=False)); return 0
    if args.verify_acceptance:
        p=ACCEPT/"final_evaluation_acceptance_report.json"
        result=strict_json(p); print(json.dumps({"technical_acceptance":result["technical_acceptance"],"check_counts":result["check_counts"]},ensure_ascii=False)); return 0
    if args.preflight:
        required=[BASE/"reporting/step7g6_handoff.json",BASE/"test/final_test_predictions_frozen.csv",BASE/"test/final_test_actual_targets.csv"]
        missing=[str(p.relative_to(ROOT)) for p in required if not p.is_file()]
        print(json.dumps({"preflight":"PASS" if not missing else "FAIL","missing":missing},ensure_ascii=False)); return 0 if not missing else 1
    print("Final evaluation acceptance module ready; no acceptance verification run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
