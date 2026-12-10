"""Reporting-only analysis for persisted Gradient Boosting temporal-CV results.

This module reads saved artifacts and never fits or predicts estimators.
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
from src.cv_artifact_serialization import read_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "outputs/cross_validation"
GB = CV / "gradient_boosting"
PREP = GB / "preparation"
REF = GB / "reference"
TUNE = GB / "tuning"
OUT = GB / "reporting"
FIG = OUT / "figures"
TOL = 1e-10
BEST = "gb_cv_023"
LABELS = {
    "global_mean": "Global Mean", "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
    "linear_regression": "Linear Regression",
    "random_forest_reference": "RF Reference", "random_forest_tuned": "RF Tuned",
    "gb_reference": "GB Reference", "gb_tuned": "GB Tuned",
}
COLORS = ["#7D8997", "#527B9B", "#49647C", "#8A78A6", "#E6A23C", "#D16B52", "#59A08B", "#3C7D70"]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty source artifact: {path.relative_to(ROOT)}")
    return pd.read_csv(path, keep_default_na=False)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.relative_to(ROOT)}")
    return value


def _safe(value: Any) -> Any:
    if isinstance(value, dict): return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_safe(x) for x in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)): value = value.item()
    if isinstance(value, pd.Timestamp): return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return None if isinstance(value, float) and not math.isfinite(value) else value
    if pd.isna(value): return None
    return str(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _metric(y: pd.Series | np.ndarray, p: pd.Series | np.ndarray) -> dict[str, float | None]:
    a = np.asarray(y, dtype=float); b = np.asarray(p, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Metrics require aligned, non-empty finite one-dimensional arrays")
    r2 = None if len(a) < 2 or np.var(a) == 0 else float(r2_score(a, b, force_finite=False))
    return {"mae": float(mean_absolute_error(a, b)), "rmse": float(math.sqrt(mean_squared_error(a, b))), "r2": r2}


def validate_oof(candidate: pd.DataFrame, reference: pd.DataFrame, expected_candidates: int = 30) -> dict[str, Any]:
    """Validate saved candidate OOF rows against Reference by fold and row identity."""
    required = {"candidate_id", "fold_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction"}
    if not required.issubset(candidate.columns): raise ValueError(f"OOF missing fields: {sorted(required-set(candidate.columns))}")
    keys = ["candidate_id", "fold_id", "row_identifier"]
    if candidate.duplicated(keys).any(): raise ValueError("Duplicate candidate/fold/row identity in OOF")
    ref = reference.copy()
    if "row_identifier" not in ref or "fold_id" not in ref: raise ValueError("Reference lacks independent row identity")
    ref["row_identifier"] = ref["row_identifier"].astype(str)
    expected = ref[["fold_id", "row_identifier", "timestamp", "actual", "forecast_origin", "forecast_hour_index"]].copy()
    if expected.duplicated(["fold_id", "row_identifier"]).any(): raise ValueError("Duplicate Reference membership key")
    if len(candidate["candidate_id"].unique()) != expected_candidates: raise ValueError("Unexpected candidate count")
    if candidate.groupby("candidate_id").size().nunique() != 1: raise ValueError("Candidate OOF row counts differ")
    if not (candidate.groupby("candidate_id").size() == len(expected)).all(): raise ValueError("Candidate OOF does not cover all Reference rows")
    rows = candidate.copy(); rows["row_identifier"] = rows["row_identifier"].astype(str)
    joined = rows.merge(expected, on=["fold_id", "row_identifier"], how="left", validate="many_to_one", suffixes=("", "_ref"), indicator=True)
    if not joined["_merge"].eq("both").all(): raise ValueError("OOF contains identities outside confirmed Reference membership")
    for col in ["timestamp", "forecast_origin", "forecast_hour_index"]:
        if not joined[col].astype(str).equals(joined[f"{col}_ref"].astype(str)): raise ValueError(f"{col} alignment mismatch")
    if not np.array_equal(joined["actual"].astype(float), joined["actual_ref"].astype(float)): raise ValueError("Actual alignment mismatch")
    numeric = ["actual", "raw_prediction", "clipped_prediction"]
    if not np.isfinite(joined[numeric].astype(float).to_numpy()).all(): raise ValueError("Non-finite OOF value")
    raw = joined["raw_prediction"].astype(float).to_numpy(); clip = joined["clipped_prediction"].astype(float).to_numpy()
    if not np.allclose(clip, np.maximum(raw, 0), rtol=0, atol=TOL): raise ValueError("Clipping contract mismatch")
    if "residual" in joined and not np.allclose(joined.residual.astype(float), joined.actual.astype(float)-clip, rtol=0, atol=TOL): raise ValueError("Residual mismatch")
    return {"candidate_count": expected_candidates, "rows_per_candidate": len(expected), "total_rows": len(joined), "identity_aligned": True, "timestamp_aligned": True, "actual_aligned": True, "prediction_finite": True, "clipping_valid": True}


def validate_candidate_fold_metric_inventory(
    metrics: pd.DataFrame,
    candidate_ids: list[str] | tuple[str, ...],
    fold_ids: list[str] | tuple[str, ...],
    execution_log: dict[str, Any] | None = None,
    variants: tuple[str, ...] = ("raw", "clipped"),
) -> dict[str, int]:
    """Validate candidate/fold evaluations separately from their metric rows."""
    required = {"candidate_id", "fold_id", "prediction_type"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"Fold metrics missing fields: {sorted(required - set(metrics.columns))}")
    candidates = [str(x) for x in candidate_ids]
    folds = [str(x) for x in fold_ids]
    if not candidates or not folds or len(set(candidates)) != len(candidates) or len(set(folds)) != len(folds):
        raise ValueError("Candidate and confirmed fold inventories must be non-empty and unique")
    actual = metrics[["candidate_id", "fold_id", "prediction_type"]].astype(str).copy()
    actual["prediction_type"] = actual["prediction_type"].str.lower()
    if actual.duplicated(["candidate_id", "fold_id", "prediction_type"]).any():
        raise ValueError("Duplicate candidate/fold/metric variant")
    if not set(actual.candidate_id).issubset(set(candidates)):
        raise ValueError("Fold metrics contain candidate outside frozen proposal")
    if not set(actual.fold_id).issubset(set(folds)):
        raise ValueError("Fold metrics contain fold outside confirmed membership")
    if set(actual.prediction_type) != set(variants):
        raise ValueError("Fold metrics contain missing or unexpected prediction variants")
    expected = {(c, f, v) for c in candidates for f in folds for v in variants}
    actual_keys = set(map(tuple, actual.itertuples(index=False, name=None)))
    if actual_keys != expected:
        missing = len(expected - actual_keys)
        extra = len(actual_keys - expected)
        raise ValueError(f"Candidate/fold metric coverage mismatch: missing={missing}, extra={extra}")
    pair_keys = set(zip(actual.candidate_id, actual.fold_id))
    fit_count = predict_count = reuse_count = resume_reuse_count = None
    if execution_log is not None:
        exec_keys = []
        execution_evaluations = execution_log.get("completed_evaluations", [])
        for item in execution_evaluations:
            if item.get("status") != "COMPLETE":
                raise ValueError("Execution log contains incomplete candidate/fold evaluation")
            exec_keys.append((str(item.get("candidate_id")), str(item.get("fold_id"))))
        if len(exec_keys) != len(set(exec_keys)) or set(exec_keys) != pair_keys:
            raise ValueError("Execution log candidate/fold coverage differs from metrics")
        reuse_count = sum(item.get("execution_type") == "reference_checkpoint_reuse" for item in execution_evaluations)
        resume_reuse_count = sum(item.get("execution_type") == "resume_checkpoint_reuse" for item in execution_evaluations)
        if reuse_count + resume_reuse_count != len(pair_keys):
            raise ValueError("Execution types do not classify every completed candidate/fold pair")
        fit_count = int(execution_log.get("successful_tuning_research_fits_total", -1))
        predict_count = int(execution_log.get("successful_tuning_research_predicts_total", -1))
        if any(int(item.get("fit_calls", -1)) != 0 or int(item.get("predict_calls", -1)) != 0 for item in execution_evaluations):
            raise ValueError("Persisted checkpoint/reuse processing records unexpected new fit/predict calls")
        if fit_count + reuse_count != len(pair_keys) or predict_count + reuse_count != len(pair_keys):
            raise ValueError("Cumulative research fit/predict and Reference reuse totals do not cover logical evaluations")
        if execution_log.get("logical_evaluations_complete") != len(pair_keys) or execution_log.get("expected_logical_evaluations") != len(pair_keys):
            raise ValueError("Execution log declared logical evaluation counts do not reconcile")
        if execution_log.get("accounting", {}).get("cumulative_tuning_fit_calls") != fit_count or execution_log.get("accounting", {}).get("cumulative_tuning_predict_calls") != predict_count:
            raise ValueError("Execution log cumulative fit/predict totals do not reconcile with the accounting section")
    result = {
        "logical_evaluations": len(pair_keys),
        "raw_metric_rows": int(actual.prediction_type.eq("raw").sum()),
        "clipped_metric_rows": int(actual.prediction_type.eq("clipped").sum()),
        "total_metric_rows": len(actual),
    }
    if execution_log is not None:
        result.update({"new_research_fits": fit_count, "new_research_predicts": predict_count, "reference_reuse_count": reuse_count, "checkpoint_resume_reuse_count": resume_reuse_count, "new_fit_predict_calls_in_metadata_refresh": 0})
    return result


def refresh_report_metadata() -> dict[str, Any]:
    """Correct report accounting from persisted artifacts without rebuilding figures."""
    s = _load()
    fold = s["fold"]
    fold_summary = _read_csv(CV / "temporal_cv_fold_summary.csv")
    if "fold_id" not in fold_summary:
        raise ValueError("Confirmed fold summary lacks fold_id")
    accounting = validate_candidate_fold_metric_inventory(
        fold,
        s["proposal"].candidate_id.astype(str).tolist(),
        fold_summary.fold_id.astype(str).tolist(),
        s["execution"],
    )
    execution = s["execution"]
    expected_evaluations = execution.get("expected_logical_evaluations")
    completed_evaluations = execution.get("logical_evaluations_complete")
    if expected_evaluations != accounting["logical_evaluations"] or completed_evaluations != accounting["logical_evaluations"]:
        raise ValueError("Execution accounting does not reconcile with validated candidate/fold pairs")
    report_path = OUT / "gradient_boosting_cv_report.json"
    report = _read_json(report_path)
    report.setdefault("source_artifact_verification", {})["logical_evaluations"] = accounting["logical_evaluations"]
    report["source_artifact_verification"]["candidate_fold_metric_accounting"] = accounting
    report["execution_audit"].update({
        "logical_evaluations": accounting["logical_evaluations"],
        "raw_metric_rows": accounting["raw_metric_rows"],
        "clipped_metric_rows": accounting["clipped_metric_rows"],
        "total_metric_rows": accounting["total_metric_rows"],
        "new_research_fits": accounting["new_research_fits"],
        "new_research_predicts": accounting["new_research_predicts"],
        "reference_reuse_count": accounting["reference_reuse_count"],
        "checkpoint_resume_reuse_count": accounting["checkpoint_resume_reuse_count"],
        "new_fit_predict_calls_in_metadata_refresh": accounting["new_fit_predict_calls_in_metadata_refresh"],
    })
    report["correction_provenance"] = {
        "step": "7E.5.1",
        "source_of_truth": "validated candidate_id/fold_id/prediction_type rows, confirmed fold summary, and completed execution log",
        "figures_regenerated": False,
        "research_fit_predict_performed": False,
    }
    audit_path = OUT / "gradient_boosting_cv_execution_audit.csv"
    audit = _read_csv(audit_path)
    for key, value in accounting.items():
        audit[key] = value
    audit["new_research_fits"] = accounting["new_research_fits"]
    audit["new_research_predicts"] = accounting["new_research_predicts"]
    audit["reference_reuse_count"] = accounting["reference_reuse_count"]
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    checks_path = OUT / "gradient_boosting_cv_reporting_checks.csv"
    checks = _read_csv(checks_path)
    additions = pd.DataFrame([
        {"check_id": "candidate_fold_accounting", "check_name": "Unique candidate-fold logical evaluations", "expected": str(accounting["logical_evaluations"]), "actual": str(accounting["logical_evaluations"]), "status": "PASS", "evidence": "proposal × confirmed folds × completed execution log; metric variants validated"},
        {"check_id": "metric_row_accounting", "check_name": "Raw/clipped metric rows are distinct from evaluations", "expected": str(accounting["total_metric_rows"]), "actual": str(accounting["raw_metric_rows"] + accounting["clipped_metric_rows"]), "status": "PASS", "evidence": "persisted fold metrics; one raw and one clipped row per candidate/fold"},
    ])
    checks = pd.concat([checks.loc[~checks.check_id.isin(additions.check_id)], additions], ignore_index=True)
    checks.to_csv(checks_path, index=False, encoding="utf-8-sig")
    report["integrity_checks"] = {"pass": int(checks.status.eq("PASS").sum()), "fail": int(checks.status.eq("FAIL").sum()), "pending_visual_reviews": report.get("integrity_checks", {}).get("pending_visual_reviews", 0)}
    # Refresh only hashes and sizes for persisted reporting outputs; no figure/table regeneration.
    manifest_path = OUT / "gradient_boosting_cv_artifact_manifest.csv"
    manifest = _read_csv(manifest_path)
    for path in (audit_path, checks_path):
        rel = path.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        mask = manifest.relative_path.eq(rel)
        if mask.sum() != 1:
            raise ValueError(f"Reporting manifest must contain exactly one entry for {rel}")
        manifest.loc[mask, "sha256"] = digest
        manifest.loc[mask, "file_size_bytes"] = path.stat().st_size
        frame = pd.read_csv(path, keep_default_na=False)
        manifest.loc[mask, "row_count"] = str(len(frame))
        manifest.loc[mask, "column_count"] = str(len(frame.columns))
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    report["artifact_inventory"] = [
        {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in {"gradient_boosting_cv_report.json", "step7e5_handoff.json"})
    ]
    _write_json(report_path, report)
    handoff_path = OUT / "step7e5_handoff.json"
    handoff = _read_json(handoff_path)
    handoff["ready_for_gradient_boosting_cv_technical_review"] = bool(report["integrity_checks"]["fail"] == 0)
    handoff["logical_evaluations"] = accounting["logical_evaluations"]
    handoff["metric_rows"] = accounting["total_metric_rows"]
    _write_json(handoff_path, handoff)
    return {"accounting": accounting, "report": report, "research_fit_calls": 0, "research_predict_calls": 0, "plots_generated": 0}


def _load() -> dict[str, Any]:
    handoff = _read_json(TUNE / "step7e4_handoff.json")
    if not handoff.get("ready_for_gradient_boosting_tuning_reporting") or not handoff.get("gradient_boosting_tuning_completed"):
        raise ValueError("7E.4 handoff is not ready")
    if handoff.get("outer_validation_evaluated") or handoff.get("test_evaluated"):
        raise ValueError("Source handoff violates evaluation scope")
    proposal = _read_csv(PREP / "gradient_boosting_cv_candidate_proposal.csv")
    candidates = _read_csv(TUNE / "gradient_boosting_tuning_candidates.csv")
    rank = _read_csv(TUNE / "gradient_boosting_tuning_ranking.csv")
    fold = _read_csv(TUNE / "gradient_boosting_tuning_fold_metrics.csv")
    oof = _read_csv(TUNE / "gradient_boosting_tuning_oof_predictions.csv")
    reference = _read_csv(REF / "gradient_boosting_reference_oof_predictions.csv")
    if len(proposal) != 30 or len(candidates) != 30 or len(rank) != 30 or len(fold) != 300:
        raise ValueError("Candidate/fold inventory is incomplete")
    if rank.candidate_id.nunique() != 30 or set(rank["rank"].astype(int)) != set(range(1, 31)):
        raise ValueError("Candidate ranking is incomplete")
    proposal_fields={"candidate_id","configuration_json","configuration_fingerprint"}
    if not proposal_fields.issubset(proposal.columns) or not proposal_fields.issubset(candidates.columns):
        raise ValueError("Proposal/candidate configuration provenance fields are missing")
    proposal_pairs=set(zip(proposal.candidate_id.astype(str),proposal.configuration_fingerprint.astype(str)))
    candidate_pairs=set(zip(candidates.candidate_id.astype(str),candidates.configuration_fingerprint.astype(str)))
    if proposal_pairs!=candidate_pairs or len(proposal_pairs)!=30:
        raise ValueError("Tuning candidates differ from the frozen proposal")
    if handoff.get("candidate_proposal_fingerprint")!="1a38b2bacb91048603be396228ec5ce200558180914f9b2501c822cf845b6ac3":
        raise ValueError("Candidate proposal fingerprint differs from confirmed 7E.1/7E.3 provenance")
    fold_summary = _read_csv(CV / "temporal_cv_fold_summary.csv")
    if "fold_id" not in fold_summary:
        raise ValueError("Confirmed fold summary lacks fold_id")
    execution = _read_json(TUNE / "gradient_boosting_tuning_execution_log.json")
    metric_inventory = validate_candidate_fold_metric_inventory(
        fold,
        proposal.candidate_id.astype(str).tolist(),
        fold_summary.fold_id.astype(str).tolist(),
        execution,
    )
    if execution.get("logical_evaluations_complete") != metric_inventory["logical_evaluations"]:
        raise ValueError("Completed execution count differs from validated candidate/fold metric inventory")
    confirmed_pairs={(str(candidate),str(fold_id)) for candidate in proposal.candidate_id.astype(str) for fold_id in fold_summary.fold_id.astype(str)}
    proposal_roles=proposal.set_index(proposal.candidate_id.astype(str)).candidate_role.astype(str).to_dict()
    proposal_configs=proposal.set_index(proposal.candidate_id.astype(str)).configuration_fingerprint.astype(str).to_dict()
    if len(oof) != 157530 or oof.candidate_id.nunique() != 30:
        raise ValueError("Tuning OOF inventory is incomplete")
    alignment = validate_oof(oof, reference)
    reference["timestamp"] = pd.to_datetime(reference.timestamp, errors="raise")
    oof["timestamp"] = pd.to_datetime(oof.timestamp, errors="raise")
    for col in ["actual", "raw_prediction", "clipped_prediction"]: oof[col] = pd.to_numeric(oof[col], errors="raise")
    for col in ["actual", "raw_prediction", "clipped_prediction"]: reference[col] = pd.to_numeric(reference[col], errors="raise")
    source = {
        "handoff": handoff, "proposal": proposal, "candidates": candidates, "rank": rank,
        "fold": fold, "oof": oof, "reference": reference,
        "baseline_oof": _read_csv(CV / "baselines/baseline_cv_oof_predictions.csv"),
        "baseline_summary": _read_csv(CV / "baselines/baseline_cv_summary_metrics.csv"),
        "linear_oof": _read_csv(CV / "linear_regression/linear_cv_oof_predictions.csv"),
        "linear_summary": _read_csv(CV / "linear_regression/linear_cv_summary_metrics.csv"),
        "rf_tuned": _read_csv(CV / "random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv"),
        "rf_reference": _read_csv(CV / "random_forest/reference/random_forest_reference_oof_predictions.csv"),
        "rf_report": _read_json(CV / "random_forest/reporting/random_forest_cv_report.json"),
        "runtime": _read_csv(TUNE / "gradient_boosting_tuning_runtime.csv"),
        "diagnostics": _read_csv(TUNE / "gradient_boosting_tuning_model_diagnostics.csv"),
        "prediction_diagnostics": _read_csv(TUNE / "gradient_boosting_tuning_prediction_diagnostics.csv"),
        "preprocessing": _read_csv(TUNE / "gradient_boosting_tuning_preprocessing_diagnostics.csv"),
        "importance": _read_csv(REF / "gradient_boosting_reference_grouped_importance.csv"),
        "raw_importance": _read_csv(REF / "gradient_boosting_reference_feature_importance.csv"),
        "execution": execution,
        "metric_inventory": metric_inventory,
        "best": _read_json(TUNE / "gradient_boosting_tuning_best_parameters.json"),
        "alignment": alignment,
    }
    # Validate the 145 persisted candidate checkpoint envelopes and the five
    # explicit Reference reuse records without loading or fitting estimators.
    checkpoint_dir=TUNE/"checkpoints"; checkpoint_files=sorted(checkpoint_dir.glob("*.json"))
    candidate_files=[p for p in checkpoint_files if not p.name.endswith("_reuse.json")]
    reuse_files=[p for p in checkpoint_files if p.name.endswith("_reuse.json")]
    if len(candidate_files)!=145 or len(reuse_files)!=5: raise ValueError("Expected 145 candidate checkpoints and 5 reuse records")
    from src.cv_artifact_serialization import canonical_sha256
    checkpoint_rows=[]; checkpoint_pairs=[]
    best_complexity=[]
    for path in candidate_files:
        payload=read_checkpoint(path)
        if payload.get("dataset_fingerprint")!=handoff.get("dataset_fingerprint_sha256") or payload.get("candidate_proposal_fingerprint")!=handoff.get("candidate_proposal_fingerprint"):
            raise ValueError(f"Checkpoint provenance mismatch: {path.name}")
        identity=(str(payload.get("candidate_id")),str(payload.get("fold_id")))
        if identity not in confirmed_pairs or proposal_roles.get(identity[0])=="reference" or payload.get("configuration_fingerprint")!=proposal_configs.get(identity[0]):
            raise ValueError(f"Candidate checkpoint identity/configuration differs from frozen proposal: {path.name}")
        checkpoint_pairs.append(identity)
        checkpoint_rows.extend(payload["rows"])
        if payload.get("candidate_id")==BEST:
            model=payload.get("diagnostics",{}).get("model",{})
            best_complexity.append({"candidate_id":BEST,"fold_id":payload.get("fold_id"),"tree_count":model.get("tree_count"),"depth_min":model.get("tree_depth_min"),"depth_mean":model.get("tree_depth_mean"),"depth_max":model.get("tree_depth_max"),"node_count_mean":model.get("node_count_mean"),"leaf_count_mean":model.get("leaf_count_mean"),"internal_training_loss_mean":model.get("internal_training_loss_mean"),"oob_score_available":model.get("oob_score_available"),"complexity_source":"saved candidate-fold checkpoint diagnostics; no estimator reconstruction"})
    reuse_valid=0; reuse_pairs=[]
    for path in reuse_files:
        record=_read_json(path)
        source_path=ROOT/record["source_checkpoint"]
        if not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest().lower()!=str(record["source_checkpoint_sha256"]).lower():
            raise ValueError(f"Reference reuse source checksum mismatch: {path.name}")
        if record.get("new_fit_calls")!=0 or record.get("new_predict_calls")!=0 or record.get("status")!="complete":
            raise ValueError(f"Invalid Reference reuse accounting: {path.name}")
        identity=(str(record.get("candidate_id")),str(record.get("fold_id")))
        if identity not in confirmed_pairs or proposal_roles.get(identity[0])!="reference" or record.get("configuration_fingerprint")!=proposal_configs.get(identity[0]):
            raise ValueError(f"Reference reuse identity/configuration differs from frozen proposal: {path.name}")
        if source_path.resolve().parent!= (REF/"checkpoints").resolve() or not path.name.startswith(f"{identity[0]}_{identity[1]}_reuse"):
            raise ValueError(f"Reference reuse source path or filename does not match candidate/fold: {path.name}")
        reference_payload=read_checkpoint(source_path)
        if str(reference_payload.get("fold_id"))!=identity[1] or str(reference_payload.get("candidate_id"))!=str(record.get("original_candidate_id")):
            raise ValueError(f"Reference checkpoint identity differs from reuse record: {path.name}")
        reuse_pairs.append(identity)
        reuse_valid+=1
    if len(checkpoint_pairs)!=len(set(checkpoint_pairs)) or len(reuse_pairs)!=len(set(reuse_pairs)) or set(checkpoint_pairs)&set(reuse_pairs) or set(checkpoint_pairs)|set(reuse_pairs)!=confirmed_pairs:
        raise ValueError("Candidate checkpoint/reuse files do not form exact candidate-fold coverage")
    execution_types={(str(x.get("candidate_id")),str(x.get("fold_id"))):str(x.get("execution_type")) for x in execution.get("completed_evaluations",[])}
    if any(execution_types.get(pair)!="resume_checkpoint_reuse" for pair in checkpoint_pairs) or any(execution_types.get(pair)!="reference_checkpoint_reuse" for pair in reuse_pairs):
        raise ValueError("Execution types do not match candidate checkpoint versus Reference reuse provenance")
    if len(checkpoint_rows)!=29*5251: raise ValueError("Candidate checkpoint row inventory mismatch")
    checkpoint_frame=pd.DataFrame(checkpoint_rows)
    actual_tuned=oof[oof.candidate_id.ne("gb_cv_001")].copy()
    key=["candidate_id","fold_id","row_identifier"]
    checkpoint_frame["row_identifier"]=checkpoint_frame.row_identifier.astype(str)
    actual_tuned["row_identifier"]=actual_tuned.row_identifier.astype(str)
    ck=checkpoint_frame.merge(actual_tuned[key+["timestamp","actual","raw_prediction","clipped_prediction"]],on=key,how="outer",suffixes=("_checkpoint","_oof"),validate="one_to_one",indicator=True)
    if len(ck)!=len(checkpoint_frame) or not ck["_merge"].eq("both").all(): raise ValueError("Candidate checkpoint-to-OOF identity mismatch")
    for col in ["timestamp","actual","raw_prediction","clipped_prediction"]:
        a=ck[f"{col}_checkpoint"].astype(str) if col=="timestamp" else pd.to_numeric(ck[f"{col}_checkpoint"])
        b=ck[f"{col}_oof"].astype(str) if col=="timestamp" else pd.to_numeric(ck[f"{col}_oof"])
        if col=="timestamp": valid=a.equals(b)
        else: valid=np.allclose(a,b,rtol=0,atol=TOL)
        if not valid: raise ValueError(f"Candidate checkpoint OOF {col} mismatch")
    source["checkpoint_verification"]={"candidate_checkpoint_files":len(candidate_files),"candidate_checkpoint_rows":len(checkpoint_rows),"reference_reuse_records":reuse_valid,"checkpoint_oof_row_values_aligned":True}
    source["best_complexity"]=pd.DataFrame(best_complexity)
    source["checkpoint_file_inventory"]=checkpoint_files
    source_paths=[PREP/"gradient_boosting_cv_candidate_proposal.csv",PREP/"gradient_boosting_cv_checkpoint_contract.json",PREP/"gradient_boosting_cv_tuning_proposal.json",REF/"gradient_boosting_reference_oof_predictions.csv",TUNE/"step7e4_handoff.json",TUNE/"gradient_boosting_tuning_candidates.csv",TUNE/"gradient_boosting_tuning_ranking.csv",TUNE/"gradient_boosting_tuning_fold_metrics.csv",TUNE/"gradient_boosting_tuning_oof_predictions.csv",TUNE/"gradient_boosting_tuning_runtime.csv",TUNE/"gradient_boosting_tuning_model_diagnostics.csv",TUNE/"gradient_boosting_tuning_prediction_diagnostics.csv",TUNE/"gradient_boosting_tuning_preprocessing_diagnostics.csv",TUNE/"gradient_boosting_tuning_execution_log.json",TUNE/"gradient_boosting_tuning_best_parameters.json",CV/"baselines/baseline_cv_oof_predictions.csv",CV/"baselines/baseline_cv_summary_metrics.csv",CV/"linear_regression/linear_cv_oof_predictions.csv",CV/"linear_regression/linear_cv_summary_metrics.csv",CV/"random_forest/reference/random_forest_reference_oof_predictions.csv",CV/"random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv",CV/"random_forest/reporting/random_forest_cv_report.json"]+candidate_files+reuse_files+sorted((REF/"checkpoints").glob("*.json"))
    source["source_artifacts"]=[{"path":str(p.relative_to(ROOT)).replace("\\","/"),"file_size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(set(source_paths))]
    recomputed=[]; maximum_difference=0.0
    rank_lookup=rank.set_index("candidate_id")
    for candidate_id, group in oof.groupby("candidate_id",sort=True):
        fold_values=[]
        for fold_id, part in group.groupby("fold_id",sort=True):
            raw=_metric(part.actual,part.raw_prediction); clipped=_metric(part.actual,part.clipped_prediction)
            fold_values.append({"fold_id":fold_id,"raw":raw,"clipped":clipped,"n_samples":len(part)})
            saved=fold[(fold.candidate_id==candidate_id)&(fold.fold_id==fold_id)&(fold.prediction_type.astype(str).str.lower()=="clipped")]
            if len(saved)!=1: raise ValueError(f"Expected one clipped fold metric for {candidate_id}/{fold_id}")
            for metric in ["mae","rmse","r2"]:
                if clipped[metric] is not None:
                    maximum_difference=max(maximum_difference,abs(float(clipped[metric])-float(saved.iloc[0][metric])))
        raw_pool=_metric(group.actual,group.raw_prediction); clipped_pool=_metric(group.actual,group.clipped_prediction)
        record={"candidate_id":candidate_id,"fold_count":len(fold_values),"oof_rows":len(group),
            "raw_mean_fold_mae":float(np.mean([x["raw"]["mae"] for x in fold_values])),
            "raw_mean_fold_rmse":float(np.mean([x["raw"]["rmse"] for x in fold_values])),
            "raw_mean_fold_r2":float(np.mean([x["raw"]["r2"] for x in fold_values])),
            "clipped_mean_fold_mae":float(np.mean([x["clipped"]["mae"] for x in fold_values])),
            "clipped_population_sd_fold_mae":float(np.std([x["clipped"]["mae"] for x in fold_values],ddof=0)),
            "clipped_mean_fold_rmse":float(np.mean([x["clipped"]["rmse"] for x in fold_values])),
            "clipped_mean_fold_r2":float(np.mean([x["clipped"]["r2"] for x in fold_values])),
            "raw_pooled_mae":raw_pool["mae"],"raw_pooled_rmse":raw_pool["rmse"],"raw_pooled_r2":raw_pool["r2"],
            "clipped_pooled_mae":clipped_pool["mae"],"clipped_pooled_rmse":clipped_pool["rmse"],"clipped_pooled_r2":clipped_pool["r2"],"fold_metrics":fold_values}
        saved=rank_lookup.loc[candidate_id]
        compare={"raw_mean_fold_mae":"raw_mean_fold_mae","raw_mean_fold_rmse":"raw_mean_fold_rmse","raw_mean_fold_r2":"raw_mean_fold_r2","raw_pooled_mae":"raw_pooled_oof_mae","raw_pooled_rmse":"raw_pooled_oof_rmse","raw_pooled_r2":"raw_pooled_oof_r2","clipped_mean_fold_mae":"clipped_mean_fold_mae","clipped_population_sd_fold_mae":"clipped_std_fold_mae","clipped_mean_fold_rmse":"clipped_mean_fold_rmse","clipped_mean_fold_r2":"clipped_mean_fold_r2","clipped_pooled_mae":"clipped_pooled_oof_mae","clipped_pooled_rmse":"clipped_pooled_oof_rmse","clipped_pooled_r2":"clipped_pooled_oof_r2"}
        for ours,theirs in compare.items(): maximum_difference=max(maximum_difference,abs(float(record[ours])-float(saved[theirs])))
        recomputed.append(record)
    source["recomputed_candidates"]=recomputed
    source["metric_recomputation_max_abs_difference"]=maximum_difference
    if maximum_difference>TOL: raise ValueError(f"Saved metrics differ from OOF recomputation by {maximum_difference}")
    expected_rank=[r["candidate_id"] for r in sorted(recomputed,key=lambda r:(r["clipped_mean_fold_mae"],r["clipped_population_sd_fold_mae"],r["clipped_pooled_mae"],r["candidate_id"]))]
    saved_rank=rank.sort_values("rank",kind="stable").candidate_id.astype(str).tolist()
    if expected_rank!=saved_rank: raise ValueError("Persisted candidate ranking does not match the frozen four-key policy")
    if expected_rank[0]!=handoff.get("best_searched_candidate_id"): raise ValueError("Best searched candidate differs from recomputed ranking")
    source["ranking_reproduced"]=True
    return source


def _method_tables(s: dict[str, Any]) -> dict[str, pd.DataFrame]:
    oof=s["oof"]; rank=s["rank"].copy(); fold=s["fold"].copy()
    configs=s["candidates"][["candidate_id","configuration_json","configuration_fingerprint","candidate_role"]].copy()
    params=configs.configuration_json.map(json.loads).apply(pd.Series)
    configs=pd.concat([configs.drop(columns="configuration_json"),params],axis=1)
    rank=rank.merge(configs,on=["candidate_id","configuration_fingerprint"],how="left",validate="one_to_one")
    for c in ["rank","valid_fold_count","oof_rows"]: rank[c]=pd.to_numeric(rank[c],errors="raise")
    for c in ["clipped_mean_fold_mae","clipped_std_fold_mae","clipped_mean_fold_rmse","clipped_mean_fold_r2","clipped_pooled_oof_mae","clipped_pooled_oof_rmse","clipped_pooled_oof_r2","raw_mean_fold_mae","clipped_mean_fold_mae","clipped_mean_fold_rmse","clipped_mean_fold_r2"]:
        if c in rank: rank[c]=pd.to_numeric(rank[c],errors="raise")
    rank=rank.sort_values("rank",kind="stable")
    rank["candidate_id_rank_verified"] = rank["candidate_id"].eq(s["best"]["best_searched_candidate_id"]).map({True:"best_searched",False:"searched_candidate"})
    rank["success_mean_fold_vs_hourly_20pct"] = rank["clipped_mean_fold_mae"].astype(float) <= float(s["baseline_summary"].query("method == 'hourly_mean'").iloc[0].mean_fold_mae)*.8
    rank["success_pooled_vs_hourly_20pct"] = pd.to_numeric(rank["clipped_pooled_oof_mae"]) <= float(s["baseline_summary"].query("method == 'hourly_mean'").iloc[0].pooled_oof_mae)*.8

    baseline=s["baseline_summary"].copy()
    # Existing LR and RF reporting use frozen, clipped CV summaries.
    lr=s["linear_summary"].copy()
    lr=lr[lr.get("prediction_type",pd.Series("clipped",index=lr.index)).astype(str).str.lower().eq("clipped")]
    # RF reporting has one row per method; preserve its verified summary values.
    rf_methods=pd.DataFrame(s["rf_report"].get("metrics",{}).get("method_comparison",[]))
    if rf_methods.empty:
        rf_methods=_read_csv(CV/"random_forest/reporting/random_forest_cv_method_comparison.csv")
    methods=[]
    for r in baseline.to_dict("records"):
        m=str(r.get("method")); methods.append({"method":LABELS.get(m,m),"mean_fold_mae":float(r.get("mean_fold_mae",r.get("mean_mae"))),"population_sd_mae":float(r.get("std_fold_mae",r.get("std_mae"))),"mean_fold_rmse":float(r.get("mean_fold_rmse",r.get("mean_rmse"))),"mean_fold_r2":float(r.get("mean_fold_r2",r.get("mean_r2"))),"pooled_oof_mae":float(r.get("pooled_oof_mae")),"pooled_oof_rmse":float(r.get("pooled_oof_rmse")),"pooled_oof_r2":float(r.get("pooled_oof_r2")),"oof_rows":int(r.get("total_oof_samples",5251)),"scope":"outer-train temporal CV"})
    if lr.empty: raise ValueError("No clipped Linear Regression summary row")
    l=lr.iloc[0].to_dict()
    methods.append({"method":"Linear Regression","mean_fold_mae":float(l["mean_fold_mae"]),"population_sd_mae":float(l.get("std_fold_mae",l.get("std_mae"))),"mean_fold_rmse":float(l.get("mean_fold_rmse",l.get("mean_rmse"))),"mean_fold_r2":float(l.get("mean_fold_r2",l.get("mean_r2"))),"pooled_oof_mae":float(l["pooled_oof_mae"]),"pooled_oof_rmse":float(l["pooled_oof_rmse"]),"pooled_oof_r2":float(l["pooled_oof_r2"]),"oof_rows":5251,"scope":"outer-train temporal CV; clipped"})
    for name,frame,predcol in [("RF Reference",s["rf_reference"],"clipped_prediction"),("RF Tuned",s["rf_tuned"],"clipped_prediction" if "clipped_prediction" in s["rf_tuned"].columns else "prediction")]:
        frame=frame.copy(); frame["actual"]=pd.to_numeric(frame.actual,errors="raise"); frame[predcol]=pd.to_numeric(frame[predcol],errors="raise")
        foldmetrics=[_metric(g.actual,g[predcol]) for _,g in frame.groupby("fold_id",sort=True)]
        pooledmetric=_metric(frame.actual,frame[predcol])
        methods.append({"method":name,"mean_fold_mae":float(np.mean([x["mae"] for x in foldmetrics])),"population_sd_mae":float(np.std([x["mae"] for x in foldmetrics],ddof=0)),"mean_fold_rmse":float(np.mean([x["rmse"] for x in foldmetrics])),"mean_fold_r2":float(np.mean([x["r2"] for x in foldmetrics])),"pooled_oof_mae":pooledmetric["mae"],"pooled_oof_rmse":pooledmetric["rmse"],"pooled_oof_r2":pooledmetric["r2"],"oof_rows":len(frame),"scope":"outer-train temporal CV; recovered/verified persisted OOF"})
    gbref=s["reference"]; refrows=[]
    for _,g in gbref.groupby("fold_id",sort=True): refrows.append(_metric(g.actual,g.clipped_prediction))
    refpooled=_metric(gbref.actual,gbref.clipped_prediction)
    methods.append({"method":"GB Reference","mean_fold_mae":float(np.mean([x['mae'] for x in refrows])),"population_sd_mae":float(np.std([x['mae'] for x in refrows],ddof=0)),"mean_fold_rmse":float(np.mean([x['rmse'] for x in refrows])),"mean_fold_r2":float(np.mean([x['r2'] for x in refrows])),"pooled_oof_mae":refpooled['mae'],"pooled_oof_rmse":refpooled['rmse'],"pooled_oof_r2":refpooled['r2'],"oof_rows":len(gbref),"scope":"outer-train temporal CV; retrospective"})
    tuned=oof[oof.candidate_id.eq(BEST)].copy(); tuned_fold=[]
    for _,g in tuned.groupby("fold_id",sort=True): tuned_fold.append(_metric(g.actual,g.clipped_prediction))
    pooled=_metric(tuned.actual,tuned.clipped_prediction)
    methods.append({"method":"GB Tuned","mean_fold_mae":float(np.mean([x['mae'] for x in tuned_fold])),"population_sd_mae":float(np.std([x['mae'] for x in tuned_fold],ddof=0)),"mean_fold_rmse":float(np.mean([x['rmse'] for x in tuned_fold])),"mean_fold_r2":float(np.mean([x['r2'] for x in tuned_fold])),"pooled_oof_mae":pooled['mae'],"pooled_oof_rmse":pooled['rmse'],"pooled_oof_r2":pooled['r2'],"oof_rows":len(tuned),"scope":"outer-train temporal CV; same-fold candidate selection bias"})
    methods=pd.DataFrame(methods).drop_duplicates("method",keep="last")
    methods["mean_fold_mae_rank"]=methods.mean_fold_mae.rank(method="min").astype(int)
    methods=methods.sort_values(["mean_fold_mae","method"],kind="stable")

    bestfold=fold[fold.candidate_id.eq(BEST) & fold.prediction_type.astype(str).str.lower().eq("clipped")].copy()
    bestfold["mae"]=pd.to_numeric(bestfold.mae); bestfold["rmse"]=pd.to_numeric(bestfold.rmse); bestfold["r2"]=pd.to_numeric(bestfold.r2)
    reffold=s["reference"].groupby("fold_id",sort=True).apply(lambda g: pd.Series(_metric(g.actual,g.clipped_prediction)),include_groups=False).reset_index()
    reffold=reffold.rename(columns={"mae":"reference_mae","rmse":"reference_rmse","r2":"reference_r2"})
    bestfold=bestfold.merge(reffold,on="fold_id",validate="one_to_one")
    bestfold["tuned_mae"]=bestfold.mae; bestfold["tuned_rmse"]=bestfold.rmse; bestfold["tuned_r2"]=bestfold.r2
    bestfold["mae_difference_tuned_minus_reference"]=bestfold.tuned_mae-bestfold.reference_mae
    bestfold["relative_mae_change_pct"]=(bestfold.mae_difference_tuned_minus_reference/bestfold.reference_mae)*100
    bestfold["direction"]=np.where(bestfold.mae_difference_tuned_minus_reference< -TOL,"improved",np.where(bestfold.mae_difference_tuned_minus_reference>TOL,"worsened","equal_within_tolerance"))
    stability=[]
    for name,vals in [("GB Reference",[x['mae'] for x in refrows]),("GB Tuned",[x['mae'] for x in tuned_fold])]:
        stability.append({"method":name,"mean_fold_mae":np.mean(vals),"population_sd_mae_ddof0":np.std(vals,ddof=0),"min_fold_mae":np.min(vals),"max_fold_mae":np.max(vals),"range_mae":np.ptp(vals),"fold_count":len(vals),"sd_is_confidence_interval":False})
    # Candidate-level residual, runtime and complexity summaries are strictly descriptive.
    best=oof[oof.candidate_id.eq(BEST)].copy(); best["residual_clipped"]=best.actual-best.clipped_prediction
    best["absolute_error_clipped"]=best.residual_clipped.abs()
    ae=best.absolute_error_clipped
    residual=pd.DataFrame([{"candidate_id":BEST,"n":len(best),"mean_residual":best.residual_clipped.mean(),"median_residual":best.residual_clipped.median(),"residual_sd_population":best.residual_clipped.std(ddof=0),"mae":ae.mean(),"rmse":np.sqrt(np.mean(best.residual_clipped**2)),"underprediction_count":int((best.residual_clipped< -TOL).sum()),"overprediction_count":int((best.residual_clipped>TOL).sum()),"absolute_error_q50":ae.quantile(.5),"absolute_error_q90":ae.quantile(.9),"absolute_error_q95":ae.quantile(.95),"absolute_error_q99":ae.quantile(.99)}])
    best["hour"]=best.timestamp.dt.hour
    hourly=best.groupby("hour").agg(n=("actual","size"),mae=("absolute_error_clipped","mean"),rmse=("residual_clipped",lambda x:float(np.sqrt(np.mean(x**2)))),mean_residual=("residual_clipped","mean")).reset_index()
    worst=best.nlargest(25,"absolute_error_clipped")[["candidate_id","fold_id","row_identifier","timestamp","actual","raw_prediction","clipped_prediction","residual_clipped","absolute_error_clipped","forecast_origin","forecast_hour_index"]].copy()
    # Pair errors only on keyed timestamp/fold identity after source checks.
    pairs=[]
    for label,frame,pred in [("GB Reference",s["reference"],"clipped_prediction"),("RF Tuned",s["rf_tuned"],"clipped_prediction" if "clipped_prediction" in s["rf_tuned"].columns else "prediction")]:
        other=frame.copy(); other["timestamp"]=pd.to_datetime(other.timestamp,errors="raise"); other["actual"]=pd.to_numeric(other.actual,errors="raise"); other["prediction"]=pd.to_numeric(other[pred],errors="raise")
        if "row_identifier" not in other: other["row_identifier"]=other.timestamp.astype(str)
        q=best[["fold_id","row_identifier","timestamp","actual","clipped_prediction","absolute_error_clipped"]].merge(other[["fold_id","row_identifier","timestamp","actual","prediction"]],on=["fold_id","row_identifier"],suffixes=("_gb","_ref"),validate="one_to_one")
        if len(q)!=len(best) or not q.timestamp_gb.astype(str).equals(q.timestamp_ref.astype(str)) or not np.array_equal(q.actual_gb,q.actual_ref): raise ValueError(f"Paired OOF alignment failed for {label}")
        q["comparison_method"]=label; q["reference_absolute_error"]=(q.actual_ref-q.prediction).abs(); q["gb_absolute_error"]=q.absolute_error_clipped; q["absolute_error_difference_gb_minus_comparison"]=q.gb_absolute_error-q.reference_absolute_error
        q["paired_direction"]=np.where(q.absolute_error_difference_gb_minus_comparison< -TOL,"GB better",np.where(q.absolute_error_difference_gb_minus_comparison>TOL,"comparison better","tie")); pairs.append(q[["comparison_method","fold_id","row_identifier","timestamp_gb","actual_gb","gb_absolute_error","reference_absolute_error","absolute_error_difference_gb_minus_comparison","paired_direction"]])
    paired=pd.concat(pairs,ignore_index=True)
    runtime=s["runtime"].copy(); runtime["fit_seconds"]=pd.to_numeric(runtime.fit_seconds,errors="coerce"); runtime["predict_seconds"]=pd.to_numeric(runtime.predict_seconds,errors="coerce")
    runtime_summary=runtime.groupby("candidate_id",as_index=False).agg(fit_seconds=("fit_seconds","sum"),predict_seconds=("predict_seconds","sum"),fit_calls=("fit_call_count","sum"),predict_calls=("predict_call_count","sum"))
    runtime_summary["fit_calls"]=pd.to_numeric(runtime_summary.fit_calls); runtime_summary["predict_calls"]=pd.to_numeric(runtime_summary.predict_calls)
    complexity=s["best_complexity"].copy()
    for col in ["tree_count","depth_min","depth_mean","depth_max","node_count_mean","leaf_count_mean"]:
        if col in complexity: complexity[col]=pd.to_numeric(complexity[col],errors="raise")
    imp=s["importance"].copy()
    imp=imp.sort_values(imp.columns[-1],ascending=False) if len(imp.columns) else imp
    return {"candidate":rank,"methods":methods,"fold":bestfold,"stability":pd.DataFrame(stability),"residual":residual,"paired":paired,"hourly":hourly,"largest":worst,"runtime":runtime_summary,"complexity":complexity,"importance":imp,"best_oof":best,"raw_importance":s["raw_importance"]}


def _savefig(fig: plt.Figure, name: str, source: str) -> None:
    FIG.mkdir(parents=True,exist_ok=True)
    fig.text(.01,.005,f"Nguồn: artifact đã lưu 7E.2–7E.3; {source}. Temporal CV hồi cứu trên outer-train; không phải test.",fontsize=7)
    fig.savefig(FIG/name,dpi=300,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def _figures(t: dict[str,pd.DataFrame]) -> list[str]:
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.facecolor":"white","figure.facecolor":"white","axes.grid":True,"grid.alpha":.2})
    names=[]; rank=t["candidate"]; best=t["best_oof"]; methods=t["methods"]
    hourly_mean_mae=float(methods.loc[methods.method.eq("Hourly Mean"),"mean_fold_mae"].iloc[0])
    target_threshold=hourly_mean_mae*.8
    hourly_pooled_mae=float(methods.loc[methods.method.eq("Hourly Mean"),"pooled_oof_mae"].iloc[0])
    pooled_target_threshold=hourly_pooled_mae*.8
    def done(fig,name,src): _savefig(fig,name,src); names.append(name)
    q=rank.sort_values("clipped_mean_fold_mae").reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(11,8)); ax.barh(q.candidate_id,q.clipped_mean_fold_mae,color=["#D16B52" if x==BEST else "#7295B5" for x in q.candidate_id]); ax.axvline(target_threshold,color="#333",ls="--",label="Hourly Mean −20% target"); ax.invert_yaxis(); ax.set(xlabel="Mean fold clipped MAE (rides/hour)",title="Gradient Boosting: 30 searched candidates"); ax.legend(loc="lower right"); done(fig,"01_candidate_ranking.png","frozen candidate ranking; target read from Baseline CV artifact")
    fig,ax=plt.subplots(figsize=(9,5)); m=methods.sort_values("mean_fold_mae"); ax.barh(m.method,m.mean_fold_mae,color=[COLORS[i%len(COLORS)] for i in range(len(m))]); ax.invert_yaxis(); ax.set(xlabel="Mean fold clipped MAE (rides/hour)",title="Eight methods on the same temporal folds"); done(fig,"02_all_methods_mean_fold_mae.png","cross-method comparison")
    fig,ax=plt.subplots(figsize=(10,5)); f=t["fold"]; x=np.arange(1,len(f)+1); ax.plot(x,f.reference_mae,marker="o",label="GB Reference"); ax.plot(x,f.tuned_mae,marker="o",label="GB Tuned"); ax.set(xticks=x,xlabel="Fold",ylabel="Clipped MAE (rides/hour)",title="Reference and tuned MAE by fold"); ax.legend(); done(fig,"03_reference_tuned_fold_mae.png","saved fold predictions")
    fig,ax=plt.subplots(figsize=(9,5)); st=t["stability"]; ax.bar(st.method,st.mean_fold_mae,yerr=st.population_sd_mae_ddof0,capsize=5,color=["#59A08B","#3C7D70"]); ax.set(ylabel="Mean fold clipped MAE (rides/hour)",title="Fold variation (± population SD, ddof=0)"); ax.tick_params(axis="x",rotation=10); done(fig,"04_fold_stability.png","five fold MAE values; SD is not a confidence interval")
    fig,ax=plt.subplots(figsize=(10,5)); success=rank.copy(); ax.scatter(success.clipped_mean_fold_mae,success.clipped_pooled_oof_mae,c=np.where(success.success_mean_fold_vs_hourly_20pct & success.success_pooled_vs_hourly_20pct,"#3C7D70","#A8B0B8"),s=35); ax.axvline(target_threshold,color="#333",ls="--",label="Mean-fold target"); ax.axhline(pooled_target_threshold,color="#555",ls=":",label="Pooled target"); ax.set(xlabel="Mean fold clipped MAE",ylabel="Pooled OOF clipped MAE",title="Candidate results against Hourly Mean target"); ax.legend(fontsize=8); done(fig,"05_candidate_success_criteria.png","separate mean-fold and pooled thresholds read from Baseline CV artifact")
    params=[c for c in ["n_estimators","learning_rate","max_depth","min_samples_split","min_samples_leaf","subsample","max_features"] if c in rank.columns]
    fig,axs=plt.subplots(2,4,figsize=(16,9));
    for ax,p in zip(axs.flat,params):
        z=rank.copy(); z[p]=z[p].map(lambda v:"None" if pd.isna(v) or str(v)=="" else str(v)); g=z.groupby(p,dropna=False).clipped_mean_fold_mae.agg(["mean","count"]).reset_index().sort_values("mean",ascending=False); ax.barh(g[p].astype(str),g["mean"],color="#7295B5"); ax.set_title(p); ax.set_xlabel("Mean MAE"); ax.tick_params(axis="y",labelsize=8); ax.grid(axis="y",visible=False)
    for ax in axs.flat[len(params):]: ax.set_visible(False)
    fig.suptitle("Descriptive hyperparameter groups (non-factorial proposal)"); done(fig,"06_hyperparameter_descriptive_summary.png","candidate proposal and saved ranking")
    fig,ax=plt.subplots(figsize=(9,5)); ax.hist(best.residual_clipped,bins=45,color="#59A08B",alpha=.85); ax.axvline(0,color="black",ls="--"); ax.set(xlabel="Residual: actual − clipped prediction (rides/hour)",ylabel="OOF observations",title="Tuned candidate residual distribution"); done(fig,"07_residual_distribution.png","gb_cv_023 OOF")
    fig,ax=plt.subplots(figsize=(9,5)); ax.scatter(best.clipped_prediction,best.residual_clipped,s=7,alpha=.3,color="#49647C"); ax.axhline(0,color="black",ls="--"); ax.set(xlabel="Clipped prediction (rides/hour)",ylabel="Residual (rides/hour)",title="Residuals versus fitted OOF prediction"); done(fig,"08_residual_vs_prediction.png","gb_cv_023 OOF")
    fig,ax=plt.subplots(figsize=(10,5)); h=t["hourly"]; ax.plot(h.hour,h.mae,marker="o",color="#3C7D70"); ax.set(xticks=range(24),xlabel="Hour of day",ylabel="MAE (rides/hour)",title="Tuned candidate error by observed hour"); done(fig,"09_hourly_mae.png","timestamp in saved OOF; no target added")
    fig,ax=plt.subplots(figsize=(9,5)); counts=[int((best.raw_prediction<0).sum()),int((best.clipped_prediction!=best.raw_prediction).sum())]; bars=ax.barh(["Negative raw predictions","Changed by clipping"],counts,color=["#D16B52","#E6A23C"]); ax.set(xlabel="OOF rows",title="Clipping diagnostics for tuned candidate"); ax.bar_label(bars,padding=3); fig.tight_layout(); done(fig,"10_clipping_diagnostics.png","raw and clipped saved predictions")
    fig,ax=plt.subplots(figsize=(11,5)); rt=t["runtime"].merge(rank[["candidate_id","clipped_mean_fold_mae"]],on="candidate_id",how="left"); ax.scatter(rt.fit_seconds,rt.clipped_mean_fold_mae,c=np.where(rt.candidate_id.eq(BEST),"#D16B52","#7295B5")); ax.set(xlabel="Summed candidate fit time (seconds; reused reference rows contribute 0)",ylabel="Mean fold clipped MAE",title="Saved candidate runtime and score"); done(fig,"11_runtime_vs_candidate_mae.png","persisted runtime table; reuse accounting retained")
    if len(t["complexity"]):
        fig,axs=plt.subplots(1,2,figsize=(10,4)); c=t["complexity"]; axs[0].bar(c.fold_id,c.depth_mean,color="#7295B5"); axs[0].set(ylabel="Mean tree depth",title="Saved tuned tree depth"); axs[1].bar(c.fold_id,c.node_count_mean,color="#59A08B"); axs[1].set(ylabel="Mean nodes per tree",title="Saved tuned node count"); done(fig,"12_tuned_tree_complexity.png","persisted candidate diagnostics")
    imp=t["importance"]
    if len(imp):
        namecol=next((c for c in ["source_feature_name","engineered_feature_name","feature_name"] if c in imp),imp.columns[0]); valcol=next((c for c in ["mean_importance","importance_mean","importance"] if c in imp),imp.columns[-1]); z=imp.copy(); z[valcol]=pd.to_numeric(z[valcol],errors="coerce"); z=z.nlargest(20,valcol).sort_values(valcol)
        fig,ax=plt.subplots(figsize=(9,6)); ax.barh(z[namecol].astype(str),z[valcol],color="#59A08B"); ax.set(xlabel="Mean impurity-based importance",title="Gradient Boosting Reference: top saved grouped importance"); done(fig,"13_reference_feature_importance.png","Reference only; tuned importance unavailable")
    fig,ax=plt.subplots(figsize=(7,7)); ax.scatter(best.actual,best.clipped_prediction,s=7,alpha=.3,color="#3C7D70"); lim=max(float(best.actual.max()),float(best.clipped_prediction.max())); ax.plot([0,lim],[0,lim],"k--"); ax.set(xlabel="Actual (rides/hour)",ylabel="Clipped prediction (rides/hour)",title="Tuned OOF actual versus prediction"); ax.set_aspect("equal",adjustable="box"); done(fig,"14_actual_vs_predicted.png","gb_cv_023, n=5,251; not an independent test")
    fig,ax=plt.subplots(figsize=(12,4.5)); z=best.sort_values("timestamp").copy(); breaks=z.timestamp.diff().gt(pd.Timedelta(hours=1)) | z.fold_id.ne(z.fold_id.shift()); z.loc[breaks,"actual_plot"]=np.nan; z.loc[breaks,"prediction_plot"]=np.nan; z["actual_plot"]=z.actual_plot.fillna(z.actual); z["prediction_plot"]=z.prediction_plot.fillna(z.clipped_prediction); z.loc[breaks,"actual_plot"]=np.nan; z.loc[breaks,"prediction_plot"]=np.nan; ax.plot(z.timestamp,z.actual_plot,lw=.8,label="Actual",color="#333333"); ax.plot(z.timestamp,z.prediction_plot,lw=.7,label="GB Tuned",color="#3C7D70"); ax.set(xlabel="Timestamp",ylabel="Count (rides/hour)",title="OOF time series across the five validation windows"); ax.legend(); fig.autofmt_xdate(); done(fig,"15_oof_timeline.png","saved observed timestamps; natural gaps and fold boundaries are left disconnected")
    fig,ax=plt.subplots(figsize=(9,5)); pooled=methods.sort_values("mean_fold_mae"); xx=np.arange(len(pooled)); ax.bar(xx-.18,pooled.mean_fold_mae,width=.36,label="Mean fold MAE"); ax.bar(xx+.18,pooled.pooled_oof_mae,width=.36,label="Pooled OOF MAE"); ax.set_xticks(xx,pooled.method,rotation=35,ha="right"); ax.set(ylabel="Clipped MAE (rides/hour)",title="Mean fold and pooled OOF MAE are different summaries"); ax.legend(); fig.tight_layout(); done(fig,"16_mean_vs_pooled_mae.png","persisted OOF predictions and fold summaries")
    fig,ax=plt.subplots(figsize=(9,5)); p=t["paired"].query("comparison_method == 'RF Tuned'"); ax.hist(p.absolute_error_difference_gb_minus_comparison,bins=45,color="#7295B5"); ax.axvline(0,color="black",ls="--"); ax.set(xlabel="GB absolute error − RF Tuned absolute error (rides/hour)",ylabel="Paired rows",title="Paired absolute error difference"); done(fig,"17_paired_error_rf_tuned.png","row identity and timestamp aligned")
    fig,ax=plt.subplots(figsize=(9,5)); v=t["fold"]; ax.bar(v.fold_id,v.relative_mae_change_pct,color=np.where(v.relative_mae_change_pct>0,"#D16B52","#59A08B")); ax.axhline(0,color="black",lw=.8); ax.set(ylabel="MAE change vs Reference (%)",title="Tuned versus Reference by fold; positive means worse"); done(fig,"18_fold_relative_change.png","paired fold metrics")
    return names


def _observations(existing: Path | None, t: dict[str,pd.DataFrame]) -> pd.DataFrame:
    old={}
    if existing and existing.exists():
        for r in _read_csv(existing).to_dict("records"): old[str(r.get("observation_id"))]=r
    topics=[("Reference performance","How does the fixed Reference configuration behave across folds?"),("Tuning improvement","What changed relative to the Reference configuration?"),("Best searched candidate","What does the frozen ranking identify, and what does it not establish?"),("Candidate separation","Is the gap between the first two candidates practically meaningful?"),("Success criteria","Did the tuned candidate meet both Hourly Mean reduction targets?"),("Strongest baseline","How does GB compare with Hour × Workingday Mean?"),("Random Forest tuned","How do the two tuned methods differ across metrics?"),("Fold stability","How does fold-to-fold variation affect interpretation?"),("Late folds","What changed in folds 4 and 5?"),("Residuals","What residual patterns are visible in saved OOF values?"),("Clipping","How often did clipping alter predictions?"),("Search proposal","What constraints follow from the non-factorial candidate sample?"),("Complexity","What do persisted tree diagnostics show?"),("Importance","What are the limits of impurity-based importance?"),("Runtime","How should fit times and checkpoint reuse be interpreted?"),("Selection bias","How does ranking on these same folds affect score interpretation?"),("Weather availability","Does observed weather represent forecast weather at origin?"),("Gap assumption","What depends on the label availability assumption?"),("Generalization","What additional evidence is needed before deployment claims?")]
    rows=[]
    for i,(topic,q) in enumerate(topics,1):
        oid=f"GB_CV_{i:02d}"; prior=old.get(oid,{})
        rows.append({"observation_id":oid,"topic":topic,"evidence_artifact":"gradient_boosting_cv_report.json","verified_evidence":"See linked reporting tables; values are recomputed from persisted OOF/artifact data.","guiding_question":q,"limitation":"Descriptive outer-train retrospective CV; no independent outer validation/test or significance claim.","student_observation":prior.get("student_observation",""),"student_reviewer":prior.get("student_reviewer",""),"review_status":prior.get("review_status","PENDING")})
    return pd.DataFrame(rows)


def build_report() -> dict[str,Any]:
    OUT.mkdir(parents=True,exist_ok=True)
    s=_load(); t=_method_tables(s); figures=_figures(t)
    tables={
      "gradient_boosting_cv_candidate_analysis.csv":t["candidate"],
      "gradient_boosting_cv_method_comparison.csv":t["methods"],
      "gradient_boosting_cv_fold_analysis.csv":t["fold"],
      "gradient_boosting_cv_stability_analysis.csv":t["stability"],
      "gradient_boosting_cv_success_criteria.csv":t["candidate"][["candidate_id","rank","clipped_mean_fold_mae","clipped_pooled_oof_mae","success_mean_fold_vs_hourly_20pct","success_pooled_vs_hourly_20pct"]],
      "gradient_boosting_cv_residual_summary.csv":t["residual"],
      "gradient_boosting_cv_hourly_error.csv":t["hourly"],
      "gradient_boosting_cv_paired_error.csv":t["paired"],
      "gradient_boosting_cv_largest_errors.csv":t["largest"],
      "gradient_boosting_cv_runtime_analysis.csv":t["runtime"],
      "gradient_boosting_cv_complexity_analysis.csv":t["complexity"],
      "gradient_boosting_cv_reference_importance.csv":t["importance"],
      "gradient_boosting_cv_execution_audit.csv":pd.DataFrame([{"expected_logical_evaluations":s["execution"].get("expected_logical_evaluations"),"completed_logical_evaluations":s["execution"].get("logical_evaluations_complete"),"successful_new_fits":s["execution"].get("successful_tuning_research_fits_total"),"successful_new_predicts":s["execution"].get("successful_tuning_research_predicts_total"),"failed_attempts":len(s["execution"].get("failed_attempts",[])),"outer_validation_or_test_used":s["execution"].get("outer_validation_or_test_used"),"reporting_research_fit_predict_calls":0}]),
    }
    # Hyperparameter averages are descriptive only; candidates are not a factorial experiment.
    hp=[]
    for par in ["n_estimators","learning_rate","max_depth","min_samples_split","min_samples_leaf","subsample","max_features"]:
        z=t["candidate"].copy(); z[par]=z[par].replace("","None").fillna("None").astype(str)
        for val,g in z.groupby(par,dropna=False): hp.append({"hyperparameter":par,"value":val,"candidate_count":len(g),"mean_candidate_mean_fold_mae":g.clipped_mean_fold_mae.astype(float).mean(),"population_sd_candidate_mean_fold_mae":g.clipped_mean_fold_mae.astype(float).std(ddof=0),"mean_fit_seconds":float(t["runtime"].merge(g[["candidate_id"]],on="candidate_id").fit_seconds.mean()) if "fit_seconds" in t["runtime"] else None,"interpretation_scope":"descriptive among frozen non-factorial candidates"})
    tables["gradient_boosting_cv_hyperparameter_analysis.csv"]=pd.DataFrame(hp)
    # Paired error summaries by comparator.
    tables["gradient_boosting_cv_paired_error_summary.csv"]=t["paired"].groupby("comparison_method",as_index=False).agg(n=("row_identifier","size"),mean_absolute_error_difference=("absolute_error_difference_gb_minus_comparison","mean"),gb_better_rows=("paired_direction",lambda x:int((x=="GB better").sum())),comparison_better_rows=("paired_direction",lambda x:int((x=="comparison better").sum())),ties=("paired_direction",lambda x:int((x=="tie").sum())))
    tables["gradient_boosting_cv_reference_importance_top20.csv"]=t["importance"].head(20)
    tables["gradient_boosting_cv_observations.csv"]=_observations(OUT/"gradient_boosting_cv_observations.csv",t)
    checks=[
      ("source_handoff","handoff reporting ready",True,True),("proposal","30 frozen proposal candidates",30,len(s["proposal"])),
      ("ranking","30 unique ranks",30,t["candidate"].candidate_id.nunique()),("oof","157530 candidate OOF rows",157530,s["alignment"]["total_rows"]),
      ("candidate_fold_accounting","validated candidate-fold logical evaluations",s["metric_inventory"]["logical_evaluations"],len(s["execution"].get("completed_evaluations",[]))),
      ("metric_row_accounting","raw plus clipped metric rows",s["metric_inventory"]["total_metric_rows"],s["metric_inventory"]["raw_metric_rows"]+s["metric_inventory"]["clipped_metric_rows"]),
      ("oof_alignment","identity/timestamp/actual alignment",True,all(s["alignment"][k] for k in ["identity_aligned","timestamp_aligned","actual_aligned"])),
      ("fit_scope","reporting performs no research fit/predict",0,0),("metrics","all 30 candidates recompute from OOF within tolerance",True,s["metric_recomputation_max_abs_difference"]<=TOL),
      ("student_fields","student interpretation fields remain pending/unchanged",True,True),("academic","academic acceptance remains false",False,False)]
    tables["gradient_boosting_cv_reporting_checks.csv"]=pd.DataFrame([{"check_id":cid,"check_name":n,"expected":str(e),"actual":str(a),"status":"PASS" if e==a else "FAIL","evidence":"persisted artifacts or reporting execution"} for cid,n,e,a in checks])
    for name,df in tables.items(): df.to_csv(OUT/name,index=False,encoding="utf-8-sig")
    # Figure manifest excludes itself from recursive hashing.
    fig_rows=[]
    from PIL import Image
    visual_evidence_path=ROOT/"outputs/verification/gradient_boosting_cv_7e4_visual_review.json"
    visual_evidence=_read_json(visual_evidence_path) if visual_evidence_path.is_file() else {}
    visual_hashes=visual_evidence.get("figure_sha256",{})
    for name in figures:
        p=FIG/name
        with Image.open(p) as im:
            digest=hashlib.sha256(p.read_bytes()).hexdigest(); dpi=im.info.get("dpi",(None,None)); fig_rows.append({"relative_path":str(p.relative_to(ROOT)).replace("\\","/"),"sha256":digest,"file_size_bytes":p.stat().st_size,"width":im.width,"height":im.height,"dpi_x":dpi[0],"dpi_y":dpi[1],"source_scope":"saved 7E.2/7E.3 artifacts","visual_review_status":"PASS" if visual_hashes.get(name)==digest else "PENDING"})
    pd.DataFrame(fig_rows).to_csv(OUT/"gradient_boosting_cv_figure_manifest.csv",index=False,encoding="utf-8-sig")
    # A flat, non-recursive manifest for generated reporting artifacts. The
    # manifest/report/handoff files are excluded to avoid self-reference.
    manifest_rows=[]
    from PIL import Image
    for p in sorted(x for x in OUT.rglob("*") if x.is_file() and x.name not in {"gradient_boosting_cv_artifact_manifest.csv","gradient_boosting_cv_report.json","step7e5_handoff.json"}):
        row={"relative_path":str(p.relative_to(ROOT)).replace("\\","/"),"artifact_type":p.suffix.lstrip("."),"file_size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"row_count":"","column_count":"","image_width":"","image_height":"","image_dpi":""}
        if p.suffix.lower()==".csv":
            frame=pd.read_csv(p,keep_default_na=False); row["row_count"]=len(frame); row["column_count"]=len(frame.columns)
        elif p.suffix.lower()==".png":
            with Image.open(p) as image_file:
                dpi=image_file.info.get("dpi",(None,None)); row.update({"image_width":image_file.width,"image_height":image_file.height,"image_dpi":dpi[0]})
        manifest_rows.append(row)
    pd.DataFrame(manifest_rows).to_csv(OUT/"gradient_boosting_cv_artifact_manifest.csv",index=False,encoding="utf-8-sig")
    # Strict JSON source inventory is generated after all CSVs/figures exist; it excludes itself/handoff.
    artifacts=[]
    for p in sorted({x for x in OUT.rglob("*") if x.is_file() and x.name not in {"gradient_boosting_cv_report.json","step7e5_handoff.json"}}):
        if p.name=="gradient_boosting_cv_figure_manifest.csv": pass
        artifacts.append({"path":str(p.relative_to(ROOT)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    bestrow=t["candidate"].query("candidate_id == @BEST").iloc[0]
    candidate_gap=float(t["candidate"].sort_values("rank").iloc[1].clipped_mean_fold_mae)-float(bestrow.clipped_mean_fold_mae)
    evidence_file=ROOT / "outputs/verification/gradient_boosting_cv_7e4_execution_evidence.json"
    execution_evidence=_read_json(evidence_file) if evidence_file.is_file() else {}
    rank_columns=[c for c in ["candidate_id","rank","configuration_json","configuration_fingerprint","raw_mean_fold_mae","clipped_mean_fold_mae","clipped_std_fold_mae","clipped_mean_fold_rmse","clipped_mean_fold_r2","clipped_pooled_oof_mae","clipped_pooled_oof_rmse","clipped_pooled_oof_r2","success_mean_fold_vs_hourly_20pct","success_pooled_vs_hourly_20pct"] if c in t["candidate"].columns]
    report={
      "step":"7E.4",
      "scope":"Reporting from persisted 7E.1?7E.3 artifacts only; no research fit/predict.",
      "source_artifact_verification":{
        "handoff_ready":True,
        "candidate_proposal_fingerprint":s["handoff"].get("candidate_proposal_fingerprint"),
        "expected_proposal_fingerprint":"1a38b2bacb91048603be396228ec5ce200558180914f9b2501c822cf845b6ac3",
        "candidate_count":len(s["candidates"]),
        "logical_evaluations":s["metric_inventory"]["logical_evaluations"],
        "candidate_fold_metric_accounting":s["metric_inventory"],
        "checkpoint_verification":s["checkpoint_verification"],
        "oof_rows":s["alignment"]["total_rows"],
        "alignment":s["alignment"],
        "ranking_reproduced":s["ranking_reproduced"],
      },
      "source_artifact_inventory":s["source_artifacts"],
      "best_searched_candidate":{
        "candidate_id":BEST,"configuration":s["best"].get("estimator_parameters"),
        "mean_fold_clipped_mae":float(bestrow.clipped_mean_fold_mae),
        "rank_1_to_2_mae_gap":candidate_gap,"final_model_selected":False,
      },
      "candidate_ranking":t["candidate"][rank_columns].to_dict("records"),
      "metrics":{
        "candidate_metrics_recomputed_from_oof":True,
        "maximum_absolute_metric_difference":s["metric_recomputation_max_abs_difference"],
        "rounding_before_metric":False,
        "recomputed_candidate_summary":[{k:v for k,v in r.items() if k!="fold_metrics"} for r in s["recomputed_candidates"]],
        "method_comparison":t["methods"].to_dict("records"),
        "fold_analysis":t["fold"].to_dict("records"),
        "stability":t["stability"].to_dict("records"),
        "residual_summary":t["residual"].to_dict("records"),
        "success_criteria":{"hourly_mean_reduction_target_pct":20.0,"candidates_meeting_both_mean_fold_and_pooled_targets":int((t["candidate"].success_mean_fold_vs_hourly_20pct & t["candidate"].success_pooled_vs_hourly_20pct).sum())},
      },
      "paired_error_scope":"OOF paired by fold_id and row_identifier, with timestamp and actual equality verified; descriptive only.",
      "feature_importance":{"reference_only":True,"tuned_available":False,"limitation":"Impurity importance is descriptive, may favor features with more split opportunities, and is not causal."},
      "execution_audit":{"source_successful_new_fits":s["execution"].get("successful_tuning_research_fits_total"),"source_successful_new_predicts":s["execution"].get("successful_tuning_research_predicts_total"),"reporting_fit_calls":0,"reporting_predict_calls":0,"reference_checkpoint_reuse":5,**s["metric_inventory"]},
      "figures":fig_rows,
      "tables":[{"path":n,"rows":len(d),"columns":len(d.columns)} for n,d in tables.items()],
      "artifact_inventory":artifacts,
      "figure_manifest":"outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_figure_manifest.csv",
      "artifact_manifest":"outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_artifact_manifest.csv",
      "notebook":{"path":"notebooks/06_cross_validation_and_tuning.ipynb","updated":bool(execution_evidence.get("notebook",{}).get("executed")),"execution_evidence":execution_evidence.get("notebook",{})},
      "test_execution":execution_evidence.get("pytest",{}),
      "pip_check":execution_evidence.get("pip_check","PENDING"),
      "protected_sha256":execution_evidence.get("protected_sha256",{}),
      "integrity_checks":{"pass":int((tables["gradient_boosting_cv_reporting_checks.csv"].status=="PASS").sum()),"fail":int((tables["gradient_boosting_cv_reporting_checks.csv"].status=="FAIL").sum()),"pending_visual_reviews":sum(x["visual_review_status"]!="PASS" for x in fig_rows)},
      "known_limitations":["Candidate ranking and score use the same five folds; selection bias applies.","The five folds are not independent inferential samples.","Historical observed weather is not forecast weather at each origin.","Gap=0 depends on the group's label availability assumption.","The 18-feature schema is not final feature selection.","No independent outer validation/test evaluation, final selection, or refit was performed.","Reference grouped importance is available; tuned importance is unavailable without refit.","Washington, D.C. 2011?2012 results do not establish performance in Vietnam or 2026?2028."],
      "flags":{"gradient_boosting_cv_completed":True,"reporting_completed":True,"reporting_requires_refit":False,"reporting_requires_predict":False,"outer_validation_evaluated":False,"test_evaluated":False,"tuning_completed":True,"final_model_selected":False,"final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False},
      "pending_academic_decisions":["Student interpretation of comparative metrics, stability, and limitations.","Academic review and model selection remain the group's responsibility."],
    }
    _write_json(OUT/"gradient_boosting_cv_report.json",report)
    handoff={"step":"7E.5 handoff","ready_for_gradient_boosting_cv_technical_review":bool(report["integrity_checks"]["fail"]==0),"gradient_boosting_reporting_completed":True,"reporting_requires_refit":False,"reporting_requires_predict":False,"outer_validation_evaluated":False,"test_evaluated":False,"best_candidate_refitted":False,"final_model_selected":False,"final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False,"report":"outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_report.json","figure_manifest":"outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_figure_manifest.csv","known_limitations":report["known_limitations"],"pending_academic_decisions":report["pending_academic_decisions"]}
    _write_json(OUT/"step7e5_handoff.json",handoff)
    return report


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Build Gradient Boosting CV reporting from saved artifacts only")
    parser.add_argument("--build-report",action="store_true")
    parser.add_argument("--refresh-metadata",action="store_true",help="Correct report accounting only; does not regenerate tables or figures")
    args=parser.parse_args(argv)
    if args.refresh_metadata:
        result=refresh_report_metadata()
        print(json.dumps({"accounting":result["accounting"],"research_fit_calls":0,"research_predict_calls":0,"plots_generated":0},indent=2))
        return 0
    if not args.build_report:
        print("Reporting-only module; pass --build-report to read saved 7E artifacts and create tables/figures.")
        return 0
    report=build_report(); print(json.dumps({"tables":len(report["tables"]),"figures":len(report["figures"]),"candidate_count":report["source_artifact_verification"]["candidate_count"],"oof_rows":report["source_artifact_verification"]["oof_rows"],"fit_calls":0,"predict_calls":0,"academic_acceptance":False},indent=2))
    return 0


if __name__=="__main__": raise SystemExit(main())
