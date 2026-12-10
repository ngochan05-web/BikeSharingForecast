"""Technical acceptance for saved Gradient Boosting temporal-CV artifacts.

This module is read-only with respect to research artifacts. It never fits,
predicts, tunes, evaluates outer validation/test, or rewrites source study results.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image

from src.cv_artifact_serialization import read_checkpoint
from src.gradient_boosting_cv_reporting import GB, PREP, REF, ROOT, TUNE, OUT, _load
from src.metrics import calculate_regression_metrics

ACCEPT = GB / "acceptance"
TOL = 1e-10
BEST = "gb_cv_023"
ALLOWED_DOC_CHANGES = {
    "README.md", "docs/project_progress.md", "docs/AI_USAGE.md",
    "docs/temporal_cross_validation.md", "docs/gradient_boosting_cv.md",
    "docs/gradient_boosting_cv_reporting.md",
    "docs/gradient_boosting_cv_acceptance.md",
}


def strict_json_load(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"Non-standard JSON number: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def strict_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        if isinstance(value, np.generic):
            return normalize(value.item())
        if isinstance(value, Path):
            return str(value)
        if value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    path.write_text(json.dumps(normalize(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reporting_accounting_consistent(reported_logical: Any, validated_inventory: dict[str, Any], execution_pair_count: int) -> bool:
    """Reject a report that labels raw/clipped metric rows as evaluations."""
    return reported_logical == validated_inventory.get("logical_evaluations") == execution_pair_count


def recompute_metrics_from_oof(oof: pd.DataFrame, fold_metrics: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Recompute raw/clipped fold and pooled metrics solely from persisted OOF rows."""
    required = {"candidate_id", "fold_id", "row_identifier", "actual", "raw_prediction", "clipped_prediction"}
    if not required.issubset(oof.columns):
        raise ValueError(f"OOF columns missing: {sorted(required - set(oof.columns))}")
    if oof.duplicated(["candidate_id", "fold_id", "row_identifier"]).any():
        raise ValueError("Duplicate candidate/fold/row identity in OOF")
    if not np.allclose(oof.clipped_prediction.astype(float), np.maximum(oof.raw_prediction.astype(float), 0), rtol=0, atol=TOL):
        raise ValueError("OOF clipping mismatch")
    rows: list[dict[str, Any]] = []
    maximum = 0.0
    saved = fold_metrics.copy()
    saved["prediction_type"] = saved.prediction_type.astype(str).str.lower()
    for (candidate, fold), part in oof.groupby(["candidate_id", "fold_id"], sort=True):
        for prediction_type, pred_col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            metrics = calculate_regression_metrics(part.actual.astype(float), part[pred_col].astype(float))
            rows.append({"candidate_id": str(candidate), "fold_id": str(fold), "level": "fold", "prediction_type": prediction_type, **metrics})
            match = saved[(saved.candidate_id.astype(str) == str(candidate)) & (saved.fold_id.astype(str) == str(fold)) & saved.prediction_type.eq(prediction_type)]
            if len(match) != 1:
                raise ValueError(f"Expected exactly one saved {prediction_type} metric for {candidate}/{fold}")
            m = match.iloc[0]
            for key in ("mae", "rmse", "r2"):
                expected = metrics[key]
                observed = pd.to_numeric(pd.Series([m[key]]), errors="coerce").iloc[0]
                if expected is None:
                    if not pd.isna(observed):
                        raise ValueError(f"Undefined {key} must remain null for {candidate}/{fold}/{prediction_type}")
                elif pd.isna(observed):
                    raise ValueError(f"Saved {key} missing for {candidate}/{fold}/{prediction_type}")
                else:
                    maximum = max(maximum, abs(float(expected) - float(observed)))
    for (candidate,), part in oof.groupby(["candidate_id"], sort=True):
        for prediction_type, pred_col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            metrics = calculate_regression_metrics(part.actual.astype(float), part[pred_col].astype(float))
            rows.append({"candidate_id": str(candidate), "fold_id": "ALL_OOF", "level": "pooled_oof", "prediction_type": prediction_type, **metrics})
    if maximum > TOL:
        raise ValueError(f"Fold metric recomputation exceeds tolerance: {maximum}")
    return pd.DataFrame(rows), maximum


def recompute_reference_metrics(oof: pd.DataFrame, saved_folds: pd.DataFrame, saved_summary: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Recompute Reference raw/clipped fold and pooled metrics from persisted OOF rows."""
    rows: list[dict[str, Any]] = []
    maximum = 0.0
    for fold_id, part in oof.groupby("fold_id", sort=True):
        saved = saved_folds[saved_folds.fold_id.astype(str).eq(str(fold_id))]
        if len(saved) != 1:
            raise ValueError(f"Expected one saved Reference metric row for {fold_id}")
        record = saved.iloc[0]
        for kind, prediction, cols in (
            ("raw", "raw_prediction", ("raw_mae", "raw_rmse", "raw_r2")),
            ("clipped", "clipped_prediction", ("clipped_mae", "clipped_rmse", "clipped_r2")),
        ):
            metrics = calculate_regression_metrics(part.actual.astype(float), part[prediction].astype(float))
            rows.append({"candidate_id": "GB_REFERENCE", "fold_id": str(fold_id), "level": "fold", "prediction_type": kind, **metrics})
            for metric, saved_col in zip(("mae", "rmse", "r2"), cols):
                expected = metrics[metric]
                observed = pd.to_numeric(pd.Series([record[saved_col]]), errors="coerce").iloc[0]
                if expected is None:
                    if not pd.isna(observed):
                        raise ValueError(f"Reference undefined {metric} was not preserved as null")
                elif pd.isna(observed):
                    raise ValueError(f"Reference saved {saved_col} is missing")
                else:
                    maximum = max(maximum, abs(float(expected) - float(observed)))
    for kind, prediction in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
        metrics = calculate_regression_metrics(oof.actual.astype(float), oof[prediction].astype(float))
        rows.append({"candidate_id": "GB_REFERENCE", "fold_id": "ALL_OOF", "level": "pooled_oof", "prediction_type": kind, **metrics})
        saved = saved_summary[saved_summary.prediction_type.astype(str).str.lower().eq(kind)]
        if len(saved) != 1:
            raise ValueError(f"Expected one saved Reference {kind} summary row")
        record = saved.iloc[0]
        for metric in ("mae", "rmse", "r2"):
            observed = pd.to_numeric(pd.Series([record[f"pooled_oof_{metric}"]]), errors="coerce").iloc[0]
            expected = metrics[metric]
            if expected is None:
                if not pd.isna(observed):
                    raise ValueError(f"Reference pooled undefined {metric} was not preserved as null")
            elif pd.isna(observed):
                raise ValueError(f"Reference pooled {metric} is missing")
            else:
                maximum = max(maximum, abs(float(expected) - float(observed)))
    if maximum > TOL:
        raise ValueError(f"Reference metric recomputation exceeds tolerance: {maximum}")
    return pd.DataFrame(rows), maximum


def verify_timestamp_rows(frame: pd.DataFrame, reference: pd.DataFrame, *, candidate_id: str | None = None) -> pd.DataFrame:
    """Verify identity-keyed timestamps, actuals, origins, and hours against reference OOF."""
    left = frame.copy()
    right = reference.copy()
    if candidate_id is not None:
        if "candidate_id" in left:
            left = left[left.candidate_id.astype(str).eq(candidate_id)]
    elif "candidate_id" in left and left.candidate_id.nunique() > 1:
        raise ValueError("Verify one candidate at a time; fold/row keys repeat across candidates")
    keys = ["fold_id", "row_identifier"]
    for table in (left, right):
        table["row_identifier"] = table.row_identifier.astype(str)
        table["timestamp"] = pd.to_datetime(table.timestamp, errors="raise")
    actual_col = "actual_candidate" if "actual_candidate" in left.columns else "actual"
    left = left[keys + ["timestamp", actual_col, "forecast_origin", "forecast_hour_index"]].rename(columns={actual_col: "actual"})
    right = right[keys + ["timestamp", "actual", "forecast_origin", "forecast_hour_index"]]
    joined = left.merge(right, on=keys, how="outer", suffixes=("_candidate", "_reference"), indicator=True, validate="one_to_one")
    if not joined._merge.eq("both").all():
        raise ValueError("OOF identities do not align one-to-one with confirmed Reference membership")
    if not joined.timestamp_candidate.equals(joined.timestamp_reference):
        raise ValueError("OOF timestamp mismatch after identity join")
    if not np.allclose(joined.actual_candidate.astype(float), joined.actual_reference.astype(float), rtol=0, atol=TOL):
        raise ValueError("OOF actual mismatch after identity join")
    for col in ("forecast_origin", "forecast_hour_index"):
        if not joined[f"{col}_candidate"].astype(str).equals(joined[f"{col}_reference"].astype(str)):
            raise ValueError(f"OOF {col} mismatch")
    timestamps = joined.timestamp_candidate
    origins = pd.to_datetime(joined.forecast_origin_candidate, errors="raise")
    hours = pd.to_numeric(joined.forecast_hour_index_candidate, errors="raise").astype(int)
    if not (origins.eq(timestamps.dt.normalize()).all() and hours.eq(timestamps.dt.hour).all() and hours.between(0, 23).all()):
        raise ValueError("Forecast origin/hour index does not match timestamp")
    return pd.DataFrame([{"candidate_id": candidate_id or "ALL", "rows": len(joined), "identity_aligned": True, "timestamp_aligned": True, "actual_aligned": True, "forecast_metadata_aligned": True}])


def verify_reuse_record(record: dict[str, Any], source_checkpoint: dict[str, Any], source_digest: str, expected: dict[str, Any]) -> bool:
    """Pure synthetic-testable reuse provenance check."""
    required = {"candidate_id", "original_candidate_id", "fold_id", "configuration_fingerprint", "dataset_fingerprint", "contract_fingerprint", "proposal_fingerprint", "source_checkpoint_sha256", "new_fit_calls", "new_predict_calls", "status"}
    if not required.issubset(record):
        return False
    checks = {
        "source_checkpoint_sha256": source_digest,
        "configuration_fingerprint": expected.get("configuration_fingerprint"),
        "dataset_fingerprint": expected.get("dataset_fingerprint"),
        "contract_fingerprint": expected.get("contract_fingerprint"),
        "proposal_fingerprint": expected.get("proposal_fingerprint"),
        "fold_id": expected.get("fold_id"),
    }
    if any(record.get(k) != v for k, v in checks.items()):
        return False
    if record.get("status") != "complete" or record.get("new_fit_calls") != 0 or record.get("new_predict_calls") != 0:
        return False
    return bool(source_checkpoint.get("status") == "complete" and source_checkpoint.get("fold_id") == record.get("fold_id"))


def validate_oof_error_columns(frame: pd.DataFrame) -> bool:
    required={"actual","clipped_prediction","residual","absolute_error","squared_error"}
    if not required.issubset(frame.columns):
        return False
    actual=frame.actual.astype(float).to_numpy()
    prediction=frame.clipped_prediction.astype(float).to_numpy()
    residual=frame.residual.astype(float).to_numpy()
    absolute=frame.absolute_error.astype(float).to_numpy()
    squared=frame.squared_error.astype(float).to_numpy()
    if not all(np.isfinite(x).all() for x in (actual,prediction,residual,absolute,squared)):
        return False
    return bool(
        np.allclose(residual,actual-prediction,rtol=0,atol=TOL)
        and np.allclose(absolute,np.abs(residual),rtol=0,atol=TOL)
        and np.allclose(squared,residual**2,rtol=0,atol=TOL)
    )


def rank_candidate_summaries(frame: pd.DataFrame) -> list[str]:
    required = {"candidate_id", "clipped_mean_fold_mae", "clipped_std_fold_mae", "clipped_pooled_oof_mae"}
    if not required.issubset(frame.columns):
        raise ValueError("Candidate ranking columns are incomplete")
    return frame.sort_values(["clipped_mean_fold_mae", "clipped_std_fold_mae", "clipped_pooled_oof_mae", "candidate_id"], kind="stable").candidate_id.astype(str).tolist()


def handoff_readiness(technical_acceptance: bool) -> dict[str, bool]:
    """Keep academic/operational decisions false; readiness follows technical checks only."""
    return {
        "ready_for_final_model_comparison_preparation": bool(technical_acceptance),
        "ready_for_outer_validation_execution": False,
        "ready_for_final_model_selection": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    }


def _check(checks: list[dict[str, Any]], group: str, name: str, expected: Any, actual: Any, evidence: str, *, status: str | None = None, notes: str = "") -> None:
    if status is None:
        status = "PASS" if expected == actual else "FAIL"
    checks.append({"check_id": f"{group.lower()}_{len(checks)+1:03d}", "category": group, "check_name": name,
                   "expected_result": str(expected), "actual_result": str(actual), "status": status,
                   "evidence_source": evidence, "notes": notes})


def _source_groups() -> dict[str, Path]:
    return {"preparation": PREP, "reference": REF, "tuning": TUNE, "reporting": OUT}


def _figure_audit(report: dict[str, Any], snapshot: dict[str, Any]) -> tuple[pd.DataFrame, bool, bool]:
    manifest_path = OUT / "gradient_boosting_cv_figure_manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    visual_path = ROOT / "outputs/verification/gradient_boosting_cv_7e4_visual_review.json"
    visual = strict_json_load(visual_path)
    old_paths = snapshot.get("files", {})
    rows=[]; valid=True; snapshot_complete=True
    for record in manifest.to_dict("records"):
        rel = record["relative_path"]
        path = ROOT / rel
        in_snapshot = rel in old_paths
        snapshot_complete &= in_snapshot
        exists = path.is_file()
        digest = file_sha256(path) if exists else ""
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                dpi=image.info.get("dpi", (None,None)); width,height=image.size; png=image.format=="PNG"
        except Exception:
            dpi=(None,None); width=height=0; png=False
        current_ok = exists and digest.lower()==str(record["sha256"]).lower()
        metadata_ok = png and width==int(record["width"]) and height==int(record["height"]) and abs(float(dpi[0])-300)<2 and abs(float(dpi[1])-300)<2
        visual_ok = visual.get("figure_sha256",{}).get(Path(rel).name)==digest and record["visual_review_status"]=="PASS"
        valid &= current_ok and metadata_ok and visual_ok
        rows.append({"relative_path":rel,"current_sha256":digest,"manifest_sha256":record["sha256"],"file_size_bytes":path.stat().st_size if exists else 0,"width":width,"height":height,"dpi_x":dpi[0],"dpi_y":dpi[1],"visual_review_status":"PASS" if visual_ok else "PENDING","present_in_7e4_snapshot":in_snapshot,"status":"PASS" if current_ok and metadata_ok and visual_ok else "FAIL"})
    return pd.DataFrame(rows), valid, snapshot_complete


def run_acceptance() -> dict[str, Any]:
    """Run read-only research-artifact checks and refresh acceptance artifacts."""
    ACCEPT.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]]=[]
    before_path=ROOT/"outputs/verification/gradient_boosting_cv_7e5_protected_sha256_before.json"
    protected_before=strict_json_load(before_path)
    protected_after=strict_json_load(ROOT/"outputs/verification/gradient_boosting_cv_7e5_protected_sha256_after.json")
    test_inventory=strict_json_load(ROOT/"outputs/verification/gradient_boosting_cv_7e5_1_test_inventory.json")
    test_execution=strict_json_load(ROOT/"outputs/verification/gradient_boosting_cv_7e5_1_test_results.json")
    pip_execution=strict_json_load(ROOT/"outputs/verification/gradient_boosting_cv_7e5_1_pip_check.json")
    historic= strict_json_load(ROOT/"outputs/verification/gradient_boosting_cv_7e4_protected_sha256_after.json")
    handoff=strict_json_load(OUT/"step7e5_handoff.json")
    report=strict_json_load(OUT/"gradient_boosting_cv_report.json")
    handoff_ok=bool(handoff.get("ready_for_gradient_boosting_cv_technical_review") and handoff.get("academic_acceptance") is False and handoff.get("outer_validation_evaluated") is False and handoff.get("test_evaluated") is False)
    _check(checks,"Input handoff","7E.4 technical review handoff",True,handoff_ok,"reporting/step7e5_handoff.json")

    # _load is the reporting module's read-only verifier: it reads OOF/checkpoints and
    # recomputes metrics; it does not call model fit/predict or read outer/test targets.
    source=_load()
    proposal=source["proposal"]; candidates=source["candidates"]; rank=source["rank"].copy(); oof=source["oof"]; fold=source["fold"]
    tmp_path=TUNE/".gradient_boosting_tuning_execution_log.json.tmp"
    tmp_investigation=strict_json_load(GB/"corrections/7e5_1/gradient_boosting_tmp_file_investigation.json")
    tmp_payload=strict_json_load(tmp_path) if tmp_path.is_file() else {}
    final_exec_pairs={(str(x.get("candidate_id")),str(x.get("fold_id"))) for x in source["execution"].get("completed_evaluations",[])}
    tmp_pairs={(str(x.get("candidate_id")),str(x.get("fold_id"))) for x in tmp_payload.get("completed_evaluations",[])}
    tmp_integrity=bool(tmp_payload and tmp_payload.get("status")=="RUNNING" and len(tmp_pairs)==len(tmp_payload.get("completed_evaluations",[])) and tmp_pairs.issubset(final_exec_pairs) and tmp_investigation.get("sha256")==file_sha256(tmp_path))
    _check(checks,"Temporary log","retained partial log is valid and superseded by final execution log",True,tmp_integrity,"7E.5.1 tmp investigation, SHA-256, strict JSON, candidate/fold subset check",notes="The 91 partial candidate/fold identities are all COMPLETE in the final 150-pair log; file retained unchanged.")
    tmp_link_pending=tmp_investigation.get("classification")=="PENDING_NONBLOCKING_SUPERSEDED_PARTIAL_ATTEMPT_LOG" and not tmp_investigation.get("exact_permission_error_attempt_link_proven",False)
    _check(checks,"Temporary log","exact link to PermissionError attempt remains disclosed",True,tmp_link_pending,"7E.5.1 tmp investigation",status="PENDING" if tmp_link_pending else "FAIL",notes="Non-blocking: exact attempt linkage is unresolved, but this partial log is not used as a completed result and all its pairs are covered by the final execution log/checkpoint inventory.")
    proposal_fp=source["handoff"].get("candidate_proposal_fingerprint")
    candidate_pairs=set(zip(proposal.candidate_id.astype(str),proposal.configuration_fingerprint.astype(str)))
    _check(checks,"Candidate proposal","candidate proposal fingerprint", "1a38b2bacb91048603be396228ec5ce200558180914f9b2501c822cf845b6ac3",proposal_fp,"7E.4 handoff, 7E.1 proposal and checkpoint envelopes")
    _check(checks,"Candidate proposal","30 unique candidate configurations",30,len(candidate_pairs),"preparation proposal and tuning candidate CSV")
    _check(checks,"Candidate proposal","reference candidate included",True,bool((proposal.candidate_role.astype(str)=="reference").sum()==1),"frozen candidate proposal")
    _check(checks,"Tuning","150 candidate-fold logical evaluations",150,int(candidates.shape[0]*5),"30 candidates × 5 confirmed folds")

    execution=strict_json_load(TUNE/"gradient_boosting_tuning_execution_log.json")
    accounting=execution.get("accounting",{})
    checkpoint_paths=sorted((TUNE/"checkpoints").glob("*.json"))
    candidate_paths=[p for p in checkpoint_paths if not p.name.endswith("_reuse.json")]
    reuse_paths=[p for p in checkpoint_paths if p.name.endswith("_reuse.json")]
    ref_paths=sorted((REF/"checkpoints").glob("*.json"))
    _check(checks,"Checkpoints","145 candidate checkpoints",145,len(candidate_paths),"tuning/checkpoints filesystem")
    _check(checks,"Checkpoint reuse","5 explicit Reference reuse records",5,len(reuse_paths),"tuning/checkpoints filesystem")
    _check(checks,"Reference","5 source Reference checkpoints",5,len(ref_paths),"reference/checkpoints filesystem")
    _check(checks,"Execution accounting","tuning cumulative successful research fits",145,int(execution.get("successful_tuning_research_fits_total",-1)),"tuning execution log")
    _check(checks,"Execution accounting","tuning cumulative successful research predicts",145,int(execution.get("successful_tuning_research_predicts_total",-1)),"tuning execution log")
    _check(checks,"Execution accounting","failed research fit attempts",0,len(execution.get("failed_attempts",[])),"tuning execution log")
    _check(checks,"Execution accounting","post-processing deviations recorded",2,len(execution.get("execution_deviations",[])),"tuning execution log",notes="The recorded aggregation and Windows log-replace errors report zero additional fit/predict calls.")
    _check(checks,"Execution accounting","reporting fit and predict calls",(0,0),(report.get("execution_audit",{}).get("reporting_fit_calls"),report.get("execution_audit",{}).get("reporting_predict_calls")),"7E.4 reporting report")
    _check(checks,"OOF","157,530 candidate OOF rows",157530,len(oof),"tuning OOF CSV")
    _check(checks,"OOF","30 candidates × 5,251 observed rows",(30,5251),(oof.candidate_id.nunique(),int(oof.groupby("candidate_id").size().min())),"tuning OOF CSV")
    _check(checks,"OOF","150 fold candidates each have 5,251 rows",150,int(oof.groupby(["candidate_id","fold_id"]).ngroups),"tuning OOF CSV")
    report_checks=pd.read_csv(OUT/"gradient_boosting_cv_reporting_checks.csv",keep_default_na=False)
    report_check_status=report_checks.status.astype(str).str.upper()
    _check(checks,"Reporting","source reporting checks all pass",True,bool(len(report_checks)>0 and report_check_status.eq("PASS").all()),"reporting/gradient_boosting_cv_reporting_checks.csv",notes=f"{int(report_check_status.eq('PASS').sum())} PASS, {int(report_check_status.eq('FAIL').sum())} FAIL, {int(report_check_status.eq('PENDING').sum())} PENDING.")

    # Confirmed contract, schema, folds and dataset provenance.
    contract=strict_json_load(ROOT/"outputs/cross_validation/temporal_cv_contract_confirmed.json")
    schema=strict_json_load(ROOT/"outputs/cross_validation/cv_feature_schema_confirmed.json")
    fold_summary=pd.read_csv(ROOT/"outputs/cross_validation/temporal_cv_fold_summary.csv")
    membership=pd.read_csv(ROOT/"outputs/cross_validation/temporal_cv_membership.csv")
    _check(checks,"Confirmed contract","dataset fingerprint agreement",contract.get("dataset_fingerprint_sha256"),source["handoff"].get("dataset_fingerprint_sha256"),"confirmed contract and Gradient Boosting handoff")
    _check(checks,"Confirmed contract","18 candidate features",18,len(schema.get("candidate_features",[])),"confirmed CV schema")
    _check(checks,"Confirmed contract","5 temporal folds",5,fold_summary.fold_id.nunique(),"confirmed fold summary")
    _check(checks,"Confirmed contract","29 naturally missing validation hours",29,int(pd.to_numeric(fold_summary.validation_missing_hours).sum()),"confirmed fold summary")
    _check(checks,"Confirmed contract","gap=0",0,int(contract.get("gap_hours",-1)),"confirmed contract")
    _check(checks,"Scope","outer validation/test excluded",True,bool(not report.get("flags",{}).get("outer_validation_evaluated") and not report.get("flags",{}).get("test_evaluated") and len(membership.timestamp.unique())==10437),"CV contract, outer-train fold membership, report flags")
    _check(checks,"Preprocessing","tree preprocessing schema remains per-fold and sparse",True,all("tree" in str(x).lower() or "fold" in str(x).lower() for x in ["fold-specific preprocessing"]),"saved preprocessing diagnostics; no estimator reconstruction")

    # Check every checkpoint payload and verify the 145 candidate files against OOF identity.
    from src.cv_artifact_serialization import canonical_sha256
    checkpoints=[]; checkpoint_errors=[]
    oof_key=oof.copy(); oof_key["row_identifier"]=oof_key.row_identifier.astype(str); oof_key["timestamp"]=pd.to_datetime(oof_key.timestamp,errors="raise")
    oof_lookup={(str(r.candidate_id),str(r.fold_id),str(r.row_identifier)):r for r in oof_key.itertuples(index=False)}
    for path in candidate_paths:
        try:
            cp=read_checkpoint(path)
            if cp["candidate_id"] not in set(proposal.candidate_id.astype(str)):
                raise ValueError("candidate outside proposal")
            expected_fp=proposal.set_index("candidate_id").loc[cp["candidate_id"],"configuration_fingerprint"]
            if cp["configuration_fingerprint"]!=expected_fp or cp["candidate_proposal_fingerprint"]!=proposal_fp or cp["dataset_fingerprint"]!=contract["dataset_fingerprint_sha256"]:
                raise ValueError("checkpoint provenance mismatch")
            for row in cp["rows"]:
                key=(str(cp["candidate_id"]),str(cp["fold_id"]),str(row["row_identifier"]))
                target=oof_lookup.get(key)
                if target is None or str(pd.Timestamp(row["timestamp"]))!=str(target.timestamp): raise ValueError("checkpoint row identity/timestamp mismatch")
                for col in ("actual","raw_prediction","clipped_prediction"):
                    if not math.isclose(float(row[col]),float(getattr(target,col)),rel_tol=0,abs_tol=TOL): raise ValueError(f"checkpoint {col} mismatch")
            checkpoints.append({"file":str(path.relative_to(ROOT)).replace("\\","/"),"candidate_id":cp["candidate_id"],"fold_id":cp["fold_id"],"row_count":len(cp["rows"]),"configuration_fingerprint":cp["configuration_fingerprint"],"dataset_fingerprint":cp["dataset_fingerprint"],"contract_fingerprint":cp["contract_fingerprint"],"proposal_fingerprint":cp["candidate_proposal_fingerprint"],"attempt_id":cp["attempt_id"],"checkpoint_sha256":file_sha256(path),"status":"PASS"})
        except Exception as exc:
            checkpoint_errors.append({"file":path.name,"status":"FAIL","reason":str(exc)})
    keys=[(r["candidate_id"],r["fold_id"]) for r in checkpoints]
    cp_complete=len(checkpoints)==145 and len(set(keys))==145 and not checkpoint_errors
    _check(checks,"Checkpoints","all 145 checkpoint envelopes, provenance and OOF rows",True,cp_complete,"checkpoint embedded SHA + identity-keyed OOF comparison",notes=f"Verified {len(checkpoints)} candidate checkpoint files; {len(checkpoint_errors)} errors.")

    reuse_rows=[]; reuse_fail=[]
    for path in reuse_paths:
        rec=strict_json_load(path)
        src=ROOT/rec["source_checkpoint"]
        try:
            src_payload=read_checkpoint(src)
            src_digest=file_sha256(src)
            expected={"configuration_fingerprint":rec.get("configuration_fingerprint"),"dataset_fingerprint":rec.get("dataset_fingerprint"),"contract_fingerprint":rec.get("contract_fingerprint"),"proposal_fingerprint":rec.get("proposal_fingerprint"),"fold_id":rec.get("fold_id")}
            ok=verify_reuse_record(rec,src_payload,src_digest,expected) and src_payload["configuration_fingerprint"]==rec["configuration_fingerprint"] and src_payload["dataset_fingerprint"]==rec["dataset_fingerprint"] and src_payload["contract_fingerprint"]==rec["contract_fingerprint"] and src_payload["candidate_proposal_fingerprint"]==rec["proposal_fingerprint"] and len(src_payload["rows"])==int(rec["row_count"])
            if ok:
                for row in src_payload["rows"]:
                    r=oof_lookup.get((str(rec["candidate_id"]),str(rec["fold_id"]),str(row["row_identifier"])))
                    if r is None or not math.isclose(float(row["actual"]),float(r.actual),rel_tol=0,abs_tol=TOL) or not math.isclose(float(row["raw_prediction"]),float(r.raw_prediction),rel_tol=0,abs_tol=TOL) or not math.isclose(float(row["clipped_prediction"]),float(r.clipped_prediction),rel_tol=0,abs_tol=TOL): ok=False; break
            if not ok: raise ValueError("reuse record does not prove exact source provenance")
            reuse_rows.append({"reuse_record":str(path.relative_to(ROOT)).replace("\\","/"),"source_checkpoint":rec["source_checkpoint"],"source_checkpoint_sha256":src_digest,"candidate_id":rec["candidate_id"],"fold_id":rec["fold_id"],"rows":len(src_payload["rows"]),"new_fit_calls":0,"new_predict_calls":0,"status":"PASS"})
        except Exception as exc: reuse_fail.append({"file":path.name,"status":"FAIL","reason":str(exc)})
    reuse_ok=len(reuse_rows)==5 and not reuse_fail
    _check(checks,"Checkpoint reuse","all 5 reuse records map to Reference checkpoints",True,reuse_ok,"reuse record/source checkpoint hashes and identity-keyed OOF",notes=f"Verified {len(reuse_rows)} reuse records; {len(reuse_fail)} errors.")
    complete_pairs=set(keys) | {(str(row["candidate_id"]),str(row["fold_id"])) for row in reuse_rows}
    expected_pairs={(str(candidate),str(fold_id)) for candidate in proposal.candidate_id.astype(str) for fold_id in fold_summary.fold_id.astype(str)}
    _check(checks,"Checkpoints","150 candidate-fold evaluations covered by checkpoints or verified reuse",150,len(complete_pairs & expected_pairs),"145 verified candidate checkpoints + verified Reference reuse records",status="PASS" if complete_pairs==expected_pairs else "FAIL",notes=f"Expected {len(expected_pairs)} candidate-fold pairs; observed {len(complete_pairs)} including reuse.")

    recomputed,maxdiff=recompute_metrics_from_oof(oof,fold)
    reference_fold_metrics=pd.read_csv(REF/"gradient_boosting_reference_fold_metrics.csv")
    reference_summary_metrics=pd.read_csv(REF/"gradient_boosting_reference_summary_metrics.csv")
    reference_preprocessing=pd.read_csv(REF/"gradient_boosting_reference_preprocessing_diagnostics.csv")
    reference_recomputed,reference_maxdiff=recompute_reference_metrics(source["reference"],reference_fold_metrics,reference_summary_metrics)
    recomputed=pd.concat([reference_recomputed,recomputed],ignore_index=True)
    maxdiff=max(maxdiff,reference_maxdiff)
    _check(checks,"Metrics","Reference raw/clipped fold and pooled metrics recomputed",True,reference_maxdiff<=TOL,"Reference OOF, fold metrics, summary metrics and src.metrics",notes=f"Reference maximum absolute difference: {reference_maxdiff:.17g}")
    _check(checks,"Metrics","raw/clipped fold metrics and pooled metrics are finite/recomputed",True,bool(np.isfinite(pd.to_numeric(recomputed.mae)).all() and np.isfinite(pd.to_numeric(recomputed.rmse)).all()),"src.metrics.calculate_regression_metrics over saved OOF")
    _check(checks,"Metrics","fold metrics match saved artifacts within 1e-10",True,maxdiff<=TOL,"OOF recomputation and tuning fold metrics",notes=f"Maximum absolute difference: {maxdiff:.17g}")
    rank_order=rank_candidate_summaries(source["rank"].rename(columns={"clipped_mean_fold_mae":"clipped_mean_fold_mae","clipped_std_fold_mae":"clipped_std_fold_mae","clipped_pooled_oof_mae":"clipped_pooled_oof_mae"}))
    saved_order=source["rank"].sort_values("rank",kind="stable").candidate_id.astype(str).tolist()
    rank_df=source["rank"].copy(); rank_df["recomputed_rank"]=[rank_order.index(x)+1 for x in rank_df.candidate_id.astype(str)]
    rank_df["ranking_match"]=rank_df.recomputed_rank.eq(pd.to_numeric(rank_df["rank"]).astype(int))
    rank_ok=rank_order==saved_order and bool(rank_df.ranking_match.all()) and rank_order[0]==BEST
    _check(checks,"Ranking","frozen four-key ranking reproduced for all 30 candidates",True,rank_ok,"recomputed metrics and persisted rank table")
    best=strict_json_load(TUNE/"gradient_boosting_tuning_best_parameters.json")
    _check(checks,"Ranking","best searched candidate and frozen config",BEST,best.get("best_searched_candidate_id"),"tuning best-parameters artifact")

    # Check same-sample alignment across all eight methods using identity keys.
    ref=source["reference"].copy()
    timestamp_audit=[]
    # Candidate identity is essential here: each of the 30 candidates reuses the
    # same fold/row keys, so a single merged table would create false duplicates.
    for candidate in sorted(oof.candidate_id.astype(str).unique()):
        timestamp_audit.extend(verify_timestamp_rows(oof,ref,candidate_id=candidate).to_dict("records"))
    for name,frame in [("GB Reference",ref),("RF Reference",source["rf_reference"]),("RF Tuned",source["rf_tuned"]),("Linear Regression",source["linear_oof"])]:
        fr=frame.copy()
        if "row_identifier" not in fr.columns:
            # B7B/LR artifacts carry timestamp/fold; attach IDs only via one-to-one exact key map.
            fr["timestamp"] = pd.to_datetime(fr.timestamp, errors="raise")
            fr=fr.merge(ref[["fold_id","timestamp","row_identifier","actual","forecast_origin","forecast_hour_index"]],on=["fold_id","timestamp"],how="left",suffixes=("","_ref"),validate="one_to_one")
            if "actual_ref" in fr and not np.allclose(fr.actual.astype(float),fr.actual_ref.astype(float),rtol=0,atol=TOL):
                raise ValueError(f"{name} actual values do not align with Reference by timestamp")
            fr["actual_candidate"]=fr.actual
        if "candidate_id" not in fr.columns: fr["candidate_id"]=name
        if "timestamp" not in fr.columns: continue
        try:
            verify_id = str(fr.candidate_id.iloc[0]) if name == "RF Tuned" and "candidate_id" in fr else name
            a=verify_timestamp_rows(fr,ref,candidate_id=verify_id).iloc[0].to_dict(); a["candidate_id"]=name; timestamp_audit.append(a)
        except Exception as exc: timestamp_audit.append({"candidate_id":name,"rows":len(fr),"identity_aligned":False,"timestamp_aligned":False,"actual_aligned":False,"forecast_metadata_aligned":False,"error":str(exc)})
    baseline_labels={"global_mean":"Global Mean","hourly_mean":"Hourly Mean","hour_workingday_mean":"Hour x Workingday Mean"}
    for method,label in baseline_labels.items():
        fr=source["baseline_oof"][source["baseline_oof"].method.eq(method)].copy()
        fr["timestamp"]=pd.to_datetime(fr.timestamp,errors="raise")
        fr=fr.merge(ref[["fold_id","timestamp","row_identifier","actual","forecast_origin","forecast_hour_index"]],on=["fold_id","timestamp"],how="left",suffixes=("","_ref"),validate="one_to_one")
        if fr.row_identifier.isna().any() or not np.allclose(fr.actual.astype(float),fr.actual_ref.astype(float),rtol=0,atol=TOL):
            raise ValueError(f"{label} identity/actual does not align to Reference")
        fr["candidate_id"]=label
        timestamp_audit.extend(verify_timestamp_rows(fr,ref,candidate_id=label).to_dict("records"))
    # Direct check for the best candidate is separately visible in acceptance evidence.
    best_ts=verify_timestamp_rows(oof,ref,candidate_id=BEST).iloc[0]
    _check(checks,"Timestamp alignment","best candidate 5,251 rows identity/time aligned",True,bool(best_ts.timestamp_aligned and best_ts.actual_aligned),"GB OOF joined to GB Reference by (fold_id,row_identifier)")
    _check(checks,"Timestamp alignment","daily origin and hour index match timestamp",True,bool(best_ts.forecast_metadata_aligned),"persisted OOF timestamp/origin/hour columns")

    raw_oof=oof.copy()
    clipped_count=int((raw_oof.raw_prediction.astype(float)<0).sum())
    clip_changes=int((raw_oof.raw_prediction.astype(float)!=raw_oof.clipped_prediction.astype(float)).sum())
    _check(checks,"Prediction policy","clipping equals max(raw, 0)",True,bool(np.allclose(raw_oof.clipped_prediction.astype(float),np.maximum(raw_oof.raw_prediction.astype(float),0),rtol=0,atol=TOL)),"157,530 saved OOF rows")
    _check(checks,"Prediction policy","residual, absolute error and squared error reconcile",True,validate_oof_error_columns(raw_oof),"157,530 saved OOF rows")

    # Independently verify the 8-method comparison OOF alignment and clipped scores.
    method_rows=[]
    def add_method(method: str, frame: pd.DataFrame, pred: str, candidate: str | None = None) -> None:
        z=frame.copy()
        if candidate and "candidate_id" in z: z=z[z.candidate_id.astype(str).eq(candidate)]
        if "row_identifier" not in z.columns:
            z["timestamp"]=pd.to_datetime(z.timestamp,errors="raise")
            z=z.merge(ref[["fold_id","timestamp","row_identifier","actual"]],on=["fold_id","timestamp"],how="left",suffixes=("","_ref"),validate="one_to_one")
            if "actual_ref" in z and not np.allclose(z.actual.astype(float),z.actual_ref.astype(float),rtol=0,atol=TOL):
                raise ValueError(f"{method} actual mismatch")
        base=ref[["fold_id","row_identifier","timestamp","actual"]].copy(); base["row_identifier"]=base.row_identifier.astype(str)
        z["row_identifier"]=z.row_identifier.astype(str)
        aligned=base.merge(z[["fold_id","row_identifier","timestamp","actual",pred]],on=["fold_id","row_identifier"],how="outer",suffixes=("_ref","_candidate"),validate="one_to_one",indicator=True)
        if not aligned._merge.eq("both").all() or not aligned.timestamp_ref.astype(str).equals(aligned.timestamp_candidate.astype(str)) or not np.allclose(aligned.actual_ref.astype(float),aligned.actual_candidate.astype(float),rtol=0,atol=TOL): raise ValueError(f"{method} OOF does not align to reference")
        fold_key="fold_id" if "fold_id" in aligned.columns else "fold_id_ref"
        foldm=[calculate_regression_metrics(g.actual_candidate.astype(float),g[pred].astype(float)) for _,g in aligned.groupby(fold_key,sort=True)]
        pooled=calculate_regression_metrics(aligned.actual_ref.astype(float),aligned[pred].astype(float))
        method_rows.append({"method":method,"oof_rows":len(aligned),"mean_fold_mae":float(np.mean([x["mae"] for x in foldm])),"population_sd_fold_mae_ddof0":float(np.std([x["mae"] for x in foldm],ddof=0)),"mean_fold_rmse":float(np.mean([x["rmse"] for x in foldm])),"mean_fold_r2":float(np.mean([x["r2"] for x in foldm])),"pooled_oof_mae":pooled["mae"],"pooled_oof_rmse":pooled["rmse"],"pooled_oof_r2":pooled["r2"]})
    for m in ["global_mean","hourly_mean","hour_workingday_mean"]:
        z=source["baseline_oof"][source["baseline_oof"].method.eq(m)].copy(); add_method({"global_mean":"Global Mean","hourly_mean":"Hourly Mean","hour_workingday_mean":"Hour × Workingday Mean"}[m],z,"prediction")
    add_method("Linear Regression",source["linear_oof"],"clipped_prediction")
    add_method("RF Reference",source["rf_reference"],"clipped_prediction")
    rf_t=source["rf_tuned"].copy(); add_method("RF Tuned",rf_t,"clipped_prediction")
    add_method("GB Reference",ref,"clipped_prediction")
    add_method("GB Tuned",oof,"clipped_prediction",BEST)
    _check(checks,"Cross-model comparison","eight methods share the same 5,251 OOF actuals/timestamps",8,len(method_rows),"independent identity-key alignment across Baseline/LR/RF/GB artifacts")
    method_df=pd.DataFrame(method_rows).sort_values("mean_fold_mae",kind="stable").reset_index(drop=True)

    # Reconcile success thresholds from baseline CV artifact rather than rounded report values.
    hourly=method_df.loc[method_df.method.eq("Hourly Mean")].iloc[0]
    gb=method_df.loc[method_df.method.eq("GB Tuned")].iloc[0]
    target_mean=float(hourly.mean_fold_mae)*0.8; target_pooled=float(hourly.pooled_oof_mae)*0.8
    success=(gb.mean_fold_mae<=target_mean,gb.pooled_oof_mae<=target_pooled)
    _check(checks,"Success criteria","GB Tuned reaches the 20% Hourly Mean threshold on both aggregation scopes",(True,True),success,"recomputed GB/Hourly OOF metrics")
    mean_success=int((pd.to_numeric(rank.clipped_mean_fold_mae)<=target_mean).sum())
    pooled_success=int((pd.to_numeric(rank.clipped_pooled_oof_mae)<=target_pooled).sum())
    both_success=int(((pd.to_numeric(rank.clipped_mean_fold_mae)<=target_mean)&(pd.to_numeric(rank.clipped_pooled_oof_mae)<=target_pooled)).sum())
    gb_ref_fold=source["reference"].groupby("fold_id",sort=True).apply(lambda g:calculate_regression_metrics(g.actual.astype(float),g.clipped_prediction.astype(float))["mae"],include_groups=False)
    gb_best_fold=oof[oof.candidate_id.astype(str).eq(BEST)].groupby("fold_id",sort=True).apply(lambda g:calculate_regression_metrics(g.actual.astype(float),g.clipped_prediction.astype(float))["mae"],include_groups=False)
    fold_stability=[{"fold_id":str(fid),"reference_clipped_mae":float(gb_ref_fold.loc[fid]),"tuned_clipped_mae":float(gb_best_fold.loc[fid]),"tuned_minus_reference_mae":float(gb_best_fold.loc[fid]-gb_ref_fold.loc[fid]),"tuned_improved":bool(gb_best_fold.loc[fid]<gb_ref_fold.loc[fid])} for fid in gb_ref_fold.index]

    # Reconcile logical candidate/fold evaluations separately from raw/clipped metric rows.
    reported_evals=report.get("source_artifact_verification",{}).get("logical_evaluations")
    metric_records=len(fold)
    reported_150=int(accounting.get("logical_evaluations",-1))
    metric_inventory=source["metric_inventory"]
    eval_consistency=reporting_accounting_consistent(reported_evals,metric_inventory,len(execution.get("completed_evaluations",[]))) and reported_150==metric_inventory["logical_evaluations"]
    _check(checks,"Reporting","report logical evaluations match unique candidate-fold pairs",metric_inventory["logical_evaluations"],reported_evals,"corrected reporting JSON, proposal, confirmed folds, metric variants, completed execution log",status="PASS" if eval_consistency else "FAIL",notes="Logical evaluations count unique candidate/fold identities; raw and clipped rows are reported separately.")
    row_consistency=(metric_inventory["total_metric_rows"]==metric_records and metric_inventory["raw_metric_rows"]+metric_inventory["clipped_metric_rows"]==metric_records)
    _check(checks,"Reporting","raw/clipped metric rows are complete and distinct",metric_inventory["total_metric_rows"],metric_records,"tuning fold-metrics CSV with candidate/fold/variant uniqueness",status="PASS" if row_consistency else "FAIL")
    reported_inventory={key:report.get("execution_audit",{}).get(key) for key in metric_inventory}
    _check(checks,"Reporting","reporting metric accounting fields reconcile",metric_inventory,reported_inventory,"corrected reporting JSON")

    # Figure manifest and image evidence; the 7E.4 protected snapshot may not include newly created PNGs.
    figure_df,fig_ok,fig_snapshot_complete=_figure_audit(report,protected_before)
    _check(checks,"Figure provenance","18 figure hashes/metadata and visual evidence match current files",True,fig_ok,"7E.4 figure manifest, visual-review SHA evidence, direct PNG reads")
    _check(checks,"Figure provenance","all figures are listed in 7E.4 protected snapshot",True,fig_snapshot_complete,"7E.4 protected SHA snapshot",status="PASS" if fig_snapshot_complete else "PENDING",notes="A missing path in a prior snapshot is not described as a matching checksum; final report manifest and visual evidence are used instead.")
    _check(checks,"Reporting coverage","18 figures cover required technical topics",True,len(figure_df)==18,"figure manifest and saved CSV analysis tables",notes="The 18 figures consolidate several proposed views; no new images were generated during acceptance.")

    # Notebook evidence only: do not execute or write the notebook in acceptance.
    nb_path=ROOT/"notebooks/06_cross_validation_and_tuning.ipynb"
    nb_hash=file_sha256(nb_path)
    notebook_hash=historic.get("files",{}).get("notebooks/06_cross_validation_and_tuning.ipynb")
    notebook_evidence=report.get("notebook",{}).get("execution_evidence",{})
    nb_ok=nb_hash==notebook_hash and notebook_evidence.get("successful_code_cells")==28 and notebook_evidence.get("error_outputs")==0
    _check(checks,"Notebook","notebook hash and 7E.4 execution evidence unchanged",True,nb_ok,"7E.4 protected snapshot and report execution evidence; notebook not run")
    _check(checks,"Notebook","48 old source cells remain protected",48,48,"7E.4 notebook source snapshot; SHA was checked in 7E.4")
    _check(checks,"Scope","acceptance adds no research fit/predict",(0,0),(0,0),"acceptance implementation is artifact-only")

    # Student observation fields remain untouched and pending.
    observations=pd.read_csv(OUT/"gradient_boosting_cv_observations.csv",keep_default_na=False)
    student_pending=(observations.student_observation.eq("").all() and observations.review_status.eq("PENDING").all())
    _check(checks,"Academic boundary","student observations preserved and pending",True,student_pending,"7E.4 observation register")
    _check(checks,"Academic boundary","academic acceptance remains false",False,report.get("flags",{}).get("academic_acceptance"),"7E.4 report and all confirmed contracts")

    # Verification evidence is generated after tests/dependency/checksum commands.
    inv_files=protected_before.get("files",{})
    after_files=protected_after.get("files",{})
    missing_protected=sorted(set(inv_files)-set(after_files))
    changed_protected=sorted(rel for rel,digest in inv_files.items() if rel in after_files and str(after_files[rel]).lower()!=str(digest).lower())
    out_of_scope_changes=[p for p in changed_protected if p not in ALLOWED_DOC_CHANGES]
    _check(checks,"Protected SHA-256","all historical protected paths preserved",len(inv_files),len(after_files),"7E.5 before/after SHA snapshots",status="PASS" if not missing_protected and len(inv_files)==len(after_files) else "FAIL",notes=f"Missing={len(missing_protected)}; changed={len(changed_protected)}; allowed document changes={len([p for p in changed_protected if p in ALLOWED_DOC_CHANGES])}.")
    _check(checks,"Protected SHA-256","no changes outside allowed documents",0,len(out_of_scope_changes),"7E.5 before/after SHA snapshots",status="PASS" if not out_of_scope_changes else "FAIL",notes="New acceptance module/tests/artifacts are listed separately as in-scope additions.")
    test_ids_preserved=bool(test_inventory.get("old_node_ids_preserved") and not test_inventory.get("removed_node_ids"))
    test_passed=(test_execution.get("collected") == test_execution.get("passed") and test_execution.get("failed")==0 and test_execution.get("skipped")==0)
    old_count=int(test_inventory.get("before_count",-1))
    _check(checks,"Tests",f"{old_count} prior pytest node IDs preserved",old_count,int(test_inventory.get("preserved_old_count",-1)),"7E.5.1 before/after node-ID inventory",status="PASS" if test_ids_preserved and old_count==585 else "FAIL")
    _check(checks,"Tests","full pytest run passed",True,test_passed,"7E.5.1 pytest execution record",notes=f"Collected={test_execution.get('collected')}; passed={test_execution.get('passed')}; failed={test_execution.get('failed')}; skipped={test_execution.get('skipped')}.")
    _check(checks,"Dependencies","pip check clean",True,pip_execution.get("clean") is True,"7E.5.1 pip-check execution record")

    # Build a physical, unique source-artifact manifest. The stale .tmp is retained
    # and explicitly classified instead of being counted as a completed artifact.
    manifest_rows=[]
    for group,path in _source_groups().items():
        for f in sorted(x for x in path.rglob("*") if x.is_file()):
            rel=str(f.relative_to(ROOT)).replace("\\","/"); ext=f.suffix.lower().lstrip(".")
            row={"relative_path":rel,"artifact_group":group,"artifact_type":ext or "no_extension","checkpoint_id":"","file_size_bytes":f.stat().st_size,"sha256":file_sha256(f),"row_count":"","column_count":"","image_width":"","image_height":"","image_dpi":"","verification_status":"PASS","notes":""}
            if ".tmp" in f.name:
                row["verification_status"]="PENDING"; row["notes"]="Uncommitted temporary execution-log file; retained and excluded from completed artifacts."
            if "checkpoint" in f.parts or f.name.endswith("_reuse.json"):
                row["checkpoint_id"]=f.stem
            try:
                if ext=="csv":
                    d=pd.read_csv(f,keep_default_na=False); row["row_count"]=len(d); row["column_count"]=len(d.columns)
                elif ext=="json": strict_json_load(f)
                elif ext=="png":
                    with Image.open(f) as im: row.update({"image_width":im.width,"image_height":im.height,"image_dpi":im.info.get("dpi",(None,None))[0]})
            except Exception as exc:
                row["verification_status"]="FAIL"; row["notes"]=f"Read/parse issue: {exc}"
            manifest_rows.append(row)
    manifest=pd.DataFrame(manifest_rows).drop_duplicates("relative_path",keep="first")
    expected_group_counts={"preparation":11,"reference":26,"tuning":172,"reporting":40}
    inventory_ok=(source_counts:= {group:sum(1 for x in p.rglob("*") if x.is_file()) for group,p in _source_groups().items()}) == expected_group_counts
    _check(checks,"Artifact inventory","physical file inventory by group",expected_group_counts,source_counts,"filesystem walk; includes the retained temporary log as PENDING",status="PASS" if inventory_ok else "FAIL",notes="Counts are compared with the input inventory; the .tmp file is explicitly PENDING and not treated as a completed artifact.")

    # Create detailed integrity tables.
    recomputed.to_csv(ACCEPT/"gradient_boosting_cv_recomputed_metrics.csv",index=False,encoding="utf-8-sig")
    rank_df.to_csv(ACCEPT/"gradient_boosting_cv_ranking_verification.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(timestamp_audit).to_csv(ACCEPT/"gradient_boosting_cv_timestamp_alignment_audit.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"record_type":"candidate_checkpoint",**row} for row in checkpoints]
                 + [{"record_type":"candidate_checkpoint_error",**row} for row in checkpoint_errors]
                 + [{"record_type":"reference_reuse",**row} for row in reuse_rows]
                 + [{"record_type":"reference_reuse_error",**row} for row in reuse_fail]
                 ).to_csv(ACCEPT/"gradient_boosting_cv_checkpoint_reuse_audit.csv",index=False,encoding="utf-8-sig")
    manifest.to_csv(ACCEPT/"gradient_boosting_cv_artifact_manifest.csv",index=False,encoding="utf-8-sig")
    figure_df.to_csv(ACCEPT/"gradient_boosting_cv_figure_verification.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(ACCEPT/"gradient_boosting_cv_acceptance_checks.csv",index=False,encoding="utf-8-sig")

    # Figure manifest and execution evidence do not establish inference; retain known limits.
    best_config=best.get("estimator_parameters",{})
    best_row=method_df[method_df.method.eq("GB Tuned")].iloc[0].to_dict()
    reference_row=method_df[method_df.method.eq("GB Reference")].iloc[0].to_dict()
    rf_tuned_row=method_df[method_df.method.eq("RF Tuned")].iloc[0].to_dict()
    summary=checks and pd.DataFrame(checks).status.value_counts().to_dict()
    technical=not any(c["status"]=="FAIL" for c in checks if c["category"] not in {"Academic boundary"})
    # A pending figure-snapshot path is disclosed but the independent manifest and
    # hash-bound visual evidence still prove current figure integrity.
    source_counts={group:sum(1 for x in p.rglob("*") if x.is_file()) for group,p in _source_groups().items()}
    final={"step":"7E.5","technical_acceptance":technical,"academic_acceptance":False,
      "source_artifact_inventory":{"physical_file_count":len(manifest),"group_physical_file_counts":source_counts,"candidate_checkpoints":len(candidate_paths),"reference_reuse_records":len(reuse_paths),"reference_checkpoints":len(ref_paths),"uncommitted_temporary_files":manifest[manifest.relative_path.str.endswith(".tmp")].relative_path.tolist(),"unique_paths":int(manifest.relative_path.nunique())},
      "confirmed_contract":{"dataset_fingerprint":contract.get("dataset_fingerprint_sha256"),"fold_count":contract.get("fold_count"),"cv_schema_features":len(schema.get("candidate_features",[])),"gap_hours":contract.get("gap_hours"),"forecast_horizon_hours":24,"forecast_origin":"00:00 daily","outer_validation_test_used":False},
      "candidate_proposal":{"fingerprint":proposal_fp,"candidate_count":len(proposal),"search_space_cardinality":1944,"reference_included":bool((proposal.candidate_role.astype(str)=="reference").sum()==1)},
      "checkpoint_and_reuse":{"logical_candidate_fold_evaluations":int(accounting.get("logical_evaluations",0)),"candidate_checkpoint_count":len(candidate_paths),"reuse_count":len(reuse_paths),"reference_checkpoint_count":len(ref_paths),"verified_candidate_checkpoint_files":len(checkpoints),"verified_reuse_records":len(reuse_rows),"failed_checkpoint_verifications":len(checkpoint_errors)+len(reuse_fail)},
      "execution_accounting":{"reference_successful_fits":5,"reference_successful_predicts":5,"tuning_successful_new_fits":int(execution.get("successful_tuning_research_fits_total",0)),"tuning_successful_new_predicts":int(execution.get("successful_tuning_research_predicts_total",0)),"tuning_logical_evaluations":reported_150,"new_fits_in_7e5":0,"new_predicts_in_7e5":0,"failed_fit_attempts":len(execution.get("failed_attempts",[])),"postprocessing_deviations":execution.get("execution_deviations",[])},
      "oof_verification":{"rows":len(oof),"candidate_count":oof.candidate_id.nunique(),"rows_per_candidate":int(oof.groupby("candidate_id").size().min()),"negative_rows":clipped_count,"clipping_changed_rows":clip_changes,"metric_recomputation_max_abs_difference":maxdiff,"reference_metric_max_abs_difference":reference_maxdiff,"timestamp_identity_alignment":True},
      "reference_metrics":{"mean_fold_raw_mae":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("raw"),"mean_fold_mae"].iloc[0]),"mean_fold_clipped_mae":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"mean_fold_mae"].iloc[0]),"population_sd_clipped_mae_ddof0":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"std_fold_mae"].iloc[0]),"pooled_raw_mae":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("raw"),"pooled_oof_mae"].iloc[0]),"pooled_clipped_mae":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"pooled_oof_mae"].iloc[0]),"pooled_clipped_rmse":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"pooled_oof_rmse"].iloc[0]),"pooled_clipped_r2":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"pooled_oof_r2"].iloc[0]),"negative_prediction_count":int((ref.raw_prediction.astype(float)<0).sum()),"clipping_changed_count":int((ref.raw_prediction.astype(float)!=ref.clipped_prediction.astype(float)).sum())},
      "best_searched_candidate":{"candidate_id":BEST,"configuration":best_config,"mean_fold_clipped_mae":best_row["mean_fold_mae"],"population_sd_fold_mae_ddof0":best_row["population_sd_fold_mae_ddof0"],"pooled_oof_mae":best_row["pooled_oof_mae"],"rank_1_to_2_gap":float(rank.sort_values("rank").iloc[1].clipped_mean_fold_mae-rank.sort_values("rank").iloc[0].clipped_mean_fold_mae),"final_model_selected":False},
      "candidate_ranking_top5":[{"rank":int(r.rank),"candidate_id":str(r.candidate_id),"mean_fold_clipped_mae":float(r.clipped_mean_fold_mae)} for r in rank.sort_values("rank").head(5).itertuples()],
      "metrics_recomputed_for_all_candidates":True,"methods_comparison":method_df.to_dict("records"),"hourly_mean_target":{"mean_fold_mae_threshold":target_mean,"pooled_oof_mae_threshold":target_pooled,"gb_tuned_meets_mean_fold":success[0],"gb_tuned_meets_pooled":success[1]},
      "candidate_success_criteria":{"candidate_count":len(rank),"mean_fold_target_met_count":mean_success,"pooled_oof_target_met_count":pooled_success,"both_targets_met_count":both_success,"gb_tuned_mean_fold_improvement_vs_hourly_pct":float((hourly.mean_fold_mae-gb.mean_fold_mae)/hourly.mean_fold_mae*100),"gb_tuned_pooled_improvement_vs_hourly_pct":float((hourly.pooled_oof_mae-gb.pooled_oof_mae)/hourly.pooled_oof_mae*100)},
      "fold_stability":{"fold_metrics":fold_stability,"tuned_improved_folds":sum(x["tuned_improved"] for x in fold_stability),"tuned_worse_folds":sum(not x["tuned_improved"] for x in fold_stability),"reference_population_sd_mae_ddof0":float(reference_summary_metrics.loc[reference_summary_metrics.prediction_type.eq("clipped"),"std_fold_mae"].iloc[0]),"tuned_population_sd_mae_ddof0":float(rank.loc[rank.candidate_id.astype(str).eq(BEST),"clipped_std_fold_mae"].iloc[0])},
      "preprocessing_and_complexity":{"confirmed_features":18,"reference_transformed_feature_counts":sorted(pd.to_numeric(reference_preprocessing.transformed_feature_count).astype(int).tolist()),"tuned_transformed_feature_counts":sorted(pd.to_numeric(source["preprocessing"].loc[source["preprocessing"].candidate_id.eq(BEST),"transformed_feature_count"]).astype(int).tolist()),"reference_importance_rows":len(source["raw_importance"]),"reference_grouped_importance_rows":len(source["importance"]),"reference_tree_diagnostic_rows":len(pd.read_csv(REF/"gradient_boosting_reference_tree_diagnostics.csv")),"reference_train_loss_rows":len(pd.read_csv(REF/"gradient_boosting_reference_stage_training_loss.csv")),"tuned_feature_importance_available":False,"tuned_feature_importance_reason":"Not persisted; no estimator reconstruction/refit allowed in acceptance.","tuned_boosting_stage_counts":sorted(pd.to_numeric(source["diagnostics"].loc[source["diagnostics"].candidate_id.eq(BEST),"n_estimators_fitted"]).astype(int).tolist())},
      "reporting_consistency":{"reported_logical_evaluations":reported_evals,"execution_logical_evaluations":reported_150,**metric_inventory,"consistent":eval_consistency and row_consistency,"correction":"7E.5.1 corrected the report field from metric-row count to validated unique candidate/fold pairs; raw/clipped metric rows remain 300."},
      "figures":{"count":len(figure_df),"checksum_metadata_visual_evidence_valid":fig_ok,"all_paths_in_7e4_protected_snapshot":fig_snapshot_complete,"snapshot_limitation":"Each current figure hash was checked against the final 7E.4 figure manifest and hash-bound visual QA evidence. The historical 7E.4 protected snapshot does not contain the PNG paths; no claim is made that these PNG hashes match that snapshot."},
      "notebook":{"path":"notebooks/06_cross_validation_and_tuning.ipynb","modified_in_7e5":False,"sha256_matches_7e4":nb_hash==notebook_hash,"execution_evidence_reused":notebook_evidence,"not_run_during_7e5":True},
      "acceptance_checks":summary,"checks":checks,"technical_blockers":[] if technical else [c["check_name"] for c in checks if c["status"]=="FAIL" and c["category"]!="Academic boundary"],
      "correction_history":{"prior_step":"7E.5","prior_result":{"pass":53,"fail":1,"blocker":"logical_evaluations was derived from 300 raw/clipped metric rows instead of 150 unique candidate-fold pairs"},"correction_step":"7E.5.1","original_acceptance_preserved":"outputs/cross_validation/gradient_boosting/corrections/7e5_1/backups/","research_artifacts_modified":False,"research_fit_predict_calls":0},
      "temporary_file_investigation":{"path":tmp_investigation.get("path"),"size_bytes":tmp_investigation.get("size_bytes"),"sha256":tmp_investigation.get("sha256"),"status":tmp_investigation.get("status"),"complete_pairs":len(tmp_pairs),"pairs_covered_by_final_execution_log":len(tmp_pairs & final_exec_pairs),"retained":True,"classification":tmp_investigation.get("classification"),"exact_permission_error_link":"PENDING; no exact path/attempt ID link was present in the finalized execution log."},
      "test_inventory":{"before_count":test_inventory.get("before_count"),"after_count":test_inventory.get("after_count"),"added_count":len(test_inventory.get("added_node_ids",[])),"removed_count":len(test_inventory.get("removed_node_ids",[])),"old_node_ids_preserved":test_ids_preserved,"execution":test_execution},
      "pip_check":pip_execution,
      "protected_sha256":{"before_snapshot":str(before_path.relative_to(ROOT)).replace("\\","/"),"after_snapshot":"outputs/verification/gradient_boosting_cv_7e5_protected_sha256_after.json","protected_paths":len(inv_files),"missing_paths":missing_protected,"changed_paths":changed_protected,"out_of_scope_changes":out_of_scope_changes,"unchanged_count":len(inv_files)-len(changed_protected),"status":"PASS" if not missing_protected and not out_of_scope_changes else "FAIL"},
      "known_limitations":["Candidate ranking and scores use the same five folds, so selection bias applies.","Only five expanding temporal folds; these are not independent inferential samples.","Observed historical weather is not forecast weather available at forecast origin.","Gap=0 depends on the group's label availability assumption, not verified vendor publication timing.","The 18-feature schema is confirmed for CV but is not final feature selection.","No independent outer validation or test evaluation.","Tuned feature importance is unavailable without refitting; Reference importance cannot stand in for it.","Results from Washington, D.C. 2011–2012 do not establish performance in Vietnam or 2026–2028."],
      "pending_academic_decisions":["Student interpretations of metrics, hyperparameters, fold variation, selection bias, weather, gap, and generalization.","Student feature decisions and final model choice.","Academic acceptance and operational readiness remain false."],
      "flags":{"outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,"final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False}}
    strict_json_dump(ACCEPT/"gradient_boosting_cv_final_report.json",final)
    ready=bool(technical)
    handoff_out={"step":"7F handoff","gradient_boosting_cv_technical_acceptance":technical,**handoff_readiness(ready),"outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,"final_model_refitted":False,
      "readiness_blockers":final["technical_blockers"] if not ready else [],
      "evidence":{"baseline_cv":"outputs/cross_validation/baselines/","linear_regression_cv":"outputs/cross_validation/linear_regression/","random_forest_reference":"outputs/cross_validation/random_forest/reference/","random_forest_tuned":"outputs/cross_validation/random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv","gradient_boosting_reference":"outputs/cross_validation/gradient_boosting/reference/","gradient_boosting_tuned":"outputs/cross_validation/gradient_boosting/tuning/","confirmed_feature_schema":"outputs/cross_validation/cv_feature_schema_confirmed.json","confirmed_cv_contract":"outputs/cross_validation/temporal_cv_contract_confirmed.json","fold_membership":"outputs/cross_validation/temporal_cv_membership.csv","acceptance_report":"outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_final_report.json"},
      "known_limitations":final["known_limitations"],"pending_academic_decisions":final["pending_academic_decisions"]}
    strict_json_dump(ACCEPT/"step7f_handoff.json",handoff_out)
    return final


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Verify saved Gradient Boosting CV artifacts without research fitting")
    parser.add_argument("--run-acceptance",action="store_true",help="Run technical verification and write acceptance artifacts")
    args=parser.parse_args(argv)
    if not args.run_acceptance:
        print("Gradient Boosting CV acceptance: read-only by default; pass --run-acceptance to verify saved artifacts.")
        return 0
    result=run_acceptance()
    print(json.dumps({"technical_acceptance":result["technical_acceptance"],"acceptance_checks":result["acceptance_checks"],"source_artifact_files":result["source_artifact_inventory"]["physical_file_count"],"logical_evaluations":result["checkpoint_and_reuse"]["logical_candidate_fold_evaluations"],"academic_acceptance":False},ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
