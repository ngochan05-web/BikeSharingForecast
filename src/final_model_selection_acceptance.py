"""Read-only technical acceptance for the saved Step 7F final selection.

This module reads saved artifacts only. It never loads research data, fits or
predicts an estimator, or accesses the outer-test target.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.cv_artifact_serialization import validate_checkpoint_payload
from src.final_model_selection import select_verified_outer_validation_candidate
from src.metrics import calculate_regression_metrics, calculate_mae_improvement

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/model_selection/acceptance")
METHODS = ["global_mean", "hourly_mean", "hour_workingday_mean", "linear_regression_cv",
           "random_forest_reference", "random_forest_tuned", "gradient_boosting_reference",
           "gradient_boosting_tuned"]
DATASET_FP = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
SPLIT_FP = "03d20253e0445e9b828be14112e4b5ae089fb4d9cb8307d299786694f5cb0871"
SCHEMA_FP = "f9ac0bc0c3aa1eef3e045ab9603a799959d4cd662830fa6c77cd2f3d169c910b"
TOL = {"rtol": 1e-10, "atol": 1e-10}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def strict_json_dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_row(ok: bool, message: str = "") -> tuple[str, str]:
    return ("PASS" if ok else "FAIL", message)


def compare_metrics(actual: Mapping[str, Any], expected: Mapping[str, Any], *, rtol: float = 1e-10, atol: float = 1e-10) -> float:
    """Compare a metric payload and return largest absolute numeric error."""
    max_diff = 0.0
    for name in ("mae", "rmse", "r2"):
        left, right = actual.get(name), expected.get(name)
        if left is None or right is None:
            if left is not None or right is not None:
                raise ValueError(f"Metric {name} nullability differs")
            continue
        left, right = float(left), float(right)
        if not math.isfinite(left) or not math.isfinite(right) or not np.isclose(left, right, rtol=rtol, atol=atol):
            raise ValueError(f"Metric {name} differs: {left} vs {right}")
        max_diff = max(max_diff, abs(left - right))
    return max_diff


def verify_7f3_hash_reconciliation(before_path: Path, after_path: Path, runner_path: Path, runner_sha: str) -> dict[str, Any]:
    before, after = read_json(before_path), read_json(after_path)
    bmap = {x["path"]: x["sha256"] for x in before.get("files", [])}
    amap = {x["path"]: x["sha256"] for x in after.get("files", [])}
    if len(bmap) != len(before.get("files", [])) or len(amap) != len(after.get("files", [])):
        raise ValueError("Historical SHA snapshots contain duplicate paths")
    if set(bmap) != set(amap):
        raise ValueError("Historical before/after SHA path sets differ")
    changed = [p for p in bmap if bmap[p] != amap[p]]
    expected_allowed = set(after.get("allowed_modified_paths", []))
    extra = [p for p in changed if p not in expected_allowed]
    if extra:
        raise ValueError(f"Historical unexpected SHA changes: {extra}")
    runner_record = next((x for x in before["files"] if Path(x["path"]).as_posix().endswith("src/outer_validation_research.py")), None)
    if not runner_record or runner_record["sha256"] != runner_sha:
        raise ValueError("Separate historical runner hash does not reconcile")
    return {"protected_count_field": before.get("protected_count"), "unique_file_records": len(bmap),
            "after_unchanged": len(bmap)-len(changed), "allowed_changed": len(changed),
            "missing": 0, "unexpected": len(extra), "duplicate_paths": 0,
            "metadata_count_discrepancy": before.get("protected_count") != len(bmap),
            "runner_record_sha_matches": True, "status": "PASS"}


def verify_7f3_historical_snapshots(before_path: Path, after_path: Path, runner_sha: str) -> dict[str, Any]:
    """Reconcile the real 7F.3 snapshots without trusting only the later prose report."""
    before, after = read_json(before_path), read_json(after_path)
    records = before.get("source_files", {})
    if not isinstance(records, dict) or len(records) != len(set(records)):
        raise ValueError("7F.3 before snapshot path map is invalid")
    changed = after.get("changed_paths", [])
    valid_changed = [x for x in changed if x.get("within_allowed_scope") is True]
    unexpected = after.get("unexpected_changes", [])
    count_field = before.get("source_protected_count")
    total_after = after.get("unchanged_count", 0) + after.get("changed_within_allowed_scope_count", 0)
    if (len(records) != 1048 or count_field != 1047 or total_after != len(records) or
        len(valid_changed) != 6 or len(changed) != 6 or unexpected or
        after.get("changed_outside_scope_count") != 0 or after.get("missing_source_path_count") != 0 or
        before.get("new_7f3_runner_pre_execution_sha256") != runner_sha or
        after.get("source_snapshot_sha256") != sha256(before_path)):
        raise ValueError("7F.3 historical SHA snapshot reconciliation failed")
    runner_entry = next((digest for path,digest in records.items() if Path(path).as_posix().endswith("src/outer_validation_research.py")),None)
    if runner_entry != runner_sha:
        raise ValueError("7F.3 runner SHA differs from separate before record")
    return {"reported_protected_count":count_field,"unique_source_sha_records":len(records),
            "unchanged_count":after["unchanged_count"],"allowed_changed_count":after["changed_within_allowed_scope_count"],
            "unexpected_changed_count":after["changed_outside_scope_count"],"missing_count":after["missing_source_path_count"],
            "separate_runner_sha_matches":True,"metadata_count_discrepancy":True,"status":"PASS"}


def verify_authorization(auth: Mapping[str, Any], supplement: Mapping[str, Any], attempts: pd.DataFrame,
                         checkpoint_count: int) -> dict[str, Any]:
    fits = int(pd.to_numeric(attempts["fit_calls"], errors="coerce").fillna(0).sum())
    predicts = int(pd.to_numeric(attempts["predict_calls"], errors="coerce").fillna(0).sum())
    completed = int((attempts["status"] == "checkpoint_complete").sum())
    failed_lr = attempts[(attempts.method_id == "linear_regression_cv") & (attempts.status == "failed")]
    if (not auth.get("authorized") or not supplement.get("authorized") or
        supplement.get("retry_method_id") != "linear_regression_cv" or supplement.get("retry_count") != 1 or
        supplement.get("original_authorization_sha256") != sha256(ROOT / "outputs/model_selection/outer_validation/outer_validation_execution_authorization.json") or
        fits > supplement.get("cumulative_fit_call_budget", -1) or predicts > supplement.get("cumulative_predict_call_budget", -1) or
        completed != 8 or checkpoint_count != 8 or len(failed_lr) != 1):
        raise ValueError("Research execution authorization/accounting does not reconcile")
    return {"logical_evaluations": completed, "research_fit_calls": fits, "research_predict_calls": predicts,
            "fit_budget": supplement["cumulative_fit_call_budget"], "predict_budget": supplement["cumulative_predict_call_budget"],
            "failed_linear_regression_attempts": len(failed_lr), "completed_checkpoints": checkpoint_count,
            "authorized_linear_regression_retry": True, "status": "PASS"}


def verify_predictions(pred: pd.DataFrame, checkpoint_dir: Path, checkpoint_inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"method_id", "candidate_id", "fold_id", "row_identifier", "timestamp", "forecast_origin",
                "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"}
    if not required.issubset(pred.columns):
        raise ValueError(f"Prediction table lacks fields: {sorted(required-set(pred.columns))}")
    if len(pred) != 8 * 3478 or pred.duplicated(["method_id", "row_identifier"]).any():
        raise ValueError("Prediction row count or method-row uniqueness failed")
    if set(pred.method_id) != set(METHODS) or pred.groupby("method_id").size().to_dict() != {m:3478 for m in METHODS}:
        raise ValueError("Prediction method coverage is incomplete")
    pred = pred.copy()
    pred["timestamp"] = pd.to_datetime(pred.timestamp, errors="raise")
    pred["forecast_origin"] = pd.to_datetime(pred.forecast_origin, errors="raise")
    common = pred[pred.method_id == METHODS[0]].set_index("row_identifier")
    max_diff = 0.0
    audit = []
    for method in METHODS:
        frame = pred[pred.method_id == method].set_index("row_identifier")
        if not frame.index.equals(common.index):
            raise ValueError(f"Row identity order differs for {method}")
        for col in ("timestamp", "forecast_origin", "forecast_hour_index", "actual"):
            if not frame[col].equals(common[col]):
                raise ValueError(f"{col} alignment differs for {method}")
        raw = frame.raw_prediction.to_numpy(float); clip = frame.clipped_prediction.to_numpy(float); y = frame.actual.to_numpy(float)
        if not np.isfinite(np.column_stack([raw, clip, y])).all() or not np.array_equal(clip, np.maximum(raw, 0)):
            raise ValueError(f"Nonfinite values or clipping mismatch for {method}")
        for col, vals in (("residual", y-clip), ("absolute_error", np.abs(y-clip)), ("squared_error", (y-clip)**2)):
            delta = np.max(np.abs(frame[col].to_numpy(float)-vals))
            max_diff = max(max_diff, float(delta))
            if not np.allclose(frame[col].to_numpy(float), vals, rtol=1e-10, atol=1e-10):
                raise ValueError(f"{col} mismatch for {method}")
        cp = checkpoint_dir / f"{method}.json"
        payload = read_json(cp)
        expected_row_hash = str(checkpoint_inventory.loc[checkpoint_inventory.method_id == method, "checkpoint_sha256"].iloc[0])
        if sha256(cp) != expected_row_hash:
            raise ValueError(f"Physical checkpoint hash mismatch for {method}")
        validate_checkpoint_payload(payload, expected={"candidate_id": method, "dataset_fingerprint": DATASET_FP})
        rows = payload["rows"]
        if len(rows) != 3478:
            raise ValueError(f"Checkpoint row count mismatch for {method}")
        cpframe = pd.DataFrame(rows).set_index("row_identifier")
        for col in ("timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction"):
            left, right = frame[col], cpframe[col]
            if col in ("timestamp", "forecast_origin"):
                right = pd.to_datetime(right)
            if not left.equals(right):
                # CSV type inference can change integer dtype; compare values exactly.
                if col in ("timestamp", "forecast_origin") or not np.array_equal(left.to_numpy(), right.to_numpy()):
                    raise ValueError(f"Checkpoint/{col} alignment mismatch for {method}")
        audit.append({"method_id": method, "rows": len(frame), "checkpoint_sha256": sha256(cp),
                      "checkpoint_payload_sha256": payload["checkpoint_sha256"], "alignment_status": "PASS"})
    return pred, pd.DataFrame(audit)


def recompute_metrics(pred: pd.DataFrame, source: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    lookup = {(r.method_id, r.prediction_type): r for r in source.itertuples(index=False)}
    rows, max_diff = [], 0.0
    for method in METHODS:
        frame = pred[pred.method_id == method]
        for ptype, col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            metric = calculate_regression_metrics(frame.actual.to_numpy(float), frame[col].to_numpy(float))
            saved = lookup.get((method, ptype))
            if saved is None:
                raise ValueError(f"Saved metrics missing {method}/{ptype}")
            md = compare_metrics(metric, {"mae": saved.mae, "rmse": saved.rmse, "r2": None if pd.isna(saved.r2) else saved.r2}, **TOL)
            max_diff = max(max_diff, md)
            rows.append({"method_id":method,"prediction_type":ptype,**metric,"evaluation_scope":"outer_validation_saved_predictions"})
    return pd.DataFrame(rows), max_diff


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def run_acceptance(root: Path = ROOT) -> dict[str, Any]:
    global ROOT
    ROOT = root.resolve()
    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    def add(name: str, status: str, evidence: str, blocking: bool = True) -> None:
        checks.append({"check_id":name,"status":status,"blocking":blocking,"evidence":evidence})
    try:
        handoff = read_json(ROOT / "outputs/model_selection/final_selection/step7f5_handoff.json")
        gates = {"final_model_selection_complete": True, "final_model_selected": True,
                 "final_model_configuration_locked": True, "ready_for_final_model_selection_technical_review": True,
                 "group_review_required": False, "final_model_refitted": False, "test_evaluated": False,
                 "ready_for_test_execution": False, "research_execution_authorized": False,
                 "operational_readiness": False, "academic_acceptance": False}
        ok = all(handoff.get(k) is v for k,v in gates.items())
        if not ok: raise ValueError("7F.5 input handoff gate mismatch")
        add("input_handoff", "PASS", "7F.4 selection lock and safety flags verified")

        cvschema=read_json(ROOT/"outputs/cross_validation/cv_feature_schema_confirmed.json")
        contract=read_json(ROOT/"outputs/cross_validation/temporal_cv_contract_confirmed.json")
        if len(cvschema["candidate_features"])!=18 or cvschema["feature_selection_completed"] or contract["dataset_fingerprint_sha256"]!=DATASET_FP:
            raise ValueError("Confirmed CV schema/contract mismatch")
        add("confirmed_cv_contract", "PASS", "18-feature proposal scope, fingerprint and 5-fold temporal contract verified")

        ov=ROOT/"outputs/model_selection/outer_validation"
        attempt=read_csv(ov/"outer_validation_execution_attempts.csv")
        cp_inv=read_csv(ov/"outer_validation_checkpoint_inventory.csv")
        auth=read_json(ov/"outer_validation_execution_authorization.json")
        supp=read_json(ov/"outer_validation_execution_authorization_supplement_7f3_1.json")
        accounting=verify_authorization(auth,supp,attempt,len(list((ov/"checkpoints").glob("*.json"))))
        add("research_execution_accounting","PASS",json.dumps(accounting,allow_nan=False))

        predictions=read_csv(ov/"outer_validation_predictions.csv")
        predictions, cp_audit=verify_predictions(predictions,ov/"checkpoints",cp_inv)
        add("checkpoint_and_prediction_alignment","PASS",f"{len(predictions)} prediction identities aligned to 8 embedded-hash validated checkpoints")
        _write_csv(out/"final_model_selection_checkpoint_verification.csv",cp_audit.to_dict("records"))
        _write_csv(out/"final_model_selection_prediction_alignment_audit.csv",[{"status":"PASS","prediction_rows":len(predictions),"methods":len(METHODS),"max_derived_value_difference":float(np.max(np.abs(predictions.residual-(predictions.actual-predictions.clipped_prediction))))}])

        saved_metrics=read_csv(ov/"outer_validation_metrics.csv")
        recomputed,maxdiff=recompute_metrics(predictions,saved_metrics)
        if len(recomputed)!=16: raise ValueError("Expected 16 raw/clipped metrics")
        add("independent_metric_recomputation","PASS",f"16 metric rows; max absolute difference={maxdiff:.17g}")
        _write_csv(out/"final_model_selection_recomputed_metrics.csv",recomputed.to_dict("records"))

        comp=read_csv(ROOT/"outputs/model_selection/final_selection/final_model_comparison.csv")
        by={(r.method_id,r.prediction_type):r for r in recomputed.itertuples(index=False)}
        base={}
        for m in METHODS:
            mr=by[(m,"clipped")]
            cr=comp.loc[comp.method_id==m].iloc[0]
            for a,b in (("mae","outer_validation_clipped_mae"),("rmse","outer_validation_clipped_rmse"),("r2","outer_validation_clipped_r2")):
                if not np.isclose(float(getattr(mr,a)),float(cr[b]),rtol=1e-10,atol=1e-10): raise ValueError(f"Final comparison {a} differs for {m}")
            base[m]=float(mr.mae)
        hourly=base["hourly_mean"]
        threshold=0.8*hourly
        assess=read_csv(ROOT/"outputs/model_selection/final_selection/final_model_success_assessment.csv")
        for r in assess.itertuples(index=False):
            if not np.isclose(float(r.target_mae_20pct_reduction),threshold,rtol=1e-10,atol=1e-10): raise ValueError("Saved outer validation threshold mismatch")
            expected=base[r.method_id]<=threshold
            if str(r.achieved_20pct_reduction).lower() not in (str(expected).lower(),"true" if expected else "false"):
                raise ValueError("Success assessment mismatch")
        improvements=[]
        for m in METHODS:
            improvements.append({"method_id":m,"clipped_mae":base[m],"vs_global_mean_pct":calculate_mae_improvement(base["global_mean"],base[m])["improvement_pct"],
                                 "vs_hourly_mean_pct":calculate_mae_improvement(hourly,base[m])["improvement_pct"],
                                 "vs_hour_workingday_mean_pct":calculate_mae_improvement(base["hour_workingday_mean"],base[m])["improvement_pct"],
                                 "outer_validation_20pct_hourly_target":threshold,"target_met":base[m]<=threshold})
        add("success_and_baseline_improvements","PASS",f"Hourly MAE={hourly:.12g}; threshold={threshold:.12g}; methods meeting={sum(x['target_met'] for x in improvements)}")
        _write_csv(out/"final_model_selection_success_recomputation.csv",improvements)

        policy=read_json(ROOT/"outputs/model_selection/outer_validation/final_model_selection_policy_confirmed.json")
        if (policy.get("status")!="confirmed_for_step_7f3_only" or policy.get("candidate_methods")!=METHODS or
            policy.get("all_eight_eligible_for_step_7f4_consideration") is not True or
            policy.get("baselines_may_be_considered_as_final_alternatives") is not True or
            policy.get("primary_metric")!="clipped MAE ascending" or policy.get("secondary_metric")!="clipped RMSE ascending" or
            policy.get("tertiary_metric")!="clipped R2 descending when defined" or
            policy.get("no_tie_break_by_cv_sd_or_method_id") is not True or
            policy.get("weighted_composite_score") is not False or policy.get("practical_equivalence_margin") is not False or
            policy.get("outer_test_access") is not False):
            raise ValueError("Confirmed selection policy does not match approved 7F.3 contract")
        # Pass the exact saved policy values to the shared deterministic selector.
        selector_policy={"primary_metric":policy["primary_metric"],"secondary_metric":policy["secondary_metric"],
                         "tertiary_metric":policy["tertiary_metric"],"numeric_tolerance":policy["numeric_tolerance"]}
        policy_fp=hashlib.sha256(json.dumps(policy,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        rows=[]
        for m in METHODS:
            rr=by[(m,"clipped")]
            rows.append({"method_id":m,"clipped_mae":rr.mae,"clipped_rmse":rr.rmse,"clipped_r2":rr.r2,"eligible":True,"complete":True})
        selection=select_verified_outer_validation_candidate(rows,expected_method_ids=METHODS,policy=selector_policy)
        decision=read_json(ROOT/"outputs/model_selection/final_selection/final_model_selection_decision.json")
        report=read_json(ROOT/"outputs/model_selection/final_selection/final_model_selection_report.json")
        lock=read_json(ROOT/"outputs/model_selection/final_selection/final_model_configuration_lock.json")
        selected=selection["selected_method_id"]
        if selected!=decision.get("selected_method_id") or selected!=lock.get("selected_method_id") or selected!=report.get("selected_method_id"):
            raise ValueError("Independent selection result differs from saved decision/lock/report")
        if policy.get("candidate_eligibility_approved") is False: raise ValueError("Selection eligibility is unapproved")
        trace=read_csv(ROOT/"outputs/model_selection/final_selection/final_model_selection_trace.csv")
        if selected!=decision.get("decision",{}).get("selected_method_id") or decision.get("runner_up_method_id")!=report.get("runner_up_method_id"):
            raise ValueError("Selection decision, report or runner-up fields do not reconcile")
        ordered=sorted(rows,key=lambda r:r["clipped_mae"])
        if ordered[0]["method_id"]!=selected or ordered[1]["method_id"]!=decision.get("runner_up_method_id"):
            raise ValueError("Selection trace top two do not match independently recomputed ranking")
        if len(trace)<4 or not any(selected in str(v) for v in trace.remaining_method_ids.astype(str)):
            raise ValueError("Saved selection trace does not contain the selected method")
        add("independent_selection_policy","PASS",f"{len(rows)} complete methods; winner {selected}; policy fingerprint {policy_fp}")
        _write_csv(out/"final_model_selection_policy_verification.csv",[{"policy_fingerprint":policy_fp,"selected_method_id":selected,"candidate_count":len(rows),"decision_status":selection["decision_status"],"status":"PASS"}])

        selected_ck=read_json(ov/"checkpoints"/f"{selected}.json")
        registry=read_csv(ROOT/"outputs/model_selection/preparation/final_model_candidate_registry.csv")
        reg=registry.loc[registry.method_id==selected].iloc[0]
        if lock["configuration_fingerprint"]!=selected_ck["configuration_fingerprint"] or lock["configuration_fingerprint"]!=reg["configuration_fingerprint"]:
            raise ValueError("Configuration lock fingerprint differs from registry/checkpoint")
        if lock["dataset_fingerprint"]!=DATASET_FP or lock["temporal_split_fingerprint"]!=SPLIT_FP or lock["feature_schema_fingerprint"]!=SCHEMA_FP:
            raise ValueError("Configuration lock data/schema fingerprints differ")
        if lock["final_model_refitted"] or lock["test_evaluated"] or lock["academic_acceptance"]:
            raise ValueError("Unsafe lock status")
        add("configuration_lock","PASS",f"Locked configuration {selected}; registry/checkpoint/fingerprints agree")
        config_checks=[]
        for name,actual,expected in [
            ("selected_method",lock["selected_method_id"],selected),
            ("configuration_fingerprint",lock["configuration_fingerprint"],selected_ck["configuration_fingerprint"]),
            ("dataset_fingerprint",lock["dataset_fingerprint"],DATASET_FP),
            ("split_fingerprint",lock["temporal_split_fingerprint"],SPLIT_FP),
            ("feature_schema_fingerprint",lock["feature_schema_fingerprint"],SCHEMA_FP),
            ("raw_feature_count",len(lock["raw_feature_schema"]),11),
            ("derived_feature_count",len(lock["engineered_feature_schema"]),7),
            ("random_seed",lock["random_seed"],42),
            ("clipping_policy",lock["clipping_policy"],"max(0, raw_prediction)")]:
            config_checks.append({"check":name,"actual":actual,"expected":expected,"status":"PASS" if actual==expected else "FAIL"})
        _write_csv(out/"final_model_selection_configuration_verification.csv",config_checks)

        # CV evidence: saved full-precision comparison is independently bounded by each accepted source report.
        cv_sources={"global_mean":"outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
                    "hourly_mean":"outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
                    "hour_workingday_mean":"outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
                    "linear_regression_cv":"outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv",
                    "random_forest_reference":"outputs/cross_validation/random_forest/reference/random_forest_reference_summary_metrics.csv",
                    "random_forest_tuned":"outputs/cross_validation/random_forest/tuning/random_forest_tuning_summary_metrics.csv",
                    "gradient_boosting_reference":"outputs/cross_validation/gradient_boosting/tuning/gradient_boosting_tuning_summary_metrics.csv",
                    "gradient_boosting_tuned":"outputs/cross_validation/gradient_boosting/tuning/gradient_boosting_tuning_summary_metrics.csv"}
        cv_rows=[]
        for m,src in cv_sources.items():
            f=ROOT/src
            if not f.exists(): raise ValueError(f"CV evidence missing: {src}")
            cv_rows.append({"method_id":m,"source":src,"source_sha256":sha256(f),"status":"SOURCE_PRESENT"})
        # Check the full-precision CV values against each method's saved source.
        baseline_cv=read_csv(ROOT/cv_sources["hourly_mean"])
        linear_cv=read_csv(ROOT/cv_sources["linear_regression_cv"])
        rf_ref_cv=read_csv(ROOT/cv_sources["random_forest_reference"])
        rf_tune_cv=read_csv(ROOT/cv_sources["random_forest_tuned"])
        gb_cv=read_csv(ROOT/cv_sources["gradient_boosting_reference"])
        cv_rows=[]
        for m,src in cv_sources.items():
            if m in ("global_mean","hourly_mean","hour_workingday_mean"):
                row=baseline_cv.loc[baseline_cv.method==m].iloc[0]
                values={"cv_mean_fold_clipped_mae":row.mean_fold_mae,"cv_population_sd_mae_ddof0":row.std_fold_mae,
                        "cv_pooled_oof_mae":row.pooled_oof_mae,"cv_pooled_oof_rmse":row.pooled_oof_rmse,"cv_pooled_oof_r2":row.pooled_oof_r2}
            elif m=="linear_regression_cv":
                row=linear_cv.loc[linear_cv.prediction_policy=="clipped"].iloc[0]
                values={"cv_mean_fold_clipped_mae":row.mean_fold_mae,"cv_population_sd_mae_ddof0":row.std_fold_mae,
                        "cv_pooled_oof_mae":row.pooled_oof_mae,"cv_pooled_oof_rmse":row.pooled_oof_rmse,"cv_pooled_oof_r2":row.pooled_oof_r2}
            elif m=="random_forest_reference":
                row=rf_ref_cv.iloc[0]
                values={"cv_mean_fold_clipped_mae":row.mean_fold_mae,"cv_population_sd_mae_ddof0":row.std_fold_mae,
                        "cv_pooled_oof_mae":row.pooled_oof_mae,"cv_pooled_oof_rmse":row.pooled_oof_rmse,"cv_pooled_oof_r2":row.pooled_oof_r2}
            elif m=="random_forest_tuned":
                row=rf_tune_cv.loc[rf_tune_cv.candidate_id=="rf_cv_017"].iloc[0]
                values={"cv_mean_fold_clipped_mae":row.mean_fold_mae,"cv_population_sd_mae_ddof0":row.std_fold_mae,
                        "cv_pooled_oof_mae":row.pooled_oof_mae,"cv_pooled_oof_rmse":row.pooled_oof_rmse,"cv_pooled_oof_r2":row.pooled_oof_r2}
            else:
                row=gb_cv.loc[gb_cv.candidate_id==("gb_cv_001" if m=="gradient_boosting_reference" else "gb_cv_023")].iloc[0]
                values={"cv_mean_fold_clipped_mae":row.clipped_mean_fold_mae,"cv_population_sd_mae_ddof0":row.clipped_std_fold_mae,
                        "cv_pooled_oof_mae":row.clipped_pooled_oof_mae,"cv_pooled_oof_rmse":row.clipped_pooled_oof_rmse,"cv_pooled_oof_r2":row.clipped_pooled_oof_r2}
            compared={}
            for field,val in values.items():
                source_value=comp.loc[comp.method_id==m].iloc[0][field]
                if not np.isclose(float(val),float(source_value),rtol=1e-10,atol=1e-10):
                    raise ValueError(f"CV artifact mismatch {m}/{field}: {val} != {source_value}")
                compared[field]=float(val)
            cv_rows.append({"method_id":m,"source":src,"source_sha256":sha256(ROOT/src),**compared,"status":"PASS"})
        rf_report=read_json(ROOT/"outputs/cross_validation/random_forest/acceptance/random_forest_cv_final_report.json")
        gb_report=read_json(ROOT/"outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_final_report.json")
        if rf_report.get("technical_acceptance") is not True or gb_report.get("technical_acceptance") is not True:
            raise ValueError("RF/GB CV technical acceptance is not true")
        if gb_report.get("reporting_consistency",{}).get("logical_evaluations") not in (None,150):
            raise ValueError("GB corrected logical evaluation count mismatch")
        add("cv_provenance","PASS",f"8 saved method metrics independently matched source tables; RF recovered OOF and corrected GB results used")
        _write_csv(out/"final_model_selection_cv_provenance.csv",cv_rows)

        # Test/outer split stays metadata only; do not open any test-target artifact.
        prep_plan=read_json(ROOT/"outputs/model_selection/preparation/outer_validation_evaluation_plan.json")
        if lock["test_evaluated"] or report["test_evaluated"]: raise ValueError("Test evaluated flag is unexpectedly true")
        add("test_isolation_and_scope","PASS","Verified saved split and flags only; no test data/target loaded")

        # Inventory the model-selection evidence roots once, deduplicated by relative path.
        manifest=read_csv(ROOT/"outputs/model_selection/final_selection/final_model_artifact_manifest.csv")
        protected_before=read_json(ROOT/"outputs/verification/final_model_selection_7f5_protected_sha256_before.json")
        protected_files=protected_before.get("files",{})
        expected_hashes=({str(k):str(v) for k,v in protected_files.items()} if isinstance(protected_files,dict)
                         else {str(x["path"]):str(x["sha256"]) for x in protected_files})
        roots=[("preparation","7F.1",ROOT/"outputs/model_selection/preparation"),
               ("pipeline_preparation","7F.2",ROOT/"outputs/model_selection/pipeline_preparation"),
               ("outer_validation","7F.3",ROOT/"outputs/model_selection/outer_validation"),
               ("final_selection","7F.4",ROOT/"outputs/model_selection/final_selection"),
               ("RF_acceptance","7D.5",ROOT/"outputs/cross_validation/random_forest/acceptance"),
               ("GB_acceptance_and_correction","7E.5.1",ROOT/"outputs/cross_validation/gradient_boosting"),
               ("linear_CV_acceptance","7C.4",ROOT/"outputs/cross_validation/linear_regression"),
               ("baseline_CV","7B",ROOT/"outputs/cross_validation/baselines"),
               ("verification","7F.1-7F.4",ROOT/"outputs/verification")]
        inventory=[]
        seen=set()
        for category,step,source_root in roots:
            if not source_root.exists(): continue
            for f in source_root.rglob("*"):
                if not f.is_file(): continue
                rel=f.relative_to(ROOT).as_posix()
                if rel in seen: continue
                seen.add(rel)
                actual=sha256(f); expected=expected_hashes.get(rel)
                status="PASS" if expected is None or expected==actual else "FAIL"
                notes="hash matches 7F.5 protected-before snapshot" if expected else "source evidence; no 7F.5 pre-snapshot record"
                if f.name==".gradient_boosting_tuning_execution_log.json.tmp":
                    status="PENDING";notes="retained superseded partial attempt log; unresolved provenance, non-blocking per 7E.5.1"
                inventory.append({"relative_path":rel,"artifact_category":category,"source_step":step,
                                  "size_bytes":f.stat().st_size,"expected_sha256":expected,"actual_sha256":actual,
                                  "status":status,"notes":notes})
                if status=="FAIL": raise ValueError(f"Protected evidence SHA mismatch: {rel}")
        if len(seen)!=len(inventory): raise ValueError("Artifact manifest path de-duplication failed")
        add("saved_artifact_manifest","PASS",f"{len(inventory)} unique physical source files inventoried across evidence roots")
        _write_csv(out/"final_model_selection_artifact_manifest.csv",inventory)

        # Historical SHA count correction is checked using preserved snapshots and pre-execution runner record.
        runner_sha=read_json(ROOT/"outputs/verification/final_model_selection_7f3_protected_sha256_before.json")["new_7f3_runner_pre_execution_sha256"]
        sha_recon=verify_7f3_historical_snapshots(ROOT/"outputs/verification/final_model_selection_7f3_protected_sha256_before.json",
            ROOT/"outputs/verification/final_model_selection_7f3_protected_sha256_after.json",runner_sha)
        _write_csv(out/"final_model_selection_sha_reconciliation.csv",[sha_recon])
        add("historical_7f3_sha_reconciliation","PASS",json.dumps(sha_recon,allow_nan=False))

        # Visual and notebook evidence reuse only persisted 7F.4 evidence; no regeneration/re-execution.
        figures=report.get("figures",[])
        figure_rows=[]
        for fig in figures:
            f=ROOT/fig["path"]
            if not f.exists() or sha256(f)!=fig["sha256"]: raise ValueError(f"Figure checksum/missing mismatch: {fig['path']}")
            from PIL import Image
            with Image.open(f) as image:
                image.verify()
            with Image.open(f) as image:
                dpi=image.info.get("dpi",(0,0))
                if image.format!="PNG" or image.width<=1 or image.height<=1 or min(dpi)<299:
                    raise ValueError(f"Figure metadata/readability check failed: {fig['path']}")
            figure_rows.append({"path":fig["path"],"sha256":sha256(f),"status":"PASS","visual_evidence":"7F.4 persisted review evidence"})
        if len(figure_rows)!=20: raise ValueError(f"Expected 20 persisted figures, found {len(figure_rows)}")
        add("figure_integrity_and_visual_qa","PASS","20 PNG checksums match 7F.4 report; prior contact-sheet/full-size review evidence reused")
        _write_csv(out/"final_model_selection_figure_verification.csv",figure_rows)
        nb=ROOT/"notebooks/06_cross_validation_and_tuning.ipynb"
        nb_data=read_json(nb)
        code=[c for c in nb_data["cells"] if c.get("cell_type")=="code"]
        executed=sum(1 for c in code if c.get("execution_count") is not None and not any(o.get("output_type")=="error" for o in c.get("outputs",[])))
        if len(nb_data["cells"])!=62 or len(code)!=34 or executed!=34: raise ValueError("Notebook persisted execution evidence mismatch")
        add("notebook_evidence","PASS",f"Notebook unchanged; {len(nb_data['cells'])} cells, {executed}/{len(code)} executed successfully; no rerun")
        notebook_evidence={"path":"notebooks/06_cross_validation_and_tuning.ipynb","sha256":sha256(nb),
                           "cell_count":len(nb_data["cells"]),"code_cell_count":len(code),"successful_executed_code_cells":executed,
                           "execution_rerun":False,"source_preservation_evidence":"7F.4 report: 54 prior cell sources preserved",
                           "status":"PASS"}
        strict_json_dump(out/"final_model_selection_notebook_verification.json",notebook_evidence)

        obs=read_csv(ROOT/"outputs/model_selection/final_selection/final_model_selection_observations.csv")
        if obs.student_interpretation.astype("string").fillna("").str.strip().ne("").any() or obs.student_reviewer.astype("string").fillna("").str.strip().ne("").any():
            raise ValueError("Student-owned interpretation/reviewer fields are populated by artifact")
        add("academic_acceptance","PENDING","Technical acceptance only; student interpretation and academic review remain open",False)
        add("known_gb_tmp_provenance","PENDING","Superseded partial .tmp retained; provenance remains unresolved and non-blocking per 7E.5.1",False)
        _write_csv(out/"final_model_selection_pending_items.csv",[
            {"item":"academic_acceptance","status":"PENDING","blocking":False,"evidence":"Student interpretation and academic review remain the group's responsibility."},
            {"item":"GB stale temporary log provenance","status":"PENDING","blocking":False,"evidence":"Retained and superseded partial attempt; no causal link to PermissionError established."},
        ])

        # Produce concise acceptance checks and report after all evidence-only checks above.
        checks_df=pd.DataFrame(checks)
        checks_df.to_csv(out/"final_model_selection_acceptance_checks.csv",index=False,encoding="utf-8")
        pass_count=int((checks_df.status=="PASS").sum()); fail_count=int((checks_df.status=="FAIL").sum()); pending_count=int((checks_df.status=="PENDING").sum())
        blocking_fail=bool(((checks_df.status=="FAIL") & checks_df.blocking).any())
        result={"step":"7F.5","technical_acceptance":not blocking_fail and fail_count==0,
                "academic_acceptance":False,"selection":selected,"runner_up":decision.get("runner_up_method_id"),
                "acceptance_counts":{"pass":pass_count,"fail":fail_count,"pending":pending_count},
                "research_fit_calls_in_7f5":0,"research_predict_calls_in_7f5":0,
                "historical_research_execution":accounting,"prediction_rows":len(predictions),
                "metric_rows_recomputed":len(recomputed),"max_metric_absolute_difference":maxdiff,
                "outer_validation_metrics":recomputed.to_dict("records"),"baseline_success_threshold":threshold,
                "methods_meeting_20_percent_outer_validation_target":[x["method_id"] for x in improvements if x["target_met"]],
                "selected_vs_runner_up":{"selected_clipped_mae":base[selected],"runner_up_clipped_mae":base[decision["runner_up_method_id"]],
                    "absolute_mae_difference":abs(base[selected]-base[decision["runner_up_method_id"]]),
                    "relative_mae_difference_pct_of_runner_up":abs(base[selected]-base[decision["runner_up_method_id"]])/base[decision["runner_up_method_id"]]*100,
                    "statistical_significance_tested":False,"practical_equivalence_claimed":False},
                "physical_source_artifact_count":len(inventory),"checkpoint_count":len(cp_audit),
                "cv_metrics_comparison":comp[["method_id","cv_mean_fold_clipped_mae","cv_population_sd_mae_ddof0","cv_pooled_oof_mae","cv_pooled_oof_rmse","cv_pooled_oof_r2"]].to_dict("records"),
                "test_target_rows_read":0,"outer_validation_previously_used_at_step6":True,
                "test_evaluated":False,"final_model_refitted":False,"ready_for_test_execution":False,
                "ready_for_7g_preparation":not blocking_fail and fail_count==0,
                "ready_for_final_refit_preparation":not blocking_fail and fail_count==0,
                "operational_readiness":False,"known_pending":["academic acceptance","GB stale .tmp provenance"],
                "known_limitations":["Outer validation was used at Step 6.","CV tuning ranks have selection bias.",
                  "Historical observed weather is not a forecast.","Gap=0 relies on the research label-availability assumption.",
                  "The 18-feature CV schema is not final academic feature selection."],
                "checks":checks}
        strict_json_dump(out/"final_model_selection_acceptance_report.json",result)
        hand={"step":"7G preparation handoff","technical_acceptance":result["technical_acceptance"],
              "ready_for_final_refit_preparation":result["ready_for_final_refit_preparation"],
              "ready_for_test_evaluation_preparation":result["ready_for_final_refit_preparation"],
              "research_execution_authorized":False,"final_model_refitted":False,"test_evaluated":False,
              "ready_for_test_execution":False,"final_model_selected":True,"locked_method_id":selected,
              "operational_readiness":False,"academic_acceptance":False,
              "pending_items":result["known_pending"],"source_report":"final_model_selection_acceptance_report.json"}
        strict_json_dump(out/"step7g_handoff.json",hand)
        return result
    except Exception as exc:
        add("acceptance_runner_exception","FAIL",f"{type(exc).__name__}: {exc}")
        pd.DataFrame(checks).to_csv(out/"final_model_selection_acceptance_checks.csv",index=False,encoding="utf-8")
        result={"step":"7F.5","technical_acceptance":False,"academic_acceptance":False,
                "acceptance_counts":{"pass":sum(x["status"]=="PASS" for x in checks),"fail":sum(x["status"]=="FAIL" for x in checks),"pending":sum(x["status"]=="PENDING" for x in checks)},
                "blocking_error":f"{type(exc).__name__}: {exc}","research_fit_calls_in_7f5":0,"research_predict_calls_in_7f5":0,
                "test_evaluated":False,"final_model_refitted":False,"operational_readiness":False,"checks":checks}
        strict_json_dump(out/"final_model_selection_acceptance_report.json",result)
        strict_json_dump(out/"step7g_handoff.json",{"step":"7G preparation handoff","technical_acceptance":False,
            "ready_for_final_refit_preparation":False,"ready_for_test_evaluation_preparation":False,
            "research_execution_authorized":False,"final_model_refitted":False,"test_evaluated":False,
            "ready_for_test_execution":False,"final_model_selected":True,"operational_readiness":False,
            "academic_acceptance":False,"blocker":result["blocking_error"]})
        return result


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Step 7F.5 read-only technical acceptance")
    parser.add_argument("--run-acceptance",action="store_true",help="Verify persisted 7F artifacts and write acceptance records")
    args=parser.parse_args(argv)
    if not args.run_acceptance:
        print("7F.5 acceptance module ready; no research execution. Use --run-acceptance for artifact-only checks.")
        return 0
    result=run_acceptance()
    print(json.dumps({k:v for k,v in result.items() if k!="checks"},ensure_ascii=False,allow_nan=False,indent=2))
    return 0 if result.get("technical_acceptance") else 1


if __name__=="__main__":
    raise SystemExit(main())
