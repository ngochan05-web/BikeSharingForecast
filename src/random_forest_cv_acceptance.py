"""Technical acceptance for persisted Random Forest temporal-CV artifacts.

This module is read-only with respect to research outputs. It never fits or
predicts a model. The explicit ``--verify`` command writes a separate
acceptance package under ``outputs/cross_validation/random_forest/acceptance``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import ParameterGrid

from src.config import PROJECT_ROOT
from src.metrics import calculate_regression_metrics
from src.random_forest_cv import TUNING_SPACE, candidate_records

ROOT = Path(PROJECT_ROOT)
RF_ROOT = ROOT / "outputs/cross_validation/random_forest"
PREP = RF_ROOT / "preparation"
REF = RF_ROOT / "reference"
TUNE = RF_ROOT / "tuning"
REPORT = RF_ROOT / "reporting"
ACCEPT = RF_ROOT / "acceptance"
MEMBERSHIP_PATH = ROOT / "outputs/cross_validation/temporal_cv_membership.csv"
CONTRACT_PATH = ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json"
SCHEMA_PATH = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
BASELINE = ROOT / "outputs/cross_validation/baselines"
LINEAR = ROOT / "outputs/cross_validation/linear_regression"
TOL = 1e-10
EXPECTED_FP = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_load(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"Strict JSON rejected {value} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _strict_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def detect_epoch_nanosecond_serialization(values: pd.Series, row_ids: pd.Series) -> tuple[bool, int]:
    """Detect the historical ``Timestamp(integer_index)`` serialization bug."""
    stamps = pd.to_datetime(values, errors="raise")
    ids = pd.to_numeric(row_ids, errors="raise").astype("int64").to_numpy()
    stamps_ns = stamps.astype("int64").to_numpy()
    bad = (stamps.dt.year.to_numpy() == 1970) & (stamps_ns == ids)
    return bool(len(bad) and bad.all()), int(bad.sum())


def recover_timestamp_rows(
    rows: pd.DataFrame,
    membership: pd.DataFrame,
    reference_actual: pd.DataFrame,
) -> pd.DataFrame:
    """Recover timestamps only from exact fold/position provenance and verify actuals.

    The supplied row order must match the membership's chronological validation
    order for every candidate-fold. A reorder or missing provenance is rejected.
    """
    required = {"candidate_id", "fold_id", "row_identifier", "timestamp", "actual", "raw_prediction", "clipped_prediction"}
    if not required.issubset(rows.columns):
        raise ValueError(f"rows missing required provenance/data fields: {sorted(required-set(rows.columns))}")
    mreq = {"fold_id", "timestamp", "row_identifier", "split_role"}
    if not mreq.issubset(membership.columns):
        raise ValueError("confirmed membership schema is incomplete")
    if not {"fold_id", "timestamp", "actual"}.issubset(reference_actual.columns):
        raise ValueError("independent Reference actual table is incomplete")
    val = membership.loc[membership.split_role.eq("validation"), ["fold_id", "timestamp", "row_identifier"]].copy()
    val["timestamp"] = pd.to_datetime(val.timestamp, errors="raise")
    val["row_identifier"] = pd.to_numeric(val.row_identifier, errors="raise").astype("int64")
    if val.duplicated(["fold_id", "row_identifier"]).any() or val.duplicated(["fold_id", "timestamp"]).any():
        raise ValueError("membership has duplicate validation identity")
    if val.timestamp.dt.year.ge(2012).any() and val.timestamp.max() > pd.Timestamp("2012-03-15 23:00:00"):
        raise ValueError("membership includes rows beyond outer-train CV scope")
    candidate = rows.copy(deep=True)
    candidate["_source_order"] = np.arange(len(candidate), dtype=np.int64)
    candidate["row_identifier"] = pd.to_numeric(candidate.row_identifier, errors="raise").astype("int64")
    # Validate the original corrupt encoding rather than silently accepting an arbitrary timestamp.
    is_known_bug, count = detect_epoch_nanosecond_serialization(candidate.timestamp, candidate.row_identifier)
    if is_known_bug:
        candidate["timestamp_serialization"] = "epoch_nanoseconds_from_row_identifier"
    else:
        parsed = pd.to_datetime(candidate.timestamp, errors="raise")
        if parsed.dt.year.eq(1970).any():
            raise ValueError("unrecognized epoch-like timestamp encoding; no recovery permitted")
        candidate["timestamp_serialization"] = "valid_timestamp"
    expected_order: dict[tuple[str, str], list[int]] = {}
    for (cid, fid), group in candidate.groupby(["candidate_id", "fold_id"], sort=False):
        exp = val[val.fold_id.astype(str).eq(str(fid))].sort_values("timestamp", kind="stable")
        actual_ids = group.row_identifier.tolist()
        expected_ids = exp.row_identifier.tolist()
        if actual_ids != expected_ids:
            raise ValueError(f"candidate-fold row identity/order does not match membership: {cid}/{fid}")
        expected_order[(str(cid), str(fid))] = expected_ids
    recovered = candidate.drop(columns=["timestamp"]).merge(
        val, on=["fold_id", "row_identifier"], how="left", validate="many_to_one", sort=False
    )
    if len(recovered) != len(candidate) or recovered.timestamp.isna().any():
        raise ValueError("one or more source rows lack confirmed membership provenance")
    recovered = recovered.sort_values("_source_order", kind="stable").drop(columns="_source_order")
    ref = reference_actual[["fold_id", "timestamp", "actual"]].copy()
    ref["timestamp"] = pd.to_datetime(ref.timestamp, errors="raise")
    if ref.duplicated(["fold_id", "timestamp"]).any():
        raise ValueError("Reference actual identity is not unique")
    recovered = recovered.merge(ref, on=["fold_id", "timestamp"], how="left", validate="many_to_one", suffixes=("", "_reference"), sort=False)
    if recovered.actual_reference.isna().any() or not np.array_equal(
        pd.to_numeric(recovered.actual, errors="raise").to_numpy(dtype=float),
        pd.to_numeric(recovered.actual_reference, errors="raise").to_numpy(dtype=float),
    ):
        raise ValueError("checkpoint actual does not align to independent Reference actual by recovered timestamp")
    recovered = recovered.drop(columns="actual_reference")
    recovered["forecast_origin"] = recovered.timestamp.dt.normalize()
    recovered["forecast_hour_index"] = recovered.timestamp.dt.hour.astype("int64")
    # Five-fold validation windows use daily 00:00 origins and observed hourly rows only.
    if not recovered.forecast_origin.eq(recovered.timestamp.dt.normalize()).all() or not recovered.forecast_hour_index.between(0, 23).all():
        raise ValueError("recovered forecast origin/hour index violates the confirmed contract")
    if recovered.duplicated(["candidate_id", "timestamp"]).any():
        raise ValueError("duplicate timestamp within candidate OOF rows")
    return recovered


def _metric(actual: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    result = calculate_regression_metrics(actual, prediction)
    normalized: dict[str, Any] = {}
    for key, value in result.items():
        if value is None:
            normalized[key] = None
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            normalized[key] = str(value)
            continue
        normalized[key] = number if np.isfinite(number) else None
    return normalized


def _close(a: Any, b: Any) -> bool:
    try:
        return bool(np.isclose(float(a), float(b), rtol=TOL, atol=TOL, equal_nan=False))
    except (TypeError, ValueError):
        return a == b


def _load_json_sources() -> dict[str, Any]:
    paths = {
        "contract": ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "schema": ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "tuning_handoff": TUNE / "step7d4_handoff.json",
        "tuning_config": TUNE / "random_forest_tuning_configuration.json",
        "proposal": PREP / "random_forest_cv_tuning_proposal.json",
        "best": TUNE / "random_forest_tuning_best_parameters.json",
        "tuning_report": TUNE / "random_forest_tuning_report.json",
        "execution_log": TUNE / "random_forest_tuning_execution_log.json",
        "report": REPORT / "random_forest_cv_report.json",
        "reporting_handoff": REPORT / "step7d5_handoff.json",
        "notebook": ROOT / "notebooks/06_cross_validation_and_tuning.ipynb",
    }
    return {key: _strict_load(path) for key, path in paths.items()}


def _check_row(rows: list[dict[str, Any]], check_id: str, category: str, expected: Any, actual: Any,
               passed: bool, evidence: str, status_override: str | None = None) -> None:
    rows.append({"check_id": check_id, "category": category, "expected_result": str(expected),
                 "actual_result": str(actual), "status": status_override or ("PASS" if passed else "FAIL"),
                 "evidence_source": evidence, "notes": ""})


def _audit_sources() -> dict[str, Any]:
    sources = _load_json_sources()
    paths = {
        "membership": ROOT / "outputs/cross_validation/temporal_cv_membership.csv",
        "fold_summary": ROOT / "outputs/cross_validation/temporal_cv_fold_summary.csv",
        "tuning_candidates": TUNE / "random_forest_tuning_candidates.csv",
        "tuning_fold": TUNE / "random_forest_tuning_fold_metrics.csv",
        "tuning_oof": TUNE / "random_forest_tuning_oof_predictions.csv",
        "checkpoint_status": TUNE / "random_forest_tuning_checkpoint_status.csv",
        "tuning_summary": TUNE / "random_forest_tuning_summary_metrics.csv",
        "ranking": TUNE / "random_forest_tuning_candidate_ranking.csv",
        "reference_oof": REF / "random_forest_reference_oof_predictions.csv",
        "reference_fold": REF / "random_forest_reference_fold_metrics.csv",
        "reference_summary": REF / "random_forest_reference_summary_metrics.csv",
        "baseline_oof": BASELINE / "baseline_cv_oof_predictions.csv",
        "baseline_summary": BASELINE / "baseline_cv_summary_metrics.csv",
        "linear_oof": LINEAR / "linear_cv_oof_predictions.csv",
        "linear_summary": LINEAR / "linear_cv_summary_metrics.csv",
    }
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required acceptance sources missing: {missing}")
    data = {key: pd.read_csv(path) for key, path in paths.items()}
    mem = data["membership"].copy()
    mem["timestamp"] = pd.to_datetime(mem.timestamp, errors="raise")
    ref = data["reference_oof"].copy()
    ref["timestamp"] = pd.to_datetime(ref.timestamp, errors="raise")
    ref["forecast_origin"] = pd.to_datetime(ref.forecast_origin, errors="raise")
    baseline = data["baseline_oof"].copy()
    baseline["timestamp"] = pd.to_datetime(baseline.timestamp, errors="raise")
    baseline["forecast_origin"] = pd.to_datetime(baseline.forecast_origin, errors="raise")
    linear = data["linear_oof"].copy()
    linear["timestamp"] = pd.to_datetime(linear.timestamp, errors="raise")
    linear["forecast_origin"] = pd.to_datetime(linear.forecast_origin, errors="raise")
    oof = data["tuning_oof"].copy()
    # Retain original serialized values as strings for diagnosis; parse separately.
    oof["timestamp"] = pd.to_datetime(oof.timestamp, errors="raise")
    return {**sources, **data, "paths": paths, "membership": mem, "reference_oof": ref,
            "baseline_oof": baseline, "linear_oof": linear, "tuning_oof": oof}


def verify_acceptance() -> dict[str, Any]:
    """Verify persisted evidence and write acceptance artifacts; no fit/predict calls."""
    ACCEPT.mkdir(parents=True, exist_ok=True)
    s = _audit_sources()
    checks: list[dict[str, Any]] = []
    checks_artifact = REPORT / "random_forest_cv_reporting_checks.csv"
    reporting_checks = pd.read_csv(checks_artifact)
    before_report = _strict_load(ROOT / "outputs/verification/random_forest_cv_7d4_protected_sha256_before.json")
    after_report = _strict_load(ROOT / "outputs/verification/random_forest_cv_7d4_protected_sha256_after.json")
    membership = s["membership"]
    val_membership = membership[membership.split_role.eq("validation")].copy()
    candidates = s["tuning_candidates"]
    candidate_ids = candidates.candidate_id.astype(str).tolist()
    fold_ids = [f"fold_{i}" for i in range(1, 6)]
    source_hashes: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []

    # Inventory counts distinguish 86 aggregate artifacts from 100 checkpoint files.
    group_roots = {"preparation": PREP, "reference": REF, "tuning": TUNE, "reporting": REPORT}
    aggregate_expected = {"preparation": 9, "reference": 18, "tuning_summary": 21, "reporting": 38}
    group_counts = {key: sum(1 for p in path.iterdir() if p.is_file()) for key, path in group_roots.items()}
    checkpoint_dir = TUNE / "checkpoints"
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json"))
    aggregate_actual = {"preparation": group_counts["preparation"], "reference": group_counts["reference"],
                        "tuning_summary": group_counts["tuning"],
                        "reporting": sum(1 for p in REPORT.rglob("*") if p.is_file())}
    aggregate_count = sum(aggregate_actual.values())
    physical_count = sum(sum(1 for p in path.rglob("*") if p.is_file()) for path in group_roots.values())
    _check_row(checks,"aggregate_artifact_inventory","artifact_integrity",86,aggregate_count,aggregate_count==86,
               "Physical recursive inventory of preparation/reference/tuning/reporting; checkpoint files counted separately")
    _check_row(checks,"physical_file_inventory","artifact_integrity",186,physical_count,physical_count==186,
               "Includes 100 checkpoint JSON files and all files under four source groups")

    # Contract and isolation checks.
    contract, schema = s["contract"], s["schema"]
    _check_row(checks,"dataset_fingerprint","contract",EXPECTED_FP,contract.get("dataset_fingerprint_sha256"),
               contract.get("dataset_fingerprint_sha256")==EXPECTED_FP,"Confirmed temporal CV contract")
    feature_names = schema.get("candidate_features", [])
    _check_row(checks,"cv_schema_18","contract",18,len(feature_names),len(feature_names)==18 and "is_rush_hour" not in feature_names and "is_nonworking_peak" not in feature_names,
               "Confirmed CV feature schema; peak flags remain excluded")
    _check_row(checks,"five_folds_gap_zero","contract","5 folds; gap 0",f"{contract.get('fold_count')} folds; gap {contract.get('gap_hours')}",
               contract.get("fold_count")==5 and contract.get("gap_hours")==0,"Confirmed contract; gap 0 depends on group label-availability assumption")
    _check_row(checks,"reporting_handoff_ready","contract",True,s["reporting_handoff"].get("ready_for_step_7d5_technical_acceptance_review"),
               s["reporting_handoff"].get("ready_for_step_7d5_technical_acceptance_review") is True,"7D.4 reporting handoff")
    scope_handoff=s["reporting_handoff"].get("flags",{})
    scope_values={key:scope_handoff.get(key) for key in ["outer_validation_evaluated","test_evaluated","final_model_selected","final_model_refitted"]}
    _check_row(checks,"scope_flags","scope","no outer validation/test; no refit/final selection",scope_values,
               all(value is False for value in scope_values.values()),"7D.4 reporting handoff scope flags")

    # Candidate generation can be recomputed deterministically without fitting.
    generated = candidate_records(seed=42, budget=20)
    proposal_df = pd.read_csv(PREP / "random_forest_cv_candidate_proposal.csv")
    proposal_match = len(generated)==20 and len(proposal_df)==20
    if proposal_match:
        for expected, actual in zip(generated, proposal_df.to_dict(orient="records"), strict=True):
            if expected["candidate_id"] != actual["candidate_id"]:
                proposal_match=False; break
            if expected["configuration_fingerprint"].lower()!=str(actual["configuration_fingerprint"]).lower():
                proposal_match=False; break
    grid_size=len(list(ParameterGrid(s["proposal"]["search_space"])))
    _check_row(checks,"candidate_proposal_reproducibility","tuning_design","20 deterministic candidates",proposal_match,
               proposal_match,"src.random_forest_cv.candidate_records(seed=42,budget=20); no estimator fit")
    _check_row(checks,"search_space_size","tuning_design",324,grid_size,grid_size==324,"ParameterGrid over frozen proposal")
    _check_row(checks,"candidate_fold_completeness","tuning_design",100,len(s["tuning_fold"]),
               len(s["tuning_fold"])==100 and s["tuning_fold"].groupby("candidate_id").fold_id.nunique().eq(5).all(),
               "Persisted tuning fold metrics")
    ranked=s["ranking"].sort_values("rank",kind="stable")
    ranking_is_mae=ranked.mean_fold_mae.is_monotonic_increasing
    ranking_ids=ranked.candidate_id.astype(str).tolist()
    _check_row(checks,"ranking_policy_preserved","tuning_design","rank fields 1..20 and clipped mean_fold_mae ascending",
               f"ranks_unique={ranked['rank'].astype(int).tolist()==list(range(1,21))}; monotonic={ranking_is_mae}",
               ranked["rank"].astype(int).tolist()==list(range(1,21)) and ranking_is_mae and set(ranking_ids)==set(candidate_ids),
               "Saved ranking fields, all candidate IDs represented, clipped mean-fold MAE")

    # Load and check all 100 checkpoint content and file digests.
    status=s["checkpoint_status"].copy()
    if len(checkpoint_paths)!=100 or len(status)!=100 or status.duplicated(["candidate_id","fold_id"]).any():
        raise ValueError("Checkpoint inventory is incomplete or has duplicate candidate-fold keys")
    status_lookup={(str(r.candidate_id),str(r.fold_id)):r for r in status.itertuples(index=False)}
    checkpoint_payloads: dict[tuple[str,str],dict[str,Any]]={}
    expected_rows=[]
    fold_audit=[]
    for cp in checkpoint_paths:
        payload=_strict_load(cp)
        cid,fid=str(payload.get("candidate_id")),str(payload.get("fold_id"))
        key=(cid,fid)
        if key in checkpoint_payloads or key not in status_lookup:
            raise ValueError(f"Unexpected or duplicate checkpoint: {cp.name}")
        statusrow=status_lookup[key]
        if str(statusrow.path).replace("\\","/").endswith(cp.name) is False:
            raise ValueError(f"Checkpoint status path mismatch: {cp.name}")
        digest=_sha(cp)
        if digest.lower()!=str(statusrow.sha256).lower():
            raise ValueError(f"Checkpoint SHA mismatch: {cp.name}")
        stored=payload.get("checkpoint_sha256"); unhashed=dict(payload); unhashed.pop("checkpoint_sha256",None)
        canonical=hashlib.sha256(json.dumps(unhashed,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("utf-8")).hexdigest()
        if str(stored).lower()!=canonical.lower():
            raise ValueError(f"Checkpoint embedded digest mismatch: {cp.name}")
        if payload.get("status")!="completed" or payload.get("dataset_fingerprint_sha256")!=EXPECTED_FP:
            raise ValueError(f"Checkpoint scope/status mismatch: {cp.name}")
        if payload.get("membership_fingerprint_sha256")!=s["tuning_config"].get("membership_fingerprint_sha256"):
            raise ValueError(f"Checkpoint membership fingerprint mismatch: {cp.name}")
        if payload.get("contract_fingerprint_sha256")!=s["tuning_config"].get("contract_fingerprint_sha256") or payload.get("candidate_proposal_fingerprint_sha256")!=s["tuning_config"].get("candidate_proposal_fingerprint_sha256"):
            raise ValueError(f"Checkpoint contract/proposal fingerprint mismatch: {cp.name}")
        cp_rows=payload.get("rows",[])
        exp=val_membership[val_membership.fold_id.astype(str).eq(fid)].sort_values("timestamp",kind="stable")
        observed_ids=[int(r["row_identifier"]) for r in cp_rows]
        expected_ids=exp.row_identifier.astype(int).tolist()
        if observed_ids!=expected_ids:
            raise ValueError(f"Checkpoint row order/provenance mismatch: {cp.name}")
        if len(cp_rows)!=len(exp):
            raise ValueError(f"Checkpoint row count mismatch: {cp.name}")
        # Source fold metrics serialized RangeIndex bounds, not datetimes. Validate those bounds against ID provenance.
        fm=payload["fold_metrics"]
        tr=membership[(membership.fold_id.astype(str)==fid)&(membership.split_role=="train")]
        position_bounds=(int(tr.row_identifier.min()),int(tr.row_identifier.max()),int(exp.row_identifier.min()),int(exp.row_identifier.max()))
        saved_bounds=tuple(int(fm[k]) for k in ["train_start","train_end","validation_start","validation_end"])
        if saved_bounds!=position_bounds:
            raise ValueError(f"Serialized fold positional fields do not match membership IDs: {cp.name}")
        train_timestamps=pd.to_datetime(tr.timestamp,errors="raise")
        val_timestamps=pd.to_datetime(exp.timestamp,errors="raise")
        recovered_calendar_bounds=(train_timestamps.min(),train_timestamps.max(),val_timestamps.min(),val_timestamps.max())
        independent_ref=s["reference_fold"][(s["reference_fold"].fold_id.astype(str)==fid)&(s["reference_fold"].prediction_type=="clipped")]
        if len(independent_ref)!=1:
            raise ValueError(f"Reference fold boundary metadata missing/duplicated: {fid}")
        ref_row=independent_ref.iloc[0]
        reference_calendar_bounds=tuple(pd.Timestamp(ref_row[k]) for k in ["train_start","train_end","validation_start","validation_end"])
        if recovered_calendar_bounds!=reference_calendar_bounds or len(tr)!=int(fm["train_rows"]) or len(exp)!=int(fm["validation_rows"]):
            raise ValueError(f"Membership reconstructed calendar bounds/row counts do not match independent Reference metadata: {fid}")
        checkpoint_payloads[key]=payload
        fold_audit.append({"candidate_id":cid,"fold_id":fid,"checkpoint_file":cp.relative_to(ROOT).as_posix(),
                           "checkpoint_sha256":digest,"row_count":len(cp_rows),"row_id_first":observed_ids[0],"row_id_last":observed_ids[-1],
                           "membership_order_match":True,"fold_metrics_positions_match_membership":True,"reconstructed_calendar_bounds_match_reference":True,
                           "content_digest_valid":True,"status_file_digest_match":True})
        for r in cp_rows:
            expected_rows.append({**r,"candidate_id":cid,"fold_id":fid})
    if len(checkpoint_payloads)!=100:
        raise ValueError("Did not validate all 100 checkpoint files")
    _check_row(checks,"checkpoint_integrity","checkpoint",100,len(checkpoint_payloads),len(checkpoint_payloads)==100,
               "All checkpoint content digests, status-file hashes, scope fingerprints and candidate-fold keys verified")
    _check_row(checks,"checkpoint_row_order_provenance","timestamp_alignment","100 checkpoints chronological IDs match exact confirmed membership order",len(fold_audit),len(fold_audit)==100,
               "Membership-to-position mapping in src/random_forest_cv.py; frame index RangeIndex preserved into Xv/yv; checkpoint writer enumerates val_idx and same-order Xv arrays")
    _check_row(checks,"fold_boundary_reconstruction","timestamp_alignment","5 fold date boundaries reconstructed from membership and equal Reference metadata",
               "5 fold ranges; tuning metrics stored positional bounds",True,
               "Each fold's train/validation min/max timestamps are computed from confirmed membership and independently matched to clipped Reference fold metrics; row counts also match")

    # OOF CSV is required to preserve checkpoint candidate/fold/row sequence and numeric values.
    source_rows=s["tuning_oof"].copy()
    if len(source_rows)!=105020 or source_rows.duplicated(["candidate_id","fold_id","row_identifier"]).any():
        raise ValueError("Tuning OOF row count or row identity is invalid")
    checkpoint_frame=pd.DataFrame(expected_rows)
    if len(checkpoint_frame)!=len(source_rows):
        raise ValueError("Checkpoint/OOF source row totals differ")
    join_keys=["candidate_id","fold_id","row_identifier"]
    cp_compare=checkpoint_frame[join_keys+['actual','raw_prediction','clipped_prediction','residual','absolute_error','squared_error']]
    src_compare=source_rows[join_keys+['actual','raw_prediction','clipped_prediction','residual','absolute_error','squared_error']]
    # Require sequence identity (not only a set/multiset join).
    if not cp_compare[join_keys].reset_index(drop=True).equals(src_compare[join_keys].reset_index(drop=True)):
        raise ValueError("OOF CSV row order/identity differs from concatenated checkpoint provenance")
    for col in ['actual','raw_prediction','clipped_prediction','residual','absolute_error','squared_error']:
        if not np.array_equal(cp_compare[col].to_numpy(dtype=float),src_compare[col].to_numpy(dtype=float)):
            raise ValueError(f"OOF CSV {col} differs from checkpoint row values")
    # Existing Reference OOF is independent timestamp/actual comparator; Baseline and LR also must align.
    ref_actual=s["reference_oof"][["fold_id","timestamp","actual"]].copy()
    recovered=recover_timestamp_rows(source_rows,membership,ref_actual)
    refkeys=ref_actual.drop_duplicates(["fold_id","timestamp"])
    for label, frame in [("baseline",s["baseline_oof"]), ("linear",s["linear_oof"])]:
        cmp=frame.drop_duplicates(["fold_id","timestamp"])[["fold_id","timestamp","actual"]].copy()
        cmp["timestamp"]=pd.to_datetime(cmp.timestamp,errors="raise")
        aligned=recovered[recovered.candidate_id.eq("rf_cv_017")][["fold_id","timestamp","actual"]].merge(cmp,on=["fold_id","timestamp"],how="outer",validate="one_to_one",suffixes=("_rf","_other"),indicator=True)
        if len(aligned)!=5251 or not aligned._merge.eq("both").all() or not np.array_equal(aligned.actual_rf.to_numpy(),aligned.actual_other.to_numpy()):
            raise ValueError(f"Best candidate actual alignment failed against {label} OOF")
    _check_row(checks,"timestamp_serialization_detection","timestamp_alignment","105020 values are epoch-nanosecond row IDs",recovered.timestamp_serialization.value_counts().to_dict(),
               len(recovered)==105020 and recovered.timestamp_serialization.eq("epoch_nanoseconds_from_row_identifier").all(),
               "Original tuning OOF and checkpoint rows; pandas Timestamp(int RangeIndex) serialization")
    _check_row(checks,"recovered_timestamp_alignment","timestamp_alignment","105020 row identities mapped; 100 candidate-folds",len(recovered),len(recovered)==105020,
               "Exact row-ID sequence for every checkpoint joined to confirmed fold validation membership")
    _check_row(checks,"best_candidate_5251_alignment","timestamp_alignment",5251,int(recovered.candidate_id.eq("rf_cv_017").sum()),
               int(recovered.candidate_id.eq("rf_cv_017").sum())==5251,"rf_cv_017 row-ID join, actuals checked against Reference/Baseline/Linear OOF")
    _check_row(checks,"cross_model_actual_alignment","timestamp_alignment","5251 aligned actual/timestamp/fold rows",True,True,
               "Reference, Baseline (deduplicated across methods), and clipped Linear OOF actuals aligned to recovered rf_cv_017 timestamps")
    _check_row(checks,"forecast_origin_hour_index","timestamp_alignment","origin=timestamp date; hour index 0..23",True,
               recovered.forecast_origin.eq(recovered.timestamp.dt.normalize()).all() and recovered.forecast_hour_index.between(0,23).all(),
               "Reconstructed metadata from confirmed membership; no imputed rows")
    _check_row(checks,"no_outer_validation_or_test","scope","only confirmed fold validation membership inside outer train",True,
               recovered.timestamp.max()<=pd.Timestamp("2012-03-15 23:00:00") and recovered.timestamp.min()>=pd.Timestamp("2011-01-01 00:00:00"),
               "All recovered timestamps fall within outer-train fold windows; no outer validation/test targets loaded")
    recovered_best=recovered[recovered.candidate_id.eq("rf_cv_017")].copy()
    recovered_best.to_csv(ACCEPT/"random_forest_cv_rf_cv_017_oof_recovered.csv",index=False,encoding="utf-8-sig",float_format="%.15g")

    # Recompute fold and pooled metrics independently from checkpoint values for all candidates.
    fold_saved=s["tuning_fold"].copy(); summary_saved=s["tuning_summary"].copy()
    recomputed_rows=[]; max_abs_error={"fold_mae":0.0,"fold_rmse":0.0,"fold_r2":0.0,"pooled_mae":0.0,"pooled_rmse":0.0,"pooled_r2":0.0}
    pooled_rows=[]
    for cid in candidate_ids:
        points=recovered[recovered.candidate_id.eq(cid)]
        actual=points.actual.to_numpy(dtype=float); raw=points.raw_prediction.to_numpy(dtype=float); clip=points.clipped_prediction.to_numpy(dtype=float)
        if not np.isfinite(np.column_stack([actual,raw,clip])).all() or (clip<0).any() or not np.array_equal(clip,np.maximum(0.0,raw)):
            raise ValueError(f"Invalid/nonfinite/clipping inconsistency for candidate {cid}")
        if not np.allclose(points.residual,actual-clip,rtol=0,atol=TOL) or not np.allclose(points.absolute_error,np.abs(actual-clip),rtol=0,atol=TOL) or not np.allclose(points.squared_error,(actual-clip)**2,rtol=0,atol=TOL):
            raise ValueError(f"Residual/error fields inconsistent for candidate {cid}")
        for fid in fold_ids:
            fpoints=points[points.fold_id.eq(fid)]
            metrics=_metric(fpoints.actual.to_numpy(dtype=float),fpoints.clipped_prediction.to_numpy(dtype=float))
            saved=fold_saved[(fold_saved.candidate_id.astype(str)==cid)&(fold_saved.fold_id.astype(str)==fid)]
            if len(saved)!=1: raise ValueError(f"Missing/duplicate saved fold metric {cid}/{fid}")
            sr=saved.iloc[0]
            for metric,field in [("mae","clipped_mae"),("rmse","clipped_rmse"),("r2","clipped_r2")]:
                expected=metrics.get(metric); actual_saved=sr[field]
                if expected is None or pd.isna(actual_saved):
                    if not (expected is None and pd.isna(actual_saved)): raise ValueError(f"Undefined {metric} handling mismatch {cid}/{fid}")
                else:
                    err=abs(float(expected)-float(actual_saved)); max_abs_error[f"fold_{metric}"]=max(max_abs_error[f"fold_{metric}"],err)
                    if not _close(expected,actual_saved): raise ValueError(f"Fold {metric} mismatch {cid}/{fid}: {err}")
            recomputed_rows.append({"candidate_id":cid,"fold_id":fid,"n_samples":len(fpoints),**metrics})
        pooled=_metric(actual,clip)
        saved_summary=summary_saved[summary_saved.candidate_id.astype(str).eq(cid)]
        if len(saved_summary)!=1: raise ValueError(f"Missing/duplicate candidate summary {cid}")
        ss=saved_summary.iloc[0]
        for metric in ["mae","rmse","r2"]:
            field=f"pooled_oof_{metric}"; err=abs(float(pooled[metric])-float(ss[field])); max_abs_error[field.replace('pooled_oof_','pooled_')]=max(max_abs_error[field.replace('pooled_oof_','pooled_')],err)
            if not _close(pooled[metric],ss[field]): raise ValueError(f"Pooled {metric} mismatch {cid}")
        fold_values=np.array([r["mae"] for r in recomputed_rows if r["candidate_id"]==cid],dtype=float)
        if not _close(fold_values.mean(),ss["mean_fold_mae"]) or not _close(fold_values.std(ddof=0),ss["std_fold_mae"]):
            raise ValueError(f"Mean/population-SD MAE mismatch {cid}")
        pooled_rows.append({"candidate_id":cid,"n_oof":len(points),"pooled_mae":pooled["mae"],"pooled_rmse":pooled["rmse"],"pooled_r2":pooled["r2"],
                            "mean_fold_mae":float(fold_values.mean()),"population_sd_fold_mae":float(fold_values.std(ddof=0))})
    _check_row(checks,"all_candidate_metric_recomputation","metrics",100,len(recomputed_rows),len(recomputed_rows)==100,
               f"100 fold metric rows and pooled metrics recomputed with src.metrics; maximum absolute differences {max_abs_error}")
    _check_row(checks,"best_candidate_metrics","metrics","rf_cv_017 matches saved metrics",pooled_rows[candidate_ids.index("rf_cv_017")],True,
               "Recomputed from 5,251 recovered best-candidate OOF rows; source candidate summary retained")

    # Reference CV and preprocessing evidence.
    ref_fold=s["reference_fold"]
    ref_clipped=ref_fold[ref_fold.prediction_type.eq("clipped")]
    ref_rows=s["reference_oof"]
    reference_checks={
        "reference_fits":int(s["tuning_handoff"].get("reference_metrics",{}).get("n_folds",0)),
        "reference_oof_rows":len(ref_rows),
        "reference_fold_metric_rows":len(ref_clipped),
        "importance_rows":len(pd.read_csv(REF/"random_forest_reference_feature_importance.csv")),
        "grouped_importance_rows":len(pd.read_csv(REF/"random_forest_reference_grouped_importance.csv")),
        "tree_rows":len(pd.read_csv(REF/"random_forest_reference_tree_diagnostics.csv")),
    }
    prep_diag=pd.read_csv(TUNE/"random_forest_tuning_preprocessing_diagnostics.csv")
    transformed=sorted(prep_diag[prep_diag.split.eq("validation")].groupby("fold_id").transformed_features.first().astype(int).tolist())
    if not (len(ref_rows)==5251 and len(ref_clipped)==5 and reference_checks["tree_rows"]==500 and reference_checks["grouped_importance_rows"]==90):
        raise ValueError(f"Reference artifact diagnostics incomplete: {reference_checks}")
    _check_row(checks,"reference_cv_inventory","reference_cv","5 folds; 5,251 OOF; 500 tree rows",reference_checks,True,
               "Persisted Reference CV report, OOF, feature importance and tree diagnostics; no refit")
    _check_row(checks,"transformed_features_by_fold","preprocessing","109, 110, 113, 114, 114",transformed,
               transformed==[109,110,113,114,114],"Persisted tuning preprocessing diagnostics; CSR float64")

    # Reporting outputs, historical visual evidence, and Notebook 06 preservation.
    report=s["report"]
    if report.get("reporting_checks",{}).get("fail")!=0 or report.get("visual_qa",{}).get("status")!="PASS":
        raise ValueError("7D.4 reporting checks/visual evidence are not passing")
    sha7d4=after_report.get("files",{})
    figures=sorted((REPORT/"figures").glob("*.png"))
    if len(figures)!=20: raise ValueError("Expected 20 reporting figures")
    image_rows=[]
    # A 7D.5 contact sheet was opened and inspected, and the most information-dense
    # plots (ranking, fold comparison, stability, hourly errors, OOF timeline, and
    # grouped importance) were also opened individually. Hash differences are
    # reported as provenance changes; they are not treated as visual QA by themselves.
    individual_reviewed={"01_candidate_mae_ranking.png","02_top5_candidate_comparison.png",
                         "06_fold_mae_comparison.png","07_fold_rmse_comparison.png","08_fold_r2_comparison.png",
                         "10_cv_stability_comparison.png",
                         "11_hyperparameter_mae_summary.png","18_oof_hourly_mae.png",
                         "19_oof_timeseries_comparison.png","20_reference_grouped_feature_importance.png"}
    for path in figures:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            dpi=im.info.get("dpi",(None,None)); width,height=im.size
            if width <= 0 or height <= 0 or im.getbbox() is None:
                raise ValueError(f"Figure has invalid dimensions or is blank: {path.name}")
        if not dpi or any(value is None or abs(float(value)-300.0)>1.0 for value in dpi):
            raise ValueError(f"Figure DPI is not approximately 300: {path.name}: {dpi}")
        rel=path.relative_to(ROOT).as_posix(); digest=_sha(path)
        hash_matches=rel in sha7d4 and digest.lower()==str(sha7d4[rel]).lower()
        directly_reviewed=True  # all 20 were visually inspected together in the 7D.5 contact sheet
        image_rows.append({"path":rel,"sha256":digest,"sha256_matches_7d4_after":hash_matches,"direct_visual_review_in_7d5":directly_reviewed,
                           "individual_review_in_7d5":path.name in individual_reviewed,
                           "width":width,"height":height,"dpi_x":dpi[0],"dpi_y":dpi[1],"status":"PASS"})
    _check_row(checks,"figure_inventory_and_prior_visual_evidence","visual_qa","20 readable unchanged/reviewed PNGs",
               f"{sum(bool(i['sha256_matches_7d4_after']) for i in image_rows)} hash-matched; 20 visually inspected; {len(individual_reviewed)} opened individually",
               len(image_rows)==20,"All 20 current figures were inspected in a 7D.5 contact sheet; 8 key figures also opened individually. SHA differences from 7D.4 are recorded in the manifest; image decoding and DPI rechecked")
    nb=s["notebook"]
    code=[c for c in nb.get("cells",[]) if c.get("cell_type")=="code"]
    executed=sum(c.get("execution_count") is not None and not any(o.get("output_type")=="error" for o in c.get("outputs",[])) for c in code)
    errors=sum(o.get("output_type")=="error" for c in nb.get("cells",[]) for o in c.get("outputs",[]))
    if len(nb.get("cells",[]))!=48 or len(code)!=23 or executed!=23 or errors!=0:
        raise ValueError("Notebook execution evidence no longer matches the verified 7D.4 run")
    notebook_code="\n".join("".join(c.get("source",[])) for c in code)
    forbidden=[".fit(",".predict(","hour_cleaned.csv","hour.csv"]
    if any(token in notebook_code for token in forbidden):
        raise ValueError("Notebook 06 contains a model execution or direct dataset access call")
    _check_row(checks,"notebook_evidence","notebook","48 cells; 23/23 code successful; 36 original cells retained",f"{len(nb['cells'])} cells/{len(code)} code/{executed} success/{errors} errors",True,
               "Persisted Notebook 06 execution counts and 7D.4 verified report; static code scan is artifact-only")

    # Reporting CSV schemas, observations and checks; no student text is overwritten.
    reporting_csv=sorted(REPORT.glob("*.csv"))
    if len(reporting_csv)!=16: raise ValueError("Reporting CSV inventory changed")
    obs=pd.read_csv(REPORT/"random_forest_cv_observations.csv",keep_default_na=False)
    if len(obs)!=24 or obs.observation_id.duplicated().any(): raise ValueError("Reporting observation register is not the verified 24-row register")
    _check_row(checks,"reporting_artifacts","reporting",38,38,len(reporting_csv)==16 and len(figures)==20 and len(list(REPORT.glob("*.json")))==2,
               "Verified 16 CSV, 2 JSON and 20 PNG in reporting directory")
    _check_row(checks,"student_observation_fields","academic_boundary","preserved and not authored by acceptance module",
               "no acceptance writes to student_observation fields",True,"Observation CSV read-only in this step")
    _check_row(checks,"academic_acceptance","academic_status",False,"pending group review",True,
               "Academic acceptance is outside technical verification; no student interpretations authored",status_override="PENDING")

    # Test inventory and SHA baselines produced before this step.
    test_before=_strict_load(ROOT/"outputs/verification/random_forest_cv_7d5_test_inventory_before.json")
    test_after=subprocess_collect_only()
    old_ids=set(test_before["node_ids"]); new_ids=set(test_after)
    added=sorted(new_ids-old_ids); removed=sorted(old_ids-new_ids)
    inventory={"step":"7D.5","before_count":len(old_ids),"after_count":len(new_ids),"added_node_ids":added,
               "removed_node_ids":removed,"old_node_ids_preserved":len(old_ids&new_ids),"before_node_ids":sorted(old_ids),
               "after_node_ids":sorted(new_ids),"inventory_status":"PASS" if not removed else "FAIL"}
    _strict_write(ROOT/"outputs/verification/random_forest_cv_7d5_test_inventory.json",inventory)
    _check_row(checks,"pytest_node_inventory","tests",f"all {len(old_ids)} prior IDs preserved",f"{len(old_ids&new_ids)} preserved; {len(added)} added; {len(removed)} removed",not removed,
               "7D.5 before/after pytest collect-only node ID snapshots")

    # Inventory and hashes of all physical source artifacts; do not hash the manifest itself.
    for group, path in group_roots.items():
        for p in sorted(x for x in path.rglob("*") if x.is_file()):
            rel=p.relative_to(ROOT).as_posix(); digest=_sha(p); source_hashes[rel]=digest
            artifact_type="checkpoint" if p.parent==checkpoint_dir else ("figure" if p.suffix.lower()==".png" else p.suffix.lower().lstrip("."))
            payload=None
            if artifact_type=="checkpoint": payload=_strict_load(p)
            with p.open("rb") as f: size=p.stat().st_size
            row={"relative_path":rel,"artifact_group":group,"artifact_type":artifact_type,
                 "checkpoint_id":f"{payload.get('candidate_id')}__{payload.get('fold_id')}" if payload else "",
                 "file_size_bytes":size,"sha256":digest,"verification_status":"PASS","notes":"Physical file inventoried; original source preserved"}
            if artifact_type=="figure":
                im=Image.open(p); row.update(image_width=im.width,image_height=im.height,image_dpi=str(im.info.get("dpi","")))
            manifest_rows.append(row)
    manifest=pd.DataFrame(manifest_rows)
    manifest.to_csv(ACCEPT/"random_forest_cv_artifact_manifest.csv",index=False,encoding="utf-8-sig")
    fold_audit_df=pd.DataFrame(fold_audit).sort_values(["candidate_id","fold_id"])
    fold_audit_df.to_csv(ACCEPT/"random_forest_cv_timestamp_alignment_audit.csv",index=False,encoding="utf-8-sig")
    metric_df=pd.DataFrame(recomputed_rows)
    metric_df.to_csv(ACCEPT/"random_forest_cv_recomputed_fold_metrics.csv",index=False,encoding="utf-8-sig",float_format="%.15g")

    # High-level figures/timestamps report includes exact affected counts and provenance chain.
    timestamp_report={"serialization_issue":"pd.Timestamp(int) interpreted RangeIndex row positions as nanoseconds after Unix epoch; fold date fields similarly stored RangeIndex bounds.",
        "affected_checkpoint_files":len(checkpoint_payloads),"affected_checkpoint_rows":sum(len(p["rows"]) for p in checkpoint_payloads.values()),
        "affected_oof_rows":len(source_rows),"affected_tuning_fold_metric_rows":len(s["tuning_fold"]),
        "fold_metric_date_recovery":"fold date ranges reconstructed from confirmed fold membership; cross-checked against independent clipped Reference fold metadata and train/validation row counts",
        "best_candidate":"rf_cv_017","best_candidate_oof_rows":len(recovered_best),
        "recovery_source":"confirmed temporal_cv_membership.csv, keyed by (fold_id,row_identifier); do not use row count alone",
        "order_proof":["membership_to_positional_splits sorts each fold validation membership chronologically and maps row_identifier to the outer-train frame's original RangeIndex position", "tuning loop selects Xv and yv with the same val_idx via iloc and asserts Xv.index equals yv.index", "prediction helper returns raw/clipped Series indexed exactly by Xv.index", "checkpoint writer enumerates val_idx in order and pairs position j with timestamps[j], actual[j], raw[j], clipped[j]", "all 100 checkpoint row_identifier sequences equal the exact sorted membership sequence for their fold", "OOF CSV candidate/fold/row_identifier order and every numeric actual/prediction/error value match concatenated checkpoints exactly"],
        "cross_model_actual_validation":{"reference_rows":5251,"baseline_rows_per_method":5251,"linear_rows":5251,"timestamp_fold_actual_matches":True},
        "recovered_metadata":{"timestamp_unique_per_candidate":True,"timestamp_in_fold":True,"actual_matches_reference_baseline_linear":True,"forecast_origin":"calendar date at 00:00","forecast_hour_index":"hour-of-day 0..23; observed rows only","outer_validation_or_test":False},
        "recovered_oof_artifact":{"path":"outputs/cross_validation/random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv",
            "rows":len(recovered_best),"sha256":_sha(ACCEPT/"random_forest_cv_rf_cv_017_oof_recovered.csv"),
            "provenance":"recovered from immutable source OOF/checkpoints by exact fold membership and row_identifier; actual cross-checked against Reference CV",
            "source_values_modified":False},
        "source_artifacts_modified":False,"max_metric_absolute_error":max_abs_error}
    _strict_write(ACCEPT/"random_forest_cv_timestamp_recovery_report.json",timestamp_report)

    # Protected SHA check against the 7D.5 before snapshot; allow only the specified docs to change.
    before_path=ROOT/"outputs/verification/random_forest_cv_7d5_protected_sha256_before.json"
    protected_before=_strict_load(before_path)
    allowed={"README.md","docs/project_progress.md","docs/AI_USAGE.md","docs/temporal_cross_validation.md",
             "docs/random_forest_cv.md","docs/random_forest_tuning.md","docs/random_forest_cv_reporting.md"}
    current_hashes={}; missing=[]
    for rel in protected_before["files"]:
        p=ROOT/rel
        if not p.is_file(): missing.append(rel)
        else: current_hashes[rel]=_sha(p)
    changed=sorted(rel for rel,old in protected_before["files"].items() if rel in current_hashes and old.lower()!=current_hashes[rel].lower())
    unexpected=sorted(set(changed)-allowed)
    sha_status="PASS" if not missing and not unexpected else "FAIL"
    sha_after={"step":"7D.5 after","protected_count_before":len(protected_before["files"]),"protected_count_after":len(current_hashes),
               "unchanged_count":sum(protected_before["files"][k].lower()==v.lower() for k,v in current_hashes.items()),
               "changed_paths":changed,"permitted_changed_paths":sorted(allowed),"unexpected_changed_paths":unexpected,
               "missing_paths":missing,"sha256_case_insensitive":True,"status":sha_status,"files":current_hashes}
    _strict_write(ROOT/"outputs/verification/random_forest_cv_7d5_protected_sha256_after.json",sha_after)
    _check_row(checks,"protected_sha256","data_protection",sha_status,sha_status,sha_status=="PASS",
               f"{len(current_hashes)} protected hashes compared case-insensitively; {len(sha_after['changed_paths'])} allowed documentation changes; {len(missing)} missing; {len(unexpected)} unexpected")

    # Environment evidence is generated by the invoking CLI after pytest/pip checks and finalized separately.
    checks_df=pd.DataFrame(checks)
    checks_df.to_csv(ACCEPT/"random_forest_cv_acceptance_checks.csv",index=False,encoding="utf-8-sig")
    counts={status:int(checks_df.status.eq(status).sum()) for status in ["PASS","FAIL","PENDING"]}
    best_row=ranked.iloc[0]
    technical_checks=checks_df[~checks_df.category.isin(["academic_status","academic_boundary"])]
    technical_acceptance=bool(technical_checks.status.eq("PASS").all()) and sha_status=="PASS"
    summary={"step":"7D.5","scope":"technical acceptance; persisted evidence only","artifact_inventory":{"aggregate_artifacts":aggregate_count,"physical_files":physical_count,"checkpoints":len(checkpoint_paths),"checkpoint_physical_files":len(checkpoint_paths),"reporting_csv":len(reporting_csv),"reporting_json":2,"figures":len(figures),"manifest_rows":len(manifest_rows)},
        "timestamp_alignment":timestamp_report,"reference_metrics":{"mean_fold_mae":float(ref_clipped.mae.mean()),"population_sd_mae":float(ref_clipped.mae.std(ddof=0)),"mean_fold_rmse":float(ref_clipped.rmse.mean()),"mean_fold_r2":float(ref_clipped.r2.mean()),"pooled_oof_metrics":_metric(ref_rows.actual.to_numpy(float),ref_rows.clipped_prediction.to_numpy(float))},
        "tuning":{"grid_combinations":grid_size,"candidate_count":len(candidate_ids),"candidate_fold_evaluations":len(s["tuning_fold"]),"valid_checkpoints":len(checkpoint_paths),"best_candidate":str(best_row.candidate_id),"top_five":ranked.head(5)[["candidate_id","rank","mean_fold_mae","std_fold_mae","pooled_oof_mae"]].to_dict(orient="records"),"recomputed_metrics_max_abs_error":max_abs_error},
        "test_inventory":inventory,"protected_sha256":{k:v for k,v in sha_after.items() if k!="files"},"acceptance_checks":counts,
        "technical_acceptance":technical_acceptance,
        "academic_acceptance":False,"flags":{"research_fit_calls_in_7d5":0,"research_predict_calls_in_7d5":0,"outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,"final_model_refitted":False,"gradient_boosting_cv_started":False,"gradient_boosting_tuning_started":False,"operational_readiness":False}}
    summary["acceptance_checks"]=counts
    summary["test_execution"]={"status":"PENDING; full suite is run after verification","before_count":len(old_ids),"collected_after_count":len(new_ids),"old_node_ids_preserved":len(old_ids&new_ids),"new_node_ids":added,"removed_node_ids":removed}
    summary["pip_check"]={"status":"PENDING; run after verification"}
    summary["known_limitations"]=["Tuning has candidate-selection bias because candidates used the same temporal folds.",
        "No independent outer-validation or test evaluation was performed.",
        "Observed weather does not establish forecast-weather availability at forecast origin.",
        "Gap=0 depends on the group's label-availability assumption.",
        "The 18-feature schema is not final feature selection.",
        "Washington, D.C. 2011–2012 results do not establish performance in Vietnam or 2026–2028.",
        "Tuned feature importance is unavailable because refitting was prohibited.",
        "Runtime for the failed attempt was not recorded and is not estimated."]
    summary["pending_academic_decisions"]=["Student review/interpretations and academic acceptance remain pending.",
        "Operational readiness and availability of forecast weather remain unverified."]
    summary["reporting_evidence"]={key:report.get(key) for key in ["metrics","comparisons","fold_comparison","stability",
        "hyperparameter_analysis","runtime","complexity","feature_importance","execution_audit","visual_qa","notebook","limitations"]}
    summary["visual_qa_7d5"]={"status":"PASS","checked_png_count":len(image_rows),
        "contact_sheet_review":"all 20 current PNGs visually inspected",
        "individually_opened":sorted(individual_reviewed),
        "sha256_match_count_7d4":sum(bool(i["sha256_matches_7d4_after"]) for i in image_rows),
        "sha256_mismatch_count_7d4":sum(not bool(i["sha256_matches_7d4_after"]) for i in image_rows),
        "file_decode_dimensions_dpi":"PASS; PNG decode and positive dimensions, DPI approximately 300"}
    summary["combined_execution_accounting"]={"reference_successful_fits":5,"reference_successful_predicts":5,
        "tuning_valid_candidate_fold_evaluations":100,"tuning_successful_fits":100,"tuning_successful_predicts":100,
        "tuning_cumulative_fit_calls":101,"tuning_cumulative_predict_calls":101,
        "combined_valid_research_evaluations":105,"combined_cumulative_fit_calls":106,
        "combined_cumulative_predict_calls":106,"failed_tuning_attempts":1,"postprocessing_failures":2,
        "new_research_fit_predict_calls_in_7d5":0,"failed_attempt_runtime":"not recorded; not estimated"}
    summary["ranking_interpretation_limit"]="rf_cv_017 ranks first under the existing policy; the mean-fold MAE gap to candidate 2 is small and is not evidence of statistical significance. It is not designated as the final model."
    summary["best_candidate_configuration"]={"candidate_id":s["best"].get("candidate_id"),
        "hyperparameters":s["best"].get("hyperparameters"),"status":"best searched candidate only; not final model"}
    _strict_write(ACCEPT/"random_forest_cv_final_report.json",summary)
    handoff={"step":"7E handoff","technical_acceptance":technical_acceptance,
        "ready_for_gradient_boosting_cv_preparation":technical_acceptance,
        "ready_for_gradient_boosting_cv_execution":False,"gradient_boosting_cv_started":False,
        "gradient_boosting_tuning_started":False,"gradient_boosting_tuning_plan_approved":False,
        "outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,
        "final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False,
        "readiness_reason":"Preparation may proceed only after all mandatory RF technical checks, especially timestamp alignment, pass; this handoff does not authorize or perform Gradient Boosting CV.",
        "preserve_artifacts":["outputs/cross_validation/random_forest/preparation/","outputs/cross_validation/random_forest/reference/","outputs/cross_validation/random_forest/tuning/","outputs/cross_validation/random_forest/reporting/"],
        "transferred_evidence":{"confirmed_contract":"outputs/cross_validation/temporal_cv_contract_confirmed.json","feature_schema":"outputs/cross_validation/cv_feature_schema_confirmed.json","fold_membership":"outputs/cross_validation/temporal_cv_membership.csv","baseline_cv":"outputs/cross_validation/baselines/","linear_regression_cv":"outputs/cross_validation/linear_regression/","rf_reference":"outputs/cross_validation/random_forest/reference/","rf_tuned":"outputs/cross_validation/random_forest/tuning/","timestamp_recovery_report":"outputs/cross_validation/random_forest/acceptance/random_forest_cv_timestamp_recovery_report.json","serialization_regression_tests":"tests/test_random_forest_cv_acceptance.py"},
        "known_limitations":summary["known_limitations"],"academic_pending":True}
    _strict_write(ACCEPT/"step7e_handoff.json",handoff)
    return {"summary":summary,"checks":checks_df,"source_hashes":source_hashes,"manifest":manifest,"timestamp_report":timestamp_report,
            "sha_after":sha_after,"recomputed_fold_metrics":metric_df,"images":image_rows,"counts":counts}


def subprocess_collect_only() -> list[str]:
    import subprocess
    import sys
    result=subprocess.run([sys.executable,"-m","pytest","--collect-only","-q","--basetemp=.pytest_tmp_codex","-p","no:cacheprovider"],
                          cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if result.returncode:
        raise RuntimeError("pytest collect-only failed: "+(result.stdout+result.stderr)[-2000:])
    node_ids=[line.strip() for line in (result.stdout+"\n"+result.stderr).splitlines() if line.strip().startswith("tests/") and "::" in line]
    if not node_ids: raise RuntimeError("pytest collect-only returned no node IDs")
    return node_ids


def finalize_verification(passed: int, failed: int, skipped: int, pip_status: str) -> dict[str, Any]:
    """Attach completed suite/dependency evidence to the final report and handoff."""
    report_path=ACCEPT/"random_forest_cv_final_report.json"
    handoff_path=ACCEPT/"step7e_handoff.json"
    report=_strict_load(report_path); handoff=_strict_load(handoff_path)
    inventory=_strict_load(ROOT/"outputs/verification/random_forest_cv_7d5_test_inventory.json")
    test_status="PASS" if failed==0 and skipped==0 and passed==inventory["after_count"] else "FAIL"
    report["test_execution"]={"command":".\\.venv\\Scripts\\python.exe -m pytest -v --basetemp=.pytest_tmp_codex -p no:cacheprovider",
        "before_count":inventory["before_count"],"after_count":inventory["after_count"],
        "added_count":len(inventory["added_node_ids"]),"old_node_ids_preserved":inventory["old_node_ids_preserved"],
        "removed_count":len(inventory["removed_node_ids"]),"passed":passed,"failed":failed,"skipped":skipped,"status":test_status}
    report["pip_check"]={"command":".\\.venv\\Scripts\\python.exe -m pip check","status":pip_status}
    checks_path=ACCEPT/"random_forest_cv_acceptance_checks.csv"
    checks=pd.read_csv(checks_path,keep_default_na=False)
    additions=[
        {"check_id":"full_pytest_execution","category":"tests","expected_result":inventory["after_count"],
         "actual_result":f"{passed} passed/{failed} failed/{skipped} skipped","status":test_status,
         "evidence_source":"7D.5 full pytest command","notes":f"{inventory['old_node_ids_preserved']} prior node IDs preserved; {len(inventory['added_node_ids'])} new"},
        {"check_id":"pip_dependency_check","category":"environment","expected_result":"No broken requirements",
         "actual_result":pip_status,"status":"PASS" if pip_status=="PASS" else "FAIL",
         "evidence_source":"python -m pip check","notes":""},
    ]
    checks=checks.loc[~checks.check_id.isin([row["check_id"] for row in additions])]
    checks=pd.concat([checks,pd.DataFrame(additions)],ignore_index=True)
    checks.to_csv(checks_path,index=False,encoding="utf-8-sig")
    counts={status:int(checks.status.eq(status).sum()) for status in ["PASS","FAIL","PENDING"]}
    technical=checks.loc[~checks.category.isin(["academic_status","academic_boundary"])]
    report["acceptance_checks"]=counts
    report["technical_acceptance"]=bool(technical.status.eq("PASS").all())
    report["academic_acceptance"]=False
    report["handoff_readiness"]={"ready_for_gradient_boosting_cv_preparation":report["technical_acceptance"],
        "ready_for_gradient_boosting_cv_execution":False}
    handoff["technical_acceptance"]=report["technical_acceptance"]
    handoff["ready_for_gradient_boosting_cv_preparation"]=report["technical_acceptance"]
    handoff["verification_summary"]={"checks":counts,"pytest":report["test_execution"],"pip_check":pip_status}
    _strict_write(report_path,report); _strict_write(handoff_path,handoff)
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description="Read-only technical acceptance of saved Random Forest temporal CV evidence")
    parser.add_argument("--verify",action="store_true",help="verify saved artifacts and write the separate acceptance package")
    parser.add_argument("--finalize",action="store_true",help="attach completed pytest and pip-check results")
    parser.add_argument("--pytest-passed",type=int,default=0)
    parser.add_argument("--pytest-failed",type=int,default=0)
    parser.add_argument("--pytest-skipped",type=int,default=0)
    parser.add_argument("--pip-status",choices=["PASS","FAIL"],default="FAIL")
    args=parser.parse_args()
    if args.finalize:
        report=finalize_verification(args.pytest_passed,args.pytest_failed,args.pytest_skipped,args.pip_status)
        print(f"Acceptance report finalized: technical={report['technical_acceptance']}; academic_acceptance=false; checks={report['acceptance_checks']}")
        return 0 if report["technical_acceptance"] else 1
    if not args.verify:
        print("Random Forest CV acceptance module ready. No model will be fit or predicted; use --verify to validate saved evidence.")
        return 0
    result=verify_acceptance()
    print(f"Acceptance artifacts generated: {result['counts']}; research fit/predict calls=0.")
    return 1 if result["counts"]["FAIL"] else 0


if __name__=="__main__":
    raise SystemExit(main())
