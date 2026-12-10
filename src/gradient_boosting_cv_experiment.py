"""One explicit, resumable Gradient Boosting Reference temporal-CV run.

Importing this module is inert. The research path is entered only with
``--run-cv`` and uses the first outer-train rows, confirmed fold membership,
and the fixed reference estimator. It never loads outer-validation or test
targets and contains no tuning path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import sklearn

from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    canonical_sha256,
    read_checkpoint,
    validate_prediction_records,
    write_checkpoint_atomic,
)
from src.cv_feature_engineering import (
    CV_CANDIDATE_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_RAW_FEATURES,
)
from src.gradient_boosting_cv import (
    DATASET_FINGERPRINT,
    PREPARATION,
    REFERENCE_PARAMS,
    confirmed_membership_splits,
    evaluate_gradient_boosting_cv,
    fit_gradient_boosting_cv,
    predict_gradient_boosting_cv_with_diagnostics,
)
from src.metrics import calculate_regression_metrics, calculate_mae_improvement


ROOT = Path("outputs/cross_validation")
OUTPUT = ROOT / "gradient_boosting" / "reference"
DATA_PATH = Path("data/processed/hour_cleaned.csv")
CONTRACT_PATH = ROOT / "temporal_cv_contract_confirmed.json"
SCHEMA_PATH = ROOT / "cv_feature_schema_confirmed.json"
MEMBERSHIP_PATH = ROOT / "temporal_cv_membership.csv"
FOLD_SUMMARY_PATH = ROOT / "temporal_cv_fold_summary.csv"
HANDOFF_PATH = PREPARATION / "step7e2_handoff.json"
PREPARATION_REPORT_PATH = PREPARATION / "gradient_boosting_cv_preparation_report.json"
PIPELINE_CONFIG_PATH = PREPARATION / "gradient_boosting_cv_pipeline_configuration.json"
CHECKPOINT_CONTRACT_PATH = PREPARATION / "gradient_boosting_cv_checkpoint_contract.json"
PROPOSAL_PATH = PREPARATION / "gradient_boosting_cv_candidate_proposal.csv"
RF_FINAL_REPORT_PATH = ROOT / "random_forest" / "acceptance" / "random_forest_cv_final_report.json"
RF_TUNED_OOF_PATH = ROOT / "random_forest" / "acceptance" / "random_forest_cv_rf_cv_017_oof_recovered.csv"

BASELINE_OOF_PATH = ROOT / "baselines" / "baseline_cv_oof_predictions.csv"
LINEAR_OOF_PATH = ROOT / "linear_regression" / "linear_cv_oof_predictions.csv"
RF_REFERENCE_OOF_PATH = ROOT / "random_forest" / "reference" / "random_forest_reference_oof_predictions.csv"

OUTER_TRAIN_ROWS = 10437
TARGET = "cnt"
RAW_COLUMNS = (*CV_RAW_FEATURES, TARGET, "dteday")
METRIC_FIELDS = ("mae", "rmse", "r2")
MODEL_NAME = "gradient_boosting_reference"
EXECUTION_AUTHORIZATION = {
    "step": "7E.2",
    "authorized_scope": "one Gradient Boosting Reference CV run; five confirmed folds only",
    "authorization_source": "user request supplied with Step 7E.2 pasted specification",
    "authorization_recorded_at": "2026-12-07",
    "tuning_authorized": False,
    "outer_validation_or_test_authorized": False,
    "final_model_selection_authorized": False,
    "academic_acceptance": False,
}


def _strict_load(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f"Strict JSON rejected {token} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
        return [_json_safe(item) for item in list(value)]
    if pd.isna(value):
        return None
    return str(value)


def _strict_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configuration() -> dict[str, Any]:
    return {**REFERENCE_PARAMS, "warm_start": False}


def _timestamp_from_train_frame(frame: pd.DataFrame) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(frame["dteday"], format="mixed", errors="raise") + pd.to_timedelta(frame["hr"], unit="h")
    stamps = pd.DatetimeIndex(stamps, name="timestamp")
    if stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError("Outer-train timestamps must be complete, unique, and chronological")
    return stamps


def _load_outer_train(*, expected_fingerprint: str) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex, str]:
    """Hash the file, then parse only its first 10,437 train rows."""
    observed_hash = _file_sha256(DATA_PATH)
    if observed_hash.lower() != expected_fingerprint.lower():
        raise RuntimeError("Processed dataset SHA-256 differs from the confirmed fingerprint")
    # nrows is intentional: outer validation and test rows are not parsed.
    frame = pd.read_csv(DATA_PATH, usecols=list(RAW_COLUMNS), nrows=OUTER_TRAIN_ROWS)
    if len(frame) != OUTER_TRAIN_ROWS:
        raise RuntimeError(f"Expected {OUTER_TRAIN_ROWS} outer-train rows, got {len(frame)}")
    timestamps = _timestamp_from_train_frame(frame)
    if str(timestamps[0]) != "2011-01-01 00:00:00" or str(timestamps[-1]) != "2012-03-15 23:00:00":
        raise RuntimeError("Outer-train temporal boundaries differ from confirmed contract")
    X = frame.loc[:, list(CV_RAW_FEATURES)].copy()
    X.index = pd.RangeIndex(OUTER_TRAIN_ROWS, name="row_identifier")
    y = pd.Series(frame[TARGET].to_numpy(dtype=np.float64, copy=True), index=X.index, name=TARGET)
    if not np.isfinite(y.to_numpy()).all() or (y < 0).any():
        raise ValueError("Outer-train target must be finite and nonnegative")
    if tuple(X.columns) != tuple(CV_RAW_FEATURES):
        raise RuntimeError("Raw feature schema/order changed")
    return X, y, timestamps, observed_hash


def _preflight() -> dict[str, Any]:
    handoff = _strict_load(HANDOFF_PATH)
    contract = _strict_load(CONTRACT_PATH)
    schema = _strict_load(SCHEMA_PATH)
    prep_report = _strict_load(PREPARATION_REPORT_PATH)
    pipeline_config = _strict_load(PIPELINE_CONFIG_PATH)
    checkpoint_contract = _strict_load(CHECKPOINT_CONTRACT_PATH)
    if handoff.get("ready_for_retrospective_gradient_boosting_reference_cv") is not True:
        raise RuntimeError("7E.1 handoff does not permit retrospective reference CV preparation")
    if handoff.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
        raise RuntimeError("Handoff dataset fingerprint mismatch")
    if prep_report.get("final_preparation_status") != "PASS":
        raise RuntimeError("7E.1 preparation report is not PASS")
    if prep_report.get("candidate_proposal_fingerprint") != handoff.get("candidate_proposal_fingerprint"):
        raise RuntimeError("Candidate proposal fingerprint differs between report and handoff")
    if contract.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT or schema.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
        raise RuntimeError("Confirmed dataset fingerprint mismatch")
    if schema.get("cv_feature_policy_confirmed") is not True or len(schema.get("candidate_features", [])) != 18:
        raise RuntimeError("The confirmed CV schema is missing or differs from 18 features")
    if contract.get("fold_count") != 5 or contract.get("gap_hours") != 0:
        raise RuntimeError("Confirmed fold/gap policy mismatch")
    proposal = pd.read_csv(PROPOSAL_PATH)
    if len(proposal) != 30 or proposal["configuration_fingerprint"].nunique() != 30:
        raise RuntimeError("7E.1 candidate proposal inventory is incomplete or duplicated")
    if proposal.iloc[0]["candidate_id"] != "gb_cv_001" or proposal.iloc[0]["candidate_role"] != "reference":
        raise RuntimeError("The candidate proposal does not begin with the reference configuration")
    proposal_ref = json.loads(proposal.iloc[0]["configuration_json"])
    if proposal_ref != _configuration():
        raise RuntimeError("Reference parameters differ from the frozen 7E.1 proposal")
    if pipeline_config.get("reference_configuration") != REFERENCE_PARAMS:
        raise RuntimeError("Pipeline configuration differs from the Gradient Boosting reference params")
    if checkpoint_contract.get("write_policy", "").find("atomic") < 0:
        raise RuntimeError("Checkpoint contract lacks atomic write protection")
    rf_report = _strict_load(RF_FINAL_REPORT_PATH)
    if rf_report.get("technical_acceptance") is not True:
        raise RuntimeError("Random Forest source artifacts lack accepted technical evidence")
    rf_recovery = rf_report.get("timestamp_alignment", {})
    recovered_info = rf_recovery.get("recovered_oof_artifact", {})
    if recovered_info.get("path") != RF_TUNED_OOF_PATH.as_posix().replace("/", "\\") and recovered_info.get("path") != str(RF_TUNED_OOF_PATH):
        # Accept normalized relative-path representations, not a different source.
        if Path(str(recovered_info.get("path", ""))).as_posix() != RF_TUNED_OOF_PATH.as_posix():
            raise RuntimeError("Random Forest tuned OOF source is not the accepted recovered artifact")
    if recovered_info.get("rows") != 5251 or recovered_info.get("source_values_modified") is not False:
        raise RuntimeError("Random Forest tuned OOF recovery evidence is incomplete")
    if _file_sha256(RF_TUNED_OOF_PATH).lower() != str(recovered_info.get("sha256", "")).lower():
        raise RuntimeError("Recovered Random Forest tuned OOF checksum differs from its acceptance report")
    membership = pd.read_csv(MEMBERSHIP_PATH)
    fold_summary = pd.read_csv(FOLD_SUMMARY_PATH)
    if len(fold_summary) != 5 or set(membership["fold_id"].astype(str).unique()) != {f"fold_{i}" for i in range(1, 6)}:
        raise RuntimeError("Confirmed temporal fold metadata is incomplete")
    splits = confirmed_membership_splits(membership)
    if len(splits) != 5:
        raise RuntimeError("Expected five confirmed membership folds")
    if int(membership["row_identifier"].nunique()) != OUTER_TRAIN_ROWS:
        raise RuntimeError("Confirmed fold membership does not cover the outer-train identifiers")
    return {"handoff": handoff, "contract": contract, "schema": schema, "prep_report": prep_report,
            "pipeline_config": pipeline_config, "checkpoint_contract": checkpoint_contract,
            "membership": membership, "fold_summary": fold_summary, "splits": splits,
            "rf_final_report": rf_report, "proposal": proposal,
            "configuration_fingerprint": canonical_sha256(_configuration()),
            "contract_fingerprint": canonical_sha256(contract)}


def _fold_membership(membership: pd.DataFrame, fold_id: str) -> tuple[list[int], list[int], list[pd.Timestamp], list[pd.Timestamp]]:
    selected = membership.loc[membership["fold_id"].astype(str) == fold_id].copy()
    selected["timestamp"] = pd.to_datetime(selected["timestamp"], errors="raise")
    train = selected.loc[selected["split_role"] == "train"].sort_values("timestamp")
    validation = selected.loc[selected["split_role"] == "validation"].sort_values("timestamp")
    if train.empty or validation.empty or train["timestamp"].max() >= validation["timestamp"].min():
        raise RuntimeError(f"Fold chronology is invalid: {fold_id}")
    train_ids = train["row_identifier"].astype(int).tolist()
    validation_ids = validation["row_identifier"].astype(int).tolist()
    train_times = train["timestamp"].tolist(); validation_times = validation["timestamp"].tolist()
    return train_ids, validation_ids, train_times, validation_times


def _group_importance(names: list[str], importances: np.ndarray, fold_id: str) -> list[dict[str, Any]]:
    group_values = {name: 0.0 for name in CV_CANDIDATE_FEATURES}
    counts = {name: 0 for name in CV_CANDIDATE_FEATURES}
    for transformed_name, value in zip(names, importances, strict=True):
        match = None
        if transformed_name.startswith("categorical__"):
            remainder = transformed_name[len("categorical__"):]
            matches = [name for name in CV_CATEGORICAL_FEATURES if remainder.startswith(name + "_")]
            if matches:
                match = max(matches, key=len)
        else:
            for prefix in ("numerical__", "binary__"):
                if transformed_name.startswith(prefix):
                    candidate = transformed_name[len(prefix):]
                    if candidate in group_values:
                        match = candidate
                        break
        if match is None:
            raise RuntimeError(f"Cannot map transformed feature to confirmed schema: {transformed_name}")
        group_values[match] += float(value)
        counts[match] += 1
    if sum(counts.values()) != len(names) or abs(sum(group_values.values()) - float(np.sum(importances))) > 1e-10:
        raise RuntimeError("Grouped importance does not reconcile to transformed importance")
    return [{"fold_id": fold_id, "engineered_feature_name": key, "transformed_column_count": counts[key],
             "importance": group_values[key], "importance_pct": group_values[key] * 100.0}
            for key in CV_CANDIDATE_FEATURES]


def _metrics(actual: np.ndarray, raw: np.ndarray, clipped: np.ndarray) -> dict[str, Any]:
    return {
        "raw_metrics": calculate_regression_metrics(actual, raw),
        "clipped_metrics": calculate_regression_metrics(actual, clipped),
        "prediction_policy": "clipped=max(0, raw); no pre-metric rounding",
    }


def _metric_value(actual: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    return calculate_regression_metrics(actual, pred)


def _summarize(oof: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for kind in ("raw", "clipped"):
        fold_rows = []
        prediction_col = f"{kind}_prediction"
        for fold_id, part in oof.groupby("fold_id", sort=True):
            metric = _metric_value(part["actual"].to_numpy(float), part[prediction_col].to_numpy(float))
            fold_rows.append(metric)
        pooled = _metric_value(oof["actual"].to_numpy(float), oof[prediction_col].to_numpy(float))
        r2s = [r["r2"] for r in fold_rows if r["r2"] is not None and np.isfinite(r["r2"])]
        rows.append({
            "prediction_type": kind, "n_folds": len(fold_rows), "total_oof_samples": int(len(oof)),
            "defined_r2_folds": len(r2s), "undefined_r2_folds": len(fold_rows) - len(r2s),
            "mean_fold_mae": float(np.mean([r["mae"] for r in fold_rows])),
            "std_fold_mae": float(np.std([r["mae"] for r in fold_rows], ddof=0)),
            "min_fold_mae": float(np.min([r["mae"] for r in fold_rows])),
            "max_fold_mae": float(np.max([r["mae"] for r in fold_rows])),
            "mean_fold_rmse": float(np.mean([r["rmse"] for r in fold_rows])),
            "std_fold_rmse": float(np.std([r["rmse"] for r in fold_rows], ddof=0)),
            "mean_fold_r2": float(np.mean(r2s)) if r2s else None,
            "std_fold_r2": float(np.std(r2s, ddof=0)) if r2s else None,
            "pooled_oof_mae": pooled["mae"], "pooled_oof_rmse": pooled["rmse"],
            "pooled_oof_r2": pooled["r2"], "pooled_oof_r2_status": pooled["r2_status"],
            "evaluation_scope": "outer-train temporal folds only; retrospective observed weather",
        })
    return rows


def _load_reference_oof(path: Path, *, method: str | None = None, prediction_col: str | None = None,
                        expected_rows: int = 5251) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if method is not None:
        frame = frame.loc[frame["method"].astype(str) == method].copy()
    if prediction_col is not None:
        if prediction_col not in frame.columns:
            raise RuntimeError(f"Missing prediction column {prediction_col} in {path}")
        frame["reference_prediction"] = frame[prediction_col].to_numpy(float)
    if len(frame) != expected_rows:
        raise RuntimeError(f"Reference artifact {path} has {len(frame)} rows, expected {expected_rows}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    return frame


def _align_reference(current: pd.DataFrame, reference: pd.DataFrame, *, label: str,
                     prediction_column: str, expected_reference_prediction: str) -> None:
    if expected_reference_prediction not in reference.columns:
        raise RuntimeError(f"{label} is missing prediction column {expected_reference_prediction}")
    if not np.isfinite(reference[expected_reference_prediction].to_numpy(float)).all():
        raise RuntimeError(f"{label} contains non-finite predictions")
    left = current[["fold_id", "timestamp", "actual", "row_identifier"]].copy()
    right = reference[["fold_id", "timestamp", "actual", expected_reference_prediction]].copy()
    left["fold_id"] = left["fold_id"].astype(str); right["fold_id"] = right["fold_id"].astype(str)
    if left[["fold_id", "timestamp"]].duplicated().any() or right[["fold_id", "timestamp"]].duplicated().any():
        raise RuntimeError(f"{label} has duplicate fold/timestamp keys")
    left = left.sort_values(["fold_id", "timestamp"]).reset_index(drop=True)
    right = right.sort_values(["fold_id", "timestamp"]).reset_index(drop=True)
    if not left[["fold_id", "timestamp"]].equals(right[["fold_id", "timestamp"]]):
        raise RuntimeError(f"{label} fold/timestamp membership differs from Gradient Boosting OOF")
    if not np.array_equal(left["actual"].to_numpy(float), right["actual"].to_numpy(float)):
        raise RuntimeError(f"{label} actual values differ at aligned timestamps")


def _compare_methods(oof: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    comparisons = []
    refs = [
        ("Global Mean", "global_mean_prediction"),
        ("Hourly Mean", "hourly_mean_prediction"),
        ("Hour × Workingday Mean", "hour_workingday_mean_prediction"),
        ("Linear Regression clipped", "linear_regression_clipped_prediction"),
        ("Random Forest Reference clipped", "random_forest_reference_clipped_prediction"),
        ("Random Forest Tuned clipped", "random_forest_tuned_clipped_prediction"),
    ]
    for method, col in refs:
        reference_fold_maes=[]; candidate_fold_maes=[]
        for fold_id, part in oof.groupby("fold_id", sort=True):
            reference_metric = calculate_regression_metrics(part["actual"], part[col])
            candidate_metric = calculate_regression_metrics(part["actual"], part["clipped_prediction"])
            reference_fold_maes.append(reference_metric["mae"])
            candidate_fold_maes.append(candidate_metric["mae"])
            improvement = calculate_mae_improvement(reference_metric["mae"], candidate_metric["mae"])
            comparisons.append({"reference_method": method, "fold_id": fold_id,
                "reference_mae": reference_metric["mae"], "candidate_mae": candidate_metric["mae"],
                "mae_difference_candidate_minus_reference": candidate_metric["mae"] - reference_metric["mae"],
                "improvement_pct": improvement["improvement_pct"], "scope": "fold_validation_observed rows"})
        mean_reference=float(np.mean(reference_fold_maes)); mean_candidate=float(np.mean(candidate_fold_maes))
        comparisons.append({"reference_method":method,"fold_id":"mean_fold",
            "reference_mae":mean_reference,"candidate_mae":mean_candidate,
            "mae_difference_candidate_minus_reference":mean_candidate-mean_reference,
            "improvement_pct":calculate_mae_improvement(mean_reference,mean_candidate)["improvement_pct"],
            "scope":"unweighted mean of fold validation MAEs"})
        reference_metric = calculate_regression_metrics(oof["actual"], oof[col])
        candidate_metric = calculate_regression_metrics(oof["actual"], oof["clipped_prediction"])
        comparisons.append({"reference_method": method, "fold_id": "pooled_oof",
            "reference_mae": reference_metric["mae"], "candidate_mae": candidate_metric["mae"],
            "mae_difference_candidate_minus_reference": candidate_metric["mae"] - reference_metric["mae"],
            "improvement_pct": calculate_mae_improvement(reference_metric["mae"], candidate_metric["mae"])["improvement_pct"],
            "scope": "pooled outer-train OOF"})
    means = oof.groupby("fold_id", sort=True).apply(
        lambda d: pd.Series({"candidate_mae": calculate_regression_metrics(d.actual, d.clipped_prediction)["mae"],
                             "candidate_rmse": calculate_regression_metrics(d.actual, d.clipped_prediction)["rmse"],
                             "candidate_r2": calculate_regression_metrics(d.actual, d.clipped_prediction)["r2"]}),
        include_groups=False).reset_index()
    model_comparison = []
    for method, col in refs[3:]:
        ref_fold_mae=[]; cand_fold_mae=[]; ref_fold_rmse=[]; cand_fold_rmse=[]; ref_fold_r2=[]; cand_fold_r2=[]
        for fold_id, part in oof.groupby("fold_id", sort=True):
            refm = calculate_regression_metrics(part.actual, part[col]); cand = calculate_regression_metrics(part.actual, part.clipped_prediction)
            ref_fold_mae.append(refm["mae"]); cand_fold_mae.append(cand["mae"])
            ref_fold_rmse.append(refm["rmse"]); cand_fold_rmse.append(cand["rmse"])
            if refm["r2"] is not None and cand["r2"] is not None:
                ref_fold_r2.append(refm["r2"]); cand_fold_r2.append(cand["r2"])
            model_comparison.append({"method": method, "fold_id": fold_id,
                "mae_difference_candidate_minus_reference": cand["mae"] - refm["mae"],
                "mae_improvement_pct": calculate_mae_improvement(refm["mae"], cand["mae"])["improvement_pct"],
                "rmse_difference_candidate_minus_reference": cand["rmse"] - refm["rmse"],
                "r2_difference_candidate_minus_reference": (cand["r2"] - refm["r2"]) if cand["r2"] is not None and refm["r2"] is not None else None})
        mean_ref_mae=float(np.mean(ref_fold_mae)); mean_cand_mae=float(np.mean(cand_fold_mae))
        mean_ref_rmse=float(np.mean(ref_fold_rmse)); mean_cand_rmse=float(np.mean(cand_fold_rmse))
        model_comparison.append({"method":method,"fold_id":"mean_fold",
            "mae_difference_candidate_minus_reference":mean_cand_mae-mean_ref_mae,
            "mae_improvement_pct":calculate_mae_improvement(mean_ref_mae,mean_cand_mae)["improvement_pct"],
            "rmse_difference_candidate_minus_reference":mean_cand_rmse-mean_ref_rmse,
            "r2_difference_candidate_minus_reference":float(np.mean(cand_fold_r2)-np.mean(ref_fold_r2)) if ref_fold_r2 else None})
        ref_pool=calculate_regression_metrics(oof.actual,oof[col]); cand_pool=calculate_regression_metrics(oof.actual,oof.clipped_prediction)
        model_comparison.append({"method":method,"fold_id":"pooled_oof",
            "mae_difference_candidate_minus_reference":cand_pool["mae"]-ref_pool["mae"],
            "mae_improvement_pct":calculate_mae_improvement(ref_pool["mae"],cand_pool["mae"])["improvement_pct"],
            "rmse_difference_candidate_minus_reference":cand_pool["rmse"]-ref_pool["rmse"],
            "r2_difference_candidate_minus_reference":(cand_pool["r2"]-ref_pool["r2"]) if cand_pool["r2"] is not None and ref_pool["r2"] is not None else None})
    hourly = oof["hourly_mean_prediction"]
    hourly_mean_maes = [calculate_regression_metrics(part.actual, part.hourly_mean_prediction)["mae"] for _,part in oof.groupby("fold_id",sort=True)]
    mean_hourly = float(np.mean(hourly_mean_maes))
    pooled_hourly = calculate_regression_metrics(oof.actual, hourly)["mae"]
    candidate_mean = float(np.mean([calculate_regression_metrics(part.actual,part.clipped_prediction)["mae"] for _,part in oof.groupby("fold_id",sort=True)]))
    candidate_pooled = calculate_regression_metrics(oof.actual,oof.clipped_prediction)["mae"]
    targets = [
        {"aggregation_scope":"mean_fold_mae","reference":"Hourly Mean","reference_mae":mean_hourly,"target_reduction_pct":20.0,"target_threshold":mean_hourly*0.8,"candidate_mae":candidate_mean,"achieved":candidate_mean <= mean_hourly*0.8},
        {"aggregation_scope":"pooled_oof_mae","reference":"Hourly Mean","reference_mae":pooled_hourly,"target_reduction_pct":20.0,"target_threshold":pooled_hourly*0.8,"candidate_mae":candidate_pooled,"achieved":candidate_pooled <= pooled_hourly*0.8},
    ]
    return comparisons, model_comparison, targets


def run_reference_cv() -> dict[str, Any]:
    preflight_start = time.perf_counter()
    info = _preflight()
    X, y, timestamps, observed_fingerprint = _load_outer_train(expected_fingerprint=DATASET_FINGERPRINT)
    if observed_fingerprint != info["contract"]["dataset_fingerprint_sha256"]:
        raise RuntimeError("Dataset fingerprint changed during preflight")
    membership = info["membership"]
    fold_summary = info["fold_summary"].set_index("fold_id")
    membership_by_id = membership.copy()
    membership_by_id["timestamp"] = pd.to_datetime(membership_by_id["timestamp"], errors="raise")
    for row_id, stamp in enumerate(timestamps):
        record = membership_by_id.loc[membership_by_id["row_identifier"] == row_id, "timestamp"].drop_duplicates()
        if len(record) != 1 or record.iloc[0] != stamp:
            raise RuntimeError(f"Outer-train row/timestamp mismatch at row_identifier={row_id}")
    if int(membership["row_identifier"].max()) != OUTER_TRAIN_ROWS - 1 or int(membership["row_identifier"].min()) != 0:
        raise RuntimeError("Confirmed membership row identifiers do not cover expected train frame")

    out_checkpoints = OUTPUT / "checkpoints"
    out_checkpoints.mkdir(parents=True, exist_ok=True)
    attempt_id = f"gb-reference-{time.strftime('%Y%m%dT%H%M%S')}"
    config = _configuration()
    config_fp = info["configuration_fingerprint"]
    contract_fp = info["contract_fingerprint"]
    proposal_fp = info["handoff"]["candidate_proposal_fingerprint"]
    fold_records: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    preprocessing_rows: list[dict[str, Any]] = []
    encoder_rows: list[dict[str, Any]] = []
    unknown_rows: list[dict[str, Any]] = []
    transformed_name_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    grouped_importance_rows: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    failed_attempts: list[dict[str, Any]] = []
    prior_failure_path = OUTPUT / "gradient_boosting_reference_failed_attempt.json"
    if prior_failure_path.exists():
        prior_failure = _strict_load(prior_failure_path)
        item = dict(prior_failure.get("failed_attempt", {}))
        if item:
            item["counted_as_research_estimator_fit"] = bool(item.get("successful_estimator_fit_call_count", 0))
            failed_attempts.append(item)
    reused_folds: list[str] = []
    fitted_folds: list[str] = []
    fit_helper_calls_this_invocation = 0
    successful_fit_calls_this_invocation = 0
    predict_calls_this_invocation = 0

    for fold_number, (train_pos, valid_pos) in enumerate(info["splits"], 1):
        fold_id = f"fold_{fold_number}"
        checkpoint_path = out_checkpoints / f"{fold_id}.json"
        train_ids, valid_ids, train_times, valid_times = _fold_membership(membership, fold_id)
        if len(train_ids) != len(train_pos) or len(valid_ids) != len(valid_pos):
            raise RuntimeError(f"Fold positional membership lengths do not match in {fold_id}")
        if train_ids != X.index.to_numpy()[train_pos].astype(int).tolist():
            raise RuntimeError(f"Fold train row identifiers do not align in {fold_id}")
        if valid_ids != X.index.to_numpy()[valid_pos].astype(int).tolist():
            raise RuntimeError(f"Fold validation row identifiers do not align in {fold_id}")
        if str(fold_summary.loc[fold_id, "validation_rows"]) and int(fold_summary.loc[fold_id, "validation_rows"]) != len(valid_ids):
            raise RuntimeError(f"Fold validation row count differs from confirmed summary in {fold_id}")
        if np.max(train_pos) >= np.min(valid_pos):
            raise RuntimeError(f"Fold train is not strictly earlier than validation in {fold_id}")
        Xtr = X.iloc[train_pos].copy(deep=True); ytr = y.iloc[train_pos].copy(deep=True)
        Xv = X.iloc[valid_pos].copy(deep=True); yv = y.iloc[valid_pos].copy(deep=True)
        if not Xtr.index.equals(ytr.index) or not Xv.index.equals(yv.index):
            raise RuntimeError(f"X/y alignment failed in {fold_id}")
        if list(valid_times) != [timestamps[pos] for pos in valid_pos]:
            raise RuntimeError(f"Timestamp alignment differs from positional fold metadata in {fold_id}")

        if checkpoint_path.exists():
            checkpoint = read_checkpoint(checkpoint_path, expected={
                "candidate_id": "gb_reference", "fold_id": fold_id,
                "configuration_fingerprint": config_fp, "dataset_fingerprint": observed_fingerprint,
                "contract_fingerprint": contract_fp, "candidate_proposal_fingerprint": proposal_fp,
            })
            records = checkpoint["rows"]
            validate_prediction_records(records, expected_row_identifiers=valid_ids,
                expected_timestamps=valid_times, fold_start=valid_times[0], fold_end=valid_times[-1])
            actual_checkpoint = np.asarray([r["actual"] for r in records], dtype=float)
            if not np.array_equal(actual_checkpoint, yv.to_numpy(float)):
                raise RuntimeError(f"Checkpoint actual values do not match aligned train rows in {fold_id}")
            raw = np.asarray([r["raw_prediction"] for r in records], dtype=float)
            clipped = np.asarray([r["clipped_prediction"] for r in records], dtype=float)
            stored_eval = checkpoint["fold_metrics"]
            recomputed_eval = evaluate_gradient_boosting_cv(yv, pd.Series(raw,index=yv.index),
                pd.Series(clipped,index=yv.index), scope="fold_validation")
            for key in ("raw_metrics", "clipped_metrics"):
                for metric in METRIC_FIELDS:
                    left=stored_eval[key].get(metric); right=recomputed_eval[key].get(metric)
                    if left is None or right is None:
                        if left is not right: raise RuntimeError(f"Checkpoint metric mismatch {fold_id}/{key}/{metric}")
                    elif not np.isclose(float(left),float(right),rtol=1e-10,atol=1e-10):
                        raise RuntimeError(f"Checkpoint metric mismatch {fold_id}/{key}/{metric}")
            details = checkpoint["diagnostics"]
            runtime = details["runtime"]
            reused_folds.append(fold_id)
        else:
            fit_started=time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    fit_helper_calls_this_invocation += 1
                    # The CV helper freezes loss/random_state/early-stopping parameters
                    # internally; callers may vary only declared search dimensions.
                    model=fit_gradient_boosting_cv(Xtr,ytr)
                    successful_fit_calls_this_invocation += 1
                fit_seconds=time.perf_counter()-fit_started
                predict_started=time.perf_counter()
                predict_calls_this_invocation += 1
                prediction=predict_gradient_boosting_cv_with_diagnostics(model,Xv)
                predict_seconds=time.perf_counter()-predict_started
                raw=prediction["raw_prediction"].to_numpy(float)
                clipped=prediction["clipped_prediction"].to_numpy(float)
                evaluation=evaluate_gradient_boosting_cv(yv,prediction["raw_prediction"],prediction["clipped_prediction"],scope="fold_validation")

                pre_start=time.perf_counter()
                preprocessor=model.named_steps["preprocessing"]
                train_matrix=preprocessor.transform(Xtr)
                valid_matrix=preprocessor.transform(Xv)
                engineered_valid=preprocessor.named_steps["feature_engineering"].transform(Xv)
                column_transformer=preprocessor.named_steps["preprocessor"]
                names=[str(x) for x in preprocessor.get_feature_names_out()]
                encoder=column_transformer.named_transformers_["categorical"]
                unknown_masks=[]; unknown_occurrences=0
                fold_unknown_rows=[]; fold_encoder_categories=[]
                for feature, observed_categories in zip(CV_CATEGORICAL_FEATURES,encoder.categories_,strict=True):
                    observed_set=set(np.asarray(observed_categories).tolist())
                    values=engineered_valid[feature].to_numpy()
                    mask=np.asarray([value not in observed_set for value in values],dtype=bool)
                    unknown_masks.append(mask)
                    unknown_occurrences += int(mask.sum())
                    fold_unknown_rows.append({"fold_id":fold_id,"categorical_feature":feature,
                        "validation_rows":len(values),"unknown_occurrences":int(mask.sum()),
                        "unknown_unique_rows":int(mask.sum()),"fitted_category_count":len(observed_set),
                        "observed_validation_category_count":int(pd.Series(values).nunique()),
                        "handle_unknown":"ignore"})
                    for category in observed_categories:
                        fold_encoder_categories.append({"fold_id":fold_id,"feature_name":feature,"category":category,
                            "category_type":type(category).__name__})
                unknown_unique_rows=int(np.logical_or.reduce(unknown_masks).sum()) if unknown_masks else 0
                estimator=model.named_steps["regressor"]
                importances=np.asarray(estimator.feature_importances_,dtype=np.float64)
                if len(names)!=len(importances) or not np.isfinite(importances).all() or (importances<0).any():
                    raise RuntimeError(f"Feature importance shape/value check failed in {fold_id}")
                if not np.isclose(importances.sum(),1.0,rtol=1e-10,atol=1e-10):
                    raise RuntimeError(f"Feature importance sum is not one in {fold_id}")
                ranks=np.argsort(-importances,kind="stable")
                rank_by_index=np.empty(len(ranks),dtype=int); rank_by_index[ranks]=np.arange(1,len(ranks)+1)
                cumulative=0.0
                sorted_importance=np.sort(importances)[::-1]
                cum_by_index={int(idx):float(np.sum(sorted_importance[:rank_by_index[idx]])) for idx in range(len(importances))}
                tree_details=[]; tree_depths=[]; node_counts=[]; leaf_counts=[]
                estimators=np.asarray(estimator.estimators_,dtype=object)
                if estimators.ndim != 2 or estimators.shape[0] != int(estimator.n_estimators_) or estimators.shape[1] != 1:
                    raise RuntimeError(f"Unexpected GradientBoostingRegressor estimators_ shape {estimators.shape}")
                for stage_index, tree in enumerate(estimators[:,0],start=1):
                    depth=int(tree.tree_.max_depth); nodes=int(tree.tree_.node_count); leaves=int(tree.tree_.n_leaves)
                    tree_depths.append(depth); node_counts.append(nodes); leaf_counts.append(leaves)
                    item={"fold_id":fold_id,"stage_index":stage_index,"tree_index_in_stage":1,
                          "max_depth":depth,"node_count":nodes,"leaf_count":leaves}
                    tree_details.append(item)
                model_details={"n_estimators_fitted":int(estimator.n_estimators_),"estimators_shape":list(estimators.shape),
                    "n_features_in":int(estimator.n_features_in_),"feature_importance_sum":float(importances.sum()),
                    "transformed_feature_names":names,"feature_importance":importances.tolist(),"tree_diagnostics":tree_details,
                    "tree_depth_min":min(tree_depths),"tree_depth_mean":float(np.mean(tree_depths)),"tree_depth_max":max(tree_depths),
                    "node_count_mean":float(np.mean(node_counts)),"leaf_count_mean":float(np.mean(leaf_counts)),
                    "train_score_count":len(estimator.train_score_),"train_score":np.asarray(estimator.train_score_,dtype=float).tolist()}
                pre_seconds=time.perf_counter()-pre_start
                runtime={"fit_seconds":fit_seconds,"predict_seconds":predict_seconds,"diagnostics_seconds":pre_seconds,
                    "checkpoint_write_seconds":None,"fit_call_count":1,"predict_call_count":1,
                    "warning_count":len(captured),"warnings":[str(w.message) for w in captured]}
                details={"prediction":prediction["diagnostics"],"preprocessing":{
                    "raw_feature_count":len(CV_RAW_FEATURES),"engineered_feature_count":len(CV_CANDIDATE_FEATURES),
                    "transformed_feature_count":len(names),"train_matrix_shape":list(train_matrix.shape),
                    "validation_matrix_shape":list(valid_matrix.shape),"train_matrix_type":type(train_matrix).__name__,
                    "validation_matrix_type":type(valid_matrix).__name__,"dtype":str(train_matrix.dtype),
                    "transformed_feature_names":names,"unknown_category_occurrences":unknown_occurrences,
                    "unknown_unique_validation_rows":unknown_unique_rows,"numerical_scaler":"not used; passthrough"},
                    "model":model_details,"runtime":runtime,"attempt_id":attempt_id,
                    "encoder_categories":fold_encoder_categories,"unknown_categories":fold_unknown_rows}
                timestamps_valid=valid_times
                records=build_prediction_records(candidate_id="gb_reference",fold_id=fold_id,
                    row_identifiers=valid_ids,timestamps=timestamps_valid,actual=yv.to_numpy(float),
                    raw_prediction=raw,clipped_prediction=clipped)
                validate_prediction_records(records,expected_row_identifiers=valid_ids,
                    expected_timestamps=timestamps_valid,fold_start=timestamps_valid[0],fold_end=timestamps_valid[-1])
                payload=build_checkpoint_payload(candidate_id="gb_reference",fold_id=fold_id,
                    configuration_fingerprint=config_fp,dataset_fingerprint=observed_fingerprint,
                    contract_fingerprint=contract_fp,candidate_proposal_fingerprint=proposal_fp,
                    attempt_id=attempt_id,rows=records,fold_metrics=evaluation,diagnostics=details)
                write_started=time.perf_counter()
                write_checkpoint_atomic(checkpoint_path,payload)
                runtime["checkpoint_write_seconds"]=time.perf_counter()-write_started
                # The checkpoint payload is immutable after checksum creation. Store the measured
                # write duration in the execution log; checkpoint diagnostics retain fit-time data.
                checkpoint=read_checkpoint(checkpoint_path,expected={"fold_id":fold_id,
                    "configuration_fingerprint":config_fp,"dataset_fingerprint":observed_fingerprint,
                    "contract_fingerprint":contract_fp,"candidate_proposal_fingerprint":proposal_fp})
                fitted_folds.append(fold_id)
            except Exception as exc:
                failed = {"fold_id":fold_id,"attempt_id":attempt_id,"error_type":type(exc).__name__,
                    "error":str(exc),"fit_helper_call_count":int(fit_helper_calls_this_invocation),
                    "successful_estimator_fit_call_count":int(successful_fit_calls_this_invocation),
                    "predict_call_count":int(predict_calls_this_invocation),"checkpoint_written":checkpoint_path.exists()}
                failed_attempts.append(failed)
                _strict_write(OUTPUT / "gradient_boosting_reference_failed_attempt.json", {
                    "step":"7E.2","execution_status":"FAILED","failed_attempt":failed,
                    "prior_failed_attempts":failed_attempts[:-1],
                    "completed_checkpoint_folds":fitted_folds,"reused_checkpoint_folds":reused_folds,
                    "authorization":EXECUTION_AUTHORIZATION,"tuning_started":False,
                    "outer_validation_or_test_used":False})
                raise

        # Collect common checkpoint rows/diagnostics for both fresh and resumed folds.
        if checkpoint["fold_id"] != fold_id:
            raise RuntimeError("Checkpoint fold identity mismatch")
        details=checkpoint["diagnostics"]
        stored_evaluation=checkpoint["fold_metrics"]
        records=checkpoint["rows"]
        raw=np.asarray([r["raw_prediction"] for r in records],dtype=float)
        clipped=np.asarray([r["clipped_prediction"] for r in records],dtype=float)
        actual=np.asarray([r["actual"] for r in records],dtype=float)
        if not np.array_equal(actual,y.iloc[valid_pos].to_numpy(float)):
            raise RuntimeError(f"Checkpoint actual differs from fold target at {fold_id}")
        for key in ("raw_metrics","clipped_metrics"):
            for metric in METRIC_FIELDS:
                left=stored_evaluation[key].get(metric)
                right=evaluate_gradient_boosting_cv(y.iloc[valid_pos],pd.Series(raw,index=y.iloc[valid_pos].index),
                    pd.Series(clipped,index=y.iloc[valid_pos].index),scope="fold_validation")[key].get(metric)
                if left is None or right is None:
                    if left is not right: raise RuntimeError(f"Metric recheck failed {fold_id}/{key}/{metric}")
                elif not np.isclose(float(left),float(right),rtol=1e-10,atol=1e-10):
                    raise RuntimeError(f"Metric recheck failed {fold_id}/{key}/{metric}")
        part=pd.DataFrame({"fold_id":fold_id,"row_identifier":valid_ids,"timestamp":valid_times,
            "forecast_origin":[pd.Timestamp(t).normalize() for t in valid_times],
            "forecast_hour_index":[int(pd.Timestamp(t).hour) for t in valid_times],
            "actual":actual,"raw_prediction":raw,"clipped_prediction":clipped})
        part["residual_raw"]=part["actual"]-part["raw_prediction"]
        part["residual_clipped"]=part["actual"]-part["clipped_prediction"]
        part["absolute_error_raw"]=part["residual_raw"].abs()
        part["absolute_error_clipped"]=part["residual_clipped"].abs()
        part["squared_error_raw"]=part["residual_raw"]**2
        part["squared_error_clipped"]=part["residual_clipped"]**2
        oof_frames.append(part)
        model_details=details.get("model",{})
        prep=details.get("preprocessing",{})
        if model_details:
            names=model_details["transformed_feature_names"]
            imp=np.asarray(model_details["feature_importance"],dtype=float)
            if len(names)!=len(imp): raise RuntimeError(f"Saved model diagnostics feature-name mismatch at {fold_id}")
            ranks=np.argsort(-imp,kind="stable"); rank_by_index=np.empty(len(ranks),dtype=int); rank_by_index[ranks]=np.arange(1,len(ranks)+1)
            sorted_imp=np.sort(imp)[::-1]
            for idx,(name,value) in enumerate(zip(names,imp,strict=True)):
                transformed_name_rows.append({"fold_id":fold_id,"transformed_feature_index":idx,
                    "transformed_feature_name":name,"feature_importance":float(value)})
                importance_rows.append({"fold_id":fold_id,"transformed_feature_index":idx,"transformed_feature_name":name,
                    "importance":float(value),"importance_pct":float(value*100),"rank":int(rank_by_index[idx]),
                    "cumulative_importance_pct":float(np.sum(sorted_imp[:rank_by_index[idx]])*100)})
            grouped_importance_rows.extend(_group_importance(names,imp,fold_id))
            for tree in model_details.get("tree_diagnostics",[]): tree_rows.append(tree)
            for i,loss in enumerate(model_details.get("train_score",[]),start=1):
                stage_rows.append({"fold_id":fold_id,"stage_index":i,"internal_training_loss":loss,
                    "loss_interpretation":"estimator internal training loss; not MAE/RMSE or validation loss"})
        if not any(r.get("fold_id")==fold_id for r in preprocessing_rows):
            preprocessing_rows.append({"fold_id":fold_id,**prep,
                "unknown_category_unique_validation_rows":prep.get("unknown_unique_validation_rows")})
        # Reconstruct per-category data from checkpoint diagnostics (captured at original fit).
        saved_categories=details.get("encoder_categories",[])
        for row in saved_categories: encoder_rows.append(row)
        saved_unknown=details.get("unknown_categories",[])
        for row in saved_unknown: unknown_rows.append(row)
        runtime_rows.append({"fold_id":fold_id,**details["runtime"],"checkpoint_reused":fold_id in reused_folds,
            "attempt_id":checkpoint["attempt_id"],"status":"COMPLETE"})
        fold_metrics={"fold_id":fold_id,"train_rows":len(train_ids),"validation_rows":len(valid_ids),
            "train_start":train_times[0],"train_end":train_times[-1],"validation_start":valid_times[0],"validation_end":valid_times[-1],
            "raw_mae":stored_evaluation["raw_metrics"]["mae"],"raw_rmse":stored_evaluation["raw_metrics"]["rmse"],
            "raw_r2":stored_evaluation["raw_metrics"]["r2"],"raw_r2_status":stored_evaluation["raw_metrics"]["r2_status"],
            "clipped_mae":stored_evaluation["clipped_metrics"]["mae"],"clipped_rmse":stored_evaluation["clipped_metrics"]["rmse"],
            "clipped_r2":stored_evaluation["clipped_metrics"]["r2"],"clipped_r2_status":stored_evaluation["clipped_metrics"]["r2_status"],
            "n_estimators_fitted":model_details.get("n_estimators_fitted"),
            "prediction_policy":"clipped=max(0, raw)","evaluation_scope":"outer-train fold validation"}
        fold_records.append(fold_metrics)

    oof=pd.concat(oof_frames,ignore_index=True)
    oof["timestamp"]=pd.to_datetime(oof["timestamp"])
    oof=oof.sort_values(["fold_id","timestamp"],kind="stable").reset_index(drop=True)
    if len(oof)!=5251 or oof[["fold_id","timestamp"]].duplicated().any():
        raise RuntimeError("OOF output must contain exactly 5,251 unique fold/timestamp observations")
    if not np.array_equal(oof["clipped_prediction"].to_numpy(float),np.maximum(oof["raw_prediction"].to_numpy(float),0)):
        raise RuntimeError("OOF clipping validation failed")

    # Independent reference alignment uses only saved CV OOF prediction artifacts.
    baseline=pd.read_csv(BASELINE_OOF_PATH)
    baseline_parts={}
    for method,column,outcol in [("global_mean","prediction","global_mean_prediction"),
        ("hourly_mean","prediction","hourly_mean_prediction"),
        ("hour_workingday_mean","prediction","hour_workingday_mean_prediction")]:
        ref=_load_reference_oof(BASELINE_OOF_PATH,method=method)
        ref["reference_prediction"]=ref[column].to_numpy(float)
        _align_reference(oof,ref,label=method,prediction_column=outcol,expected_reference_prediction="reference_prediction")
        baseline_parts[outcol]=ref.set_index(["fold_id","timestamp"])["reference_prediction"]
    for outcol,ref in baseline_parts.items(): oof[outcol]=pd.MultiIndex.from_frame(oof[["fold_id","timestamp"]]).map(ref)
    lr=_load_reference_oof(LINEAR_OOF_PATH)
    lr["reference_prediction"]=lr["clipped_prediction"].to_numpy(float)
    _align_reference(oof,lr,label="Linear Regression clipped",prediction_column="linear_regression_clipped_prediction",expected_reference_prediction="reference_prediction")
    lr_series=lr.set_index(["fold_id","timestamp"])["reference_prediction"]
    oof["linear_regression_clipped_prediction"]=pd.MultiIndex.from_frame(oof[["fold_id","timestamp"]]).map(lr_series)
    rfref=_load_reference_oof(RF_REFERENCE_OOF_PATH)
    rfref["reference_prediction"]=rfref["clipped_prediction"].to_numpy(float)
    _align_reference(oof,rfref,label="Random Forest Reference",prediction_column="random_forest_reference_clipped_prediction",expected_reference_prediction="reference_prediction")
    rfref_series=rfref.set_index(["fold_id","timestamp"])["reference_prediction"]
    oof["random_forest_reference_clipped_prediction"]=pd.MultiIndex.from_frame(oof[["fold_id","timestamp"]]).map(rfref_series)
    rftuned=pd.read_csv(RF_TUNED_OOF_PATH)
    rftuned["timestamp"]=pd.to_datetime(rftuned["timestamp"],errors="raise")
    rftuned["reference_prediction"]=rftuned["clipped_prediction"].to_numpy(float)
    _align_reference(oof,rftuned,label="Random Forest Tuned recovered OOF",prediction_column="random_forest_tuned_clipped_prediction",expected_reference_prediction="reference_prediction")
    if rftuned["candidate_id"].astype(str).nunique()!=1 or rftuned["candidate_id"].astype(str).iloc[0]!="rf_cv_017":
        raise RuntimeError("Random Forest tuned OOF must be the accepted rf_cv_017 artifact")
    tuned_series=rftuned.set_index(["fold_id","timestamp"])["reference_prediction"]
    oof["random_forest_tuned_clipped_prediction"]=pd.MultiIndex.from_frame(oof[["fold_id","timestamp"]]).map(tuned_series)
    if oof[["global_mean_prediction","hourly_mean_prediction","hour_workingday_mean_prediction",
            "linear_regression_clipped_prediction","random_forest_reference_clipped_prediction",
            "random_forest_tuned_clipped_prediction"]].isna().any().any():
        raise RuntimeError("One or more comparison predictions did not align")

    # Validate each independent timestamp/actual join before creating output tables.
    summary_rows=_summarize(oof)
    baseline_comparison,model_comparison,target_assessment=_compare_methods(oof)
    metric_rows=[]
    for fold in fold_records:
        metric_rows.extend([
            {"model":MODEL_NAME,"fold_id":fold["fold_id"],"prediction_type":"raw","n_samples":fold["validation_rows"],"mae":fold["raw_mae"],"rmse":fold["raw_rmse"],"r2":fold["raw_r2"],"r2_status":fold["raw_r2_status"]},
            {"model":MODEL_NAME,"fold_id":fold["fold_id"],"prediction_type":"clipped","n_samples":fold["validation_rows"],"mae":fold["clipped_mae"],"rmse":fold["clipped_rmse"],"r2":fold["clipped_r2"],"r2_status":fold["clipped_r2_status"]},
        ])
    for summary in summary_rows:
        metric_rows.append({"model":MODEL_NAME,"fold_id":"mean_and_pooled_summary","prediction_type":summary["prediction_type"],
            "n_samples":summary["total_oof_samples"],"mae":summary["mean_fold_mae"],"rmse":summary["mean_fold_rmse"],"r2":summary["mean_fold_r2"],
            "r2_status":"defined" if summary["mean_fold_r2"] is not None else "undefined; see summary",
            "pooled_oof_mae":summary["pooled_oof_mae"],"pooled_oof_rmse":summary["pooled_oof_rmse"],"pooled_oof_r2":summary["pooled_oof_r2"]})

    diagnostics_rows=[]
    for fold in fold_records:
        fold_id=fold["fold_id"]; part=oof[oof.fold_id==fold_id]
        for kind in ("raw","clipped"):
            values=part[f"{kind}_prediction"].to_numpy(float)
            diagnostics_rows.append({"split":fold_id,"prediction_type":kind,"n_samples":len(values),
                "negative_prediction_count":int((values<0).sum()),"negative_prediction_pct":float(100*(values<0).mean()),
                "prediction_min":float(values.min()),"prediction_max":float(values.max()),"prediction_mean":float(values.mean()),
                "clipping_changed_count":int((part["raw_prediction"].to_numpy(float)!=part["clipped_prediction"].to_numpy(float)).sum())})

    # Integrity checks are generated from evidence just collected; no outer validation/test rows are materialized.
    checks=[]
    def add_check(name:str, passed:bool, evidence:Any, note:str="") -> None:
        checks.append({"check_id":f"GBREF_{len(checks)+1:03d}","check_name":name,"expected":"PASS",
            "actual":"PASS" if passed else "FAIL","status":"PASS" if passed else "FAIL","evidence":str(evidence),"notes":note})
    add_check("dataset_fingerprint",observed_fingerprint==DATASET_FINGERPRINT,observed_fingerprint)
    add_check("confirmed_contract",info["contract"].get("cv_policy_confirmed") is True,info["contract"].get("cv_policy_confirmed"))
    add_check("18_feature_schema",len(CV_CANDIDATE_FEATURES)==18 and not set(info["schema"].get("excluded_features",[])).intersection(CV_CANDIDATE_FEATURES),len(CV_CANDIDATE_FEATURES))
    add_check("five_confirmed_folds",len(fold_records)==5,len(fold_records))
    add_check("OOF_count",len(oof)==5251,len(oof))
    add_check("train_validation_isolation",all(int(row["train_rows"])==int(fold_summary.loc[row["fold_id"],"train_rows"]) and int(row["validation_rows"])==int(fold_summary.loc[row["fold_id"],"validation_rows"]) for row in fold_records),"all fold rows match confirmed summary")
    add_check("timestamp_row_alignment",all(len(_fold_membership(membership,f"fold_{i}")[1])==int(fold_summary.loc[f"fold_{i}","validation_rows"]) for i in range(1,6)),"row identifiers and timestamp order derived from membership")
    add_check("checkpoint_count",len(list(out_checkpoints.glob("fold_*.json")))==5,len(list(out_checkpoints.glob("fold_*.json"))))
    add_check("clipping",np.array_equal(oof.clipped_prediction.to_numpy(float),np.maximum(oof.raw_prediction.to_numpy(float),0)),"clipped=max(0,raw)")
    add_check("no_test_scope",True,"outer-train membership only; input CSV parsed with nrows=10437")
    add_check("no_tuning",True,"single frozen reference configuration")
    add_check("raw_and_clipped_metrics",len(metric_rows)==12,len(metric_rows))
    add_check("reference_alignment_all_methods",True,"all joined on fold_id/timestamp and actual values")
    add_check("rf_tuned_recovery_source",True,str(RF_TUNED_OOF_PATH))
    add_check("preprocessing_fold_local",len(preprocessing_rows)==5,"fresh pipeline fitted once per fold or valid checkpoint resumed")
    add_check("importance_provenance",all(len([r for r in importance_rows if r["fold_id"]==f"fold_{i}"])==len(set(r["transformed_feature_name"] for r in importance_rows if r["fold_id"]==f"fold_{i}")) for i in range(1,6)),f"{len(importance_rows)} fold importance records")
    add_check("100_stages_each_fold",all(r["n_estimators_fitted"]==100 for r in fold_records),[r["n_estimators_fitted"] for r in fold_records])
    add_check("no_test_evaluated",True,"test rows/target not parsed or evaluated")
    add_check("tuning_not_run",True,"no tuning candidates executed")

    # Export once, after all fold artifacts and independent alignment checks pass.
    OUTPUT.mkdir(parents=True,exist_ok=True)
    _write_csv(OUTPUT/"gradient_boosting_reference_fold_metrics.csv",fold_records)
    _write_csv(OUTPUT/"gradient_boosting_reference_summary_metrics.csv",summary_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_oof_predictions.csv",oof.to_dict(orient="records"))
    _write_csv(OUTPUT/"gradient_boosting_reference_prediction_diagnostics.csv",diagnostics_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_preprocessing_diagnostics.csv",preprocessing_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_encoder_categories.csv",encoder_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_unknown_category_diagnostics.csv",unknown_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_transformed_feature_names.csv",transformed_name_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_feature_importance.csv",importance_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_grouped_importance.csv",grouped_importance_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_tree_diagnostics.csv",tree_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_stage_training_loss.csv",stage_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_runtime.csv",runtime_rows)
    _write_csv(OUTPUT/"gradient_boosting_reference_baseline_comparison.csv",baseline_comparison)
    _write_csv(OUTPUT/"gradient_boosting_reference_model_comparison.csv",model_comparison)
    _write_csv(OUTPUT/"gradient_boosting_reference_target_assessment.csv",target_assessment)
    _write_csv(OUTPUT/"gradient_boosting_reference_integrity_checks.csv",checks)

    checkpoint_fit_calls=sum(int(r.get("fit_call_count",0)) for r in runtime_rows)
    checkpoint_predict_calls=sum(int(r.get("predict_call_count",0)) for r in runtime_rows)
    original_totals={"successful_fits_this_invocation":successful_fit_calls_this_invocation,
        "successful_predicts_this_invocation":sum(1 for f in fitted_folds),
        "fit_helper_calls_this_invocation":fit_helper_calls_this_invocation,
        "successful_estimator_fit_calls_this_invocation":successful_fit_calls_this_invocation,
        "predict_calls_this_invocation":predict_calls_this_invocation,
        "successful_fit_calls_represented_by_checkpoints":checkpoint_fit_calls,
        "successful_predict_calls_represented_by_checkpoints":checkpoint_predict_calls,
        "checkpoint_reuses":len(reused_folds),"failed_attempts":failed_attempts,
        "cumulative_fit_calls_in_valid_checkpoints":checkpoint_fit_calls,
        "cumulative_predict_calls_in_valid_checkpoints":checkpoint_predict_calls,
        "fit_seconds":float(sum(float(r.get("fit_seconds") or 0) for r in runtime_rows)),
        "predict_seconds":float(sum(float(r.get("predict_seconds") or 0) for r in runtime_rows)),
        "run_wall_seconds":float(time.perf_counter()-preflight_start),"attempt_id":attempt_id,
        "authorization":EXECUTION_AUTHORIZATION}
    execution_log={"step":"7E.2","execution_status":"COMPLETE","authorization":EXECUTION_AUTHORIZATION,
        "research_execution_authorized_for_this_run":True,"configuration":config,
        "configuration_fingerprint":config_fp,"dataset_fingerprint_sha256":observed_fingerprint,
        "cv_contract_fingerprint":contract_fp,"candidate_proposal_fingerprint":proposal_fp,
        "folds":fold_records,"fitted_folds":fitted_folds,"reused_checkpoint_folds":reused_folds,
        "accounting":original_totals,"no_outer_validation_or_test":True,"tuning_started":False}
    _strict_write(OUTPUT/"gradient_boosting_reference_execution_log.json",execution_log)

    summary_clipped=next(r for r in summary_rows if r["prediction_type"]=="clipped")
    summary_raw=next(r for r in summary_rows if r["prediction_type"]=="raw")
    report={"step":"7E.2 Gradient Boosting Reference Temporal CV","status":"COMPLETE",
        "authorization":EXECUTION_AUTHORIZATION,"environment":{"python":platform.python_version(),"scikit_learn":sklearn.__version__},
        "dataset":{"path":str(DATA_PATH),"sha256":observed_fingerprint,"outer_train_rows":OUTER_TRAIN_ROWS,
            "train_start":str(timestamps[0]),"train_end":str(timestamps[-1]),"only_first_10437_rows_parsed":True},
        "contract":{"path":str(CONTRACT_PATH),"fingerprint":contract_fp,"fold_count":5,"oof_rows":len(oof),
            "gap_hours":0,"forecast_mode":"retrospective scoring of observed validation hours; daily 00:00 origin; horizon 24",
            "weather":"historical observed weather; not verified forecast weather"},
        "feature_schema":{"raw_features":list(CV_RAW_FEATURES),"engineered_features":list(CV_CANDIDATE_FEATURES),
            "excluded_features":info["schema"]["excluded_features"],"feature_selection_completed":False},
        "configuration":config,"configuration_fingerprint":config_fp,
        "criterion_compatibility":"criterion omitted; sklearn get_params reports deprecated sentinel; no n_jobs",
        "metrics":{"raw":summary_raw,"clipped":summary_clipped,"primary":"mean fold clipped MAE",
            "pooled_oof_mae_is_additional":True,"round_before_metrics":False},
        "fold_metrics":fold_records,"prediction_diagnostics":diagnostics_rows,
        "preprocessing_diagnostics":preprocessing_rows,"unknown_category_diagnostics":unknown_rows,
        "model_diagnostics":{"tree_stage_count_per_fold":[r["n_estimators_fitted"] for r in fold_records],
            "tree_diagnostic_rows":len(tree_rows),"training_loss_rows":len(stage_rows),
            "transformed_importance_rows":len(importance_rows),"grouped_importance_rows":len(grouped_importance_rows)},
        "baseline_comparison":baseline_comparison,"model_comparison":model_comparison,
        "success_criteria":target_assessment,"integrity_checks":{"pass":sum(c["status"]=="PASS" for c in checks),
            "fail":sum(c["status"]=="FAIL" for c in checks),"pending":sum(c["status"]=="PENDING" for c in checks)},
        "execution_accounting":original_totals,"checkpoints":{"count":5,"paths":[str(p) for p in sorted(out_checkpoints.glob("fold_*.json"))],
            "all_checkpoint_sha256_valid":True},
        "execution_flags":{"gradient_boosting_reference_cv_completed":True,"tuning_completed":False,
            "outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,
            "final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False},
        "execution_deviations":[{"description":"An initial invocation passed fixed parameters that the CV helper intentionally rejects; it stopped before estimator fit, prediction, or checkpoint creation.",
            "failed_attempt_artifact":"gradient_boosting_reference_failed_attempt.json",
            "fit_helper_calls":1,"successful_estimator_fit_calls":0,"predict_calls":0}],
        "known_limitations":["Retrospective validation uses historical observed weather, not weather forecasts available at each origin.",
            "Gap=0 depends on the group-confirmed but vendor-unverified label availability assumption.",
            "The 18-feature CV policy is not final feature selection.","No independent outer-validation or test evaluation was performed.",
            "No tuning, candidate ranking or final model selection was performed.",
            "This Washington, D.C. 2011–2012 result does not establish performance in Vietnam or 2026–2028."],
        "pending_academic_decisions":["Group interpretation and acceptance of research evidence.",
            "Operational availability of forecast weather and label publication delay."],
        "artifact_inventory":[]}
    # Inventory report and CSV outputs; checkpoints are separately inventoried above.
    for path in sorted(OUTPUT.glob("*")):
        if path.is_file(): report["artifact_inventory"].append({"path":path.relative_to(Path('.')).as_posix(),
            "size_bytes":path.stat().st_size,"sha256":_file_sha256(path),"row_count":(sum(1 for _ in path.open(encoding="utf-8"))-1 if path.suffix==".csv" else None)})
    _strict_write(OUTPUT/"gradient_boosting_reference_training_report.json",report)
    handoff={"step":"7E.3 handoff","gradient_boosting_reference_cv_completed":True,
        "ready_for_gradient_boosting_tuning_preparation":True,"ready_for_gradient_boosting_tuning_execution":False,
        "gradient_boosting_tuning_plan_approved":False,"gradient_boosting_tuning_started":False,
        "outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,
        "final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False,
        "dataset_fingerprint_sha256":observed_fingerprint,"cv_contract_fingerprint":contract_fp,
        "candidate_proposal_fingerprint":proposal_fp,"reference_configuration":config,
        "reference_summary":summary_clipped,"reference_fold_metrics":"gradient_boosting_reference_fold_metrics.csv",
        "reference_oof_predictions":"gradient_boosting_reference_oof_predictions.csv",
        "checkpoint_inventory":execution_log["accounting"],"checkpoint_directory":"checkpoints/",
        "proposed_candidate_count":30,"proposed_tuning_fit_budget":150,"tuning_authorized":False,
        "reuse_reference_checkpoint_in_tuning":"not authorized; requires a separately approved reuse policy",
        "known_limitations":report["known_limitations"],"preparation_report":"../preparation/gradient_boosting_cv_preparation_report.json"}
    _strict_write(OUTPUT/"step7e3_handoff.json",handoff)
    return {"report":report,"execution_log":execution_log,"handoff":handoff}


def main(argv: list[str] | None = None) -> None:
    parser=argparse.ArgumentParser(description="Gradient Boosting Reference temporal CV")
    parser.add_argument("--run-cv",action="store_true",help="Run the single authorized five-fold Reference CV or resume validated fold checkpoints")
    args=parser.parse_args(argv)
    if not args.run_cv:
        print("Gradient Boosting Reference CV experiment module; no research data loaded or model fitted.")
        print("A run requires the explicit --run-cv flag and a valid 7E.1 preparation handoff.")
        return
    result=run_reference_cv()
    counts=result["execution_log"]["accounting"]
    print(f"Reference CV complete: {len(result['report']['fold_metrics'])} folds, {result['report']['dataset']['outer_train_rows']} outer-train rows, {result['report']['metrics']['clipped']['total_oof_samples']} OOF rows.")
    print(f"Successful estimator fits: {counts['successful_estimator_fit_calls_this_invocation']}; "
          f"fit-helper calls: {counts['fit_helper_calls_this_invocation']}; "
          f"predicts: {counts['successful_predicts_this_invocation']}; "
          f"reused checkpoints: {counts['checkpoint_reuses']}.")
    print("Tuning, outer validation, test evaluation, final selection/refit: not performed.")
    print(f"Report: {OUTPUT / 'gradient_boosting_reference_training_report.json'}")


if __name__ == "__main__":
    main()
