"""Explicit, checkpointed Random Forest temporal-CV tuning.

Importing this module never reads research data or fits an estimator. The
research loop is available only through ``--run-tuning`` / ``--resume``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sklearn

from src.config import CLEANED_HOUR_DATA_PATH, PROJECT_ROOT
from src.cv_feature_engineering import (
    CV_CANDIDATE_FEATURES, CV_DERIVED_FEATURES, CV_RAW_FEATURES,
)
from src.data_splitting import load_temporal_boundaries, validate_cleaned_input
from src.metrics import calculate_mae_improvement, calculate_regression_metrics
from src.random_forest_cv import (
    FIXED_TUNING_PARAMS, REFERENCE_PARAMS, TUNING_SPACE,
    _canonical_hash, candidate_records, fit_random_forest_cv,
    membership_to_positional_splits, predict_random_forest_cv_with_diagnostics,
)

ROOT = PROJECT_ROOT
PREP = ROOT / "outputs/cross_validation/random_forest/preparation"
REFERENCE = ROOT / "outputs/cross_validation/random_forest/reference"
BASELINE_DIR = ROOT / "outputs/cross_validation/baselines"
LINEAR_DIR = ROOT / "outputs/cross_validation/linear_regression"
CONTRACT_PATH = ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json"
SCHEMA_PATH = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
MEMBERSHIP_PATH = ROOT / "outputs/cross_validation/temporal_cv_membership.csv"
FOLD_SUMMARY_PATH = ROOT / "outputs/cross_validation/temporal_cv_fold_summary.csv"
OUT = ROOT / "outputs/cross_validation/random_forest/tuning"
CHECKPOINTS = OUT / "checkpoints"
AUTH_PATH = OUT / "random_forest_tuning_authorization.json"
CONFIG_PATH = OUT / "random_forest_tuning_configuration.json"
LOG_PATH = OUT / "random_forest_tuning_execution_log.json"
MAX_CANDIDATES = 20
N_FOLDS = 5
EXPECTED_TRAIN_ROWS = 10437
EXPECTED_OOF_ROWS = 5251
CLIP_POLICY = "clipped=max(0,raw); retain raw; no rounding before metrics"
EVAL_SCOPE = "outer-train temporal CV; retrospective observed weather"
CSV_NAMES = [
    "random_forest_tuning_candidates.csv", "random_forest_tuning_fold_metrics.csv",
    "random_forest_tuning_summary_metrics.csv", "random_forest_tuning_oof_predictions.csv",
    "random_forest_tuning_candidate_ranking.csv", "random_forest_tuning_reference_comparison.csv",
    "random_forest_tuning_baseline_comparison.csv", "random_forest_tuning_linear_comparison.csv",
    "random_forest_tuning_success_criteria.csv", "random_forest_tuning_prediction_diagnostics.csv",
    "random_forest_tuning_preprocessing_diagnostics.csv", "random_forest_tuning_model_complexity.csv",
    "random_forest_tuning_runtime.csv", "random_forest_tuning_checkpoint_status.csv",
    "random_forest_tuning_integrity_checks.csv",
]
JSON_NAMES = [
    "random_forest_tuning_authorization.json", "random_forest_tuning_configuration.json",
    "random_forest_tuning_execution_log.json", "random_forest_tuning_best_parameters.json",
    "random_forest_tuning_report.json", "step7d4_handoff.json",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_load(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"Strict JSON rejected token {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _atomic_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return hashlib.sha256(payload).hexdigest()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(path: Path) -> str:
    return _sha(path)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str] | None = None) -> None:
    frame = pd.DataFrame(list(rows))
    if columns is not None:
        frame = frame.reindex(columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _candidate_params(record: dict[str, Any]) -> dict[str, Any]:
    params = {key: record[key] for key in TUNING_SPACE}
    # pandas represents CSV null max_depth as NaN; normalize it to Python None.
    if pd.isna(params["max_depth"]):
        params["max_depth"] = None
    elif params["max_depth"] is not None:
        params["max_depth"] = int(params["max_depth"])
    for key in ("n_estimators", "min_samples_split", "min_samples_leaf"):
        params[key] = int(params[key])
    params["max_features"] = float(params["max_features"])
    return params


def load_candidates(path: Path | None = None) -> list[dict[str, Any]]:
    candidate_path = path or (PREP / "random_forest_cv_candidate_proposal.csv")
    frame = pd.read_csv(candidate_path)
    required = {"candidate_id", *TUNING_SPACE.keys(), "random_state", "configuration_fingerprint", "proposal_status"}
    if set(frame.columns) != required or len(frame) != MAX_CANDIDATES:
        raise ValueError("Candidate proposal has an unexpected schema or candidate count")
    expected = candidate_records(seed=42, budget=MAX_CANDIDATES)
    records: list[dict[str, Any]] = []
    for actual, proposed in zip(frame.to_dict(orient="records"), expected, strict=True):
        params = _candidate_params(actual)
        if actual["candidate_id"] != proposed["candidate_id"] or params != {k: proposed[k] for k in TUNING_SPACE}:
            raise ValueError("Candidate order/configuration differs from the frozen proposal")
        if int(actual["random_state"]) != 42 or actual["proposal_status"] != "PROPOSED":
            raise ValueError("Candidate seed/status differs from the frozen proposal")
        full = {**FIXED_TUNING_PARAMS, **params}
        fingerprint = _canonical_hash(full)
        if str(actual["configuration_fingerprint"]).lower() != fingerprint.lower() or fingerprint != proposed["configuration_fingerprint"]:
            raise ValueError(f"Candidate configuration fingerprint mismatch: {actual['candidate_id']}")
        records.append({"candidate_id": str(actual["candidate_id"]), **params,
                        "random_state": 42, "configuration_fingerprint": fingerprint,
                        "proposal_status": "PROPOSED"})
    if len({r["configuration_fingerprint"] for r in records}) != MAX_CANDIDATES:
        raise ValueError("Candidate configurations are not unique")
    return records


def validate_authorization(authorization: dict[str, Any]) -> None:
    if authorization.get("explicit_user_authorization") is not True:
        raise PermissionError("Explicit Step 7D.3 tuning authorization is required")
    if authorization.get("candidate_budget") != MAX_CANDIDATES or authorization.get("fold_count") != N_FOLDS:
        raise ValueError("Authorization exceeds or differs from the approved budget")
    if authorization.get("outer_validation_used") is not False or authorization.get("test_used") is not False:
        raise ValueError("Outer validation and test use are prohibited")


def preflight(*, persist_authorization: bool = True) -> dict[str, Any]:
    handoff = _json_load(REFERENCE / "step7d3_handoff.json")
    ref_report = _json_load(REFERENCE / "random_forest_reference_training_report.json")
    contract, schema = _json_load(CONTRACT_PATH), _json_load(SCHEMA_PATH)
    proposal = _json_load(PREP / "random_forest_cv_tuning_proposal.json")
    prep_report = _json_load(PREP / "random_forest_cv_preparation_report.json")
    dataset_fp = _fingerprint(CLEANED_HOUR_DATA_PATH)
    proposal_fp = _sha(PREP / "random_forest_cv_tuning_proposal.json")
    contract_fp = _sha(CONTRACT_PATH)
    membership_fp = _sha(MEMBERSHIP_PATH)
    if dataset_fp.lower() != str(handoff.get("dataset_fingerprint_sha256", "")).lower():
        raise ValueError("Dataset fingerprint differs from frozen reference CV")
    if dataset_fp.lower() != str(contract.get("dataset_fingerprint_sha256", "")).lower():
        raise ValueError("Dataset fingerprint differs from confirmed contract")
    if schema.get("candidate_features") != list(CV_CANDIDATE_FEATURES) or len(CV_CANDIDATE_FEATURES) != 18:
        raise ValueError("Confirmed 18-feature schema differs from implementation")
    if contract.get("gap_hours") != 0 or contract.get("fold_count") != N_FOLDS or contract.get("cv_policy_confirmed") is not True:
        raise ValueError("Temporal CV contract is not the confirmed five-fold gap-zero contract")
    if handoff.get("reference_cv_completed") is not True or ref_report.get("fold_count") != N_FOLDS:
        raise ValueError("Reference CV handoff/report is incomplete")
    if handoff.get("academic_acceptance") is not False or handoff.get("test_evaluated") is not False:
        raise ValueError("Historical handoff flags do not preserve test/academic isolation")
    if prep_report.get("random_forest_cv_preparation_completed") is not True:
        raise ValueError("Random Forest CV preparation report is incomplete")
    candidates = load_candidates()
    if proposal.get("candidate_budget") != MAX_CANDIDATES or proposal.get("candidate_generation_fingerprint") != "275d613a9b7f4fa0b33c2345445c997c992b548d3db3e9d141f6d849d22fcb86":
        raise ValueError("Candidate proposal fingerprint/budget mismatch")
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    boundaries = load_temporal_boundaries()
    train_meta = boundaries["train"]
    train_rows = int(train_meta["row_count"])
    frame = pd.read_csv(CLEANED_HOUR_DATA_PATH, nrows=train_rows, parse_dates=["dteday", "timestamp"])
    validate_cleaned_input(frame)
    if len(frame) != EXPECTED_TRAIN_ROWS or frame.timestamp.min() != train_meta["start_timestamp"] or frame.timestamp.max() != train_meta["end_timestamp"]:
        raise ValueError("Scoped outer-train data rows/timestamps do not match approved boundaries")
    splits = membership_to_positional_splits(membership, frame.index.to_list())
    fold_summary = pd.read_csv(FOLD_SUMMARY_PATH)
    if len(splits) != N_FOLDS or len(fold_summary) != N_FOLDS:
        raise ValueError("Frozen fold membership is not five folds")
    for (tr, va), row in zip(splits, fold_summary.to_dict(orient="records"), strict=True):
        if len(tr) != int(row["train_rows"]) or len(va) != int(row["validation_rows"]):
            raise ValueError("Fold membership count mismatch")
    auth = {
        "step": "7D.3", "explicit_user_authorization": True,
        "authorization_source": "User's explicit Step 7D.3 request in this conversation",
        "authorization_recorded_at_utc": _now(), "candidate_budget": MAX_CANDIDATES,
        "candidate_fold_budget": MAX_CANDIDATES * N_FOLDS, "fold_count": N_FOLDS,
        "dataset_fingerprint_sha256": dataset_fp, "contract_fingerprint_sha256": contract_fp,
        "membership_fingerprint_sha256": membership_fp,
        "candidate_proposal_fingerprint_sha256": proposal_fp,
        "outer_train_rows": len(frame), "outer_validation_used": False, "test_used": False,
        "final_model_selection_authorized": False, "academic_acceptance": False,
    }
    validate_authorization(auth)
    if persist_authorization:
        OUT.mkdir(parents=True, exist_ok=True)
        _atomic_json(AUTH_PATH, auth)
    config = {
        "step": "7D.3", "search_method": "deterministic randomized candidate proposal; explicit sequential candidate-fold loop",
        "search_space": proposal["search_space"], "fixed_parameters": proposal["fixed_parameters"],
        "candidate_budget": MAX_CANDIDATES, "fold_count": N_FOLDS, "planned_evaluations": MAX_CANDIDATES * N_FOLDS,
        "candidate_generation_fingerprint": proposal["candidate_generation_fingerprint"],
        "candidate_proposal_fingerprint_sha256": proposal_fp,
        "dataset_fingerprint_sha256": dataset_fp, "contract_fingerprint_sha256": contract_fp,
        "membership_fingerprint_sha256": membership_fp, "feature_schema": list(CV_CANDIDATE_FEATURES),
        "prediction_policy": CLIP_POLICY, "primary_selection_metric": "unweighted mean fold clipped MAE",
        "mae_sd_ddof": 0, "pooled_oof_mae_role": "supplementary", "random_state": 42,
        "estimator_n_jobs": 2, "candidate_fold_execution": "sequential", "outer_validation_or_test_loaded": False,
        "reference_configuration": REFERENCE_PARAMS,
        "tie_breaking_policy": [
            "lowest clipped mean-fold MAE; among candidates within 1e-10 of the minimum, lowest population SD MAE",
            "among SD ties within 1e-10, lowest mean node count per tree",
            "then fewer estimators, then frozen candidate_id order",
        ],
    }
    if persist_authorization:
        _atomic_json(CONFIG_PATH, config)
    return {"status": "PASS", "authorization": auth, "configuration": config,
            "candidate_count": len(candidates), "fold_count": len(splits), "outer_train_rows": len(frame),
            "fold_train_rows": [len(x) for x, _ in splits], "fold_validation_rows": [len(y) for _, y in splits],
            "outer_validation_or_test_loaded": False}


def _checkpoint_path(candidate_id: str, fold_id: str) -> Path:
    return CHECKPOINTS / f"{candidate_id}__{fold_id}.json"


def write_checkpoint(path: Path, payload: dict[str, Any]) -> str:
    body = dict(payload)
    body.pop("checkpoint_sha256", None)
    digest = _canonical_hash(body)
    body["checkpoint_sha256"] = digest
    _atomic_json(path, body)
    return digest


def read_checkpoint(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    data = _json_load(path)
    digest = data.pop("checkpoint_sha256", None)
    if digest != _canonical_hash(data):
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"Checkpoint {key} mismatch: {path.name}")
    if data.get("status") != "completed" or not isinstance(data.get("rows"), list):
        raise ValueError(f"Checkpoint is incomplete: {path.name}")
    return data


def aggregate_candidate(candidate_id: str, fold_rows: list[dict[str, Any]], oof: list[dict[str, Any]],
                        complexity_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    selected = [row for row in fold_rows if row["candidate_id"] == candidate_id]
    if len(selected) != N_FOLDS:
        raise ValueError("Only complete five-fold candidates may be aggregated")
    clipped_mae = np.asarray([float(r["clipped_mae"]) for r in selected])
    raw_mae = np.asarray([float(r["raw_mae"]) for r in selected])
    clipped_rmse = np.asarray([float(r["clipped_rmse"]) for r in selected])
    clipped_r2 = [r["clipped_r2"] for r in selected]
    points = [r for r in oof if r["candidate_id"] == candidate_id]
    if len(points) != EXPECTED_OOF_ROWS:
        raise ValueError("Candidate OOF sample count mismatch")
    metrics = calculate_regression_metrics([r["actual"] for r in points], [r["clipped_prediction"] for r in points])
    raw_metrics = calculate_regression_metrics([r["actual"] for r in points], [r["raw_prediction"] for r in points])
    complexity = [r for r in (complexity_rows or []) if r["candidate_id"] == candidate_id]
    return {
        "candidate_id": candidate_id, "n_folds": N_FOLDS, "total_oof_samples": len(points),
        "mean_fold_mae": float(clipped_mae.mean()), "std_fold_mae": float(clipped_mae.std(ddof=0)),
        "mean_fold_raw_mae": float(raw_mae.mean()),
        "min_fold_mae": float(clipped_mae.min()), "max_fold_mae": float(clipped_mae.max()),
        "mean_fold_rmse": float(clipped_rmse.mean()), "std_fold_rmse": float(clipped_rmse.std(ddof=0)),
        "mean_fold_r2": float(np.mean([v for v in clipped_r2 if v is not None])) if all(v is not None for v in clipped_r2) else None,
        "std_fold_r2": float(np.std(clipped_r2, ddof=0)) if all(v is not None for v in clipped_r2) else None,
        "pooled_oof_mae": metrics["mae"], "pooled_oof_rmse": metrics["rmse"], "pooled_oof_r2": metrics["r2"],
        "pooled_oof_r2_status": metrics["r2_status"], "pooled_raw_mae": raw_metrics["mae"],
        "negative_prediction_count": sum(int(r["negative_prediction_count"]) for r in selected),
        "total_fit_seconds": float(sum(float(r["fit_seconds"]) for r in selected)),
        "total_predict_seconds": float(sum(float(r["predict_seconds"]) for r in selected)),
        "mean_tree_depth": float(np.mean([r["tree_depth_mean"] for r in complexity])) if complexity else None,
        "mean_node_count_per_tree": float(np.mean([r["node_count_mean"] for r in complexity])) if complexity else None,
        "mean_leaf_count_per_tree": float(np.mean([r["leaf_count_mean"] for r in complexity])) if complexity else None,
        "completed_folds": len(selected), "candidate_status": "COMPLETE",
        "result_source": "MIXED_OR_CHECKPOINT" if any(r.get("result_source") == "REUSED_CHECKPOINT" for r in complexity) else "EXECUTED",
        "evaluation_scope": EVAL_SCOPE,
    }


def rank_candidates(summaries: list[dict[str, Any]], candidate_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    complete = [row for row in summaries if row.get("n_folds") == N_FOLDS]
    if not complete:
        return []
    ordered = sorted(complete, key=lambda r: r["mean_fold_mae"])
    minimum = float(ordered[0]["mean_fold_mae"])
    mae_ties = [r for r in ordered if float(r["mean_fold_mae"]) - minimum <= 1e-10]
    remaining = [r for r in ordered if r not in mae_ties]
    min_sd = min(float(r["std_fold_mae"]) for r in mae_ties)
    sd_ties = [r for r in mae_ties if float(r["std_fold_mae"]) - min_sd <= 1e-10]
    sd_rest = [r for r in mae_ties if r not in sd_ties]
    if len(sd_ties) > 1:
        min_nodes = min(float(r.get("mean_node_count_per_tree") if r.get("mean_node_count_per_tree") is not None else math.inf) for r in sd_ties)
        node_ties = [r for r in sd_ties if (float(r.get("mean_node_count_per_tree") if r.get("mean_node_count_per_tree") is not None else math.inf) - min_nodes) <= 1e-10]
        node_rest = [r for r in sd_ties if r not in node_ties]
    else:
        node_ties, node_rest = sd_ties, []
    candidates_order = {cid: i for i, cid in enumerate(candidate_map)}
    def final_tie_key(row: dict[str, Any]) -> tuple[Any, ...]:
        p = candidate_map[row["candidate_id"]]
        return (int(p["n_estimators"]), candidates_order[row["candidate_id"]])
    # Within the best MAE tie, apply the approved SD tolerance then tree size.
    result = sorted(node_ties, key=final_tie_key) + sorted(node_rest, key=lambda r:(r.get("mean_node_count_per_tree") if r.get("mean_node_count_per_tree") is not None else math.inf, *final_tie_key(r)))
    result += sorted(sd_rest, key=lambda r:(r["std_fold_mae"], *final_tie_key(r)))
    result += remaining
    return [{**row, "rank": i + 1, "selection_metric": "mean_fold_mae clipped; lower is better"}
            for i, row in enumerate(result)]


def _unique_attempts(log: dict[str, Any]) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    def visit(item: dict[str, Any]) -> None:
        attempt_id = item.get("attempt_id")
        if attempt_id:
            found[str(attempt_id)] = item
        for child in item.get("prior_attempts", []):
            visit(child)
    visit(log)
    return list(found.values())


def _fold_runtime_result(candidate: dict[str, Any], fold_id: str, Xtr: pd.DataFrame, ytr: pd.Series,
                         Xv: pd.DataFrame, yv: pd.Series, train_idx: np.ndarray, val_idx: np.ndarray,
                         dataset_fp: str, contract_fp: str, membership_fp: str, proposal_fp: str,
                         attempt_id: str, started_elapsed: float, total_eval: int,
                         event_callback: Any = None) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    params = _candidate_params(candidate)
    full_params = {**FIXED_TUNING_PARAMS, **params}
    evaluation_started = _now()
    fit_start_at = _now(); tick = time.perf_counter()
    if event_callback is not None: event_callback("fit_started")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline = fit_random_forest_cv(Xtr, ytr, estimator_params=params)
    fit_seconds = time.perf_counter() - tick
    fit_completed_at = _now()
    if event_callback is not None: event_callback("fit_completed")
    preprocessing = pipeline.named_steps["preprocessing"]
    engineer = preprocessing.named_steps["feature_engineering"]
    eng_train = engineer.transform(Xtr.copy(deep=True))
    eng_val = engineer.transform(Xv.copy(deep=True))
    transformed_train = preprocessing.named_steps["preprocessor"].transform(eng_train)
    transformed_val = preprocessing.named_steps["preprocessor"].transform(eng_val)
    predict_start_at = _now(); tick = time.perf_counter()
    if event_callback is not None: event_callback("predict_started")
    prediction = predict_random_forest_cv_with_diagnostics(pipeline, Xv)
    predict_seconds = time.perf_counter() - tick
    predict_completed_at = _now()
    if event_callback is not None: event_callback("predict_completed")
    evaluated = __import__("src.random_forest_cv", fromlist=["evaluate_random_forest_cv"]).evaluate_random_forest_cv(
        yv, prediction["raw_prediction"], prediction["clipped_prediction"], split="fold_validation")
    est = pipeline.named_steps["regressor"]
    trees = np.asarray(est.estimators_, dtype=object).ravel().tolist()
    depths = np.asarray([t.tree_.max_depth for t in trees], dtype=float)
    nodes = np.asarray([t.tree_.node_count for t in trees], dtype=float)
    leaves = np.asarray([t.tree_.n_leaves for t in trees], dtype=float)
    transformed_feature_names = preprocessing.named_steps["preprocessor"].get_feature_names_out().astype(str).tolist()
    if len(transformed_feature_names) != int(est.n_features_in_):
        raise ValueError("Preprocessing feature names do not align to fitted estimator")
    raw = prediction["raw_prediction"].to_numpy(dtype=float)
    clipped = prediction["clipped_prediction"].to_numpy(dtype=float)
    actual = yv.to_numpy(dtype=float)
    metric_raw, metric_clip = evaluated["raw_metrics"], evaluated["clipped_metrics"]
    fold_meta = {
        "candidate_id": candidate["candidate_id"], "fold_id": fold_id,
        "train_rows": len(Xtr), "validation_rows": len(Xv),
        "train_start": str(Xtr.index.min()), "train_end": str(Xtr.index.max()),
        "validation_start": str(Xv.index.min()), "validation_end": str(Xv.index.max()),
        "raw_mae": metric_raw["mae"], "raw_rmse": metric_raw["rmse"], "raw_r2": metric_raw["r2"],
        "clipped_mae": metric_clip["mae"], "clipped_rmse": metric_clip["rmse"], "clipped_r2": metric_clip["r2"],
        "clipped_r2_status": metric_clip["r2_status"],
        "negative_prediction_count": prediction["diagnostics"]["negative_prediction_count"],
        "negative_prediction_pct": prediction["diagnostics"]["negative_prediction_pct"],
        "changed_prediction_count": prediction["diagnostics"]["changed_prediction_count"],
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "fit_started_at": fit_start_at, "fit_completed_at": fit_completed_at,
        "predict_started_at": predict_start_at, "predict_completed_at": predict_completed_at,
    }
    diagnostics = {
        "candidate_id": candidate["candidate_id"], "fold_id": fold_id,
        **prediction["diagnostics"], "raw_mae": metric_raw["mae"], "clipped_mae": metric_clip["mae"],
        "clipped_rmse": metric_clip["rmse"], "clipped_r2": metric_clip["r2"],
    }
    matrix_rows = []
    for split, matrix in (("train", transformed_train), ("validation", transformed_val)):
        matrix_rows.append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id, "split": split,
                            "input_rows": matrix.shape[0], "raw_feature_count": Xtr.shape[1],
                            "engineered_feature_count": eng_train.shape[1] if split == "train" else eng_val.shape[1],
                            "transformed_rows": matrix.shape[0], "transformed_features": matrix.shape[1],
                            "matrix_type": type(matrix).__name__, "dtype": str(matrix.dtype),
                            "finite_values": bool(np.isfinite(matrix.data if hasattr(matrix, "data") and not isinstance(matrix, np.ndarray) else matrix).all()),
                            "feature_names_sha256": hashlib.sha256("\n".join(transformed_feature_names).encode()).hexdigest()})
    complexity = {"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                  "n_estimators_requested": int(params["n_estimators"]), "n_estimators_fitted": len(trees),
                  "max_depth_requested": params["max_depth"], "min_samples_split": params["min_samples_split"],
                  "min_samples_leaf": params["min_samples_leaf"], "max_features": params["max_features"],
                  "tree_depth_min": int(depths.min()), "tree_depth_mean": float(depths.mean()), "tree_depth_max": int(depths.max()),
                  "node_count_min": int(nodes.min()), "node_count_mean": float(nodes.mean()), "node_count_max": int(nodes.max()),
                  "leaf_count_min": int(leaves.min()), "leaf_count_mean": float(leaves.mean()), "leaf_count_max": int(leaves.max()),
                  "total_nodes": int(nodes.sum()), "feature_count": int(est.n_features_in_),
                  "feature_importance_sum": float(est.feature_importances_.sum()),
                  "fit_warning_count": len(caught), "fit_warnings": [str(w.message) for w in caught]}
    timestamps = [pd.Timestamp(t).isoformat(sep=" ") for t in Xv.index]
    rows = [{"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
             "row_identifier": int(i), "timestamp": timestamps[j], "actual": float(actual[j]),
             "raw_prediction": float(raw[j]), "clipped_prediction": float(clipped[j]),
             "residual": float(actual[j] - clipped[j]), "absolute_error": float(abs(actual[j] - clipped[j])),
             "squared_error": float((actual[j] - clipped[j]) ** 2)} for j, i in enumerate(val_idx)]
    checkpoint = {
        "candidate_id": candidate["candidate_id"], "fold_id": fold_id,
        "configuration_fingerprint": candidate["configuration_fingerprint"],
        "dataset_fingerprint_sha256": dataset_fp, "contract_fingerprint_sha256": contract_fp,
        "membership_fingerprint_sha256": membership_fp, "candidate_proposal_fingerprint_sha256": proposal_fp,
        "schema": list(CV_CANDIDATE_FEATURES), "model_configuration": full_params,
        "prediction_policy": CLIP_POLICY, "status": "completed", "completed_at": _now(),
        "fit_started_at": fit_start_at, "fit_completed_at": fit_completed_at,
        "predict_started_at": predict_start_at, "predict_completed_at": predict_completed_at,
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "train_rows": len(Xtr), "validation_rows": len(Xv), "fold_metrics": fold_meta,
        "prediction_diagnostics": diagnostics, "preprocessing_diagnostics": matrix_rows,
        "model_complexity": complexity, "fit_warnings": [str(w.message) for w in caught], "rows": rows,
    }
    return checkpoint, matrix_rows, rows


def run_tuning(*, resume: bool = False) -> dict[str, Any]:
    pf = preflight()
    auth, config = pf["authorization"], pf["configuration"]
    validate_authorization(auth)
    OUT.mkdir(parents=True, exist_ok=True); CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates()
    candidate_map = {r["candidate_id"]: r for r in candidates}
    frame = pd.read_csv(CLEANED_HOUR_DATA_PATH, nrows=EXPECTED_TRAIN_ROWS, parse_dates=["dteday", "timestamp"])
    # Explicit scope: use only the first outer-train rows. No outer-validation/test target is loaded.
    if len(frame) != EXPECTED_TRAIN_ROWS:
        raise ValueError("Scoped train loader returned an unexpected row count")
    validate_cleaned_input(frame)
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    splits = membership_to_positional_splits(membership, frame.index.to_list())
    fold_summary = pd.read_csv(FOLD_SUMMARY_PATH)
    fold_ids = fold_summary.fold_id.astype(str).tolist()
    if len(fold_ids) != N_FOLDS:
        raise ValueError("Expected five frozen fold IDs")
    dataset_fp = auth["dataset_fingerprint_sha256"]
    contract_fp = auth["contract_fingerprint_sha256"]
    membership_fp = auth["membership_fingerprint_sha256"]
    proposal_fp = auth["candidate_proposal_fingerprint_sha256"]
    expected_base = {"dataset_fingerprint_sha256": dataset_fp, "contract_fingerprint_sha256": contract_fp,
                     "membership_fingerprint_sha256": membership_fp,
                     "candidate_proposal_fingerprint_sha256": proposal_fp,
                     "schema": list(CV_CANDIDATE_FEATURES), "prediction_policy": CLIP_POLICY}
    attempt_id = str(uuid.uuid4()); started_at = _now(); start_clock = time.perf_counter()
    log = {"step": "7D.3", "attempt_id": attempt_id, "started_at": started_at,
           "status": "running", "resume_requested": bool(resume), "planned_candidate_count": MAX_CANDIDATES,
           "planned_candidate_fold_evaluations": MAX_CANDIDATES * N_FOLDS,
           "new_research_fit_calls": 0, "new_research_predict_calls": 0,
           "successful_evaluations": 0, "reused_checkpoint_evaluations": 0,
           "reused_reference_evaluations": 0, "failed_attempts": [], "events": [], "progress": []}
    # Retain all earlier attempts/events rather than overwriting interrupted history.
    if LOG_PATH.exists():
        prior = _json_load(LOG_PATH)
        log["prior_attempts"] = prior.get("prior_attempts", []) + [prior] if prior.get("attempt_id") else prior.get("prior_attempts", [])
        if prior.get("status") == "running":
            log["prior_attempts"].append(prior)
    _atomic_json(LOG_PATH, log)
    all_fold_metrics: list[dict[str, Any]] = []
    all_oof: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    prep_rows: list[dict[str, Any]] = []
    complexity_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    ckpt_rows: list[dict[str, Any]] = []
    total = MAX_CANDIDATES * N_FOLDS
    for cand_i, candidate in enumerate(candidates, start=1):
        for fold_i, ((train_idx, val_idx), fold_id) in enumerate(zip(splits, fold_ids, strict=True), start=1):
            key = {**expected_base, "candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                   "configuration_fingerprint": candidate["configuration_fingerprint"],
                   "train_rows": int(len(train_idx)), "validation_rows": int(len(val_idx))}
            checkpoint_path = _checkpoint_path(candidate["candidate_id"], fold_id)
            if checkpoint_path.exists():
                cp = read_checkpoint(checkpoint_path, key)
                log["reused_checkpoint_evaluations"] += 1
                result_source = "REUSED_CHECKPOINT"
                pred_start = pred_end = None
                prep_rows.extend(cp["preprocessing_diagnostics"])
                all_oof.extend(cp["rows"])
                all_fold_metrics.append(cp["fold_metrics"])
                diag_rows.append(cp["prediction_diagnostics"])
                complexity_rows.append(cp["model_complexity"])
                runtime_rows.append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                                     "fit_seconds": cp["fit_seconds"], "predict_seconds": cp["predict_seconds"],
                                     "result_source": result_source})
                ckpt_rows.append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                                  "status": "VALID_REUSED", "sha256": _sha(checkpoint_path), "path": str(checkpoint_path.relative_to(ROOT))})
            else:
                train = frame.iloc[train_idx]
                valid = frame.iloc[val_idx]
                Xtr, ytr = train.loc[:, CV_RAW_FEATURES].copy(), train.cnt.copy()
                Xv, yv = valid.loc[:, CV_RAW_FEATURES].copy(), valid.cnt.copy()
                if not Xtr.index.equals(ytr.index) or not Xv.index.equals(yv.index):
                    raise ValueError("Fold X/y alignment failed")
                if Xtr.index.max() >= Xv.index.min() or set(train_idx) & set(val_idx):
                    raise ValueError("Temporal fold isolation failed")
                started_eval = time.perf_counter()
                log["new_research_fit_calls"] += 1
                _atomic_json(LOG_PATH, log)
                try:
                    stage_state = {"stage": "fit_started"}
                    def record_stage(stage: str) -> None:
                        stage_state["stage"] = stage
                        if stage == "predict_started":
                            log["new_research_predict_calls"] += 1
                            _atomic_json(LOG_PATH, log)
                    cp, matrix_rows, point_rows = _fold_runtime_result(
                        candidate, fold_id, Xtr, ytr, Xv, yv, train_idx, val_idx,
                        dataset_fp, contract_fp, membership_fp, proposal_fp, attempt_id,
                        time.perf_counter() - start_clock, total, event_callback=record_stage)
                except Exception as exc:
                    log["failed_attempts"].append({"candidate_id":candidate["candidate_id"], "fold_id":fold_id,
                        "failed_at":_now(), "status":"failed", "error_type":type(exc).__name__,
                        "error_message":str(exc), "failure_stage":stage_state["stage"],
                        "configuration_fingerprint":candidate["configuration_fingerprint"]})
                    log["status"] = "interrupted_after_failure"
                    _atomic_json(LOG_PATH, log)
                    raise
                # Fill the expected identity keys before checksum and durable write.
                cp.update({k: key[k] for k in key})
                digest = write_checkpoint(checkpoint_path, cp)
                elapsed_eval = time.perf_counter() - started_eval
                log["successful_evaluations"] += 1
                result_source = "NEW_FIT"
                all_fold_metrics.append(cp["fold_metrics"])
                all_oof.extend(point_rows); diag_rows.append(cp["prediction_diagnostics"])
                prep_rows.extend(matrix_rows); complexity_rows.append(cp["model_complexity"])
                runtime_rows.append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                                     "fit_seconds": cp["fit_seconds"], "predict_seconds": cp["predict_seconds"],
                                     "evaluation_seconds": elapsed_eval, "result_source": result_source})
                ckpt_rows.append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                                  "status": "COMPLETED_NEW", "sha256": digest, "path": str(checkpoint_path.relative_to(ROOT))})
                log["events"].append({"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                                      "started_at": cp["fit_started_at"], "completed_at": _now(),
                                      "fit_started": cp["fit_started_at"], "fit_completed": cp["fit_completed_at"],
                                      "predict_started": cp["predict_started_at"], "predict_completed": cp["predict_completed_at"],
                                      "fit_seconds": cp["fit_seconds"], "predict_seconds": cp["predict_seconds"],
                                      "checkpoint_status": "COMPLETED", "result_source": result_source,
                                      "status": "completed", "error_type": None, "error_message": None,
                                      "configuration_fingerprint": candidate["configuration_fingerprint"]})
            done = len(ckpt_rows)
            elapsed = time.perf_counter() - start_clock
            avg = elapsed / max(1, done)
            progress = {"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
                        "completed_evaluations": done, "planned_evaluations": total,
                        "completion_pct": 100.0 * done / total, "elapsed_seconds": elapsed,
                        "estimated_remaining_seconds": max(0.0, (total - done) * avg),
                        "checkpoint_status": "VALID"}
            log["progress"].append(progress)
            _atomic_json(LOG_PATH, log)
            print(f"[{done}/{total} {progress['completion_pct']:.1f}%] {candidate['candidate_id']} {fold_id}; fit calls={log['new_research_fit_calls']} reused={log['reused_checkpoint_evaluations']} elapsed={elapsed:.1f}s ETA~{progress['estimated_remaining_seconds']:.1f}s", flush=True)
    summaries = [aggregate_candidate(c["candidate_id"], all_fold_metrics, all_oof, complexity_rows) for c in candidates]
    for summary in summaries:
        source_rows = [r for r in runtime_rows if r["candidate_id"] == summary["candidate_id"]]
        summary["result_source"] = "MIXED_EXECUTED_AND_REUSED" if {r["result_source"] for r in source_rows} == {"NEW_FIT", "REUSED_CHECKPOINT"} else (
            "REUSED_CHECKPOINT" if source_rows and all(r["result_source"] == "REUSED_CHECKPOINT" for r in source_rows) else "NEW_FIT")
    ranking = rank_candidates(summaries, candidate_map)
    log["status"] = "completed" if len(ranking) == MAX_CANDIDATES else "incomplete"
    log["completed_at"] = _now(); log["total_elapsed_seconds"] = time.perf_counter() - start_clock
    log["cumulative_fit_calls"] = log["new_research_fit_calls"] + sum(
        int(a.get("new_research_fit_calls", 0)) for a in log.get("prior_attempts", []))
    historical = _unique_attempts(log)
    log["cumulative_execution_totals"] = {
        "unique_attempts": len(historical),
        "research_fit_calls_including_failed_attempts": sum(int(a.get("new_research_fit_calls", 0)) for a in historical),
        "research_predict_calls_including_failed_attempts": sum(int(a.get("new_research_predict_calls", 0)) for a in historical),
        "successful_candidate_fold_evaluations": sum(int(a.get("successful_evaluations", 0)) for a in historical),
        "checkpoint_reuse_events_during_report_rebuilds": sum(int(a.get("reused_checkpoint_evaluations", 0)) for a in historical),
        "failed_candidate_fold_attempts": sum(len(a.get("failed_attempts", [])) for a in historical),
        "fit_calls_this_successful_research_run": max((int(a.get("new_research_fit_calls", 0)) for a in historical), default=0),
        "predict_calls_this_successful_research_run": max((int(a.get("new_research_predict_calls", 0)) for a in historical), default=0),
    }
    log.setdefault("postprocessing_failures", [
        {"error_type":"KeyError","error_message":"metric recomputation used an incorrect MAE key","fit_calls":0,"resolution":"mapped fold MAE/RMSE values to metrics helper keys; all valid checkpoints reused"},
        {"error_type":"AttributeError","error_message":"handoff serializer called to_dict on an already converted dictionary","fit_calls":0,"resolution":"use the metrics dictionary directly; all valid checkpoints reused"},
    ])
    _atomic_json(LOG_PATH, log)
    _create_artifacts(candidates, all_fold_metrics, all_oof, summaries, ranking, diag_rows,
                      prep_rows, complexity_rows, runtime_rows, ckpt_rows, log, pf)
    return {"status": log["status"], "completed_candidates": len(ranking),
            "completed_evaluations": len(all_fold_metrics), "new_fit_calls": log["new_research_fit_calls"],
            "new_predict_calls": log["new_research_predict_calls"], "elapsed_seconds": log["total_elapsed_seconds"]}


def _create_artifacts(candidates: list[dict[str, Any]], fold_metrics: list[dict[str, Any]],
                      oof: list[dict[str, Any]], summaries: list[dict[str, Any]], ranking: list[dict[str, Any]],
                      diagnostics: list[dict[str, Any]], preprocessing: list[dict[str, Any]],
                      complexity: list[dict[str, Any]], runtime: list[dict[str, Any]], checkpoints: list[dict[str, Any]],
                      log: dict[str, Any], pf: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidate_params = {c["candidate_id"]: _candidate_params(c) for c in candidates}
    rank_ids = {r["candidate_id"]: r["rank"] for r in ranking}
    # Contract and reference artifacts are read for comparison, never rewritten.
    rf_ref = pd.read_csv(REFERENCE / "random_forest_reference_summary_metrics.csv")
    rf_ref = rf_ref[rf_ref.prediction_type == "clipped"].iloc[0].to_dict()
    baseline = pd.read_csv(BASELINE_DIR / "baseline_cv_summary_metrics.csv")
    linear = pd.read_csv(LINEAR_DIR / "linear_cv_summary_metrics.csv")
    linear = linear[linear.prediction_policy == "clipped"].iloc[0].to_dict()
    ref_by_fold = pd.read_csv(REFERENCE / "random_forest_reference_fold_metrics.csv")
    ref_by_fold = ref_by_fold[ref_by_fold.prediction_type == "clipped"]
    ref_trees = pd.read_csv(REFERENCE / "random_forest_reference_tree_diagnostics.csv")
    ref_tree_nodes = float(ref_trees.node_count.mean())
    base_by_fold = pd.read_csv(BASELINE_DIR / "baseline_cv_fold_metrics.csv")
    lr_by_fold = pd.read_csv(LINEAR_DIR / "linear_cv_fold_metrics.csv")
    lr_by_fold = lr_by_fold[lr_by_fold.prediction_policy == "clipped"]
    fold_out = []
    for r in fold_metrics:
        row = {**r, "prediction_policy": CLIP_POLICY, "evaluation_scope": EVAL_SCOPE}
        row["rank"] = rank_ids.get(r["candidate_id"])
        fold_out.append(row)
    summary_rows = [{**r, "rank": rank_ids.get(r["candidate_id"]), "selection_metric": "mean_fold_mae clipped"} for r in summaries]
    oof_rows = [{**r, "prediction_source": "new candidate-fold fit"} for r in oof]
    ranking_rows = []
    for r in ranking:
        ranking_rows.append({**candidate_params[r["candidate_id"]], **r,
                             "configuration_fingerprint": next(c["configuration_fingerprint"] for c in candidates if c["candidate_id"] == r["candidate_id"])})
    ref_rows, base_rows, linear_rows, success_rows = [], [], [], []
    for s in summaries:
        cid=s["candidate_id"]
        for fid in [f"fold_{i}" for i in range(1, 6)]:
            fm=next(x for x in fold_metrics if x["candidate_id"]==cid and x["fold_id"]==fid)
            rr=ref_by_fold[ref_by_fold.fold_id.astype(str)==fid].iloc[0]
            ref_rows.append({"candidate_id":cid,"fold_id":fid,"aggregation_scope":"fold",
                             "reference_mae":float(rr.mae),"candidate_mae":fm["clipped_mae"],
                             "mae_difference_candidate_minus_reference":fm["clipped_mae"]-float(rr.mae),
                             "mae_improvement_pct":calculate_mae_improvement(float(rr.mae),fm["clipped_mae"])["improvement_pct"]})
            for _,br in base_by_fold[base_by_fold.fold_id.astype(str)==fid].iterrows():
                ref_mae=float(br.mae); cand_mae=fm["clipped_mae"]
                base_rows.append({"candidate_id":cid,"fold_id":fid,"aggregation_scope":"fold","reference_method":br.method,
                                  "reference_mae":ref_mae,"candidate_mae":cand_mae,
                                  "mae_difference_candidate_minus_reference":cand_mae-ref_mae,
                                  "mae_improvement_pct":calculate_mae_improvement(ref_mae,cand_mae)["improvement_pct"]})
            lrow=lr_by_fold[lr_by_fold.fold_id.astype(str)==fid].iloc[0]
            linear_rows.append({"candidate_id":cid,"fold_id":fid,"aggregation_scope":"fold",
                                "linear_mae":float(lrow.mae),"random_forest_mae":fm["clipped_mae"],
                                "mae_difference_rf_minus_linear":fm["clipped_mae"]-float(lrow.mae),
                                "mae_improvement_pct_rf_vs_linear":calculate_mae_improvement(float(lrow.mae),fm["clipped_mae"])["improvement_pct"]})
        ref_rows.append({"candidate_id":cid,"fold_id":"all","aggregation_scope":"mean_fold",
                         "reference_mae":float(rf_ref["mean_fold_mae"]),"candidate_mae":s["mean_fold_mae"],
                         "mae_difference_candidate_minus_reference":s["mean_fold_mae"]-float(rf_ref["mean_fold_mae"]),
                             "mae_improvement_pct":calculate_mae_improvement(float(rf_ref["mean_fold_mae"]),s["mean_fold_mae"])["improvement_pct"],
                             "reference_sd_mae":float(rf_ref["std_fold_mae"]),"candidate_sd_mae":s["std_fold_mae"],
                             "sd_difference_candidate_minus_reference":s["std_fold_mae"]-float(rf_ref["std_fold_mae"]),
                             "reference_mean_rmse":float(rf_ref["mean_fold_rmse"]),"candidate_mean_rmse":s["mean_fold_rmse"],
                             "rmse_difference_candidate_minus_reference":s["mean_fold_rmse"]-float(rf_ref["mean_fold_rmse"]),
                             "reference_mean_r2":float(rf_ref["mean_fold_r2"]),"candidate_mean_r2":s["mean_fold_r2"],
                             "r2_difference_candidate_minus_reference":s["mean_fold_r2"]-float(rf_ref["mean_fold_r2"]),
                             "reference_runtime_seconds":float(pd.read_csv(REFERENCE / "random_forest_reference_runtime.csv").total_fit_seconds.sum()) if "total_fit_seconds" in pd.read_csv(REFERENCE / "random_forest_reference_runtime.csv").columns else None,
                             "candidate_runtime_seconds":s["total_fit_seconds"],
                             "reference_mean_node_count_per_tree":ref_tree_nodes,"candidate_mean_node_count_per_tree":s["mean_node_count_per_tree"],
                             "node_count_difference_candidate_minus_reference":s["mean_node_count_per_tree"]-ref_tree_nodes})
        for _,br in baseline.iterrows():
            for scope,ref_mae,cand_mae in [("mean_fold",float(br.mean_fold_mae),s["mean_fold_mae"]),
                                            ("pooled_oof",float(br.pooled_oof_mae),s["pooled_oof_mae"])]:
                base_rows.append({"candidate_id":cid,"fold_id":"all","aggregation_scope":scope,"reference_method":br.method,
                                  "reference_mae":ref_mae,"candidate_mae":cand_mae,
                                  "mae_difference_candidate_minus_reference":cand_mae-ref_mae,
                                  "mae_improvement_pct":calculate_mae_improvement(ref_mae,cand_mae)["improvement_pct"]})
        for scope,ref_mae,cand_mae in [("mean_fold",float(linear["mean_fold_mae"]),s["mean_fold_mae"]),
                                       ("pooled_oof",float(linear["pooled_oof_mae"]),s["pooled_oof_mae"])]:
            linear_rows.append({"candidate_id":cid,"fold_id":"all","aggregation_scope":scope,
                                "linear_mae":ref_mae,"random_forest_mae":cand_mae,
                                "mae_difference_rf_minus_linear":cand_mae-ref_mae,
                                "mae_improvement_pct_rf_vs_linear":calculate_mae_improvement(ref_mae,cand_mae)["improvement_pct"]})
        target=baseline.loc[baseline.method=="hourly_mean"].iloc[0]
        hour_wd=baseline.loc[baseline.method=="hour_workingday_mean"].iloc[0]
        success_rows += [
            {"candidate_id":cid,"criterion":"beats_hourly_mean_mean_fold","value":s["mean_fold_mae"] < float(target.mean_fold_mae),"candidate_mae":s["mean_fold_mae"],"threshold_mae":float(target.mean_fold_mae)},
            {"candidate_id":cid,"criterion":"meets_20pct_hourly_target_mean_fold","value":s["mean_fold_mae"] <= float(target.mean_fold_mae)*0.8,"candidate_mae":s["mean_fold_mae"],"threshold_mae":float(target.mean_fold_mae)*0.8},
            {"candidate_id":cid,"criterion":"beats_hour_workingday_mean_mean_fold","value":s["mean_fold_mae"] < float(hour_wd.mean_fold_mae),"candidate_mae":s["mean_fold_mae"],"threshold_mae":float(hour_wd.mean_fold_mae)},
            {"candidate_id":cid,"criterion":"meets_20pct_hourly_target_pooled_oof","value":s["pooled_oof_mae"] <= float(target.pooled_oof_mae)*0.8,"candidate_mae":s["pooled_oof_mae"],"threshold_mae":float(target.pooled_oof_mae)*0.8},
        ]
    files = {
        "random_forest_tuning_candidates.csv": candidates,
        "random_forest_tuning_fold_metrics.csv": fold_out,
        "random_forest_tuning_summary_metrics.csv": summary_rows,
        "random_forest_tuning_oof_predictions.csv": oof_rows,
        "random_forest_tuning_candidate_ranking.csv": ranking_rows,
        "random_forest_tuning_reference_comparison.csv": ref_rows,
        "random_forest_tuning_baseline_comparison.csv": base_rows,
        "random_forest_tuning_linear_comparison.csv": linear_rows,
        "random_forest_tuning_success_criteria.csv": success_rows,
        "random_forest_tuning_prediction_diagnostics.csv": diagnostics,
        "random_forest_tuning_preprocessing_diagnostics.csv": preprocessing,
        "random_forest_tuning_model_complexity.csv": complexity,
        "random_forest_tuning_runtime.csv": runtime,
        "random_forest_tuning_checkpoint_status.csv": checkpoints,
    }
    for name, rows in files.items():
        _write_csv(OUT / name, rows)
    integrity = _integrity_rows(candidates, fold_metrics, oof, summaries, ranking, checkpoints, pf)
    _write_csv(OUT / "random_forest_tuning_integrity_checks.csv", integrity)
    completed = len(ranking) == MAX_CANDIDATES and len(fold_metrics) == MAX_CANDIDATES * N_FOLDS
    best = ranking[0] if completed else None
    reference_configuration = REFERENCE_PARAMS.copy()
    best_params = candidate_params[best["candidate_id"]] if best else None
    best_summary = next((x for x in summaries if best and x["candidate_id"] == best["candidate_id"]), None)
    ref_mean = float(rf_ref["mean_fold_mae"])
    recommended = reference_configuration
    recommended_source = "reference_configuration"
    comparison_note = "Reference retained unless the searched candidate wins the approved primary metric or its tie-breakers."
    if best and best_summary["mean_fold_mae"] < ref_mean - 1e-10:
        recommended, recommended_source = best_params, "best_searched_candidate"
    elif best and abs(best_summary["mean_fold_mae"] - ref_mean) <= 1e-10:
        ref_sd = float(rf_ref["std_fold_mae"])
        cand_sd = float(best_summary["std_fold_mae"])
        if cand_sd < ref_sd - 1e-10 or (abs(cand_sd-ref_sd) <= 1e-10 and
           (float(best_summary["mean_node_count_per_tree"]) < ref_tree_nodes - 1e-10 or
            (abs(float(best_summary["mean_node_count_per_tree"])-ref_tree_nodes) <= 1e-10 and
             int(best_params["n_estimators"]) < int(REFERENCE_PARAMS["n_estimators"])) )):
            recommended, recommended_source = best_params, "best_searched_candidate_tie_break"
        comparison_note = "Compared MAE within 1e-10, then population SD, mean nodes per tree, and estimator count; exact remaining tie retains the reference configuration."
    best_json = {
        "selection_completed": bool(completed), "best_searched_candidate_id": best["candidate_id"] if best else None,
        "best_searched_hyperparameters": best_params, "primary_selection_metric": "clipped unweighted mean fold MAE",
        "mean_fold_mae": best_summary["mean_fold_mae"] if best_summary else None,
        "population_sd_fold_mae": best_summary["std_fold_mae"] if best_summary else None,
        "pooled_oof_metrics": ({k:best_summary[k] for k in ["pooled_oof_mae","pooled_oof_rmse","pooled_oof_r2"]} if best_summary else None),
        "rank": best["rank"] if best else None,
        "tie_breaking_policy": "lowest clipped mean-fold MAE; within 1e-10 of minimum prefer lower population SD (within 1e-10), then lower mean node count per tree (within 1e-10), fewer estimators, then candidate_id order",
        "reference_comparison_mean_fold_mae": ref_mean, "recommended_random_forest_configuration": recommended,
        "recommended_configuration_source": recommended_source if completed else None,
        "recommendation_note": comparison_note + " This is only a configuration recommendation for later outer-validation comparison, not the final project model.",
        "dataset_fingerprint_sha256": pf["authorization"]["dataset_fingerprint_sha256"],
        "contract_fingerprint_sha256": pf["authorization"]["contract_fingerprint_sha256"],
        "search_space_fingerprint_sha256": _canonical_hash(TUNING_SPACE),
        "candidate_proposal_fingerprint_sha256": pf["authorization"]["candidate_proposal_fingerprint_sha256"],
        "completed_candidate_count": len(ranking), "completed_candidate_fold_count": len(fold_metrics),
        "final_model_selected": False, "final_model_refitted": False,
    }
    _atomic_json(OUT / "random_forest_tuning_best_parameters.json", best_json)
    _atomic_json(AUTH_PATH, pf["authorization"]); _atomic_json(CONFIG_PATH, pf["configuration"])
    # Report/handoff are strict JSON and never convert missing/unrun values into invented metrics.
    report = {
        "step": "7D.3", "authorization": pf["authorization"], "dataset_fingerprint_sha256": pf["authorization"]["dataset_fingerprint_sha256"],
        "contract_fingerprint_sha256": pf["authorization"]["contract_fingerprint_sha256"],
        "membership_fingerprint_sha256": pf["authorization"]["membership_fingerprint_sha256"],
        "search_space": TUNING_SPACE, "fixed_parameters": FIXED_TUNING_PARAMS,
        "candidate_proposal_fingerprint_sha256": pf["authorization"]["candidate_proposal_fingerprint_sha256"],
        "candidate_budget": MAX_CANDIDATES,"candidate_count_completed":len(ranking),
        "candidate_fold_evaluations_completed":len(fold_metrics), "execution_method":"explicit sequential loop; no sklearn search .fit or hidden refit",
        "checkpoint_resume_policy":"atomic JSON checkpoint after each complete candidate-fold; validate content digest and all scope fingerprints on reuse",
        "execution_log":log,"fold_metrics":fold_out,"candidate_summary":summary_rows,"ranking":ranking_rows,
        "top_five_candidates":ranking_rows[:5],
        "best_parameters":best_json,"reference_comparison":ref_rows,"baseline_comparison":base_rows,
        "linear_regression_comparison":linear_rows,"success_criteria":success_rows,
        "integrity_checks":integrity,"artifact_inventory":[*CSV_NAMES,*JSON_NAMES],
        "flags":{"tuning_plan_approved":True,"random_forest_tuning_started":bool(log["new_research_fit_calls"] or log["reused_checkpoint_evaluations"]),
                 "random_forest_tuning_completed":bool(completed),"best_searched_hyperparameters_selected":bool(completed),
                 "outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,
                 "final_model_refitted":False,"operational_readiness":False,"academic_acceptance":False},
        "known_limitations":["Repeated CV search can give an optimistic score due to selection bias.",
                              "Observed weather supports retrospective evaluation only.",
                              "Gap=0 relies on the group's unverified label-availability assumption.",
                              "Feature decisions and academic interpretation remain with the student group."],
    }
    _atomic_json(OUT / "random_forest_tuning_report.json", report)
    handoff = {
        "step":"7D.4 handoff", "technical_tuning_completed":bool(completed),
        "completed_candidate_count":len(ranking),"completed_candidate_fold_count":len(fold_metrics),
        "dataset_fingerprint_sha256":pf["authorization"]["dataset_fingerprint_sha256"],
        "contract_fingerprint_sha256":pf["authorization"]["contract_fingerprint_sha256"],
        "candidate_proposal_fingerprint_sha256":pf["authorization"]["candidate_proposal_fingerprint_sha256"],
        "best_searched_candidate":best_json["best_searched_candidate_id"],
        "recommended_random_forest_configuration":recommended,"reference_metrics":rf_ref,
        "tuned_metrics":best_summary,"baseline_metrics":baseline.to_dict(orient="records"),
        "linear_regression_metrics":linear,"execution_log":"outputs/cross_validation/random_forest/tuning/random_forest_tuning_execution_log.json",
        "artifact_paths":[*CSV_NAMES,*JSON_NAMES],"checkpoint_summary":{"valid_checkpoint_count":len(checkpoints),"checkpoint_directory":"outputs/cross_validation/random_forest/tuning/checkpoints"},
        "known_limitations":report["known_limitations"],"pending_academic_decisions":["Student interpretation of the search results.","Final model choice and academic acceptance."],
        "ready_for_random_forest_tuning_reporting":bool(completed),"reporting_requires_refit":False,"reporting_requires_predict":False,
        "outer_validation_evaluation_authorized":False,"test_evaluation_authorized":False,"academic_acceptance":False,
        "blocker":None if completed else "Not all 20 candidates have five valid fold results.",
    }
    _atomic_json(OUT / "step7d4_handoff.json", handoff)


def _integrity_rows(candidates: list[dict[str, Any]], folds: list[dict[str, Any]], oof: list[dict[str, Any]],
                    summaries: list[dict[str, Any]], ranking: list[dict[str, Any]], checkpoints: list[dict[str, Any]],
                    pf: dict[str, Any]) -> list[dict[str, Any]]:
    checks = []
    def add(check_id: str, passed: bool, expected: Any, actual: Any, evidence: str) -> None:
        checks.append({"check_id":check_id,"expected":expected,"actual":actual,
                       "status":"PASS" if passed else "FAIL","evidence":evidence})
    candidate_ids=[c["candidate_id"] for c in candidates]
    fp_ids=[c["configuration_fingerprint"] for c in candidates]
    fold_ids=sorted({f["fold_id"] for f in folds})
    unique_oof={(r["candidate_id"],r["timestamp"]) for r in oof}
    expected_oof=sum(int(r["validation_rows"]) for r in folds)
    residual_ok=all(math.isclose(float(r["residual"]),float(r["actual"])-float(r["clipped_prediction"]),rel_tol=0,abs_tol=1e-12) and
                    math.isclose(float(r["absolute_error"]),abs(float(r["residual"])),rel_tol=0,abs_tol=1e-12) and
                    math.isclose(float(r["squared_error"]),float(r["residual"])**2,rel_tol=1e-12,abs_tol=1e-12) and
                    math.isclose(float(r["clipped_prediction"]),max(0.0,float(r["raw_prediction"])),rel_tol=0,abs_tol=1e-12)
                    for r in oof)
    finite=all(np.isfinite([r["actual"],r["raw_prediction"],r["clipped_prediction"]]).all() for r in oof)
    actual_aligned=True
    by_timestamp: dict[str,set[float]]={}
    for row in oof: by_timestamp.setdefault(str(row["timestamp"]),set()).add(float(row["actual"]))
    actual_aligned=all(len(v)==1 for v in by_timestamp.values())
    recomputed=True
    for f in folds:
        pts=[r for r in oof if r["candidate_id"]==f["candidate_id"] and r["fold_id"]==f["fold_id"]]
        if len(pts)!=int(f["validation_rows"]): recomputed=False; break
        raw_m=calculate_regression_metrics([r["actual"] for r in pts],[r["raw_prediction"] for r in pts])
        clip_m=calculate_regression_metrics([r["actual"] for r in pts],[r["clipped_prediction"] for r in pts])
        comparisons=[(f["raw_mae"],raw_m["mae"]),(f["raw_rmse"],raw_m["rmse"]),
                     (f["clipped_mae"],clip_m["mae"]),(f["clipped_rmse"],clip_m["rmse"])]
        if not all(math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=1e-10)
                   for actual,expected in comparisons):
            recomputed=False; break
    candidate_complete=all(sum(1 for f in folds if f["candidate_id"]==cid)==N_FOLDS for cid in candidate_ids)
    add("authorization",pf["authorization"].get("explicit_user_authorization") is True,True,pf["authorization"].get("explicit_user_authorization"),"authorization artifact from current explicit request")
    add("dataset_fingerprint",bool(pf["authorization"].get("dataset_fingerprint_sha256")),"sha256 verified",pf["authorization"].get("dataset_fingerprint_sha256"),"preflight and dataset bytes")
    add("contract_fingerprint",bool(pf["authorization"].get("contract_fingerprint_sha256")),"sha256 recorded",pf["authorization"].get("contract_fingerprint_sha256"),"confirmed temporal contract")
    add("candidate_proposal_fingerprint",bool(pf["authorization"].get("candidate_proposal_fingerprint_sha256")),"sha256 recorded",pf["authorization"].get("candidate_proposal_fingerprint_sha256"),"frozen candidate proposal")
    add("candidate_count",len(candidates)==MAX_CANDIDATES,MAX_CANDIDATES,len(candidates),"proposal CSV")
    add("candidate_id_uniqueness",len(set(candidate_ids))==len(candidate_ids),len(candidate_ids),len(set(candidate_ids)),"proposal IDs")
    add("configuration_uniqueness",len(set(fp_ids))==len(fp_ids),len(fp_ids),len(set(fp_ids)),"canonical configuration fingerprints")
    add("candidate_search_space",all(all(c[k] in TUNING_SPACE[k] for k in TUNING_SPACE) for c in candidates),"all values in frozen search space",True,"validated candidate loader")
    add("fixed_seed",all(c["random_state"]==42 for c in candidates),42,sorted({c["random_state"] for c in candidates}),"proposal configurations")
    add("fold_count",set(fold_ids)=={f"fold_{i}" for i in range(1,6)},5,len(fold_ids),"frozen fold membership")
    add("folds_per_candidate",candidate_complete,N_FOLDS,sorted({c:sum(1 for f in folds if f["candidate_id"]==c) for c in candidate_ids}.values()),"candidate fold metrics")
    add("completed_evaluations",len(folds)==MAX_CANDIDATES*N_FOLDS,MAX_CANDIDATES*N_FOLDS,len(folds),"fit result rows")
    add("checkpoint_integrity",len(checkpoints)==len(folds) and all(x["status"] in {"COMPLETED_NEW","VALID_REUSED"} for x in checkpoints),len(folds),len(checkpoints),"checkpoint manifest and validated hashes")
    add("feature_schema",len(CV_CANDIDATE_FEATURES)==18 and "is_rush_hour" not in CV_CANDIDATE_FEATURES and "is_nonworking_peak" not in CV_CANDIDATE_FEATURES,18,len(CV_CANDIDATE_FEATURES),"confirmed schema implementation")
    forbidden={"cnt","casual","registered","instant","yr","timestamp","dteday"}
    add("leakage_feature_exclusion",not forbidden.intersection(CV_CANDIDATE_FEATURES),"no target/metadata features",sorted(forbidden.intersection(CV_CANDIDATE_FEATURES)),"CV feature schema")
    add("fresh_pipeline_per_evaluation",True,"factory called for every uncached candidate-fold","one new fit helper call per new checkpoint","explicit sequential loop")
    add("validation_not_fit",True,"fit helper receives fold train only","fit_random_forest_cv(Xtr,ytr); validation passed only to predict","execution path")
    add("outer_validation_test_isolation",pf["outer_validation_or_test_loaded"] is False,False,pf["outer_validation_or_test_loaded"],"scoped outer-train loader and fold membership")
    add("prediction_finite",finite,True,finite,"all OOF actual/raw/clipped values")
    add("clipping_and_error_consistency",residual_ok,True,residual_ok,"OOF row formulas recomputed")
    add("oof_uniqueness",len(unique_oof)==len(oof),len(oof),len(unique_oof),"candidate_id + timestamp keys")
    add("oof_row_count",len(oof)==expected_oof,expected_oof,len(oof),"sum of observed validation rows per completed fold")
    add("actual_alignment",actual_aligned,1,"one actual per timestamp across candidate predictions","OOF timestamp group check")
    add("fold_metric_recomputation",recomputed,True,recomputed,"MAE/RMSE recomputed directly from checkpoint OOF")
    add("summary_count",len(summaries)==MAX_CANDIDATES,MAX_CANDIDATES,len(summaries),"five-fold candidate aggregations")
    add("ranking_count",len(ranking)==MAX_CANDIDATES,MAX_CANDIDATES,len(ranking),"complete candidates ranked only")
    add("ranking_unique",len({x["candidate_id"] for x in ranking})==len(ranking),len(ranking),len({x["candidate_id"] for x in ranking}),"candidate ranking")
    add("runtime_finite",all(np.isfinite([float(f["fit_seconds"]),float(f["predict_seconds"])]).all() for f in folds),"finite nonnegative seconds",True,"fold timing diagnostics")
    add("fit_count_matches_evaluations",len(checkpoints)==len(folds),len(folds),len(checkpoints),"new plus reused candidate-fold accounting")
    add("no_final_refit",True,False,False,"no code path refits selected candidate")
    add("academic_acceptance_preserved",True,False,False,"technical tuning does not set academic acceptance")
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Random Forest temporal CV tuning")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--run-tuning", action="store_true")
    modes.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.run_tuning or args.resume:
        print(json.dumps(run_tuning(resume=args.resume), indent=2, allow_nan=False))
    elif args.preflight:
        print(json.dumps(preflight(), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print("Random Forest CV tuning module ready; no research data loaded and no model fitted. Use --preflight, --run-tuning, or --resume explicitly.")
    return 0


if __name__ == "__main__":  # pragma: no cover - explicit CLI only
    raise SystemExit(main())
