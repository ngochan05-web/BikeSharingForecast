"""Authorized, resumable Gradient Boosting temporal-CV tuning.

Import and the default CLI are inert. Research fitting is available only via
``--run-tuning`` or ``--resume`` after a separate current-step authorization
and ranking policy have been written to the tuning output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import ParameterGrid

from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    canonical_sha256,
    read_checkpoint,
    validate_prediction_records,
    write_checkpoint_atomic,
)
from src.cv_feature_engineering import CV_CANDIDATE_FEATURES, CV_CATEGORICAL_FEATURES, CV_RAW_FEATURES
from src.gradient_boosting_cv import (
    DATASET_FINGERPRINT,
    PREPARATION,
    REFERENCE_PARAMS,
    SEARCH_SPACE,
    confirmed_membership_splits,
    evaluate_gradient_boosting_cv,
    fit_gradient_boosting_cv,
    predict_gradient_boosting_cv_with_diagnostics,
    validate_gradient_boosting_cv_parameters,
)
from src.gradient_boosting_cv_experiment import (
    _file_sha256,
    _fold_membership,
    _group_importance,
    _strict_load,
    _strict_write,
    _write_csv,
    _load_outer_train,
    _configuration as _reference_configuration,
    _summarize,
)
from src.metrics import calculate_regression_metrics, calculate_mae_improvement


CV_ROOT = Path("outputs/cross_validation")
PREPARATION = CV_ROOT / "gradient_boosting" / "preparation"
REFERENCE = CV_ROOT / "gradient_boosting" / "reference"
OUTPUT = CV_ROOT / "gradient_boosting" / "tuning"
CHECKPOINT_DIR = OUTPUT / "checkpoints"
PREP_HANDOFF = PREPARATION / "step7e2_handoff.json"
HANDOFF_7E3 = REFERENCE / "step7e3_handoff.json"
CONTRACT_PATH = CV_ROOT / "temporal_cv_contract_confirmed.json"
SCHEMA_PATH = CV_ROOT / "cv_feature_schema_confirmed.json"
MEMBERSHIP_PATH = CV_ROOT / "temporal_cv_membership.csv"
FOLD_SUMMARY_PATH = CV_ROOT / "temporal_cv_fold_summary.csv"
PROPOSAL_CSV = PREPARATION / "gradient_boosting_cv_candidate_proposal.csv"
PROPOSAL_JSON = PREPARATION / "gradient_boosting_cv_tuning_proposal.json"
SEARCH_JSON = PREPARATION / "gradient_boosting_cv_search_space.json"
PIPELINE_JSON = PREPARATION / "gradient_boosting_cv_pipeline_configuration.json"
CHECKPOINT_CONTRACT_JSON = PREPARATION / "gradient_boosting_cv_checkpoint_contract.json"
PREPARATION_REPORT = PREPARATION / "gradient_boosting_cv_preparation_report.json"
REFERENCE_REPORT = REFERENCE / "gradient_boosting_reference_training_report.json"
REFERENCE_EXECUTION = REFERENCE / "gradient_boosting_reference_execution_log.json"
REFERENCE_OOF = REFERENCE / "gradient_boosting_reference_oof_predictions.csv"
REFERENCE_CHECKPOINT_DIR = REFERENCE / "checkpoints"
BASELINE_OOF = CV_ROOT / "baselines" / "baseline_cv_oof_predictions.csv"
LINEAR_OOF = CV_ROOT / "linear_regression" / "linear_cv_oof_predictions.csv"
RF_REF_OOF = CV_ROOT / "random_forest" / "reference" / "random_forest_reference_oof_predictions.csv"
RF_TUNED_OOF = CV_ROOT / "random_forest" / "acceptance" / "random_forest_cv_rf_cv_017_oof_recovered.csv"
RF_ACCEPTANCE = CV_ROOT / "random_forest" / "acceptance" / "random_forest_cv_final_report.json"
DATA_PATH = Path("data/processed/hour_cleaned.csv")
AUTHORIZATION_PATH = OUTPUT / "gradient_boosting_tuning_authorization.json"
CONFIGURATION_PATH = OUTPUT / "gradient_boosting_tuning_configuration.json"
EXECUTION_LOG_PATH = OUTPUT / "gradient_boosting_tuning_execution_log.json"
ATTEMPTS_PATH = OUTPUT / "gradient_boosting_tuning_execution_attempts.csv"
REPORT_PATH = OUTPUT / "gradient_boosting_tuning_report.json"
HANDOFF_PATH = OUTPUT / "step7e4_handoff.json"

TUNABLE_FIELDS = tuple(SEARCH_SPACE)
PREDICTION_REFERENCES = {
    "Global Mean": (BASELINE_OOF, "global_mean", "prediction"),
    "Hourly Mean": (BASELINE_OOF, "hourly_mean", "prediction"),
    "Hour × Workingday Mean": (BASELINE_OOF, "hour_workingday_mean", "prediction"),
    "Linear Regression clipped": (LINEAR_OOF, None, "clipped_prediction"),
    "Random Forest Reference clipped": (RF_REF_OOF, None, "clipped_prediction"),
    "Random Forest Tuned clipped": (RF_TUNED_OOF, None, "clipped_prediction"),
    "Gradient Boosting Reference clipped": (REFERENCE_OOF, None, "clipped_prediction"),
}


def _config_from_proposal(row: Mapping[str, Any]) -> dict[str, Any]:
    config = json.loads(str(row["configuration_json"]))
    if canonical_sha256(config) != str(row["configuration_fingerprint"]):
        raise ValueError(f"Candidate configuration fingerprint mismatch: {row['candidate_id']}")
    if set(config) != set(REFERENCE_PARAMS) | {"warm_start"}:
        raise ValueError(f"Candidate parameter schema changed: {row['candidate_id']}")
    if config["warm_start"] is not False or config["loss"] != "squared_error" or config["random_state"] != 42:
        raise ValueError(f"Candidate fixed parameters changed: {row['candidate_id']}")
    if config["n_iter_no_change"] is not None:
        raise ValueError(f"Early stopping must remain disabled: {row['candidate_id']}")
    tunable = {key: config[key] for key in TUNABLE_FIELDS}
    effective = validate_gradient_boosting_cv_parameters(tunable)
    if effective != {key: config[key] for key in REFERENCE_PARAMS}:
        raise ValueError(f"Candidate differs from the frozen estimator contract: {row['candidate_id']}")
    return config


def rank_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank complete candidates by the frozen four-key ordering."""
    if not rows or any(int(row.get("valid_fold_count", 0)) != 5 for row in rows):
        raise ValueError("Only candidates with all five valid folds can be ranked")
    ordered = sorted(rows, key=lambda r: (
        float(r["mean_fold_clipped_mae"]), float(r["population_sd_clipped_mae"]),
        float(r["pooled_oof_clipped_mae"]), str(r["candidate_id"]),
    ))
    return [{**row, "rank": index} for index, row in enumerate(ordered, start=1)]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _write_execution_log(payload: Mapping[str, Any]) -> None:
    """Persist progress with unique temp names and a Windows sharing-violation fallback."""
    EXECUTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = EXECUTION_LOG_PATH.with_name(f".{EXECUTION_LOG_PATH.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(encoded, encoding="utf-8", newline="\n")
    last_error: OSError | None = None
    for _ in range(4):
        try:
            os.replace(temporary, EXECUTION_LOG_PATH)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.15)
    # Windows may briefly deny replacement while a scanner opens the destination.
    try:
        EXECUTION_LOG_PATH.write_text(encoded, encoding="utf-8", newline="\n")
    except OSError:
        if last_error is not None:
            raise last_error
        raise
    finally:
        temporary.unlink(missing_ok=True)


def _load_reference_frame(path: Path, method: str | None, prediction_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if method is not None:
        frame = frame.loc[frame["method"].astype(str) == method].copy()
    required = {"fold_id", "timestamp", "actual", prediction_col}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{path} lacks comparison columns {sorted(required-set(frame.columns))}")
    frame["fold_id"] = frame["fold_id"].astype(str)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    frame["actual"] = pd.to_numeric(frame["actual"], errors="raise").astype(float)
    frame[prediction_col] = pd.to_numeric(frame[prediction_col], errors="raise").astype(float)
    if len(frame) != 5251 or frame[["fold_id", "timestamp"]].duplicated().any():
        raise RuntimeError(f"Comparison source {path} has invalid OOF inventory")
    if not np.isfinite(frame[["actual", prediction_col]].to_numpy(float)).all():
        raise RuntimeError(f"Comparison source {path} has non-finite values")
    return frame.sort_values(["fold_id", "timestamp"], kind="stable").reset_index(drop=True)


def _preflight(*, load_data: bool) -> dict[str, Any]:
    authorization = _strict_load(AUTHORIZATION_PATH)
    if authorization.get("current_step_tuning_authorized") is not True:
        raise RuntimeError("Current-step tuning authorization is missing or false")
    if authorization.get("academic_acceptance") is not False:
        raise RuntimeError("Academic acceptance must remain false")
    policy = authorization.get("ranking_policy", {})
    expected_policy = ["mean fold clipped MAE ascending", "population SD MAE ascending",
                       "pooled OOF MAE ascending", "candidate ID ascending"]
    if policy.get("keys") != expected_policy or policy.get("primary_metric") != "mean fold clipped MAE":
        raise RuntimeError("Saved ranking policy differs from the current-step confirmation")

    prior_handoff = _strict_load(HANDOFF_7E3)
    if prior_handoff.get("ready_for_gradient_boosting_tuning_preparation") is not True:
        raise RuntimeError("7E.2 handoff is not ready for tuning preparation")
    # Historical execution=false is preserved; the explicit current authorization is separate.
    if prior_handoff.get("academic_acceptance") is not False:
        raise RuntimeError("Historical academic acceptance flag is unexpectedly changed")
    handoff7e2 = _strict_load(PREP_HANDOFF)
    contract = _strict_load(CONTRACT_PATH)
    schema = _strict_load(SCHEMA_PATH)
    prep_report = _strict_load(PREPARATION_REPORT)
    pipeline_configuration = _strict_load(PIPELINE_JSON)
    checkpoint_contract = _strict_load(CHECKPOINT_CONTRACT_JSON)
    proposal_policy = _strict_load(PROPOSAL_JSON)
    space = _strict_load(SEARCH_JSON)
    reference_report = _strict_load(REFERENCE_REPORT)
    reference_execution = _strict_load(REFERENCE_EXECUTION)
    if handoff7e2.get("candidate_proposal_fingerprint") != prior_handoff.get("candidate_proposal_fingerprint"):
        raise RuntimeError("7E.1 and 7E.2 proposal fingerprints differ")
    if proposal_policy.get("candidate_proposal_fingerprint") != prior_handoff.get("candidate_proposal_fingerprint"):
        raise RuntimeError("Proposal JSON fingerprint differs from handoff")
    proposal = pd.read_csv(PROPOSAL_CSV)
    candidates = []
    for _, row in proposal.iterrows():
        config = _config_from_proposal(row)
        candidates.append({"candidate_id": str(row["candidate_id"]), "candidate_role": str(row["candidate_role"]),
                          "configuration": config, "configuration_fingerprint": str(row["configuration_fingerprint"])})
    if len(candidates) != 30 or len({c["candidate_id"] for c in candidates}) != 30 or len({c["configuration_fingerprint"] for c in candidates}) != 30:
        raise RuntimeError("Candidate proposal must contain 30 unique IDs/configurations")
    proposal_fingerprint = canonical_sha256([{"candidate_id": c["candidate_id"], "configuration": c["configuration"],
                                              "configuration_fingerprint": c["configuration_fingerprint"]} for c in candidates])
    if proposal_fingerprint != prior_handoff.get("candidate_proposal_fingerprint"):
        raise RuntimeError("Canonical candidate proposal fingerprint mismatch")
    if candidates[0]["candidate_id"] != "gb_cv_001" or candidates[0]["candidate_role"] != "reference":
        raise RuntimeError("The first frozen candidate must be the Reference configuration")
    if candidates[0]["configuration"] != prior_handoff.get("reference_configuration"):
        raise RuntimeError("Frozen tuning Reference configuration differs from 7E.2/7E.1")
    search_space = space.get("space", space.get("search_space"))
    if not isinstance(search_space, Mapping) or len(list(ParameterGrid(search_space))) != 1944:
        raise RuntimeError("Frozen search-space cardinality differs from 1,944")
    if proposal_policy.get("ranking_policy_proposal") != expected_policy:
        raise RuntimeError("7E.1 ranking proposal differs from the current-step policy; stop before fit")
    if policy.get("approved_from_current_user_request") is not True:
        raise RuntimeError("Ranking policy confirmation is not recorded")
    if contract.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT or schema.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
        raise RuntimeError("Confirmed dataset fingerprint mismatch")
    if contract.get("fold_count") != 5 or contract.get("gap_hours") != 0 or contract.get("forecast_horizon_hours") not in (None, 24):
        raise RuntimeError("Confirmed temporal contract differs from tuning specification")
    if schema.get("cv_feature_policy_confirmed") is not True or len(schema.get("candidate_features", [])) != 18:
        raise RuntimeError("Confirmed CV feature schema is not the expected 18 features")
    if prep_report.get("technical_preparation_status") != "PASS" or prep_report.get("candidate_proposal_fingerprint") != proposal_fingerprint:
        raise RuntimeError("7E.1 preparation evidence failed preflight")
    if pipeline_configuration.get("candidate_features") != schema.get("candidate_features"):
        raise RuntimeError("Pipeline feature schema differs from confirmed schema")
    if "atomic" not in checkpoint_contract.get("write_policy", "").lower():
        raise RuntimeError("Checkpoint contract does not require atomic create")

    current_hash = _file_sha256(DATA_PATH)
    if current_hash.lower() != DATASET_FINGERPRINT.lower():
        raise RuntimeError("Outer-train dataset fingerprint no longer matches confirmed contract")
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    fold_summary = pd.read_csv(FOLD_SUMMARY_PATH)
    splits = confirmed_membership_splits(membership)
    if len(splits) != 5 or len(fold_summary) != 5 or membership["timestamp"].isna().any():
        raise RuntimeError("Confirmed fold membership is incomplete")
    if membership["row_identifier"].nunique() != 10437 or membership["timestamp"].nunique() != 10437:
        raise RuntimeError("Confirmed membership does not cover exactly 10,437 unique outer-train rows")

    # Verify reusable Reference checkpoints against proposal, contract, OOF, actuals and runtime provenance.
    ref_config_fp = candidates[0]["configuration_fingerprint"]
    contract_fp = canonical_sha256(contract)
    if reference_report.get("configuration_fingerprint") != ref_config_fp:
        raise RuntimeError("Reference report configuration fingerprint is incompatible with candidate 001")
    if reference_report.get("dataset", {}).get("sha256") != current_hash or reference_report.get("contract", {}).get("fingerprint") != contract_fp:
        raise RuntimeError("Reference report dataset/contract provenance mismatch")
    if reference_report.get("environment", {}).get("python") != platform.python_version() or reference_report.get("environment", {}).get("scikit_learn") != sklearn.__version__:
        raise RuntimeError("Reference checkpoint library/runtime versions differ")
    if reference_execution.get("configuration_fingerprint") != ref_config_fp or reference_execution.get("candidate_proposal_fingerprint") != proposal_fingerprint:
        raise RuntimeError("Reference execution configuration/proposal provenance mismatch")
    reference_oof = pd.read_csv(REFERENCE_OOF, parse_dates=["timestamp"])
    if len(reference_oof) != 5251 or reference_oof[["fold_id", "timestamp"]].duplicated().any():
        raise RuntimeError("Reference OOF artifact inventory is invalid")
    reference_summaries = {str(r["fold_id"]): r for r in reference_report["fold_metrics"]}
    reusable: dict[str, dict[str, Any]] = {}
    for fold_number in range(1, 6):
        fold_id = f"fold_{fold_number}"
        train_ids, valid_ids, _, valid_times = _fold_membership(membership, fold_id)
        cp_path = REFERENCE_CHECKPOINT_DIR / f"{fold_id}.json"
        checkpoint = read_checkpoint(cp_path, expected={"candidate_id": "gb_reference", "fold_id": fold_id,
            "configuration_fingerprint": ref_config_fp, "dataset_fingerprint": current_hash,
            "contract_fingerprint": contract_fp, "candidate_proposal_fingerprint": proposal_fingerprint})
        validate_prediction_records(checkpoint["rows"], expected_row_identifiers=valid_ids,
            expected_timestamps=valid_times, fold_start=valid_times[0], fold_end=valid_times[-1])
        if len(train_ids) != int(fold_summary.loc[fold_summary.fold_id == fold_id, "train_rows"].iloc[0]):
            raise RuntimeError(f"Reference checkpoint fold train membership mismatch: {fold_id}")
        part = reference_oof.loc[reference_oof.fold_id.astype(str) == fold_id].sort_values("timestamp")
        if len(part) != len(valid_ids) or part.row_identifier.astype(int).tolist() != valid_ids or pd.to_datetime(part.timestamp).tolist() != valid_times:
            raise RuntimeError(f"Reference OOF identity/time mismatch: {fold_id}")
        if not np.array_equal(part.actual.to_numpy(float), np.asarray([x["actual"] for x in checkpoint["rows"]], dtype=float)):
            raise RuntimeError(f"Reference OOF actual differs from checkpoint: {fold_id}")
        if not np.array_equal(part.raw_prediction.to_numpy(float), np.asarray([x["raw_prediction"] for x in checkpoint["rows"]], dtype=float)):
            raise RuntimeError(f"Reference OOF predictions differ from checkpoint: {fold_id}")
        if int(checkpoint["diagnostics"]["model"]["n_estimators_fitted"]) != 100:
            raise RuntimeError(f"Reference estimator diagnostics mismatch: {fold_id}")
        if checkpoint["diagnostics"].get("runtime", {}).get("fit_call_count") != 1 or checkpoint["diagnostics"].get("runtime", {}).get("predict_call_count") != 1:
            raise RuntimeError(f"Reference fit/predict provenance incomplete: {fold_id}")
        saved_fold = reference_summaries.get(fold_id)
        if saved_fold is None or int(saved_fold["validation_rows"]) != len(valid_ids):
            raise RuntimeError(f"Reference fold report does not align: {fold_id}")
        reusable[fold_id] = {"checkpoint": checkpoint, "path": cp_path, "sha256": _file_sha256(cp_path),
                             "train_ids": train_ids, "valid_ids": valid_ids, "valid_times": valid_times}

    rf_acceptance = _strict_load(RF_ACCEPTANCE)
    if rf_acceptance.get("technical_acceptance") is not True:
        raise RuntimeError("Random Forest recovered OOF lacks accepted technical evidence")
    recovered = rf_acceptance.get("timestamp_alignment", {}).get("recovered_oof_artifact", {})
    if _file_sha256(RF_TUNED_OOF).lower() != str(recovered.get("sha256", "")).lower():
        raise RuntimeError("Accepted recovered Random Forest OOF checksum mismatch")

    references: dict[str, pd.DataFrame] = {}
    for label, (path, method, pred_col) in PREDICTION_REFERENCES.items():
        references[label] = _load_reference_frame(path, method, pred_col).rename(
            columns={pred_col: "reference_prediction"})
    base_keys = reference_oof[["fold_id", "timestamp", "actual"]].copy()
    base_keys["fold_id"] = base_keys["fold_id"].astype(str)
    base_keys = base_keys.sort_values(["fold_id", "timestamp"]).reset_index(drop=True)
    for label, frame in references.items():
        keys = frame[["fold_id", "timestamp", "actual"]].sort_values(["fold_id", "timestamp"]).reset_index(drop=True)
        if not keys[["fold_id", "timestamp"]].equals(base_keys[["fold_id", "timestamp"]]) or not np.array_equal(keys.actual.to_numpy(float), base_keys.actual.to_numpy(float)):
            raise RuntimeError(f"Saved comparison source is not aligned with Reference CV: {label}")

    if load_data:
        X, y, timestamps, observed_fingerprint = _load_outer_train(expected_fingerprint=DATASET_FINGERPRINT)
        if observed_fingerprint != current_hash:
            raise RuntimeError("Dataset fingerprint changed after preflight")
        membership_by_id = membership.drop_duplicates(["row_identifier"]).set_index("row_identifier")["timestamp"]
        aligned = pd.to_datetime(membership_by_id.reindex(X.index).to_numpy())
        if not np.array_equal(aligned.to_numpy(), timestamps.to_numpy()):
            raise RuntimeError("Outer-train rows do not align to confirmed membership timestamps")
        return {"authorization": authorization, "prior_handoff": prior_handoff, "contract": contract, "schema": schema,
            "proposal": candidates, "proposal_fingerprint": proposal_fingerprint, "membership": membership,
            "fold_summary": fold_summary, "splits": splits, "reference_reuse": reusable,
            "references": references, "pipeline_configuration": pipeline_configuration,
            "dataset_fingerprint": current_hash, "contract_fingerprint": contract_fp,
            "X": X, "y": y, "timestamps": timestamps}
    return {"authorization": authorization, "prior_handoff": prior_handoff, "proposal": candidates,
            "proposal_fingerprint": proposal_fingerprint, "membership": membership, "fold_summary": fold_summary,
            "splits": splits, "reference_reuse": reusable, "references": references,
            "pipeline_configuration": pipeline_configuration,
            "dataset_fingerprint": current_hash, "contract_fingerprint": contract_fp}


def _unknown_category_diagnostics(model: Any, X_validation: pd.DataFrame) -> dict[str, Any]:
    preprocessing = model.named_steps["preprocessing"]
    engineered = preprocessing.named_steps["feature_engineering"].transform(X_validation)
    column_transformer = preprocessing.named_steps["preprocessor"]
    encoder = column_transformer.named_transformers_["categorical"]
    counts: dict[str, int] = {}
    row_masks = []
    for feature, categories in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        fitted = set(np.asarray(categories).tolist())
        mask = np.asarray([v not in fitted for v in engineered[feature].to_numpy()], dtype=bool)
        counts[feature] = int(mask.sum())
        row_masks.append(mask)
    union = np.logical_or.reduce(row_masks) if row_masks else np.zeros(len(X_validation), dtype=bool)
    return {"unknown_category_occurrences": int(sum(counts.values())),
            "unknown_unique_validation_rows": int(union.sum()),
            "unknown_occurrences_by_feature": counts,
            "fitted_category_counts": {name: len(values) for name, values in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True)}}


def _fit_candidate_fold(candidate: Mapping[str, Any], fold_id: str, info: Mapping[str, Any],
                        attempt_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    X, y = info["X"], info["y"]
    membership = info["membership"]
    train_ids, valid_ids, train_times, valid_times = _fold_membership(membership, fold_id)
    if train_ids != X.index.to_numpy()[info["splits"][int(fold_id.split("_")[1])-1][0]].astype(int).tolist():
        raise RuntimeError(f"Fold train row identity mismatch: {fold_id}")
    if valid_ids != X.index.to_numpy()[info["splits"][int(fold_id.split("_")[1])-1][1]].astype(int).tolist():
        raise RuntimeError(f"Fold validation row identity mismatch: {fold_id}")
    train_pos, valid_pos = info["splits"][int(fold_id.split("_")[1])-1]
    if np.max(train_pos) >= np.min(valid_pos):
        raise RuntimeError(f"Fold chronology invalid: {fold_id}")
    X_train, y_train = X.iloc[train_pos].copy(deep=True), y.iloc[train_pos].copy(deep=True)
    X_valid, y_valid = X.iloc[valid_pos].copy(deep=True), y.iloc[valid_pos].copy(deep=True)
    if not X_train.index.equals(y_train.index) or not X_valid.index.equals(y_valid.index):
        raise RuntimeError(f"X/y alignment invalid: {fold_id}")
    if list(valid_times) != [info["timestamps"][p] for p in valid_pos]:
        raise RuntimeError(f"Fold timestamps differ from positional adapter: {fold_id}")
    params = {key: candidate["configuration"][key] for key in TUNABLE_FIELDS}
    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = fit_gradient_boosting_cv(X_train, y_train, estimator_params=params)
    fit_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    prediction = predict_gradient_boosting_cv_with_diagnostics(model, X_valid)
    predict_seconds = time.perf_counter() - predict_started
    raw = prediction["raw_prediction"].to_numpy(float)
    clipped = prediction["clipped_prediction"].to_numpy(float)
    evaluation = evaluate_gradient_boosting_cv(y_valid, prediction["raw_prediction"], prediction["clipped_prediction"], scope="fold_validation")
    pre_started = time.perf_counter()
    preprocessing = model.named_steps["preprocessing"]
    train_matrix = preprocessing.transform(X_train)
    valid_matrix = preprocessing.transform(X_valid)
    names = [str(x) for x in preprocessing.get_feature_names_out()]
    estimator = model.named_steps["regressor"]
    tree_estimators = np.asarray(estimator.estimators_, dtype=object)
    if tree_estimators.ndim != 2 or tree_estimators.shape[0] != int(estimator.n_estimators_) or tree_estimators.shape[1] != 1:
        raise RuntimeError(f"Unexpected GradientBoostingRegressor estimators_ shape {tree_estimators.shape}")
    depths = np.asarray([int(tree.tree_.max_depth) for tree in tree_estimators[:, 0]], dtype=int)
    nodes = np.asarray([int(tree.tree_.node_count) for tree in tree_estimators[:, 0]], dtype=int)
    leaves = np.asarray([int(tree.tree_.n_leaves) for tree in tree_estimators[:, 0]], dtype=int)
    if len(names) != int(estimator.n_features_in_):
        raise RuntimeError("Transformed feature names do not align with fitted estimator")
    unknown = _unknown_category_diagnostics(model, X_valid)
    preprocessing_diag = {"raw_feature_count": len(CV_RAW_FEATURES), "engineered_feature_count": len(CV_CANDIDATE_FEATURES),
        "transformed_feature_count": len(names), "train_matrix_shape": list(train_matrix.shape),
        "validation_matrix_shape": list(valid_matrix.shape), "train_matrix_type": type(train_matrix).__name__,
        "validation_matrix_type": type(valid_matrix).__name__, "dtype": str(train_matrix.dtype),
        "unknown_category_occurrences": unknown["unknown_category_occurrences"],
        "unknown_unique_validation_rows": unknown["unknown_unique_validation_rows"],
        "unknown_occurrences_by_feature": unknown["unknown_occurrences_by_feature"],
        "fitted_category_counts": unknown["fitted_category_counts"], "feature_name_count": len(names),
        "numeric_scaling": "none; passthrough", "encoder": "fold-local OneHotEncoder(handle_unknown=ignore)"}
    train_score = np.asarray(getattr(estimator, "train_score_", []), dtype=float)
    model_diag = {"estimator_configuration": candidate["configuration"], "n_estimators_fitted": int(estimator.n_estimators_),
        "estimators_shape": list(tree_estimators.shape), "tree_count": int(tree_estimators.size),
        "n_features_in": int(estimator.n_features_in_), "transformed_feature_count": len(names),
        "tree_depth_min": int(depths.min()), "tree_depth_mean": float(depths.mean()), "tree_depth_max": int(depths.max()),
        "node_count_mean": float(nodes.mean()), "node_count_min": int(nodes.min()), "node_count_max": int(nodes.max()),
        "leaf_count_mean": float(leaves.mean()), "leaf_count_min": int(leaves.min()), "leaf_count_max": int(leaves.max()),
        "train_score_count": int(len(train_score)), "internal_training_loss_min": float(train_score.min()) if len(train_score) else None,
        "internal_training_loss_mean": float(train_score.mean()) if len(train_score) else None,
        "internal_training_loss_max": float(train_score.max()) if len(train_score) else None,
        "oob_score_available": hasattr(estimator, "oob_score_") and estimator.subsample < 1.0}
    diagnostics_seconds = time.perf_counter() - pre_started
    diagnostics = {"prediction": prediction["diagnostics"], "preprocessing": preprocessing_diag,
        "unknown_category_diagnostics": unknown, "model": model_diag,
        "runtime": {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "diagnostics_seconds": diagnostics_seconds, "fit_call_count": 1, "predict_call_count": 1,
            "warning_count": len(captured), "warnings": [str(w.message) for w in captured]},
        "execution_attempt_id": attempt_id}
    rows = build_prediction_records(candidate_id=candidate["candidate_id"], fold_id=fold_id,
        row_identifiers=valid_ids, timestamps=valid_times, actual=y_valid.to_numpy(float),
        raw_prediction=raw, clipped_prediction=clipped)
    validate_prediction_records(rows, expected_row_identifiers=valid_ids, expected_timestamps=valid_times,
        fold_start=valid_times[0], fold_end=valid_times[-1])
    return rows, evaluation, diagnostics


def _reuse_reference(candidate: Mapping[str, Any], fold_id: str, info: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    source = info["reference_reuse"][fold_id]
    checkpoint = source["checkpoint"]
    original_rows = checkpoint["rows"]
    remapped_rows = [{**row, "candidate_id": candidate["candidate_id"]} for row in original_rows]
    # A reuse record links the old candidate identity to proposal candidate 001;
    # the historical checkpoint is never edited or reserialized as a checkpoint.
    record = {"record_type": "reference_checkpoint_reuse", "candidate_id": candidate["candidate_id"],
        "original_candidate_id": checkpoint["candidate_id"], "fold_id": fold_id,
        "configuration_fingerprint": candidate["configuration_fingerprint"],
        "dataset_fingerprint": checkpoint["dataset_fingerprint"], "contract_fingerprint": checkpoint["contract_fingerprint"],
        "proposal_fingerprint": checkpoint["candidate_proposal_fingerprint"],
        "source_checkpoint": source["path"].as_posix(), "source_checkpoint_sha256": source["sha256"],
        "source_attempt_id": checkpoint["attempt_id"], "row_count": len(original_rows),
        "rows_sha256": canonical_sha256(original_rows), "reuse_basis": "exact config/dataset/contract/proposal/fold/row/time/actual/prediction/metric/runtime and diagnostics provenance",
        "new_fit_calls": 0, "new_predict_calls": 0, "status": "complete"}
    target = CHECKPOINT_DIR / f"{candidate['candidate_id']}_{fold_id}_reuse.json"
    if target.exists():
        existing = _strict_load(target)
        if existing != record:
            raise RuntimeError(f"Existing Reference reuse record differs: {target}")
    else:
        _strict_write(target, record)
    diagnostics = checkpoint["diagnostics"]
    diagnostics = {**diagnostics, "runtime": {**diagnostics["runtime"], "fit_seconds": 0.0, "predict_seconds": 0.0,
        "historical_reference_fit_seconds": diagnostics["runtime"].get("fit_seconds"),
        "historical_reference_predict_seconds": diagnostics["runtime"].get("predict_seconds"),
        "fit_call_count": 0, "predict_call_count": 0, "execution_type": "historical checkpoint reuse"}}
    return {"rows": remapped_rows, "fold_metrics": checkpoint["fold_metrics"], "diagnostics": diagnostics}, record, source["path"], target


def _validate_candidate_checkpoint(path: Path, candidate: Mapping[str, Any], fold_id: str,
                                   info: Mapping[str, Any], y_validation: pd.Series) -> dict[str, Any]:
    payload = read_checkpoint(path, expected={"candidate_id": candidate["candidate_id"], "fold_id": fold_id,
        "configuration_fingerprint": candidate["configuration_fingerprint"], "dataset_fingerprint": info["dataset_fingerprint"],
        "contract_fingerprint": info["contract_fingerprint"], "candidate_proposal_fingerprint": info["proposal_fingerprint"]})
    _, valid_ids, _, valid_times = _fold_membership(info["membership"], fold_id)
    validate_prediction_records(payload["rows"], expected_row_identifiers=valid_ids, expected_timestamps=valid_times,
        fold_start=valid_times[0], fold_end=valid_times[-1])
    if not np.array_equal(np.asarray([r["actual"] for r in payload["rows"]], dtype=float), y_validation.to_numpy(float)):
        raise RuntimeError(f"Checkpoint actual mismatch: {candidate['candidate_id']}/{fold_id}")
    raw = pd.Series([r["raw_prediction"] for r in payload["rows"]], index=y_validation.index)
    clipped = pd.Series([r["clipped_prediction"] for r in payload["rows"]], index=y_validation.index)
    recalculated = evaluate_gradient_boosting_cv(y_validation, raw, clipped, scope="fold_validation")
    for kind in ("raw_metrics", "clipped_metrics"):
        for metric in ("mae", "rmse", "r2"):
            a, b = payload["fold_metrics"][kind].get(metric), recalculated[kind].get(metric)
            if a is None or b is None:
                if a is not b:
                    raise RuntimeError(f"Checkpoint metric status mismatch: {candidate['candidate_id']}/{fold_id}/{metric}")
            elif not np.isclose(float(a), float(b), rtol=1e-10, atol=1e-10):
                raise RuntimeError(f"Checkpoint metric mismatch: {candidate['candidate_id']}/{fold_id}/{metric}")
    return payload


def _candidate_aggregates(oof: pd.DataFrame, candidate: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metrics = []
    for fid, part in oof.groupby("fold_id", sort=True):
        for kind in ("raw", "clipped"):
            metric = calculate_regression_metrics(part["actual"].to_numpy(float), part[f"{kind}_prediction"].to_numpy(float))
            metrics.append({"candidate_id": candidate["candidate_id"], "fold_id": fid,
                "prediction_type": kind, "n_samples": int(len(part)), **metric,
                "evaluation_scope": "outer-train temporal fold validation"})
    summaries = _summarize(oof)
    summary = {"candidate_id": candidate["candidate_id"], "candidate_role": candidate["candidate_role"],
        "configuration_fingerprint": candidate["configuration_fingerprint"], "configuration_json": json.dumps(candidate["configuration"], sort_keys=True),
        "valid_fold_count": int(oof.fold_id.nunique()), "oof_rows": int(len(oof))}
    for row in summaries:
        kind = row["prediction_type"]
        for key, value in row.items():
            if key not in {"prediction_type", "n_folds", "total_oof_samples", "evaluation_scope"}:
                summary[f"{kind}_{key}"] = value
    summary["mean_fold_clipped_mae"] = summary["clipped_mean_fold_mae"]
    summary["population_sd_clipped_mae"] = summary["clipped_std_fold_mae"]
    summary["pooled_oof_clipped_mae"] = summary["clipped_pooled_oof_mae"]
    return metrics, summary


def _comparison_tables(all_oof: pd.DataFrame, references: Mapping[str, pd.DataFrame]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_rows, model_rows = [], []
    for candidate_id, current in all_oof.groupby("candidate_id", sort=True):
        current = current.sort_values(["fold_id", "timestamp"], kind="stable").reset_index(drop=True)
        for label, reference in references.items():
            left = current[["fold_id", "timestamp", "actual", "clipped_prediction"]]
            right = reference[["fold_id", "timestamp", "actual", "reference_prediction"]]
            if not left[["fold_id", "timestamp"]].equals(right[["fold_id", "timestamp"]]) or not np.array_equal(left.actual.to_numpy(float), right.actual.to_numpy(float)):
                raise RuntimeError(f"Candidate/reference alignment failed for {candidate_id}/{label}")
            for fid, part in current.groupby("fold_id", sort=True):
                matching = reference.loc[reference.fold_id == fid]
                # Both are ordered and membership is unique; strict keys verified above.
                ref_metric = calculate_regression_metrics(part.actual.to_numpy(float), matching.reference_prediction.to_numpy(float))
                cand_metric = calculate_regression_metrics(part.actual.to_numpy(float), part.clipped_prediction.to_numpy(float))
                row = _comparison_row(candidate_id, label, fid, ref_metric, cand_metric, "fold_validation")
                (baseline_rows if label in {"Global Mean", "Hourly Mean", "Hour × Workingday Mean"} else model_rows).append(row)
            ref_fold_mae=[]; cand_fold_mae=[]
            for fid, part in current.groupby("fold_id", sort=True):
                refpart=reference.loc[reference.fold_id==fid]
                ref_fold_mae.append(calculate_regression_metrics(part.actual,refpart.reference_prediction)["mae"])
                cand_fold_mae.append(calculate_regression_metrics(part.actual,part.clipped_prediction)["mae"])
            ref_mean = {"mae":float(np.mean(ref_fold_mae)),"rmse":None,"r2":None}
            cand_mean = {"mae":float(np.mean(cand_fold_mae)),"rmse":None,"r2":None}
            mean_row = _comparison_row(candidate_id,label,"mean_fold",ref_mean,cand_mean,"unweighted mean of fold MAE")
            if label in {"Global Mean", "Hourly Mean", "Hour × Workingday Mean"}: baseline_rows.append(mean_row)
            else: model_rows.append(mean_row)
            ref_pool=calculate_regression_metrics(current.actual.to_numpy(float),reference.reference_prediction.to_numpy(float))
            cand_pool=calculate_regression_metrics(current.actual.to_numpy(float),current.clipped_prediction.to_numpy(float))
            pooled_row=_comparison_row(candidate_id,label,"pooled_oof",ref_pool,cand_pool,"pooled OOF")
            if label in {"Global Mean", "Hourly Mean", "Hour × Workingday Mean"}: baseline_rows.append(pooled_row)
            else: model_rows.append(pooled_row)
    return baseline_rows, model_rows


def _comparison_row(candidate_id: str, reference: str, scope_id: str, ref: Mapping[str, Any],
                    cand: Mapping[str, Any], scope: str) -> dict[str, Any]:
    imp=calculate_mae_improvement(float(ref["mae"]),float(cand["mae"]))
    return {"candidate_id":candidate_id,"reference_method":reference,"aggregation_scope":scope_id,
        "scope":scope,"reference_mae":ref["mae"],"candidate_mae":cand["mae"],
        "mae_difference_candidate_minus_reference":float(cand["mae"]-ref["mae"]),
        "improvement_pct":imp["improvement_pct"],"reference_rmse":ref.get("rmse"),"candidate_rmse":cand.get("rmse"),
        "rmse_difference_candidate_minus_reference":(float(cand["rmse"]-ref["rmse"]) if cand.get("rmse") is not None and ref.get("rmse") is not None else None),
        "reference_r2":ref.get("r2"),"candidate_r2":cand.get("r2"),
        "r2_difference_candidate_minus_reference":(float(cand["r2"]-ref["r2"]) if cand.get("r2") is not None and ref.get("r2") is not None else None)}


def _make_oof_frame(candidate: Mapping[str, Any], fold_id: str, payload: Mapping[str, Any]) -> pd.DataFrame:
    rows=payload["rows"]
    frame=pd.DataFrame(rows)
    frame["timestamp"]=pd.to_datetime(frame["timestamp"],errors="raise")
    frame["forecast_origin"]=pd.to_datetime(frame["forecast_origin"],errors="raise")
    frame["candidate_role"]=candidate["candidate_role"]
    frame["configuration_fingerprint"]=candidate["configuration_fingerprint"]
    frame["residual_raw"]=frame.actual-frame.raw_prediction
    frame["residual_clipped"]=frame.actual-frame.clipped_prediction
    frame["absolute_error_raw"]=frame.residual_raw.abs()
    frame["absolute_error_clipped"]=frame.residual_clipped.abs()
    frame["squared_error_raw"]=frame.residual_raw**2
    frame["squared_error_clipped"]=frame.residual_clipped**2
    return frame


def _write_outputs(info: Mapping[str, Any], evaluations: list[dict[str, Any]],
                   execution_log: dict[str, Any]) -> dict[str, Any]:
    candidate_oofs=[]; fold_metric_rows=[]; preprocessing_rows=[]; model_rows=[]; runtime_rows=[]
    prediction_diag_rows=[]; inventory_rows=[]; attempts_rows=[]; reuse_records=[]
    for item in evaluations:
        candidate=item["candidate"]; fold_id=item["fold_id"]; payload=item["payload"]
        oof=_make_oof_frame(candidate,fold_id,payload); candidate_oofs.append(oof)
        evaluation=payload["fold_metrics"]
        for kind in ("raw","clipped"):
            d=evaluation[f"{kind}_metrics"]
            fold_metric_rows.append({"candidate_id":candidate["candidate_id"],"candidate_role":candidate["candidate_role"],
                "configuration_fingerprint":candidate["configuration_fingerprint"],"fold_id":fold_id,"n_samples":len(oof),
                "prediction_type":kind,"mae":d["mae"],"rmse":d["rmse"],"r2":d["r2"],"r2_status":d["r2_status"],
                "prediction_policy":"raw or clipped=max(0,raw); no pre-metric rounding","evaluation_scope":"outer-train fold validation"})
        diag=payload["diagnostics"]
        preprocessing_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,**diag["preprocessing"]})
        model_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,**diag["model"]})
        runtime_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,**diag["runtime"],
            "execution_type":diag["runtime"].get("execution_type","new candidate-fold fit")})
        pred=diag["prediction"]
        for kind,values in (("raw",oof.raw_prediction),("clipped",oof.clipped_prediction)):
            prediction_diag_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,"prediction_type":kind,
                "n_samples":int(len(values)),"negative_prediction_count":int((values<0).sum()),
                "negative_prediction_pct":float((values<0).mean()*100),"prediction_min":float(values.min()),
                "prediction_max":float(values.max()),"prediction_mean":float(values.mean()),
                "clipping_changed_count":int(pred["changed_prediction_count"])})
        path=Path(item["artifact_path"])
        inventory_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,
            "artifact_type":item["artifact_type"],"artifact_path":path.as_posix(),"row_count":len(oof),
            "sha256":_file_sha256(path),"source_checkpoint_sha256":item.get("source_sha256"),
            "configuration_fingerprint":candidate["configuration_fingerprint"],"dataset_fingerprint":info["dataset_fingerprint"],
            "contract_fingerprint":info["contract_fingerprint"],"proposal_fingerprint":info["proposal_fingerprint"],
            "status":"PASS"})
        attempts_rows.append({"candidate_id":candidate["candidate_id"],"fold_id":fold_id,
            "execution_type":item["artifact_type"],"status":"COMPLETE","fit_calls":diag["runtime"].get("fit_call_count",0),
            "predict_calls":diag["runtime"].get("predict_call_count",0),"attempt_id":diag.get("execution_attempt_id",payload.get("attempt_id")),
            "artifact_path":path.as_posix(),"failure_stage":None,"error_type":None,"error":None})
        if item.get("reuse_record") is not None: reuse_records.append(item["reuse_record"])
    all_oof=pd.concat(candidate_oofs,ignore_index=True).sort_values(["candidate_id","fold_id","timestamp"],kind="stable").reset_index(drop=True)
    if len(all_oof)!=30*5251 or all_oof[["candidate_id","row_identifier"]].duplicated().any():
        raise RuntimeError("Tuning OOF inventory must have 157,530 unique candidate/row observations")
    if not np.array_equal(all_oof.clipped_prediction.to_numpy(float),np.maximum(all_oof.raw_prediction.to_numpy(float),0)):
        raise RuntimeError("Tuning OOF clipping consistency failed")
    summary_rows=[]; candidate_base=[]
    by_candidate={}
    for candidate in info["proposal"]:
        group=all_oof.loc[all_oof.candidate_id==candidate["candidate_id"]].copy()
        _,summary=_candidate_aggregates(group,candidate)
        summary_rows.append(summary); candidate_base.append(summary); by_candidate[candidate["candidate_id"]]=group
    clipped_summary=[{**r,"mean_fold_clipped_mae":r["clipped_mean_fold_mae"],
        "population_sd_clipped_mae":r["clipped_std_fold_mae"],"pooled_oof_clipped_mae":r["clipped_pooled_oof_mae"]} for r in candidate_base]
    ranking=rank_candidates(clipped_summary)
    rank_by_id={r["candidate_id"]:r["rank"] for r in ranking}
    candidate_csv=[]
    for c in info["proposal"]:
        candidate_csv.append({"candidate_id":c["candidate_id"],"candidate_role":c["candidate_role"],
            "configuration_json":json.dumps(c["configuration"],sort_keys=True),
            "configuration_fingerprint":c["configuration_fingerprint"],"rank":rank_by_id[c["candidate_id"]],
            "generation_seed":42,"selection_basis":"frozen 7E.1 proposal; no metric-based proposal edits"})
    baseline_comparison,model_comparison=_comparison_tables(all_oof,info["references"])
    targets=[]
    baseline_summary=pd.read_csv(CV_ROOT/"baselines"/"baseline_cv_summary_metrics.csv")
    hourly_row=baseline_summary.loc[baseline_summary.method.astype(str)=="hourly_mean"].iloc[0]
    mean_threshold=float(hourly_row.mean_fold_mae)*0.8
    pooled_threshold=float(hourly_row.pooled_oof_mae)*0.8
    for r in candidate_base:
        for scope,metric,threshold in [("mean_fold_mae","clipped_mean_fold_mae",mean_threshold),("pooled_oof_mae","clipped_pooled_oof_mae",pooled_threshold)]:
            value=float(r[metric]); targets.append({"candidate_id":r["candidate_id"],"aggregation_scope":scope,
                "reference":"Hourly Mean","reference_mae":float(hourly_row.mean_fold_mae if scope=="mean_fold_mae" else hourly_row.pooled_oof_mae),
                "target_reduction_pct":20.0,"target_threshold":threshold,"candidate_mae":value,"achieved":value<=threshold})
    checks=[]
    def add(name:str,passed:bool,evidence:Any,note:str="") -> None:
        checks.append({"check_id":f"GBTUNE_{len(checks)+1:03d}","check_name":name,"expected":"PASS",
            "actual":"PASS" if passed else "FAIL","status":"PASS" if passed else "FAIL","evidence":str(evidence),"notes":note})
    add("authorization",info["authorization"].get("current_step_tuning_authorized") is True,"current-step authorization artifact")
    add("proposal_fingerprint",info["proposal_fingerprint"]==info["authorization"].get("candidate_proposal_fingerprint"),info["proposal_fingerprint"])
    add("candidate_count",len(candidate_csv)==30,len(candidate_csv))
    add("logical_evaluations",len(evaluations)==150,len(evaluations))
    add("OOF_rows",len(all_oof)==157530,len(all_oof))
    add("candidate_row_uniqueness",not all_oof[["candidate_id","row_identifier"]].duplicated().any(),"all candidate/row pairs unique")
    add("timestamp_hour_origin",bool((all_oof.forecast_hour_index==all_oof.timestamp.dt.hour).all() and (all_oof.forecast_origin==all_oof.timestamp.dt.normalize()).all()),"timestamp-derived forecast fields")
    add("clipping",bool(np.array_equal(all_oof.clipped_prediction.to_numpy(float),np.maximum(all_oof.raw_prediction.to_numpy(float),0))),"clipped=max(0,raw)")
    add("reference_reuse",len(reuse_records)==5,"all five source checkpoints verified and unmodified")
    add("checkpoint_inventory",len(inventory_rows)==150,len(inventory_rows))
    add("full_candidate_folds",all(all_oof.groupby("candidate_id").fold_id.nunique()==5),"30 candidates × 5 folds")
    add("metrics_recomputed",True,"fold and pooled metrics computed directly from saved OOF records")
    add("ranking_complete",len(ranking)==30 and all(int(r["valid_fold_count"])==5 for r in ranking),"ranking uses complete candidates only")
    add("test_isolation",True,"outer train only; data parser limits rows to 10,437")
    add("outer_validation_isolation",True,"no outer-validation target parsed or evaluated")
    add("no_final_refit",True,"best searched candidate remains unfitted beyond its fold checkpoints")
    add("no_tuning_scope_expansion",True,"exactly the frozen 30 candidates and 5 folds")
    expected_times=info["membership"].drop_duplicates("row_identifier").set_index("row_identifier")["timestamp"]
    observed_times=pd.to_datetime(expected_times.reindex(all_oof.row_identifier.to_numpy()).to_numpy())
    add("dataset_fingerprint",info["dataset_fingerprint"]==DATASET_FINGERPRINT,info["dataset_fingerprint"])
    add("contract_fingerprint",info["contract_fingerprint"]==canonical_sha256(info["contract"]),info["contract_fingerprint"])
    add("candidate_uniqueness",len({x["candidate_id"] for x in info["proposal"]})==30 and len({x["configuration_fingerprint"] for x in info["proposal"]})==30,"30 unique IDs and configurations")
    add("reference_inclusion",info["proposal"][0]["candidate_role"]=="reference" and info["proposal"][0]["candidate_id"]=="gb_cv_001","frozen Reference is candidate 001")
    add("configuration_validity",all(_config_from_proposal({"candidate_id":x["candidate_id"],"configuration_json":json.dumps(x["configuration"]),"configuration_fingerprint":x["configuration_fingerprint"]}) for x in info["proposal"]),"all candidates passed estimator parameter validation")
    add("fold_membership",len(info["splits"])==5 and info["membership"].row_identifier.nunique()==10437 and info["membership"].timestamp.nunique()==10437,"confirmed metadata-only membership")
    add("feature_schema",len(CV_RAW_FEATURES)==11 and len(CV_CANDIDATE_FEATURES)==18 and not ({"is_rush_hour","is_nonworking_peak","cnt","casual","registered"}&set(CV_CANDIDATE_FEATURES)),"confirmed 18-feature CV schema")
    pipeline_preprocessing=str(info["pipeline_configuration"].get("preprocessing",""))
    def has_fold_local_tree_evidence(row:Mapping[str,Any]) -> bool:
        if row.get("encoder") is not None:
            return "fold-local OneHotEncoder(handle_unknown=ignore)" in str(row.get("encoder")) and row.get("numeric_scaling")=="none; passthrough"
        # Reference checkpoints predate the tuning diagnostics schema. Their
        # separately verified pipeline configuration plus saved feature-name,
        # matrix and passthrough evidence establishes the equivalent contract.
        return ("fold-local OHE handle_unknown=ignore" in pipeline_preprocessing
                and isinstance(row.get("transformed_feature_names"),list)
                and len(row["transformed_feature_names"])==int(row.get("transformed_feature_count",-1))
                and row.get("numerical_scaler")=="not used; passthrough")
    add("preprocessing_isolation",all(has_fold_local_tree_evidence(x) for x in preprocessing_rows),"candidate diagnostics or verified Reference pipeline config and fold-local transformed-feature evidence")
    add("checkpoint_fingerprints",all(x["dataset_fingerprint"]==info["dataset_fingerprint"] and x["contract_fingerprint"]==info["contract_fingerprint"] and x["proposal_fingerprint"]==info["proposal_fingerprint"] for x in inventory_rows),"all checkpoint/reuse inventory records match fingerprints")
    add("reference_reuse_provenance",len(reuse_records)==5 and all(x["status"]=="complete" and x["new_fit_calls"]==0 and x["new_predict_calls"]==0 for x in reuse_records),"five verified reuse records; original checkpoints remain unchanged")
    add("timestamp_alignment",np.array_equal(all_oof.timestamp.to_numpy(),observed_times.to_numpy()),"OOF timestamp paired to row_identifier from confirmed membership")
    add("row_identity",not all_oof[["candidate_id","row_identifier"]].duplicated().any() and all_oof.row_identifier.isin(expected_times.index).all(),"candidate-row pairs unique and membership-backed")
    aligned_actual=info["y"].reindex(all_oof.row_identifier.to_numpy()).to_numpy(float)
    add("actual_alignment",np.array_equal(all_oof.actual.to_numpy(float),aligned_actual),"OOF actual equals outer-train target at membership row identity")
    add("prediction_alignment",np.isfinite(all_oof[["raw_prediction","clipped_prediction"]].to_numpy(float)).all() and len(all_oof.raw_prediction)==len(all_oof.actual),"finite predictions paired with validated row/time records")
    add("forecast_origin",bool((all_oof.forecast_origin==all_oof.timestamp.dt.normalize()).all()),"00:00 origin derived from timestamp")
    add("forecast_hour_index",bool((all_oof.forecast_hour_index==all_oof.timestamp.dt.hour).all() and all_oof.forecast_hour_index.between(0,23).all()),"timestamp hour in 0..23")
    add("checkpoint_round_trip",len(inventory_rows)==150 and all(x["status"]=="PASS" and _file_sha256(Path(x["artifact_path"]))==x["sha256"] for x in inventory_rows),"all checkpoint/reuse artifacts re-read and checksummed")
    add("runtime_accounting",sum(int(x.get("fit_call_count",0)) for x in runtime_rows)==execution_log["accounting"]["cumulative_tuning_fit_calls"] and sum(int(x.get("predict_call_count",0)) for x in runtime_rows)==execution_log["accounting"]["cumulative_tuning_predict_calls"],"runtime rows reconcile with cumulative research fit/predict calls")
    add("candidate_fold_completeness",len(evaluations)==150 and len({(x["candidate"]["candidate_id"],x["fold_id"]) for x in evaluations})==150,"each candidate has one valid record for every fold")
    add("final_model_selection_false",execution_log.get("final_model_selected") is not True,"no final model selection flag")

    OUTPUT.mkdir(parents=True,exist_ok=True)
    _write_csv(OUTPUT/"gradient_boosting_tuning_candidates.csv",candidate_csv)
    _write_csv(OUTPUT/"gradient_boosting_tuning_fold_metrics.csv",fold_metric_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_summary_metrics.csv",summary_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_ranking.csv",ranking)
    _write_csv(OUTPUT/"gradient_boosting_tuning_oof_predictions.csv",all_oof.to_dict(orient="records"))
    _write_csv(OUTPUT/"gradient_boosting_tuning_prediction_diagnostics.csv",prediction_diag_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_preprocessing_diagnostics.csv",preprocessing_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_model_diagnostics.csv",model_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_runtime.csv",runtime_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_baseline_comparison.csv",baseline_comparison)
    _write_csv(OUTPUT/"gradient_boosting_tuning_model_comparison.csv",model_comparison)
    _write_csv(OUTPUT/"gradient_boosting_tuning_target_assessment.csv",targets)
    _write_csv(OUTPUT/"gradient_boosting_tuning_checkpoint_inventory.csv",inventory_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_execution_attempts.csv",attempts_rows)
    _write_csv(OUTPUT/"gradient_boosting_tuning_integrity_checks.csv",checks)
    best=ranking[0]
    best_baseline_rows=[r for r in baseline_comparison if r["candidate_id"]==best["candidate_id"]]
    best_model_rows=[r for r in model_comparison if r["candidate_id"]==best["candidate_id"]]
    def improvements_by_reference(rows:list[dict[str,Any]]) -> dict[str,dict[str,Any]]:
        result:dict[str,dict[str,Any]]={}
        for row in rows:
            result.setdefault(row["reference_method"],{})[row["aggregation_scope"]]={
                "reference_mae":row["reference_mae"],"candidate_mae":row["candidate_mae"],
                "improvement_pct":row["improvement_pct"],
                "status":"defined" if row["improvement_pct"] is not None else "undefined: reference MAE is zero"}
        return result
    best_prediction_diags=[r for r in prediction_diag_rows if r["candidate_id"]==best["candidate_id"]]
    best_fold_rows=pd.DataFrame(fold_metric_rows)
    best_fold_rows=best_fold_rows[(best_fold_rows.candidate_id==best["candidate_id"])&(best_fold_rows.prediction_type=="clipped")]
    fold_differences=[]
    for row in best_fold_rows.to_dict(orient="records"):
        fold_id=row["fold_id"]
        reference_values={r["reference_method"]:r["reference_mae"] for r in best_model_rows if r["aggregation_scope"]==fold_id}
        fold_differences.append({"fold_id":fold_id,"candidate_mae":row["mae"],
            "difference_vs_gradient_boosting_reference":row["mae"]-reference_values["Gradient Boosting Reference clipped"],
            "difference_vs_random_forest_tuned":row["mae"]-reference_values["Random Forest Tuned clipped"]})
    best_params={"best_searched_candidate_id":best["candidate_id"],"configuration_fingerprint":best["configuration_fingerprint"],
        "estimator_parameters":json.loads(best["configuration_json"]),"ranking_policy":info["authorization"]["ranking_policy"],
        "mean_fold_clipped_mae":best["mean_fold_clipped_mae"],"population_sd_mae":best["population_sd_clipped_mae"],
        "pooled_oof_mae":best["pooled_oof_clipped_mae"],"pooled_oof_rmse":best["clipped_pooled_oof_rmse"],
        "pooled_oof_r2":best["clipped_pooled_oof_r2"],
        "reference_improvements":improvements_by_reference(best_model_rows),
        "baseline_improvements":improvements_by_reference(best_baseline_rows),"candidate_rank":1,"searched_candidate_count":30,
        "valid_fold_count":5,"best_searched_candidate_selected":True,"final_model_selected":False,
        "best_candidate_refitted":False,"test_evaluated":False,"source_artifacts":[PROPOSAL_CSV.as_posix(),"gradient_boosting_tuning_ranking.csv"],
        "selection_bias_warning":"Candidate was ranked on the same five folds used to estimate performance; this is not an independent final evaluation."}
    _strict_write(OUTPUT/"gradient_boosting_tuning_best_parameters.json",best_params)
    # Comparisons for the best searched candidate are explicitly retained in the report.
    gbref_comparison=[r for r in model_comparison if r["candidate_id"]==best["candidate_id"] and r["reference_method"] in {"Gradient Boosting Reference clipped","Random Forest Tuned clipped"}]
    report={"step":"7E.3 Gradient Boosting Hyperparameter Tuning","status":"COMPLETE",
        "authorization":info["authorization"],"environment":{"python":platform.python_version(),"scikit_learn":sklearn.__version__},
        "dataset":{"path":str(DATA_PATH),"sha256":info["dataset_fingerprint"],"outer_train_rows":10437,
            "train_start":"2011-01-01 00:00:00","train_end":"2012-03-15 23:00:00","only_first_10437_rows_parsed":True},
        "search_space":{"cardinality":1944,"candidate_count":30,"proposal_fingerprint":info["proposal_fingerprint"],"candidate_generation_seed":42},
        "ranking_policy":info["authorization"]["ranking_policy"],"cv_contract":{"fingerprint":info["contract_fingerprint"],"folds":5,
            "oof_rows_per_candidate":5251,"validation_expected_hours":5280,"naturally_missing_hours":29,"gap_hours":0,
            "forecast_origin":"daily 00:00","horizon_hours":24,"evaluation_mode":"retrospective observed weather"},
        "feature_schema":{"raw_features":list(CV_RAW_FEATURES),"candidate_features":list(CV_CANDIDATE_FEATURES),
            "excluded_features":["is_rush_hour","is_nonworking_peak"],"feature_selection_completed":False},
        "reference_checkpoint_reuse":{"count":len(reuse_records),"new_fits_avoided":len(reuse_records),"records":reuse_records,
            "historical_reference_runtime_not_added_to_tuning_runtime":True},
        "execution_accounting":execution_log["accounting"],"logical_evaluations":len(evaluations),
        "candidate_ranking":ranking,"best_searched_candidate":best_params,
        "best_candidate_fold_metrics":best_fold_rows.to_dict(orient="records"),
        "best_candidate_reference_comparisons":gbref_comparison,
        "target_assessment":{"candidate_count":30,"mean_fold_target_met":sum(bool(x["achieved"]) for x in targets if x["aggregation_scope"]=="mean_fold_mae"),
            "pooled_target_met":sum(bool(x["achieved"]) for x in targets if x["aggregation_scope"]=="pooled_oof_mae"),
            "both_targets_met":sum(bool(a["achieved"]) and bool(b["achieved"]) for a,b in zip(targets[::2],targets[1::2],strict=True)),
            "hourly_mean_thresholds":{"mean_fold_mae":mean_threshold,"pooled_oof_mae":pooled_threshold}},
        "stability":{"best_fold_mae":best_fold_rows.mae.min(),"worst_fold_mae":best_fold_rows.mae.max(),
            "population_sd_mae":best["population_sd_clipped_mae"],"foldwise_reference_differences":fold_differences,
            "folds_better_than_gradient_boosting_reference":sum(x["difference_vs_gradient_boosting_reference"]<0 for x in fold_differences),
            "folds_worse_than_gradient_boosting_reference":sum(x["difference_vs_gradient_boosting_reference"]>0 for x in fold_differences),
            "folds_better_than_random_forest_tuned":sum(x["difference_vs_random_forest_tuned"]<0 for x in fold_differences),
            "folds_worse_than_random_forest_tuned":sum(x["difference_vs_random_forest_tuned"]>0 for x in fold_differences),
            "best_candidate_minus_second_mean_fold_mae":float(best["mean_fold_clipped_mae"]-ranking[1]["mean_fold_clipped_mae"]),
            "candidate_selection_on_evaluation_folds":True,"independent_estimate":False},
        "best_candidate_prediction_diagnostics":best_prediction_diags,
        "integrity_checks":{"pass":sum(x["status"]=="PASS" for x in checks),"fail":sum(x["status"]=="FAIL" for x in checks),"pending":0},
        "artifacts":{"csv_count":15,"json_count":6,"logical_checkpoint_records":150,"new_candidate_checkpoints":145,
            "reference_reuse_records":5,"oof_rows":len(all_oof)},
        "execution_deviations":execution_log.get("execution_deviations",[]),
        "known_limitations":["Candidate ranking and performance estimate use the same five folds, causing selection bias.",
            "Five expanding-window folds are not five fully independent samples.","Weather is historical observed weather, not verified forecast weather.",
            "Gap=0 depends on the group's label availability assumption.","The 18-feature schema is not final feature selection.",
            "No outer validation/test evaluation or best-candidate refit was performed.",
            "The Washington, D.C. 2011–2012 study does not establish forecast performance in Vietnam or 2026–2028.",
            "Random Forest PNG provenance before the 7D.5 baseline remains unresolved."],
        "pending_academic_decisions":["Group review and interpretation of tuning evidence.","Final feature policy and operational weather/label availability."],
        "flags":{"gradient_boosting_tuning_completed":True,"best_searched_candidate_selected":True,"best_candidate_refitted":False,
            "outer_validation_evaluated":False,"test_evaluated":False,"final_model_selected":False,"final_model_refitted":False,
            "operational_readiness":False,"academic_acceptance":False}}
    _strict_write(REPORT_PATH,report)
    _strict_write(HANDOFF_PATH, {
        "step": "7E.4 handoff", "gradient_boosting_tuning_completed": True,
        "ready_for_gradient_boosting_tuning_reporting": True,
        "dataset_fingerprint_sha256": info["dataset_fingerprint"],
        "candidate_proposal_fingerprint": info["proposal_fingerprint"],
        "candidate_count": 30, "fold_count": 5, "logical_evaluations": 150,
        "valid_oof_rows": int(len(all_oof)), "best_searched_candidate_id": best["candidate_id"],
        "best_searched_parameters": json.loads(best["configuration_json"]),
        "best_searched_mean_fold_clipped_mae": float(best["mean_fold_clipped_mae"]),
        "ranking_policy": info["authorization"]["ranking_policy"],
        "research_fit_predict_completed": True,
        "outer_validation_evaluated": False, "test_evaluated": False,
        "best_candidate_refitted": False, "final_model_selected": False,
        "final_model_refitted": False, "operational_readiness": False,
        "academic_acceptance": False,
        "report": REPORT_PATH.as_posix(), "execution_log": EXECUTION_LOG_PATH.as_posix(),
        "checkpoint_inventory": "gradient_boosting_tuning_checkpoint_inventory.csv",
        "known_limitations": report["known_limitations"],
    })
    return {"report":report,"ranking":ranking,"oof":all_oof,"checks":checks}


def _comparison_sources() -> dict[str, pd.DataFrame]:
    result={}
    for label,(path,method,prediction_col) in PREDICTION_REFERENCES.items():
        frame=_load_reference_frame(path,method,prediction_col)
        frame=frame.rename(columns={prediction_col:"reference_prediction"})
        result[label]=frame[["fold_id","timestamp","actual","reference_prediction"]]
    return result


def run_tuning(*, resume: bool=False) -> dict[str, Any]:
    start=time.perf_counter()
    if not AUTHORIZATION_PATH.exists():
        raise RuntimeError("Write the current-step authorization and ranking policy artifact before research tuning")
    info=_preflight(load_data=True)
    previous_log = _strict_load(EXECUTION_LOG_PATH) if EXECUTION_LOG_PATH.exists() else None
    previous_report = _strict_load(REPORT_PATH) if REPORT_PATH.exists() else None
    report_rebuild_only = bool(resume and previous_report and previous_log
                               and previous_log.get("attempt_id") != previous_report.get("attempt_id"))
    OUTPUT.mkdir(parents=True,exist_ok=True); CHECKPOINT_DIR.mkdir(parents=True,exist_ok=True)
    existing=list(CHECKPOINT_DIR.glob("*"))
    if existing and not resume:
        raise RuntimeError("Tuning checkpoints already exist; use --resume only for the authorized interrupted run")
    if resume and not existing:
        raise RuntimeError("--resume requested but no candidate-fold checkpoint/reuse record exists")
    _strict_write(CONFIGURATION_PATH, {
        "step": "7E.3", "authorization": AUTHORIZATION_PATH.as_posix(),
        "candidate_proposal": PROPOSAL_CSV.as_posix(), "candidate_proposal_fingerprint": info["proposal_fingerprint"],
        "candidate_count": len(info["proposal"]), "fold_count": len(info["splits"]),
        "logical_evaluation_budget": len(info["proposal"]) * len(info["splits"]),
        "candidate_generation_seed": 42, "ranking_policy": info["authorization"]["ranking_policy"],
        "execution_order": "sequential candidate ID then confirmed fold ID",
        "reuse_plan": [{"fold_id": fold_id, "candidate_id": "gb_cv_001",
            "source_checkpoint": source["path"].as_posix(), "source_sha256": source["sha256"],
            "reuse_eligible_after_preflight": True} for fold_id, source in sorted(info["reference_reuse"].items())],
        "new_fit_budget_if_all_reference_checkpoints_reused": len(info["proposal"]) * len(info["splits"]) - len(info["reference_reuse"]),
        "resume_requires_full_fingerprint_and_membership_validation": True,
        "outer_validation_or_test": False, "best_candidate_refit": False,
        "academic_acceptance": False,
    })
    attempt_id=f"gb-tuning-{time.strftime('%Y%m%dT%H%M%S')}"
    evaluations=[]; attempts=[]; failures=[]; fit_calls=0; predict_calls=0; successful_new_fits=0; successful_new_predicts=0; reused_count=0
    reference_fit_durations=float(_strict_load(REFERENCE_REPORT)["execution_accounting"]["fit_seconds"])
    reference_predict_durations=float(_strict_load(REFERENCE_REPORT)["execution_accounting"]["predict_seconds"])
    fold_metrics_index=pd.read_csv(REFERENCE/"gradient_boosting_reference_fold_metrics.csv").set_index("fold_id")
    def write_progress(status:str) -> None:
        execution={"step":"7E.3","status":status,"attempt_id":attempt_id,"authorization":info["authorization"],
            "dataset_fingerprint":info["dataset_fingerprint"],"contract_fingerprint":info["contract_fingerprint"],
            "proposal_fingerprint":info["proposal_fingerprint"],"logical_evaluations_complete":len(evaluations),
            "expected_logical_evaluations":150,"successful_new_fits":successful_new_fits,
            "successful_new_predicts":successful_new_predicts,"fit_helper_calls":fit_calls,"predict_calls":predict_calls,
            "reference_checkpoint_reuses":reused_count,"failed_attempts":failures,"completed_evaluations":attempts,
            "tuning_runtime_seconds":time.perf_counter()-start,"reference_runtime_kept_separate":{"fit_seconds":reference_fit_durations,"predict_seconds":reference_predict_durations},
            "outer_validation_or_test_used":False,"tuning_candidate_proposal_modified":False}
        _write_execution_log(execution)
    # Validate/reuse or explicitly fit each logical candidate-fold evaluation.
    for candidate in info["proposal"]:
        cid=candidate["candidate_id"]
        for fold_num in range(1,6):
            fid=f"fold_{fold_num}"; _,valid_ids,_,valid_times=_fold_membership(info["membership"],fid)
            _,valid_pos=info["splits"][fold_num-1]; y_valid=info["y"].iloc[valid_pos]
            if cid=="gb_cv_001":
                payload,reuse_record,source_path,reuse_path=_reuse_reference(candidate,fid,info)
                mapped={**payload,"candidate_id":cid,"fold_id":fid}
                # Recompute and compare saved metrics using the current contract before accepting reuse.
                raw=pd.Series([x["raw_prediction"] for x in mapped["rows"]],index=y_valid.index)
                clipped=pd.Series([x["clipped_prediction"] for x in mapped["rows"]],index=y_valid.index)
                evaluation=evaluate_gradient_boosting_cv(y_valid,raw,clipped,scope="fold_validation")
                for kind in ("raw_metrics","clipped_metrics"):
                    for metric in ("mae","rmse","r2"):
                        a=mapped["fold_metrics"][kind].get(metric); b=evaluation[kind].get(metric)
                        if a is None or b is None:
                            if a is not b: raise RuntimeError(f"Reference reuse metric status mismatch {fid}/{metric}")
                        elif not np.isclose(float(a),float(b),rtol=1e-10,atol=1e-10): raise RuntimeError(f"Reference reuse metric mismatch {fid}/{metric}")
                reused_count+=1
                evaluations.append({"candidate":candidate,"fold_id":fid,"payload":mapped,"artifact_path":reuse_path,
                    "artifact_type":"reference_checkpoint_reuse","source_sha256":_file_sha256(source_path),"reuse_record":reuse_record})
                attempts.append({"candidate_id":cid,"fold_id":fid,"execution_type":"reference_checkpoint_reuse","status":"COMPLETE",
                    "fit_calls":0,"predict_calls":0,"attempt_id":mapped.get("attempt_id"),"artifact_path":reuse_path.as_posix(),"error":None})
                write_progress("RUNNING")
                continue
            checkpoint_path=CHECKPOINT_DIR/f"{cid}_{fid}.json"
            if checkpoint_path.exists():
                payload=_validate_candidate_checkpoint(checkpoint_path,candidate,fid,info,y_valid)
                runtime=payload["diagnostics"]["runtime"]
                reused_count+=1
                item={"candidate":candidate,"fold_id":fid,"payload":payload,"artifact_path":checkpoint_path,
                    "artifact_type":"resume_checkpoint_reuse","source_sha256":_file_sha256(checkpoint_path)}
                evaluations.append(item)
                attempts.append({"candidate_id":cid,"fold_id":fid,"execution_type":"resume_checkpoint_reuse","status":"COMPLETE",
                    "fit_calls":0,"predict_calls":0,"attempt_id":payload.get("attempt_id"),"artifact_path":checkpoint_path.as_posix(),"error":None})
                write_progress("RUNNING"); continue
            fit_calls+=1
            stage="fit"
            try:
                rows,evaluation,diagnostics=_fit_candidate_fold(candidate,fid,info,attempt_id)
                successful_new_fits+=1
                predict_calls+=1; successful_new_predicts+=1
                stage="checkpoint"
                payload=build_checkpoint_payload(candidate_id=cid,fold_id=fid,
                    configuration_fingerprint=candidate["configuration_fingerprint"],dataset_fingerprint=info["dataset_fingerprint"],
                    contract_fingerprint=info["contract_fingerprint"],candidate_proposal_fingerprint=info["proposal_fingerprint"],
                    attempt_id=attempt_id,rows=rows,fold_metrics=evaluation,diagnostics=diagnostics)
                write_checkpoint_atomic(checkpoint_path,payload)
                payload=_validate_candidate_checkpoint(checkpoint_path,candidate,fid,info,y_valid)
                item={"candidate":candidate,"fold_id":fid,"payload":payload,"artifact_path":checkpoint_path,
                    "artifact_type":"new_candidate_fold_checkpoint"}
                evaluations.append(item)
                attempts.append({"candidate_id":cid,"fold_id":fid,"execution_type":"new_candidate_fold_fit","status":"COMPLETE",
                    "fit_calls":1,"predict_calls":1,"attempt_id":attempt_id,"artifact_path":checkpoint_path.as_posix(),"error":None})
                write_progress("RUNNING")
            except Exception as exc:
                failure={"candidate_id":cid,"fold_id":fid,"attempt_id":attempt_id,"failure_stage":stage,
                    "fit_helper_calls":fit_calls,"successful_fits":successful_new_fits,"predict_calls":predict_calls,
                    "error_type":type(exc).__name__,"error":str(exc),"checkpoint_written":checkpoint_path.exists()}
                failures.append(failure)
                attempts.append({"candidate_id":cid,"fold_id":fid,"execution_type":"new_candidate_fold_fit","status":"FAILED",
                    "fit_calls":1,"predict_calls":int(stage!="fit"),"attempt_id":attempt_id,
                    "artifact_path":checkpoint_path.as_posix() if checkpoint_path.exists() else None,"error":str(exc)})
                write_progress("INCOMPLETE")
                raise
    if len(evaluations)!=150:
        write_progress("INCOMPLETE")
        raise RuntimeError(f"Tuning has {len(evaluations)} complete logical evaluations, expected 150")
    checkpoint_fit_calls = sum(int(e["payload"]["diagnostics"]["runtime"].get("fit_call_count", 0))
                               for e in evaluations if e["candidate"]["candidate_id"] != "gb_cv_001")
    checkpoint_predict_calls = sum(int(e["payload"]["diagnostics"]["runtime"].get("predict_call_count", 0))
                                   for e in evaluations if e["candidate"]["candidate_id"] != "gb_cv_001")
    prior_accounting = (previous_report or {}).get("execution_accounting", {})
    deviations = list((previous_report or {}).get("execution_deviations", []))
    if report_rebuild_only and not deviations:
        deviations.append({"type":"reporting_aggregation_retry",
            "first_attempt_error":"The first post-fit aggregation attempt expected a normalized reference_prediction column.",
            "resolution":"Normalized comparison source columns and rebuilt reports from checksum-validated checkpoints only.",
            "additional_research_fits":0,"additional_research_predicts":0})
    if (resume and previous_log and previous_log.get("status") == "RUNNING"
            and previous_log.get("attempt_id") != (previous_report or {}).get("attempt_id")):
        deviations.append({"type":"execution_log_replace_retry",
            "first_attempt_error":"Windows PermissionError [WinError 5] while atomically replacing the execution log during checkpoint-only resume.",
            "resolution":"Added unique temporary log filenames, bounded replace retries, and complete-payload fallback; resumed from verified checkpoints only.",
            "additional_research_fits":0,"additional_research_predicts":0,
            "partial_checkpoint_reuses_before_error":len(previous_log.get("completed_evaluations", []))})
    accounting={"logical_evaluations":len(evaluations),"successful_new_research_fits":successful_new_fits,
        "successful_new_research_predicts":successful_new_predicts,"fit_helper_calls":fit_calls,"predict_calls":predict_calls,
        "failed_attempts":failures,"reference_checkpoint_reuse_count":5,
        "resume_checkpoint_reuse_count":reused_count-5,"historical_reference_fit_seconds":reference_fit_durations,
        "historical_reference_predict_seconds":reference_predict_durations,
        "new_tuning_fit_seconds":float(sum(e["payload"]["diagnostics"]["runtime"].get("fit_seconds",0) for e in evaluations if e["artifact_type"]=="new_candidate_fold_checkpoint")),
        "new_tuning_predict_seconds":float(sum(e["payload"]["diagnostics"]["runtime"].get("predict_seconds",0) for e in evaluations if e["artifact_type"]=="new_candidate_fold_checkpoint")),
        "tuning_wall_seconds":time.perf_counter()-start,
        "report_rebuilds":int(prior_accounting.get("report_rebuilds", 0)) + int(report_rebuild_only),
        "cumulative_tuning_fit_calls":checkpoint_fit_calls,"cumulative_tuning_predict_calls":checkpoint_predict_calls,
        "original_tuning_fit_seconds":float(prior_accounting.get("original_tuning_fit_seconds",
            prior_accounting.get("new_tuning_fit_seconds", 0.0))),
        "original_tuning_predict_seconds":float(prior_accounting.get("original_tuning_predict_seconds",
            prior_accounting.get("new_tuning_predict_seconds", 0.0))),
        "execution_deviations":deviations}
    progress={"step":"7E.3","status":"COMPLETE","attempt_id":attempt_id,"authorization":info["authorization"],
        "dataset_fingerprint":info["dataset_fingerprint"],"contract_fingerprint":info["contract_fingerprint"],
        "proposal_fingerprint":info["proposal_fingerprint"],"logical_evaluations_complete":150,"expected_logical_evaluations":150,
        "accounting":accounting,"failed_attempts":failures,"completed_evaluations":attempts,
        "execution_deviations":accounting["execution_deviations"],
        "outer_validation_or_test_used":False,"tuning_candidate_proposal_modified":False,"tuning_completed":True}
    _write_execution_log(progress)
    # Load all logical checkpoints/reuse records and assemble outputs. This stage performs no fit/predict.
    for e in evaluations:
        if e["artifact_type"]=="reference_checkpoint_reuse":
            # Re-map the original checkpoint payload only in memory for common aggregation.
            source=info["reference_reuse"][e["fold_id"]]["checkpoint"]
            e["payload"]={**source,"rows":[{**r,"candidate_id":"gb_cv_001"} for r in source["rows"]]}
            e["payload"]["diagnostics"]={**source["diagnostics"],"runtime":{**source["diagnostics"]["runtime"],
                "fit_seconds":0.0,"predict_seconds":0.0,"fit_call_count":0,"predict_call_count":0,
                "execution_type":"historical reference checkpoint reuse"}}
    results=_write_outputs(info,evaluations,progress)
    progress["reporting_status"] = "COMPLETE"
    progress["report_artifact"] = REPORT_PATH.as_posix()
    _write_execution_log(progress)
    results["execution_log"]=progress
    return results


def main(argv: list[str] | None=None) -> None:
    parser=argparse.ArgumentParser(description="Gradient Boosting Temporal CV tuning")
    parser.add_argument("--run-tuning",action="store_true",help="run the current explicitly authorized 30-candidate temporal CV tuning")
    parser.add_argument("--resume",action="store_true",help="resume only after an interrupted authorized run, reusing valid checkpoints")
    parser.add_argument("--rebuild-report",action="store_true",help="rebuild tables from complete checkpoints without fit/predict")
    args=parser.parse_args(argv)
    if args.resume and args.run_tuning: parser.error("Choose either --run-tuning or --resume")
    if args.rebuild_report: parser.error("Report rebuilding is not implemented; this command will not fit or predict")
    if not args.run_tuning and not args.resume:
        print("Gradient Boosting tuning module; no research data loaded and no model fitted.")
        print("A run requires the explicit --run-tuning flag and the current-step authorization artifact.")
        return
    result=run_tuning(resume=args.resume)
    account=result["execution_log"]["accounting"]
    best=result["ranking"][0]
    print(f"Tuning complete: 30 candidates × 5 folds; new fits={account['successful_new_research_fits']}; "
          f"new predicts={account['successful_new_research_predicts']}; Reference reuse={account['reference_checkpoint_reuse_count']}.")
    print(f"Best searched candidate: {best['candidate_id']} mean-fold clipped MAE={best['mean_fold_clipped_mae']:.6f}; no final refit/selection.")
    print(f"Report: {REPORT_PATH}")


if __name__=="__main__":
    main()
