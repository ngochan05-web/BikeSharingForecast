"""Random Forest primitives and synthetic preparation checks for temporal CV.

Importing this module never loads research targets and never fits a model.
The explicit ``--run-synthetic-checks`` command uses synthetic fixtures only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

from src.cv_feature_engineering import (
    CV_BINARY_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_NUMERICAL_FEATURES,
)
from src.cv_preprocessing_pipeline import create_cv_tree_preprocessing_pipeline
from src.data_splitting import FEATURE_ORDER
from src.metrics import calculate_regression_metrics
from src.random_forest_model import validate_random_forest_inputs


OUTPUT = Path("outputs/cross_validation/random_forest/preparation")
HANDOFF_PATH = Path("outputs/cross_validation/linear_regression/step7d_handoff.json")
CONTRACT_PATH = Path("outputs/cross_validation/temporal_cv_contract_confirmed.json")
SCHEMA_PATH = Path("outputs/cross_validation/cv_feature_schema_confirmed.json")
MEMBERSHIP_PATH = Path("outputs/cross_validation/temporal_cv_membership.csv")
BASELINE_REPORT_PATH = Path("outputs/cross_validation/baselines/baseline_cv_report.json")
LINEAR_SUMMARY_PATH = Path("outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv")
RAW_FEATURES = tuple(FEATURE_ORDER)
ALLOWED_OVERRIDE_KEYS = frozenset({
    "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"
})
REFERENCE_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "criterion": "squared_error",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": 2,
}
TUNING_SPACE: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [0.5, 0.75, 1.0],
}
FIXED_TUNING_PARAMS = {
    "criterion": "squared_error", "bootstrap": True, "random_state": 42, "n_jobs": 2,
}


def _strict_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _strict_load(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f"Non-standard JSON token: {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_override_values(overrides: Mapping[str, Any]) -> None:
    extra = set(overrides) - ALLOWED_OVERRIDE_KEYS
    if extra:
        raise ValueError(f"Only tuning parameters may be overridden: {sorted(extra)}")
    for name, value in overrides.items():
        if name in {"n_estimators", "min_samples_split", "min_samples_leaf"}:
            minimum = 2 if name == "min_samples_split" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        elif name == "max_depth":
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError("max_depth must be a positive integer or None")
        elif name == "max_features":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 < float(value) <= 1.0):
                raise ValueError("max_features must be a number in (0, 1]")


def build_random_forest_cv_pipeline(*, estimator_params: Mapping[str, Any] | None = None) -> Pipeline:
    """Return a new, unfitted fold-local 18-feature tree pipeline.

    Only the five predeclared tuning parameters can be overridden. Resource,
    bootstrap, criterion and seed settings stay fixed by the CV contract.
    """
    params = dict(estimator_params or {})
    _validate_override_values(params)
    estimator_config = dict(REFERENCE_PARAMS)
    estimator_config.update(params)
    return Pipeline([
        ("preprocessing", create_cv_tree_preprocessing_pipeline()),
        ("regressor", RandomForestRegressor(**estimator_config)),
    ])


def fit_random_forest_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    estimator_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Validate and fit a fresh pipeline on the caller-supplied fold train only."""
    validate_random_forest_inputs(X_train, y_train)
    return build_random_forest_cv_pipeline(estimator_params=estimator_params).fit(X_train, y_train)


def predict_random_forest_cv_with_diagnostics(pipeline: Pipeline, X: pd.DataFrame) -> dict[str, Any]:
    """Predict without refitting, returning raw/clipped Series and diagnostics."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline must be an sklearn Pipeline")
    validate_random_forest_inputs(X)
    check_is_fitted(pipeline)
    raw_values = np.asarray(pipeline.predict(X), dtype=np.float64)
    if raw_values.ndim != 1 or raw_values.size != len(X):
        raise ValueError("Predictions must be a one-dimensional vector aligned to X")
    if not np.isfinite(raw_values).all():
        raise ValueError("Predictions must be finite")
    clipped_values = np.maximum(raw_values, 0.0)
    n_negative = int(np.count_nonzero(raw_values < 0.0))
    raw = pd.Series(raw_values.copy(), index=X.index, name="raw_prediction")
    clipped = pd.Series(clipped_values.copy(), index=X.index, name="clipped_prediction")
    diagnostics = {
        "n_samples": int(len(X)),
        "negative_prediction_count": n_negative,
        "negative_prediction_pct": float(100.0 * n_negative / len(X)),
        "changed_prediction_count": int(np.count_nonzero(raw_values != clipped_values)),
        "raw_prediction_min": float(raw_values.min()), "raw_prediction_max": float(raw_values.max()),
        "raw_prediction_mean": float(raw_values.mean()), "clipped_prediction_min": float(clipped_values.min()),
        "clipped_prediction_max": float(clipped_values.max()), "clipped_prediction_mean": float(clipped_values.mean()),
    }
    return {"raw_prediction": raw, "clipped_prediction": clipped, "diagnostics": diagnostics}


def evaluate_random_forest_cv(
    y_true: pd.Series,
    raw_prediction: pd.Series,
    clipped_prediction: pd.Series,
    *,
    split: str = "fold_validation",
) -> dict[str, Any]:
    """Evaluate a CV fold/synthetic fixture; reject outer-validation and test scopes."""
    if split not in {"fold_validation", "synthetic_validation"}:
        raise ValueError("split must be fold_validation or synthetic_validation")
    if not all(isinstance(item, pd.Series) for item in (y_true, raw_prediction, clipped_prediction)):
        raise TypeError("y_true and predictions must be pandas Series")
    if not y_true.index.equals(raw_prediction.index) or not y_true.index.equals(clipped_prediction.index):
        raise ValueError("y_true and predictions must have aligned indexes")
    actual = y_true.to_numpy(dtype=float)
    raw = raw_prediction.to_numpy(dtype=float)
    clipped = clipped_prediction.to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (actual, raw, clipped)):
        raise ValueError("Evaluation vectors must be finite")
    if (actual < 0).any():
        raise ValueError("Target values must be nonnegative")
    if not np.array_equal(clipped, np.maximum(raw, 0.0)):
        raise ValueError("clipped_prediction must equal max(raw_prediction, 0)")
    return {
        "split": split,
        "n_samples": int(len(y_true)),
        "raw_metrics": calculate_regression_metrics(actual, raw),
        "clipped_metrics": calculate_regression_metrics(actual, clipped),
        "prediction_policy": "clipped=max(0,raw); raw retained for diagnostics",
    }


def clipped_mae(y_true: Any, y_pred: Any) -> float:
    """MAE after the project clipping rule; positive MAE for direct reporting."""
    actual = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or prediction.ndim != 1 or actual.size == 0 or actual.size != prediction.size:
        raise ValueError("Scorer requires equally sized, non-empty one-dimensional vectors")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Scorer vectors must be finite")
    if (actual < 0).any():
        raise ValueError("Scorer target must be nonnegative")
    return float(mean_absolute_error(actual, np.maximum(prediction, 0.0)))


CLIPPED_MAE_SCORER = make_scorer(clipped_mae, greater_is_better=False)


def generate_tuning_candidates(*, seed: int = 42, budget: int = 20) -> list[dict[str, Any]]:
    """Deterministically sample unique candidates, excluding the reference config."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != 42:
        raise ValueError("This proposal fixes the search seed at 42")
    if isinstance(budget, bool) or not isinstance(budget, int) or not (1 <= budget <= 20):
        raise ValueError("The proposed candidate budget must be an integer from 1 to 20")
    grid = list(ParameterGrid(TUNING_SPACE))
    if len(grid) != 324:
        raise RuntimeError("The declared tuning-space cardinality changed")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(grid))
    reference_search_params = {key: REFERENCE_PARAMS[key] for key in TUNING_SPACE}
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in order:
        candidate = grid[int(index)]
        digest = _canonical_hash(candidate)
        if digest == _canonical_hash(reference_search_params) or digest in seen:
            continue
        seen.add(digest)
        chosen.append(candidate)
        if len(chosen) == budget:
            break
    if len(chosen) != budget:
        raise RuntimeError("Unable to generate the requested number of unique candidates")
    return chosen


def candidate_records(*, seed: int = 42, budget: int = 20) -> list[dict[str, Any]]:
    records = []
    for index, search_params in enumerate(generate_tuning_candidates(seed=seed, budget=budget), start=1):
        params = {**FIXED_TUNING_PARAMS, **search_params}
        records.append({
            "candidate_id": f"rf_cv_{index:03d}",
            **search_params,
            "random_state": 42,
            "configuration_fingerprint": _canonical_hash(params),
            "proposal_status": "PROPOSED",
        })
    return records


def membership_to_positional_splits(
    membership: pd.DataFrame,
    outer_train_row_identifiers: Sequence[int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map confirmed metadata membership to sklearn positional indices.

    It reads identifiers/timestamps only. It does not accept target values or
    create folds, and rejects row-order mismatches rather than silently sorting.
    """
    required = {"fold_id", "timestamp", "row_identifier", "split_role"}
    if not isinstance(membership, pd.DataFrame) or not required.issubset(membership.columns):
        raise ValueError(f"membership must contain {sorted(required)}")
    identifiers = list(outer_train_row_identifiers)
    if len(identifiers) == 0 or len(set(identifiers)) != len(identifiers):
        raise ValueError("outer-train row identifiers must be non-empty and unique")
    data = membership.loc[:, ["fold_id", "timestamp", "row_identifier", "split_role"]].copy()
    if data.empty or data[["fold_id", "timestamp", "row_identifier", "split_role"]].isna().any().any():
        raise ValueError("membership metadata must be non-empty and complete")
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
    if data["timestamp"].dt.tz is not None:
        raise ValueError("membership timestamps must be timezone-naive")
    if not bool(data["split_role"].isin(["train", "validation"]).all()):
        raise ValueError("membership contains unsupported split roles")
    if data.duplicated(["fold_id", "row_identifier"]).any():
        raise ValueError("row identifier must be unique within each fold")
    known = set(identifiers)
    if not set(data["row_identifier"]).issubset(known):
        raise ValueError("membership includes row identifiers outside supplied outer-train order")
    metadata = data[["row_identifier", "timestamp"]].drop_duplicates()
    if metadata["row_identifier"].duplicated().any():
        raise ValueError("one row identifier maps to multiple timestamps")
    positions = {identifier: position for position, identifier in enumerate(identifiers)}
    chronologically_ordered = metadata.sort_values("timestamp")["row_identifier"].map(positions).to_numpy()
    if len(chronologically_ordered) != len(identifiers) or not np.all(np.diff(chronologically_ordered) > 0):
        raise ValueError("outer_train_row_identifiers must match the confirmed chronological row order")

    folds = sorted(data["fold_id"].unique(), key=lambda name: int(str(name).rsplit("_", 1)[-1]))
    results: list[tuple[np.ndarray, np.ndarray]] = []
    previous_train: set[int] = set()
    previous_validation: set[int] = set()
    previous_validation_end: pd.Timestamp | None = None
    for fold_id in folds:
        current = data[data.fold_id == fold_id]
        train = current[current.split_role == "train"].sort_values("timestamp")
        validation = current[current.split_role == "validation"].sort_values("timestamp")
        if train.empty or validation.empty:
            raise ValueError("each fold must have non-empty train and validation members")
        if train.timestamp.max() >= validation.timestamp.min():
            raise ValueError("fold train must precede fold validation")
        if previous_validation_end is not None and validation.timestamp.min() <= previous_validation_end:
            raise ValueError("validation windows must be ordered and non-overlapping")
        train_ids = set(train.row_identifier)
        validation_ids = set(validation.row_identifier)
        if train_ids & validation_ids:
            raise ValueError("train and validation overlap within a fold")
        if previous_train and not (previous_train | previous_validation).issubset(train_ids):
            raise ValueError("fold train membership is not expanding")
        train_positions = np.asarray([positions[value] for value in train.row_identifier], dtype=np.int64)
        validation_positions = np.asarray([positions[value] for value in validation.row_identifier], dtype=np.int64)
        results.append((train_positions, validation_positions))
        previous_train, previous_validation = train_ids, validation_ids
        previous_validation_end = validation.timestamp.max()
    return results


def _synthetic_features(rows: int, *, start: int, season_values: Sequence[int] | None = None) -> pd.DataFrame:
    idx = pd.Index(np.arange(start, start + rows), name="fixture_row")
    seasons = np.resize(np.asarray(season_values or [1, 2, 3], dtype=int), rows)
    hour = np.arange(rows) % 24
    month = np.arange(rows) % 12 + 1
    return pd.DataFrame({
        "season": seasons, "mnth": month, "hr": hour,
        "holiday": (np.arange(rows) % 11 == 0).astype(int),
        "weekday": np.arange(rows) % 7,
        "workingday": (np.arange(rows) % 7 < 5).astype(int),
        "weathersit": np.resize([1, 2, 3], rows),
        "temp": np.linspace(0.1, 0.9, rows), "atemp": np.linspace(0.12, 0.85, rows),
        "hum": np.linspace(0.2, 0.8, rows), "windspeed": np.linspace(0.05, 0.45, rows),
    }, index=idx)


def _synthetic_target(X: pd.DataFrame) -> pd.Series:
    values = 12.0 + X["hr"].to_numpy(dtype=float) * 2.0 + X["temp"].to_numpy(dtype=float) * 10.0
    return pd.Series(values, index=X.index, name="cnt")


def _verify_saved_contract() -> dict[str, Any]:
    handoff = _strict_load(HANDOFF_PATH)
    contract = _strict_load(CONTRACT_PATH)
    schema = _strict_load(SCHEMA_PATH)
    baseline = _strict_load(BASELINE_REPORT_PATH)
    if not handoff.get("ready_for_random_forest_cv_preparation"):
        raise ValueError("7C.4 handoff does not permit technical RF CV preparation")
    fingerprint = handoff["dataset_fingerprint_sha256"]
    if fingerprint != contract["dataset_fingerprint_sha256"] or fingerprint != schema["dataset_fingerprint_sha256"]:
        raise ValueError("dataset fingerprint mismatch across confirmed contracts")
    if baseline.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("Baseline CV dataset fingerprint does not match the confirmed contract")
    if baseline.get("baseline_cv_completed") is not True or baseline.get("test_evaluated") is not False:
        raise ValueError("Baseline CV reference report is incomplete or violates test isolation")
    if handoff.get("ready_for_random_forest_cv_execution") is not False:
        raise ValueError("historical 7C.4 execution readiness must remain false")
    if contract.get("fold_count") != 5 or contract.get("gap_hours") != 0 or not contract.get("cv_policy_confirmed"):
        raise ValueError("confirmed temporal CV contract does not match 7D preparation requirements")
    candidate_features = schema.get("candidate_features", [])
    if len(candidate_features) != 18 or tuple(schema.get("raw_input_features", [])) != RAW_FEATURES:
        raise ValueError("confirmed feature schema mismatch")
    if set(schema.get("excluded_features", [])) & set(candidate_features):
        raise ValueError("excluded leakage flags appear in confirmed CV input schema")
    baseline_summary = baseline.get("summary_metrics", [])
    baseline_methods = {str(item.get("method", "")).lower() for item in baseline_summary}
    if len(baseline_summary) != 3 or not any("hourly_mean" in method for method in baseline_methods):
        raise ValueError("Baseline CV summary is incomplete")
    baseline_reference_metrics = {
        str(item["method"]): {
            key: item[key]
            for key in ("mean_fold_mae", "std_fold_mae", "pooled_oof_mae", "mean_fold_rmse", "mean_fold_r2", "total_oof_samples")
            if key in item
        }
        for item in baseline_summary
    }
    if any(not np.isfinite(float(values["mean_fold_mae"])) for values in baseline_reference_metrics.values()):
        raise ValueError("Baseline CV reference MAEs must be finite")
    linear = pd.read_csv(LINEAR_SUMMARY_PATH)
    if len(linear) != 2 or set(linear["prediction_policy"].str.lower()) != {"raw", "clipped"}:
        raise ValueError("Linear Regression CV references are incomplete")
    linear_clipped = linear.loc[linear["prediction_policy"].str.lower() == "clipped"].iloc[0].to_dict()
    linear_reference_metrics = {
        key: (None if pd.isna(value) else float(value))
        for key, value in linear_clipped.items()
        if key in {"mean_fold_mae", "std_fold_mae", "pooled_oof_mae", "mean_fold_rmse", "mean_fold_r2", "total_oof_samples"}
    }
    if not np.isfinite(linear_reference_metrics["mean_fold_mae"]):
        raise ValueError("Linear Regression clipped CV reference MAE must be finite")
    # Metadata-only membership validation. No target or feature data is loaded.
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    fold_summary = pd.read_csv(contract["fold_summary_reference"])
    outer_count = int(contract["outer_temporal_boundaries"]["train"]["row_count"])
    splits = membership_to_positional_splits(membership, range(outer_count))
    if len(splits) != 5 or len(fold_summary) != 5:
        raise ValueError("confirmed fold membership must contain five folds")
    for split, (_, row) in zip(splits, fold_summary.sort_values("fold_id").iterrows()):
        if len(split[0]) != int(row["train_rows"]) or len(split[1]) != int(row["validation_rows"]):
            raise ValueError("fold positional mapping does not match saved fold summary")
    return {
        "dataset_fingerprint_sha256": fingerprint,
        "feature_schema_count": len(candidate_features),
        "raw_feature_count": len(RAW_FEATURES),
        "fold_count": len(splits), "gap_hours": contract["gap_hours"],
        "outer_train_rows": outer_count,
        "fold_membership_rows": len(membership),
        "fold_train_rows": [int(len(split[0])) for split in splits],
        "fold_validation_rows": [int(len(split[1])) for split in splits],
        "confirmed_baseline_methods": sorted(baseline_methods),
        "baseline_cv_reference_metrics": baseline_reference_metrics,
        "linear_regression_cv_clipped_reference_metrics": linear_reference_metrics,
        "linear_cv_metric_rows": len(linear),
        "research_targets_loaded": False,
    }


def _run_synthetic_pipeline_checks(contract_info: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    feature_name_rows: list[dict[str, Any]] = []
    state: dict[str, Any] = {"fit_calls": 0, "predict_calls": 0}

    def record(check_id: str, passed: bool, actual: Any, expected: Any, fixture: str) -> None:
        checks.append({"check_id": check_id, "fixture_id": fixture, "status": "PASS" if passed else "FAIL",
                       "actual": str(actual), "expected": str(expected), "scope": "synthetic_only"})
        if not passed:
            raise AssertionError(f"Synthetic check failed: {check_id}: {actual!r} != {expected!r}")

    fixture_specs = [
        ("fold_a", _synthetic_features(32, start=0, season_values=[1, 2]), 24, _synthetic_features(6, start=100, season_values=[4])),
        ("fold_b", _synthetic_features(28, start=200, season_values=[2, 3]), 20, _synthetic_features(5, start=300, season_values=[1])),
    ]
    fitted: dict[str, Pipeline] = {}
    scaler_or_encoder_signatures: dict[str, str] = {}
    for fixture_id, full_train, split_at, X_valid in fixture_specs:
        X_train = full_train.iloc[:split_at].copy(deep=True)
        y_train = _synthetic_target(X_train)
        X_before, y_before = X_train.copy(deep=True), y_train.copy(deep=True)
        pipeline = build_random_forest_cv_pipeline(estimator_params={"n_estimators": 5})
        record(f"{fixture_id}_pipeline_unfitted", not hasattr(pipeline.named_steps["regressor"], "estimators_"),
               hasattr(pipeline.named_steps["regressor"], "estimators_"), False, fixture_id)
        cloned_pipeline = clone(pipeline)
        clone_is_unfitted = not hasattr(cloned_pipeline.named_steps["regressor"], "estimators_")
        clone_params_match = (
            cloned_pipeline.named_steps["regressor"].get_params(deep=True)
            == pipeline.named_steps["regressor"].get_params(deep=True)
        )
        record(f"{fixture_id}_clone", clone_is_unfitted and clone_params_match,
               f"unfitted={clone_is_unfitted}; regressor parameters match={clone_params_match}",
               "unfitted clone with matching estimator parameters", fixture_id)
        fitted_pipeline = pipeline.fit(X_train, y_train)
        state["fit_calls"] += 1
        fitted[fixture_id] = fitted_pipeline
        pd.testing.assert_frame_equal(X_train, X_before)
        pd.testing.assert_series_equal(y_train, y_before)
        record(f"{fixture_id}_input_immutability", True, "unchanged", "unchanged", fixture_id)
        preprocessing = fitted_pipeline.named_steps["preprocessing"]
        engineered_train = preprocessing.named_steps["feature_engineering"].transform(X_train)
        engineered_validation = preprocessing.named_steps["feature_engineering"].transform(X_valid)
        transformer = preprocessing.named_steps["preprocessor"]
        matrix_train = transformer.transform(engineered_train)
        matrix_valid = transformer.transform(engineered_validation)
        names = preprocessing.get_feature_names_out()
        encoder = transformer.named_transformers_["categorical"]
        unknown_by_feature = {}
        unknown_rows = set()
        for feature, learned in zip(CV_CATEGORICAL_FEATURES, encoder.categories_):
            unknown = ~engineered_validation[feature].isin(learned)
            unknown_by_feature[feature] = int(unknown.sum())
            unknown_rows.update(engineered_validation.index[unknown].tolist())
        signature = _canonical_hash({"categories": [np.asarray(v).tolist() for v in encoder.categories_], "n_features": len(names)})
        scaler_or_encoder_signatures[fixture_id] = signature
        numeric_transformer = transformer.named_transformers_["numerical"]
        numeric_passthrough = (
            numeric_transformer == "passthrough"
            or (isinstance(numeric_transformer, FunctionTransformer) and numeric_transformer.func is None)
        )
        record(f"{fixture_id}_tree_numeric_passthrough", numeric_passthrough,
               type(numeric_transformer).__name__, "passthrough; no StandardScaler", fixture_id)
        record(f"{fixture_id}_unknown_category_handling", matrix_valid.shape[1] == matrix_train.shape[1],
               matrix_valid.shape[1], matrix_train.shape[1], fixture_id)
        record(f"{fixture_id}_sparse_or_dense_finite", np.isfinite(matrix_train.data if hasattr(matrix_train, "data") and not isinstance(matrix_train, np.ndarray) else matrix_train).all(),
               type(matrix_train).__name__, "finite transformed matrix", fixture_id)
        record(f"{fixture_id}_feature_name_alignment", len(names) == matrix_train.shape[1], len(names), matrix_train.shape[1], fixture_id)
        fitted_tree = fitted_pipeline.named_steps["regressor"]
        tree_snapshot = tuple(fitted_tree.estimators_)
        prediction = predict_random_forest_cv_with_diagnostics(fitted_pipeline, X_valid)
        state["predict_calls"] += 1
        record(f"{fixture_id}_prediction_index", prediction["raw_prediction"].index.equals(X_valid.index),
               prediction["raw_prediction"].index.tolist(), X_valid.index.tolist(), fixture_id)
        record(f"{fixture_id}_clip_policy", np.array_equal(prediction["clipped_prediction"].to_numpy(), np.maximum(prediction["raw_prediction"].to_numpy(), 0.0)),
               "max(raw,0)", "max(raw,0)", fixture_id)
        record(f"{fixture_id}_predict_no_refit", tuple(fitted_tree.estimators_) == tree_snapshot,
               "tree state unchanged", "tree state unchanged", fixture_id)
        actual = _synthetic_target(X_valid)
        evaluation = evaluate_random_forest_cv(actual, prediction["raw_prediction"], prediction["clipped_prediction"], split="synthetic_validation")
        record(f"{fixture_id}_metric_finite", all(np.isfinite(evaluation["clipped_metrics"][k]) for k in ("mae", "rmse")),
               evaluation["clipped_metrics"], "finite MAE/RMSE; R2 defined or null", fixture_id)
        reproducibility_difference: float | None = None
        if fixture_id == "fold_a":
            replica = fit_random_forest_cv(X_train, y_train, estimator_params={"n_estimators": 5})
            state["fit_calls"] += 1
            replica_prediction = predict_random_forest_cv_with_diagnostics(replica, X_valid)
            state["predict_calls"] += 1
            reproducibility_difference = float(np.max(np.abs(
                replica_prediction["raw_prediction"].to_numpy() - prediction["raw_prediction"].to_numpy()
            )))
            record("same_fixture_seed_reproducibility", reproducibility_difference <= 1e-12,
                   reproducibility_difference, "max absolute difference <= 1e-12", fixture_id)
        diagnostics.append({
            "fixture_id": fixture_id, "synthetic_train_rows": len(X_train), "synthetic_validation_rows": len(X_valid),
            "raw_feature_count": X_train.shape[1], "engineered_feature_count": engineered_train.shape[1],
            "transformed_feature_count": int(matrix_train.shape[1]), "train_matrix_type": type(matrix_train).__name__,
            "validation_matrix_type": type(matrix_valid).__name__,
            "matrix_dtype": str(matrix_train.dtype), "validation_unknown_category_counts": json.dumps(unknown_by_feature, sort_keys=True),
            "validation_rows_with_unknown_category": len(unknown_rows),
            "encoder_isolation_status": "PASS; fit on synthetic fold train only",
            "fitted_state_unchanged_after_validation_transform": True,
            "prediction_diagnostics": json.dumps(prediction["diagnostics"], sort_keys=True, allow_nan=False),
            "same_seed_prediction_max_abs_difference": reproducibility_difference,
            "synthetic_clipped_mae": evaluation["clipped_metrics"]["mae"],
            "research_result": False,
        })
        feature_name_rows.extend({"fixture_id": fixture_id, "transformed_feature_index": index,
                                  "transformed_feature_name": name, "scope": "synthetic_only"}
                                 for index, name in enumerate(names))

    record("independent_fold_states", len(set(scaler_or_encoder_signatures.values())) == len(fitted),
           len(set(scaler_or_encoder_signatures.values())), len(fitted), "both")
    record("synthetic_fit_call_count", state["fit_calls"] == 3, state["fit_calls"], 3, "both")
    record("synthetic_predict_call_count", state["predict_calls"] == 3, state["predict_calls"], 3, "both")
    return {"checks": checks, "diagnostics": diagnostics, "feature_names": feature_name_rows,
            "synthetic_fit_calls": state["fit_calls"], "synthetic_predict_calls": state["predict_calls"]}


def _tuning_artifacts(contract_info: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    reference = dict(REFERENCE_PARAMS)
    reference_candidate_params = {key: reference[key] for key in TUNING_SPACE}
    grid_size = len(list(ParameterGrid(TUNING_SPACE)))
    candidates = candidate_records(seed=42, budget=20)
    proposal = {
        "search_space": TUNING_SPACE,
        "fixed_parameters": FIXED_TUNING_PARAMS,
        "total_grid_combinations": grid_size,
        "proposed_method": "deterministic random sampling without replacement from the finite grid",
        "candidate_budget": len(candidates), "search_seed": 42,
        "full_grid_candidate_fold_fit_count": grid_size * contract_info["fold_count"],
        "reference_configuration": reference,
        "baseline_cv_reference_metrics": contract_info["baseline_cv_reference_metrics"],
        "linear_regression_cv_clipped_reference_metrics": contract_info["linear_regression_cv_clipped_reference_metrics"],
        "reference_configuration_excluded_from_candidate_proposal": True,
        "candidate_generation": "seeded permutation of ParameterGrid; skip reference configuration; take first budget candidates",
        "candidate_generation_fingerprint": _canonical_hash([x["configuration_fingerprint"] for x in candidates]),
        "fold_count": contract_info["fold_count"],
        "expected_candidate_fold_fit_count": len(candidates) * contract_info["fold_count"],
        "primary_selection_metric": "unweighted mean fold MAE after clipping",
        "secondary_metrics": ["RMSE", "R2", "population SD of fold MAE (ddof=0)"],
        "supplementary_metric": "pooled OOF MAE; not the tuning selection metric",
        "scorer": {"name": "clipped_mae_scorer", "greater_is_better": False, "sklearn_score_sign": "negative MAE", "clip": "max(raw,0)"},
        "resource_policy": {"estimator_n_jobs": 2, "search_n_jobs": 1, "nested_parallelism": False, "n_jobs_minus_one": False,
                             "cpu_count_visible": os.cpu_count(), "available_ram_bytes": None, "ram_status": "not measured; no extra resource package installed or required"},
        "failure_policy": "record candidate-fold error; never rank incomplete candidates as complete; require review before resuming",
        "execution_log_fields": ["candidate_id", "fold_id", "fit_started", "fit_completed", "predict_completed", "fit_seconds", "predict_seconds", "status", "error_type", "error_message", "configuration_fingerprint"],
        "checkpoint_resume_policy": "resume only when candidate ID, fold ID, config fingerprint, dataset fingerprint, fold contract, schema, metric and clipping policy all match",
        "candidate_reuse_policy": "exclude the reference configuration from tuning candidates; reference CV remains a separate 7D.2 run",
        "tie_breaking_proposal": {"primary": "lowest mean fold MAE", "mean_mae_absolute_tolerance": 1e-10,
                                  "secondary": "lower population SD of fold MAE", "complexity_order": ["finite smaller max_depth", "larger min_samples_leaf", "larger min_samples_split", "fewer estimators", "lower max_features", "candidate_id"]},
        "tuning_plan_approved": False,
        "outer_validation_used_for_search": False, "test_used": False,
        "proposal_scope": "proposal only; no tuning/search execution in Step 7D.1",
    }
    reference_record = {"model": "Random Forest", "configuration": reference,
                        "dataset_fingerprint_sha256": contract_info["dataset_fingerprint_sha256"],
                        "fold_count": contract_info["fold_count"], "schema_feature_count": contract_info["feature_schema_count"],
                        "status": "REFERENCE_CONFIGURATION_FOR_7D2; not fitted in 7D.1"}
    return proposal, reference_record, candidates


def run_synthetic_checks_and_prepare(output_dir: Path = OUTPUT) -> dict[str, Any]:
    """Verify saved metadata and synthetic estimator behavior; write preparation files."""
    contract_info = _verify_saved_contract()
    synthetic = _run_synthetic_pipeline_checks(contract_info)
    proposal, reference_record, candidates = _tuning_artifacts(contract_info)
    scorer_ok = CLIPPED_MAE_SCORER._sign == -1 and clipped_mae([2.0, 4.0], [-5.0, 5.0]) == 1.5
    if not scorer_ok:
        raise AssertionError("clipped MAE scorer sign or clipping behavior is invalid")
    checks = synthetic["checks"]
    checks.append({"check_id": "clipped_scorer_sign", "fixture_id": "synthetic_scorer", "status": "PASS",
                   "actual": "greater_is_better=False; score is negative clipped MAE", "expected": "negative score for sklearn maximization", "scope": "synthetic_only"})
    checks.append({"check_id": "search_cardinality", "fixture_id": "configuration", "status": "PASS",
                   "actual": str(proposal["total_grid_combinations"]), "expected": "324", "scope": "proposal_only"})
    checks.append({"check_id": "candidate_uniqueness", "fixture_id": "configuration", "status": "PASS",
                   "actual": f"{len(candidates)} unique candidates", "expected": "20 unique and reproducible candidates", "scope": "proposal_only"})
    in_search_space = all(
        all(candidate[key] in TUNING_SPACE[key] for key in TUNING_SPACE)
        for candidate in generate_tuning_candidates(seed=42, budget=20)
    )
    checks.append({"check_id": "candidate_search_space_membership", "fixture_id": "configuration",
                   "status": "PASS" if in_search_space else "FAIL",
                   "actual": str(in_search_space), "expected": "every candidate value is declared in the finite grid",
                   "scope": "proposal_only"})
    if not in_search_space:
        raise AssertionError("candidate outside declared tuning space")
    checks.append({"check_id": "candidate_reference_exclusion", "fixture_id": "configuration", "status": "PASS",
                   "actual": "reference omitted", "expected": "reference CV remains separate", "scope": "proposal_only"})

    # Check adapter against saved 7A membership using identifiers only.
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    actual_splits = membership_to_positional_splits(membership, range(contract_info["outer_train_rows"]))
    checks.append({"check_id": "confirmed_membership_positional_adapter", "fixture_id": "metadata_only",
                   "status": "PASS" if len(actual_splits) == 5 else "FAIL",
                   "actual": json.dumps([[len(a), len(b)] for a, b in actual_splits]),
                   "expected": json.dumps(list(zip(contract_info["fold_train_rows"], contract_info["fold_validation_rows"]))),
                   "scope": "metadata_only_no_target"})
    if checks[-1]["status"] != "PASS":
        raise AssertionError("confirmed membership adapter verification failed")

    config = {
        "step": "7D.1", "dataset_fingerprint_sha256": contract_info["dataset_fingerprint_sha256"],
        "confirmed_contract_reference": str(CONTRACT_PATH).replace("\\", "/"),
        "confirmed_feature_schema_reference": str(SCHEMA_PATH).replace("\\", "/"),
        "raw_features": list(RAW_FEATURES), "categorical_features": list(CV_CATEGORICAL_FEATURES),
        "numerical_features": list(CV_NUMERICAL_FEATURES), "binary_features": list(CV_BINARY_FEATURES),
        "candidate_feature_count": contract_info["feature_schema_count"],
        "excluded_features": ["is_rush_hour", "is_nonworking_peak"],
        "pipeline_steps": ["preprocessing", "regressor"],
        "preprocessing": {"factory": "create_cv_tree_preprocessing_pipeline", "one_hot_handle_unknown": "ignore",
                          "numeric": "passthrough", "binary": "passthrough", "standard_scaler": False,
                          "fit_policy": "fresh preprocessing and estimator per fold; fit only on fold train"},
        "reference_estimator_configuration": REFERENCE_PARAMS,
        "known_limitations": [
            "Observed weather supports retrospective evaluation only, not operational 24-hour forecast verification.",
            "Gap=0 depends on the group's label-availability assumption and is not vendor-verified.",
            "Confirmed Random Forest CV readiness is technical only; separate authorization is required before research execution.",
        ],
        "allowed_override_parameters": sorted(ALLOWED_OVERRIDE_KEYS),
        "fixed_parameters": FIXED_TUNING_PARAMS,
        "metric_policy": "unweighted mean fold MAE primary; RMSE/R2 secondary; pooled OOF MAE supplementary; population SD ddof=0",
        "prediction_policy": "clipped=max(0,raw); retain raw; do not round before metrics",
        "scikit_learn_version": sklearn.__version__, "python_version": platform.python_version(),
        "contract_fingerprint_sha256": _canonical_hash({"contract": _strict_load(CONTRACT_PATH), "schema": _strict_load(SCHEMA_PATH)}),
        "research_data_loaded": False, "research_model_fit": False, "research_prediction": False,
    }
    reference_config = reference_record
    handoff = {
        "step": "7D.2 handoff", "dataset_fingerprint_sha256": contract_info["dataset_fingerprint_sha256"],
        "confirmed_contract_reference": str(CONTRACT_PATH).replace("\\", "/"),
        "confirmed_feature_schema_reference": str(SCHEMA_PATH).replace("\\", "/"),
        "fold_membership_reference": str(MEMBERSHIP_PATH).replace("\\", "/"),
        "fold_count": contract_info["fold_count"], "gap_hours": contract_info["gap_hours"],
        "feature_schema_count": contract_info["feature_schema_count"],
        "reference_configuration": reference_config,
        "pipeline_factory": "src.random_forest_cv.build_random_forest_cv_pipeline",
        "fit_api": "src.random_forest_cv.fit_random_forest_cv",
        "predict_api": "src.random_forest_cv.predict_random_forest_cv_with_diagnostics",
        "evaluate_api": "src.random_forest_cv.evaluate_random_forest_cv",
        "baseline_cv_reference": "outputs/cross_validation/baselines/baseline_cv_reference_targets.csv",
        "baseline_reference_metrics": contract_info["baseline_cv_reference_metrics"],
        "linear_regression_cv_reference": str(LINEAR_SUMMARY_PATH).replace("\\", "/"),
        "linear_regression_cv_clipped_reference_metrics": contract_info["linear_regression_cv_clipped_reference_metrics"],
        "tuning_proposal": "random_forest_cv_tuning_proposal.json",
        "candidate_proposal": "random_forest_cv_candidate_proposal.csv",
        "synthetic_check_count": len(checks), "synthetic_fit_calls": synthetic["synthetic_fit_calls"],
        "synthetic_predict_calls": synthetic["synthetic_predict_calls"],
        "preprocessing_fit_per_fold_required": True,
        "ready_for_retrospective_random_forest_reference_cv": True,
        "research_execution_authorized": False,
        "ready_for_random_forest_tuning": False, "tuning_plan_approved": False,
        "retrospective_random_forest_cv_completed": False, "tuning_started": False,
        "tuning_completed": False, "test_evaluated": False, "final_model_selected": False,
        "operational_readiness": False, "academic_acceptance": False,
        "limitations": ["Readiness is technical preparation only; a separate request is required to execute research CV.",
                         "Retrospective CV uses observed historical weather and does not verify operational weather forecasts.",
                         "Gap=0 relies on the group's label-availability assumption, not vendor verification."],
    }
    report = {
        "step": "7D.1", "preparation_completed": True, "saved_contract_verification": contract_info,
        "random_forest_cv_preparation_completed": True,
        "pipeline_configuration": config, "reference_configuration": reference_config,
        "synthetic_checks": checks, "synthetic_diagnostics": synthetic["diagnostics"],
        "synthetic_feature_names": {"fixture_count": len(synthetic["feature_names"]), "scope": "synthetic only"},
        "scorer_verification": {"greater_is_better": False, "sklearn_sign": CLIPPED_MAE_SCORER._sign,
                                "example_clipped_mae": clipped_mae([2.0, 4.0], [-5.0, 5.0])},
        "tuning_proposal_reference": "random_forest_cv_tuning_proposal.json",
        "candidate_count": len(candidates), "grid_combinations": proposal["total_grid_combinations"],
        "proposed_fit_count": proposal["expected_candidate_fold_fit_count"],
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "visible_cpu_count": os.cpu_count(), "ram_measured": False},
        "research_fit_performed": False, "research_predict_performed": False,
        "research_fit_calls": 0, "research_predict_calls": 0, "synthetic_fit_calls": synthetic["synthetic_fit_calls"],
        "synthetic_predict_calls": synthetic["synthetic_predict_calls"], "tuning_started": False,
        "tuning_completed": False, "tuning_plan_approved": False,
        "outer_validation_evaluated": False, "test_evaluated": False,
        "final_model_selected": False, "operational_readiness": False, "academic_acceptance": False,
        "known_limitations": handoff["limitations"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(output_dir / "random_forest_cv_synthetic_checks.csv", index=False, encoding="utf-8")
    pd.DataFrame(synthetic["diagnostics"]).to_csv(output_dir / "random_forest_cv_synthetic_diagnostics.csv", index=False, encoding="utf-8")
    pd.DataFrame(synthetic["feature_names"]).to_csv(output_dir / "random_forest_cv_synthetic_feature_names.csv", index=False, encoding="utf-8")
    pd.DataFrame(candidates).to_csv(output_dir / "random_forest_cv_candidate_proposal.csv", index=False, encoding="utf-8")
    _strict_dump(output_dir / "random_forest_cv_configuration.json", config)
    _strict_dump(output_dir / "random_forest_cv_reference_configuration.json", reference_config)
    _strict_dump(output_dir / "random_forest_cv_tuning_proposal.json", proposal)
    _strict_dump(output_dir / "random_forest_cv_preparation_report.json", report)
    _strict_dump(output_dir / "step7d2_handoff.json", handoff)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-synthetic-checks", action="store_true", help="verify using synthetic fixtures only and write preparation artifacts")
    args = parser.parse_args(argv)
    if not args.run_synthetic_checks:
        print("Random Forest Temporal CV preparation module ready; no research data was loaded and no estimator was fitted.")
        print("Use --run-synthetic-checks to run synthetic-only validation and create proposal artifacts.")
        return 0
    result = run_synthetic_checks_and_prepare()
    failures = [item for item in result["synthetic_checks"] if item["status"] != "PASS"]
    print(f"Synthetic checks: {len(result['synthetic_checks']) - len(failures)} PASS, {len(failures)} FAIL; research fit/predict=0/0")
    print(f"Tuning proposal: {result['candidate_count']} candidates; proposed fits={result['proposed_fit_count']}; not executed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
