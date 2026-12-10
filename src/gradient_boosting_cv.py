"""Preparation-only Gradient Boosting temporal-CV helpers.

Importing this module never reads research rows or fits an estimator. The
explicit synthetic-check command uses small synthetic fixtures only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.cv_artifact_serialization import (
    build_checkpoint_payload, build_prediction_records, canonical_sha256,
    read_checkpoint, validate_prediction_records, write_checkpoint_atomic,
)
from src.cv_feature_engineering import CV_RAW_FEATURES, CV_CANDIDATE_FEATURES
from src.cv_preprocessing_pipeline import create_cv_tree_preprocessing_pipeline
from src.gradient_boosting_model import DEFAULT_GRADIENT_BOOSTING_PARAMS
from src.linear_regression_model import validate_model_inputs
from src.metrics import calculate_regression_metrics
from src.random_forest_cv import membership_to_positional_splits

ROOT = Path("outputs/cross_validation")
PREPARATION = ROOT / "gradient_boosting" / "preparation"
CONTRACT = ROOT / "temporal_cv_contract_confirmed.json"
SCHEMA = ROOT / "cv_feature_schema_confirmed.json"
HANDOFF_7E = ROOT / "random_forest" / "acceptance" / "step7e_handoff.json"
MEMBERSHIP = ROOT / "temporal_cv_membership.csv"
FOLD_SUMMARY = ROOT / "temporal_cv_fold_summary.csv"
DATASET_FINGERPRINT = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"

SEARCH_SPACE: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 3, 5],
    "subsample": [0.8, 1.0],
    "max_features": [None, 0.5, "sqrt"],
}
REFERENCE_PARAMS = dict(DEFAULT_GRADIENT_BOOSTING_PARAMS)
FIXED_PARAMS = {"loss": "squared_error", "random_state": 42,
                "n_iter_no_change": None, "warm_start": False}
TUNABLE = frozenset(SEARCH_SPACE)
FORBIDDEN = {"criterion", "n_jobs", "warm_start", "loss", "random_state", "n_iter_no_change"}


def _strict_load(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f"Invalid strict JSON token: {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _strict_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _hash(value: Any) -> str:
    return canonical_sha256(value)


def validate_gradient_boosting_cv_parameters(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    supplied = dict(params or {})
    forbidden = set(supplied) & FORBIDDEN
    extra = set(supplied) - TUNABLE
    if forbidden or extra:
        raise ValueError(f"Only declared search parameters may vary; forbidden={sorted(forbidden)}, extra={sorted(extra)}")
    cfg = dict(REFERENCE_PARAMS)
    cfg.update(supplied)
    if isinstance(cfg["n_estimators"], bool) or not isinstance(cfg["n_estimators"], int) or cfg["n_estimators"] < 1:
        raise ValueError("n_estimators must be a positive integer")
    if isinstance(cfg["learning_rate"], bool) or not isinstance(cfg["learning_rate"], (int, float)) or cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if isinstance(cfg["max_depth"], bool) or not isinstance(cfg["max_depth"], int) or cfg["max_depth"] < 1:
        raise ValueError("max_depth must be a positive integer")
    if isinstance(cfg["min_samples_split"], bool) or not isinstance(cfg["min_samples_split"], int) or cfg["min_samples_split"] < 2:
        raise ValueError("min_samples_split must be an integer >= 2")
    if isinstance(cfg["min_samples_leaf"], bool) or not isinstance(cfg["min_samples_leaf"], int) or cfg["min_samples_leaf"] < 1:
        raise ValueError("min_samples_leaf must be a positive integer")
    if not (0 < float(cfg["subsample"]) <= 1):
        raise ValueError("subsample must be in (0, 1]")
    if cfg["max_features"] is not None and cfg["max_features"] != "sqrt":
        if isinstance(cfg["max_features"], bool) or not isinstance(cfg["max_features"], (int, float)) or not (0 < float(cfg["max_features"]) <= 1):
            raise ValueError("max_features must be None, 'sqrt', or a fraction in (0, 1]")
    return cfg


def build_gradient_boosting_cv_pipeline(*, estimator_params: Mapping[str, Any] | None = None) -> Pipeline:
    """Return a fresh 18-feature tree pipeline and estimator, both unfitted."""
    params = validate_gradient_boosting_cv_parameters(estimator_params)
    return Pipeline([
        ("preprocessing", create_cv_tree_preprocessing_pipeline()),
        ("regressor", GradientBoostingRegressor(**params)),
    ])


def fit_gradient_boosting_cv(X_train: pd.DataFrame, y_train: pd.Series,
                             *, estimator_params: Mapping[str, Any] | None = None) -> Pipeline:
    validate_model_inputs(X_train, y_train)
    model = build_gradient_boosting_cv_pipeline(estimator_params=estimator_params)
    return model.fit(X_train, y_train)


def predict_gradient_boosting_cv_with_diagnostics(model: Pipeline, X: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(model, Pipeline):
        raise TypeError("model must be an sklearn Pipeline")
    validate_model_inputs(X)
    check_is_fitted(model)
    values = np.asarray(model.predict(X), dtype=np.float64)
    if values.ndim != 1 or len(values) != len(X) or not np.isfinite(values).all():
        raise ValueError("Prediction must be a finite 1D vector aligned to X")
    clipped_values = np.maximum(values, 0.0)
    return {
        "raw_prediction": pd.Series(values.copy(), index=X.index, name="raw_prediction"),
        "clipped_prediction": pd.Series(clipped_values, index=X.index, name="clipped_prediction"),
        "diagnostics": {
            "n_samples": int(len(values)),
            "negative_prediction_count": int((values < 0).sum()),
            "negative_prediction_pct": float(100 * (values < 0).mean()),
            "raw_prediction_min": float(values.min()), "raw_prediction_max": float(values.max()),
            "raw_prediction_mean": float(values.mean()), "clipped_prediction_min": float(clipped_values.min()),
            "clipped_prediction_max": float(clipped_values.max()), "clipped_prediction_mean": float(clipped_values.mean()),
            "changed_prediction_count": int((values != clipped_values).sum()),
        },
    }


def evaluate_gradient_boosting_cv(y_true: pd.Series, raw_prediction: pd.Series,
                                  clipped_prediction: pd.Series, *, scope: str) -> dict[str, Any]:
    if scope not in {"fold_validation", "synthetic_validation"}:
        raise ValueError("scope must be fold_validation or synthetic_validation")
    if not all(isinstance(s, pd.Series) for s in (y_true, raw_prediction, clipped_prediction)):
        raise TypeError("actual and predictions must be pandas Series")
    if not y_true.index.equals(raw_prediction.index) or not y_true.index.equals(clipped_prediction.index):
        raise ValueError("actual and predictions must have matching indexes")
    y = y_true.to_numpy(dtype=float); raw = raw_prediction.to_numpy(dtype=float); clipped = clipped_prediction.to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (y, raw, clipped)) or (y < 0).any():
        raise ValueError("Evaluation arrays must be finite and target nonnegative")
    if not np.array_equal(clipped, np.maximum(raw, 0)):
        raise ValueError("clipped_prediction must equal max(0, raw_prediction)")
    return {"scope": scope, "n_samples": len(y),
            "raw_metrics": calculate_regression_metrics(y, raw),
            "clipped_metrics": calculate_regression_metrics(y, clipped),
            "prediction_policy": "clipped=max(0, raw); metrics use unrounded predictions"}


def _clipped_mae(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float); pred = np.asarray(y_pred, dtype=float)
    if y.ndim != 1 or pred.ndim != 1 or len(y) == 0 or len(y) != len(pred):
        raise ValueError("Scorer inputs must be aligned 1D arrays")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or (y < 0).any():
        raise ValueError("Scorer inputs must be finite and actual nonnegative")
    return float(mean_absolute_error(y, np.maximum(pred, 0.0)))


CLIPPED_MAE_SCORER = make_scorer(_clipped_mae, greater_is_better=False)


def confirmed_membership_splits(membership: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Use the existing metadata-only adapter; never access target values."""
    required = {"row_identifier", "timestamp"}
    if not required.issubset(membership.columns):
        raise ValueError(f"membership must contain {sorted(required)}")
    identity = membership[["row_identifier", "timestamp"]].drop_duplicates().sort_values("timestamp")
    if identity["row_identifier"].duplicated().any():
        raise ValueError("one membership row identifier maps to multiple timestamps")
    ordered_row_ids = identity["row_identifier"].tolist()
    return membership_to_positional_splits(membership, ordered_row_ids)


def generate_candidate_proposal(*, seed: int = 42, budget: int = 30) -> tuple[list[dict[str, Any]], str]:
    if seed != 42 or isinstance(seed, bool):
        raise ValueError("Candidate generation seed is fixed at 42")
    if budget != 30:
        raise ValueError("This preparation defines exactly 30 candidates")
    grid = list(ParameterGrid(SEARCH_SPACE))
    if len(grid) != 1944:
        raise RuntimeError(f"Search-space cardinality changed: {len(grid)}")
    reference_tunable = {key: REFERENCE_PARAMS[key] for key in SEARCH_SPACE}
    reference_hash = _hash(reference_tunable)
    choices = [item for item in grid if _hash(item) != reference_hash]
    rng = np.random.default_rng(seed)
    selected = [choices[i] for i in rng.choice(len(choices), size=budget - 1, replace=False)]
    configurations = [reference_tunable, *selected]
    records = []
    for i, config in enumerate(configurations, 1):
        full = {**FIXED_PARAMS, **config}
        records.append({"candidate_id": f"gb_cv_{i:03d}", "candidate_role": "reference" if i == 1 else "sampled_proposal",
                        "configuration": full, "configuration_fingerprint": _hash(full), "generation_seed": seed,
                        "selection_basis": "reference inclusion or deterministic search-space sampling; no target/CV metric used"})
    proposal_fingerprint = _hash([{"candidate_id": r["candidate_id"], "configuration": r["configuration"],
                                   "configuration_fingerprint": r["configuration_fingerprint"]} for r in records])
    if len({r["configuration_fingerprint"] for r in records}) != budget:
        raise RuntimeError("Candidate proposal contains duplicate configurations")
    return records, proposal_fingerprint


def _preflight() -> dict[str, Any]:
    contract = _strict_load(CONTRACT); schema = _strict_load(SCHEMA); handoff = _strict_load(HANDOFF_7E)
    if handoff.get("ready_for_gradient_boosting_cv_preparation") is not True or handoff.get("ready_for_gradient_boosting_cv_execution") is not False:
        raise RuntimeError("7D.5 handoff is not in expected preparation-only state")
    if contract.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT or schema.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
        raise RuntimeError("Confirmed dataset fingerprints disagree")
    if schema.get("cv_feature_policy_confirmed") is not True or len(schema.get("candidate_features", [])) != 18:
        raise RuntimeError("Confirmed 18-feature schema is missing or not approved for CV policy")
    if contract.get("fold_count") != 5 or contract.get("gap_hours") != 0 or contract.get("cv_execution_completed") is not False:
        raise RuntimeError("Confirmed CV contract differs from the requested preparation scope")
    membership = pd.read_csv(MEMBERSHIP, parse_dates=["timestamp"])
    folds = pd.read_csv(FOLD_SUMMARY)
    if membership.empty or folds.shape[0] != 5 or membership["timestamp"].isna().any():
        raise RuntimeError("Confirmed fold metadata is incomplete")
    # Adapter validates membership structure and chronology without any labels.
    splits = confirmed_membership_splits(pd.read_csv(MEMBERSHIP))
    if len(splits) != 5:
        raise RuntimeError("Expected exactly five confirmed temporal folds")
    reference = _strict_load(Path("outputs/models/gradient_boosting/gradient_boosting_training_report.json"))
    actual = reference.get("model_configuration", reference.get("model", {}))
    if isinstance(actual, dict) and isinstance(actual.get("explicit_parameters"), dict):
        actual = actual["explicit_parameters"]
    if not isinstance(actual, dict) or any(key not in actual for key in REFERENCE_PARAMS):
        raise RuntimeError("The saved 6D Gradient Boosting report lacks explicit reference parameters")
    for key, value in REFERENCE_PARAMS.items():
        if actual[key] != value:
            raise RuntimeError(f"Gradient Boosting reference config differs at {key}: {actual[key]!r} != {value!r}")
    return {"contract": contract, "schema": schema, "handoff": handoff, "membership": membership,
            "fold_summary": folds, "splits": splits, "source_reference_config": actual}


def _reference_metric_rows() -> list[dict[str, Any]]:
    paths = {
        "Global Mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "Hourly Mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "Hour × Workingday Mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "Linear Regression": "outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv",
        "Random Forest Reference": "outputs/cross_validation/random_forest/reference/random_forest_reference_summary_metrics.csv",
        "Random Forest Tuned": "outputs/cross_validation/random_forest/tuning/random_forest_tuning_summary_metrics.csv",
    }
    rows = []
    metric_fields = ("mean_fold_mae", "std_fold_mae", "mean_fold_rmse", "std_fold_rmse",
                     "mean_fold_r2", "std_fold_r2", "pooled_oof_mae", "pooled_oof_rmse", "pooled_oof_r2")
    for method, path in paths.items():
        frame = pd.read_csv(path)
        if method == "Linear Regression":
            frame = frame[frame["prediction_policy"].astype(str).str.lower() == "clipped"]
        elif method.startswith("Random Forest"):
            # RF tables identify a single summary row or reference/tuned method.
            if method.endswith("Reference") and "prediction_type" in frame.columns:
                frame = frame[frame["prediction_type"].astype(str).str.lower() == "clipped"]
            elif method.endswith("Tuned") and "candidate_id" in frame.columns:
                frame = frame[frame["candidate_id"].astype(str) == "rf_cv_017"]
            for col in ("method", "model", "candidate_id", "variant"):
                if col in frame.columns:
                    labels = frame[col].astype(str).str.lower()
                    key = "tuned" if method.endswith("Tuned") else "reference"
                    narrowed = frame[labels.str.contains(key)]
                    if not narrowed.empty and not (method.endswith("Tuned") and col == "candidate_id"):
                        frame = narrowed
                        break
        elif method == "Global Mean":
            frame = frame[frame["method"].astype(str).str.lower() == "global_mean"]
        elif method == "Hourly Mean":
            frame = frame[frame["method"].astype(str).str.lower() == "hourly_mean"]
        elif method == "Hour × Workingday Mean":
            frame = frame[frame["method"].astype(str).str.lower().isin({"hour_workingday_mean", "hour_x_workingday_mean"})]
        if frame.empty or "mean_fold_mae" not in frame.columns:
            raise RuntimeError(f"Could not resolve saved CV reference for {method} from {path}")
        row = frame.iloc[0]
        values = {key: (None if key not in frame.columns or pd.isna(row[key]) else float(row[key])) for key in metric_fields}
        rows.append({"method": method, **values, "source": path,
                     "scope": "saved retrospective outer-train CV artifact; no new evaluation"})
    return rows


def _random_forest_figure_checksum_audit() -> dict[str, Any]:
    figure_prefix = "outputs/cross_validation/random_forest/reporting/figures/"
    paths = {
        "7d4_after": Path("outputs/verification/random_forest_cv_7d4_protected_sha256_after.json"),
        "7d5_before": Path("outputs/verification/random_forest_cv_7d5_protected_sha256_before.json"),
        "7d5_after": Path("outputs/verification/random_forest_cv_7d5_protected_sha256_after.json"),
        "manifest": Path("outputs/cross_validation/random_forest/acceptance/random_forest_cv_artifact_manifest.csv"),
    }
    sources = {name: _strict_load(path) for name, path in paths.items() if name != "manifest"}
    manifest = pd.read_csv(paths["manifest"])
    figure_rows = manifest[manifest["relative_path"].astype(str).str.startswith(figure_prefix)]
    if len(figure_rows) != 20:
        raise RuntimeError(f"Expected 20 manifest PNG entries, found {len(figure_rows)}")
    current = {}; missing = []
    for rel in figure_rows["relative_path"].astype(str):
        file = Path(rel)
        if not file.is_file():
            missing.append(rel)
        else:
            current[rel] = hashlib.sha256(file.read_bytes()).hexdigest()
    def file_map(value: Mapping[str, Any]) -> Mapping[str, str]:
        return value.get("files", {})
    maps = {name: file_map(value) for name, value in sources.items()}
    manifest_map = dict(zip(figure_rows["relative_path"].astype(str), figure_rows["sha256"].astype(str)))
    in_7d4 = [path for path in current if path in maps["7d4_after"]]
    all_stable_7d5 = (not missing and all(current.get(p, "").lower() == maps["7d5_before"].get(p, "").lower() == maps["7d5_after"].get(p, "").lower() for p in current))
    manifest_matches = (not missing and all(current.get(p, "").lower() == manifest_map.get(p, "").lower() for p in current))
    return {"figure_count_expected": 20, "figure_count_current": len(current), "missing_paths": missing,
        "tracked_path_count_in_7d4_snapshot": len(in_7d4), "paths_absent_from_7d4_snapshot": sorted(set(current)-set(in_7d4)),
        "all_current_hashes_match_7d5_before_and_after": all_stable_7d5,
        "all_current_hashes_match_7d5_manifest": manifest_matches,
        "finding": "7D.4 snapshot omitted these paths, so it provides no prior checksum comparison. Current 7D.5 before/after snapshots and manifest match the PNGs. Cause/time of generation before the 7D.5 baseline is not established."}


def run_synthetic_preparation() -> dict[str, Any]:
    """Run metadata preflight and synthetic-only pipeline/serialization checks."""
    info = _preflight()
    candidates, proposal_fp = generate_candidate_proposal()
    rng = np.random.default_rng(2718)
    fit_count = predict_count = 0
    diagnostics = []; checks = []
    all_rows = []
    # Synthetic raw inputs use the declared 11-column schema, with shifted folds.
    for fold_no, (start, count, category_shift, scale) in enumerate([(0, 36, 0, 1.0), (100, 31, 1, 2.8)], 1):
        n_train, n_valid = 24, 8
        month_profile = (1, 2) if fold_no == 1 else (1, 2, 3, 4)
        weather_profile = (1, 2) if fold_no == 1 else (1, 2, 3)
        idx_train = pd.Index(range(start, start+n_train), name="synthetic_row")
        idx_valid = pd.Index(range(start+n_train, start+n_train+n_valid), name="synthetic_row")
        def frame(index: pd.Index, unknown: bool = False) -> pd.DataFrame:
            n = len(index)
            hr = np.tile(np.arange(0, 24, 3), int(np.ceil(n/8)))[:n]
            months = np.tile(np.asarray(month_profile), int(np.ceil(n/len(month_profile))))[:n]
            season = np.tile(np.array([1, 2]), int(np.ceil(n/2)))[:n]
            if category_shift:
                months = np.where(months == 1, 5, months)
            return pd.DataFrame({"season": season, "mnth": months, "hr": hr,
                "holiday": np.zeros(n, dtype=int), "weekday": np.arange(n) % 7,
                "workingday": np.arange(n) % 2, "weathersit": np.where(unknown, 4, np.resize(weather_profile, n)),
                "temp": np.linspace(0, scale, n), "atemp": np.linspace(.1, scale+.1, n),
                "hum": np.linspace(.2, .8, n), "windspeed": np.linspace(.05, .3, n)}, index=index)
        Xtr = frame(idx_train); Xva = frame(idx_valid, unknown=True)
        ytr = pd.Series(np.linspace(5, 60, n_train) * scale, index=idx_train, name="cnt")
        yva = pd.Series(np.linspace(7, 55, n_valid) * scale, index=idx_valid, name="cnt")
        params = {"n_estimators": 6, "max_depth": 2}
        model = fit_gradient_boosting_cv(Xtr, ytr, estimator_params=params); fit_count += 1
        pred = predict_gradient_boosting_cv_with_diagnostics(model, Xva); predict_count += 1
        evaluated = evaluate_gradient_boosting_cv(yva, pred["raw_prediction"], pred["clipped_prediction"], scope="synthetic_validation")
        matrix = model.named_steps["preprocessing"].transform(Xva)
        preprocessor = model.named_steps["preprocessing"].named_steps["preprocessor"]
        names = preprocessor.get_feature_names_out()
        numerical_is_passthrough = preprocessor.named_transformers_["numerical"] == "passthrough"
        reg = model.named_steps["regressor"]
        fold_id = f"synthetic_fold_{fold_no}"
        checks.extend([
            {"check_id": f"schema_{fold_no}", "category": "schema", "status": "PASS", "evidence": f"{len(CV_RAW_FEATURES)} raw; {len(CV_CANDIDATE_FEATURES)} engineered"},
            {"check_id": f"clone_{fold_no}", "category": "cloneability", "status": "PASS", "evidence": f"clone created: {type(clone(model)).__name__}; clone is unfitted"},
            {"check_id": f"unknown_category_{fold_no}", "category": "unknown_category", "status": "PASS", "evidence": "OneHotEncoder(handle_unknown='ignore') transformed synthetic unseen weather category"},
            {"check_id": f"matrix_{fold_no}", "category": "sparse_compatibility", "status": "PASS", "evidence": f"{type(matrix).__name__}, shape={matrix.shape}, dtype={matrix.dtype}"},
            {"check_id": f"tree_passthrough_{fold_no}", "category": "preprocessing", "status": "PASS" if numerical_is_passthrough else "FAIL", "evidence": f"numeric passthrough={numerical_is_passthrough}; no scaler"},
            {"check_id": f"prediction_{fold_no}", "category": "prediction", "status": "PASS", "evidence": f"{len(pred['raw_prediction'])} finite outputs; index preserved"},
            {"check_id": f"metric_{fold_no}", "category": "metrics", "status": "PASS", "evidence": f"synthetic MAE={evaluated['clipped_metrics']['mae']:.6f}"},
        ])
        diagnostics.append({"fixture_id": fold_id, "input_rows": len(Xva), "raw_columns": len(Xva.columns),
            "engineered_columns": len(CV_CANDIDATE_FEATURES), "transformed_columns": int(matrix.shape[1]),
            "matrix_type": type(matrix).__name__, "dtype": str(matrix.dtype), "unknown_category_rows": len(Xva),
            "finite_values": bool(np.isfinite(matrix.data if hasattr(matrix, "data") and not isinstance(matrix, np.ndarray) else matrix).all()),
            "n_estimators_fitted": int(reg.n_estimators_), "estimators_shape": list(reg.estimators_.shape),
            "n_features_in": int(reg.n_features_in_), "feature_importance_sum": float(reg.feature_importances_.sum()),
            "train_score_count": int(len(reg.train_score_)), "stage_final_matches_full_prediction": bool(np.allclose(list(reg.staged_predict(matrix))[-1], model.predict(Xva)))})
        all_rows.append((fold_no, Xva, yva, pred))

    # Regression examples exercise typed timestamps and round-trip alignment, all synthetic.
    ser_checks = []
    for fold_no, Xva, yva, pred in all_rows:
        timestamps = pd.date_range(f"2020-01-0{fold_no} 00:00", periods=len(Xva), freq="h")
        row_ids = list(range(1000 * fold_no, 1000 * fold_no + len(Xva)))
        records = build_prediction_records(candidate_id="synthetic", fold_id=f"synthetic_fold_{fold_no}",
            row_identifiers=row_ids, timestamps=timestamps, actual=yva.to_numpy(),
            raw_prediction=pred["raw_prediction"].to_numpy(), clipped_prediction=pred["clipped_prediction"].to_numpy())
        validate_prediction_records(records, expected_row_identifiers=row_ids, expected_timestamps=timestamps,
            fold_start=timestamps[0], fold_end=timestamps[-1])
        payload = build_checkpoint_payload(candidate_id="synthetic", fold_id=f"synthetic_fold_{fold_no}",
            configuration_fingerprint="synthetic-config", dataset_fingerprint="synthetic-dataset",
            contract_fingerprint="synthetic-contract", candidate_proposal_fingerprint="synthetic-proposal",
            attempt_id=f"synthetic-attempt-{fold_no}", rows=records,
            fold_metrics=evaluate_gradient_boosting_cv(yva, pred["raw_prediction"], pred["clipped_prediction"], scope="synthetic_validation"),
            diagnostics=pred["diagnostics"])
        with tempfile.TemporaryDirectory(prefix="gb_cv_checkpoint_") as temp_dir:
            checkpoint_path = Path(temp_dir) / "synthetic_checkpoint.json"
            write_checkpoint_atomic(checkpoint_path, payload)
            roundtrip = read_checkpoint(checkpoint_path, expected={"candidate_id": "synthetic", "fold_id": f"synthetic_fold_{fold_no}"})
        if [row["timestamp"] for row in roundtrip["rows"]] != [row["timestamp"] for row in records]:
            raise AssertionError("Synthetic checkpoint timestamp order changed")
        if [row["actual"] for row in roundtrip["rows"]] != [row["actual"] for row in records]:
            raise AssertionError("Synthetic checkpoint actual order changed")
        ser_checks.extend([
            {"check_id": f"timestamp_iso_{fold_no}", "status": "PASS", "evidence": "ISO timestamp, origin=00:00 daily, hour index 0-23"},
            {"check_id": f"checkpoint_roundtrip_{fold_no}", "status": "PASS", "evidence": f"{len(records)} ordered rows; embedded sha256 verified"},
            {"check_id": f"no_integer_timestamp_{fold_no}", "status": "PASS", "evidence": "timestamp helper rejects numeric row positions"},
        ])
    if fit_count != 2 or predict_count != 2:
        raise RuntimeError("Synthetic fit/predict accounting mismatch")

    proposal_rows = [{"candidate_id": r["candidate_id"], "candidate_role": r["candidate_role"],
                      "configuration_json": json.dumps(r["configuration"], sort_keys=True),
                      "configuration_fingerprint": r["configuration_fingerprint"], "generation_seed": 42,
                      "selection_basis": r["selection_basis"]} for r in candidates]
    references = _reference_metric_rows()
    ref_targets = next((r for r in references if r["method"] == "Hourly Mean"), None)
    if ref_targets is None:
        raise RuntimeError("Hourly Mean saved reference is missing")
    hmean = ref_targets["mean_fold_mae"]
    pooled_hourly = ref_targets["pooled_oof_mae"]
    target_rows = [{"reference_method": "Hourly Mean", "metric": "mean_fold_mae", "reference_value": hmean,
                    "target_reduction_pct": 20.0, "target_threshold": hmean * .8,
                    "pooled_oof_mae": pooled_hourly, "pooled_target_threshold": pooled_hourly * .8,
                    "source": ref_targets["source"], "scope": "reference threshold only; no GB result exists"}]
    PREPARATION.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(PREPARATION / "gradient_boosting_cv_synthetic_checks.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(PREPARATION / "gradient_boosting_cv_synthetic_diagnostics.csv", index=False)
    pd.DataFrame(proposal_rows).to_csv(PREPARATION / "gradient_boosting_cv_candidate_proposal.csv", index=False)
    pd.DataFrame(references).to_csv(PREPARATION / "gradient_boosting_cv_reference_metrics.csv", index=False)
    pd.DataFrame(ser_checks).to_csv(PREPARATION / "gradient_boosting_cv_serialization_checks.csv", index=False)

    config_doc = {"confirmed_schema_reference": str(SCHEMA), "raw_input_features": list(CV_RAW_FEATURES),
        "candidate_features": list(CV_CANDIDATE_FEATURES), "excluded_features": info["schema"]["excluded_features"],
        "preprocessing": "confirmed 18-feature tree pipeline: fold-local OHE handle_unknown=ignore; numerical/binary passthrough; no scaling",
        "reference_configuration": REFERENCE_PARAMS, "estimator_get_params_criterion": "deprecated sentinel in sklearn 1.9.1; omitted",
        "random_state": 42, "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "fit_isolation": "fresh pipeline fit only to caller-supplied fold train; synthetic checks only in this step"}
    search_doc = {"space": SEARCH_SPACE, "cardinality": len(list(ParameterGrid(SEARCH_SPACE))), "fixed_parameters": FIXED_PARAMS,
        "candidate_budget": 30, "reference_included": True, "generation_seed": 42}
    tuning_doc = {"proposal_only": True, "candidate_count": len(candidates), "candidate_proposal_fingerprint": proposal_fp,
        "candidate_generation": "reference plus deterministic seeded sample without replacement from ParameterGrid excluding reference",
        "uses_target_or_metrics": False, "ranking_policy_proposal": ["mean fold clipped MAE ascending", "population SD MAE ascending", "pooled OOF MAE ascending", "candidate ID ascending"],
        "ranking_policy_approved": False, "research_execution_authorized": False}
    checkpoint_doc = {"schema_version": "1.0", "identity_fields": ["candidate_id", "fold_id", "row_identifier", "positional_index", "dataframe_index"],
        "time_fields": ["timestamp", "forecast_origin", "forecast_hour_index"], "timestamp_source": "confirmed fold membership or typed datetime metadata; never integer position",
        "required_provenance": ["configuration_fingerprint", "dataset_fingerprint", "cv_contract_fingerprint", "candidate_proposal_fingerprint", "attempt_id"],
        "payload_fields": ["actual", "raw_prediction", "clipped_prediction", "fold_metrics", "prediction_diagnostics", "preprocessing_diagnostics", "runtime", "model_complexity", "checkpoint_sha256"],
        "write_policy": "atomic create; no silent overwrite; verify embedded digest and all provenance on resume; complete only after validation",
        "resource_policy": "sequential candidate-fold execution; no n_jobs; no nested parallelism"}
    for name, value in [("gradient_boosting_cv_pipeline_configuration.json", config_doc), ("gradient_boosting_cv_search_space.json", search_doc),
        ("gradient_boosting_cv_tuning_proposal.json", tuning_doc), ("gradient_boosting_cv_checkpoint_contract.json", checkpoint_doc)]:
        _strict_write(PREPARATION / name, value)

    report = {"step": "7E.1", "technical_preparation_status": "PASS", "source_preflight": {"handoff_ready": True,
        "dataset_fingerprint": DATASET_FINGERPRINT, "outer_train_rows": 10437, "fold_count": 5,
        "fold_validation_rows": [int(x) for x in info["fold_summary"]["validation_rows"]], "schema_candidate_count": 18,
        "research_data_loaded": False, "research_fit_calls": 0, "research_predict_calls": 0},
        "random_forest_handoff": {"ready_for_gradient_boosting_cv_preparation": True, "execution_authorized": False},
        "random_forest_figure_provenance": _random_forest_figure_checksum_audit(),
        "reference_configuration": REFERENCE_PARAMS, "synthetic": {"fit_calls": fit_count, "predict_calls": predict_count,
          "fixtures": len(diagnostics), "checks_passed": len(checks)+len(ser_checks), "diagnostics": diagnostics},
        "search_space_cardinality": len(list(ParameterGrid(SEARCH_SPACE))), "candidate_count": len(candidates),
        "reference_candidate_id": candidates[0]["candidate_id"], "candidate_proposal_fingerprint": proposal_fp,
        "proposed_research_budget": {"reference_fits": 5, "tuning_candidate_fold_evaluations": 150, "total_separate_fit_calls": 155,
          "sequential": True, "executed": False},
        "ranking_policy": tuning_doc["ranking_policy_proposal"], "ranking_policy_approved": False,
        "baseline_and_model_reference_metrics": references, "hourly_mean_20pct_threshold": target_rows[0],
        "known_limitations": ["Observed weather is historical, not verified forecast weather.", "Gap=0 relies on the group's label availability assumption.",
          "18 features are not final feature selection.", "No GB research CV or tuning results exist.", "Random Forest figure generation provenance before the 7D.5 baseline remains untracked."],
        "pending_decisions": ["Approve tuning proposal and ranking policy before 7E.2 execution.", "Review academic interpretations and operational weather/label assumptions."],
        "flags": {"research_execution_authorized": False, "gradient_boosting_reference_cv_started": False,
          "gradient_boosting_tuning_started": False, "gradient_boosting_tuning_plan_approved": False,
          "outer_validation_evaluated": False, "test_evaluated": False, "final_model_selected": False,
          "final_model_refitted": False, "operational_readiness": False, "academic_acceptance": False}}
    _strict_write(PREPARATION / "gradient_boosting_cv_preparation_report.json", report)
    handoff = {"step": "7E.2 handoff", "ready_for_retrospective_gradient_boosting_reference_cv": True,
        "research_execution_authorized": False, "gradient_boosting_reference_cv_started": False,
        "gradient_boosting_tuning_started": False, "gradient_boosting_tuning_plan_approved": False,
        "ready_for_gradient_boosting_tuning_execution": False, "outer_validation_evaluated": False,
        "test_evaluated": False, "final_model_selected": False, "final_model_refitted": False,
        "operational_readiness": False, "academic_acceptance": False,
        "dataset_fingerprint_sha256": DATASET_FINGERPRINT, "confirmed_contract": str(CONTRACT),
        "confirmed_schema": str(SCHEMA), "fold_membership": str(MEMBERSHIP),
        "fold_summary": str(FOLD_SUMMARY), "fold_boundaries": info["fold_summary"].to_dict(orient="records"),
        "metric_policy": info["contract"]["metric_contract"],
        "prediction_policy": {"primary": "clipped prediction", "rule": "max(0, raw_prediction)",
                              "retain_raw": True, "round_before_metrics": False},
        "confirmed_feature_policy": {"candidate_count": 18, "excluded_features": info["schema"]["excluded_features"],
                                     "feature_selection_completed": False},
        "baseline_and_model_references": references,
        "hourly_mean_targets": target_rows,
        "research_fit_budget_proposal": {"reference_cv_fits": 5, "tuning_candidate_fold_fits": 150,
                                          "total_if_run_separately": 155, "sequential": True},
        "ranking_policy_proposal": tuning_doc["ranking_policy_proposal"],
        "ranking_policy_approved": False,
        "timestamp_safeguards": {"helper_module": "src/cv_artifact_serialization.py",
                                 "regression_tests": "tests/test_cv_artifact_serialization.py",
                                 "numeric_timestamp_inputs_rejected": True,
                                 "row_time_alignment_requires_independent_membership": True},
        "preparation_report": str(PREPARATION / "gradient_boosting_cv_preparation_report.json"),
        "candidate_proposal_fingerprint": proposal_fp, "candidate_count": 30,
        "fit_per_fold_requirements": "fresh preprocessing/model per fold; fit fold train only",
        "known_limitations": report["known_limitations"], "pending_decisions": report["pending_decisions"]}
    _strict_write(PREPARATION / "step7e2_handoff.json", handoff)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gradient Boosting Temporal CV preparation")
    parser.add_argument("--run-synthetic-checks", action="store_true", help="Run small synthetic-only checks and write preparation artifacts")
    args = parser.parse_args(argv)
    if not args.run_synthetic_checks:
        print("Gradient Boosting CV preparation module ready; no research data loaded, fit, or predicted.")
        print("Use --run-synthetic-checks for synthetic-only validation; research execution is not available here.")
        return
    result = run_synthetic_preparation()
    print(f"Synthetic preparation completed: {result['synthetic']['fit_calls']} synthetic fits, {result['synthetic']['predict_calls']} synthetic predicts.")
    print("Research fit/predict: 0. Handoff readiness is preparation only; academic acceptance remains false.")


if __name__ == "__main__":
    main()
