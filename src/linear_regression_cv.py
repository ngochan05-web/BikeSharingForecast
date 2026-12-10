"""Synthetic-validated Linear Regression pipeline primitives for temporal CV.

Importing this module never reads the research dataset or fits an estimator.
Use ``--run-synthetic-checks`` only to verify and report small synthetic
fixtures; actual research CV is outside this module's Step 7C.1 scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import PROJECT_ROOT
from src.cv_feature_engineering import (
    CV_BINARY_FEATURES,
    CV_CANDIDATE_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_DERIVED_FEATURES,
    CV_EXCLUDED_FEATURES,
    CV_NUMERICAL_FEATURES,
    CV_RAW_FEATURES,
    validate_cv_raw_features,
)
from src.cv_preprocessing_pipeline import (
    create_cv_linear_preprocessing_pipeline,
    create_cv_preprocessing_pipeline,
    create_cv_tree_preprocessing_pipeline,
)
from src.linear_regression_model import clip_nonnegative_predictions, validate_model_inputs
from src.metrics import calculate_regression_metrics, validate_regression_inputs
from src.temporal_cv_confirmation import (
    validate_fingerprint_consistency,
    validate_gap_policy,
    validate_metric_policy,
)

PIPELINE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cross_validation" / "pipeline"
CONFIRMED_SCHEMA_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "cv_feature_schema_confirmed.json"
CONFIRMED_CONTRACT_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "temporal_cv_contract_confirmed.json"
POLICY_CONFIRMATION_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "cv_policy_confirmation.json"
BASELINE_HANDOFF_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "step7c_handoff.json"
BASELINE_REPORT_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_report.json"
CONFIRMED_BASELINE_HANDOFF_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "step7b_handoff_confirmed.json"
BASELINE_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_summary_metrics.csv"
BASELINE_TARGETS_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_reference_targets.csv"
BASELINE_CHECKS_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_integrity_checks.csv"
EXPECTED_LINEAR_PARAMS = {"fit_intercept": True, "positive": False}


def build_linear_regression_cv_pipeline() -> Pipeline:
    """Create a new, unfitted CV Pipeline with 18 features and LinearRegression."""
    return Pipeline(
        steps=[
            ("preprocessing", create_cv_linear_preprocessing_pipeline()),
            ("estimator", LinearRegression(fit_intercept=True, positive=False)),
        ]
    )


def fit_linear_regression_cv(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a fresh complete CV Pipeline only on the caller-provided fold train."""
    validate_model_inputs(X_train, y_train)
    pipeline = build_linear_regression_cv_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_linear_regression_cv_with_diagnostics(
    pipeline: Pipeline, X: pd.DataFrame
) -> dict[str, Any]:
    """Predict without refitting; return aligned raw/clipped values and diagnostics."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline phải là sklearn Pipeline.")
    validate_model_inputs(X)
    check_is_fitted(pipeline)
    try:
        raw_values = np.asarray(pipeline.predict(X), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pipeline.predict(X) phải trả prediction dạng số.") from exc
    if raw_values.ndim != 1 or len(raw_values) != len(X):
        raise ValueError("Prediction phải là vector 1D có đúng số dòng X.")
    if not np.isfinite(raw_values).all():
        raise ValueError("Prediction chứa NaN hoặc Infinity.")
    clipped_values = clip_nonnegative_predictions(raw_values)
    raw = pd.Series(raw_values.copy(), index=X.index, name="raw_prediction", dtype=float)
    clipped = pd.Series(clipped_values.copy(), index=X.index, name="clipped_prediction", dtype=float)
    n_negative = int(np.count_nonzero(raw_values < 0))
    diagnostics = {
        "n_samples": int(len(X)),
        "negative_prediction_count": n_negative,
        "negative_prediction_pct": float(n_negative / len(X) * 100.0),
        "raw_prediction_min": float(raw_values.min()),
        "raw_prediction_max": float(raw_values.max()),
        "raw_prediction_mean": float(raw_values.mean()),
        "clipped_prediction_min": float(clipped_values.min()),
        "clipped_prediction_max": float(clipped_values.max()),
        "clipped_prediction_mean": float(clipped_values.mean()),
        "changed_prediction_count": int(np.count_nonzero(raw_values != clipped_values)),
    }
    return {"raw_prediction": raw, "clipped_prediction": clipped, "diagnostics": diagnostics}


def evaluate_linear_regression_cv_fold(
    y_true: pd.Series,
    raw_prediction: pd.Series,
    clipped_prediction: pd.Series,
    *,
    split: str,
) -> dict[str, Any]:
    """Evaluate synthetic or fold validation only; outer splits are forbidden."""
    if split not in {"fold_validation", "synthetic_validation"}:
        raise ValueError("CV Evaluate chỉ nhận fold_validation hoặc synthetic_validation.")
    values = (y_true, raw_prediction, clipped_prediction)
    if not all(isinstance(value, pd.Series) for value in values):
        raise TypeError("Actual và hai prediction phải là pandas Series.")
    if not y_true.index.equals(raw_prediction.index) or not y_true.index.equals(clipped_prediction.index):
        raise ValueError("Index actual/raw/clipped phải khớp và cùng thứ tự.")
    actual, raw_values = validate_regression_inputs(y_true, raw_prediction)
    clipped_actual, clipped_values = validate_regression_inputs(y_true, clipped_prediction)
    if (actual < 0).any():
        raise ValueError("Target không được âm.")
    if (clipped_values < 0).any():
        raise ValueError("Clipped prediction không được âm.")
    if not np.array_equal(clipped_values, clip_nonnegative_predictions(raw_values)):
        raise ValueError("Clipped prediction phải bằng max(0, raw_prediction).")
    return {
        "split": split,
        "n_samples": int(len(actual)),
        "raw_metrics": calculate_regression_metrics(actual, raw_values),
        "clipped_metrics": calculate_regression_metrics(clipped_actual, clipped_values),
        "clipping_policy_status": "max(0, raw_prediction); no rounding",
    }


def _strict_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"JSON không strict: {value}")),
    )


def validate_cv_research_handoff() -> dict[str, Any]:
    """Read contract metadata/artifacts only; never load research rows or targets."""
    schema = _strict_json(CONFIRMED_SCHEMA_PATH)
    contract = _strict_json(CONFIRMED_CONTRACT_PATH)
    confirmation = _strict_json(POLICY_CONFIRMATION_PATH)
    confirmed_baseline_handoff = _strict_json(CONFIRMED_BASELINE_HANDOFF_PATH)
    baseline_handoff = _strict_json(BASELINE_HANDOFF_PATH)
    baseline_report = _strict_json(BASELINE_REPORT_PATH)
    baseline_summary = pd.read_csv(BASELINE_SUMMARY_PATH)
    baseline_targets = pd.read_csv(BASELINE_TARGETS_PATH)
    baseline_checks = pd.read_csv(BASELINE_CHECKS_PATH)

    schema_features = schema.get("candidate_features")
    if schema_features != list(CV_CANDIDATE_FEATURES):
        raise ValueError("Confirmed CV schema không khớp 18 feature transformer.")
    if schema.get("raw_input_features") != list(CV_RAW_FEATURES) or schema.get("derived_features") != list(CV_DERIVED_FEATURES):
        raise ValueError("Confirmed schema raw/derived lists không khớp CV transformer.")
    schema_groups = schema.get("feature_groups", {})
    expected_groups = {
        "categorical": list(CV_CATEGORICAL_FEATURES),
        "binary": list(CV_BINARY_FEATURES),
        "numerical": list(CV_NUMERICAL_FEATURES),
    }
    if schema_groups != expected_groups or schema.get("excluded_features") != list(CV_EXCLUDED_FEATURES):
        raise ValueError("Confirmed schema feature groups/excluded features không khớp.")
    if schema.get("cv_feature_policy_confirmed") is not True:
        raise ValueError("Confirmed feature policy chưa được xác nhận.")
    if schema.get("academic_acceptance") is not False:
        raise ValueError("Không được nâng academic_acceptance trong 7C.1.")
    if contract.get("cv_policy_confirmed") is not True or contract.get("cv_design_completed") is not True:
        raise ValueError("Temporal CV contract chưa xác nhận hoặc chưa hoàn tất thiết kế.")
    if contract.get("fold_count") != 5:
        raise ValueError("Contract phải có đúng 5 fold đã chốt.")
    if confirmed_baseline_handoff.get("ready_for_baseline_cv") is not True:
        raise ValueError("Confirmed 7B handoff chưa cho phép Baseline CV.")
    if confirmed_baseline_handoff.get("ready_for_model_cv") is not False:
        raise ValueError("Không được thay đổi ready_for_model_cv của confirmed 7B handoff.")
    gap_errors = validate_gap_policy(contract.get("gap_hours"), contract.get("gap_rationale", ""))
    if gap_errors:
        raise ValueError("Gap policy không hợp lệ: " + "; ".join(gap_errors))
    if confirmation.get("forecast_policy", {}).get("origin_schedule") != "one origin at 00:00 on each validation calendar day":
        raise ValueError("Forecast origin schedule không khớp xác nhận 7A.1.")
    if confirmation.get("forecast_policy", {}).get("horizon_hours") != 24:
        raise ValueError("Forecast horizon không khớp xác nhận 7A.1.")
    metric_errors = validate_metric_policy(contract.get("metric_contract", {}))
    if metric_errors:
        raise ValueError("Metric contract không hợp lệ: " + "; ".join(metric_errors))
    if baseline_handoff.get("baseline_cv_completed") is not True or baseline_report.get("baseline_cv_completed") is not True:
        raise ValueError("Baseline CV chưa hoàn thành theo handoff/report.")
    if baseline_handoff.get("ready_for_ml_cv") is not False:
        raise ValueError("Không được tự thay đổi trạng thái ready_for_ml_cv của Bước 7B.")
    if baseline_report.get("test_evaluated") is not False or baseline_report.get("academic_acceptance") is not False:
        raise ValueError("Baseline report có cờ test/academic không phù hợp.")
    if baseline_checks.empty or not baseline_checks["status"].eq("PASS").all():
        raise ValueError("Baseline CV integrity checks phải đầy đủ và đều PASS.")
    if baseline_report.get("outer_train_only") is not True or baseline_report.get("outer_validation_or_test_targets_loaded") is not False:
        raise ValueError("Baseline CV report không chứng minh được test/outer-validation isolation.")
    if baseline_report.get("successful_run_fit_operations") != 15:
        raise ValueError("Baseline CV report không ghi nhận đủ 15 fit operations thành công.")
    for method in ("global_mean", "hourly_mean", "hour_workingday_mean"):
        if method not in set(baseline_summary["method"]):
            raise ValueError(f"Thiếu Baseline CV summary: {method}.")
    if not baseline_summary["n_folds"].eq(5).all():
        raise ValueError("Baseline CV summary không có đủ năm fold cho mỗi phương pháp.")
    if not baseline_targets["target_reduction_pct"].eq(20.0).all():
        raise ValueError("Mục tiêu 20% trong Baseline handoff không nhất quán.")

    fingerprint = contract.get("dataset_fingerprint_sha256")
    validate_fingerprint_consistency(
        fingerprint,
        [schema.get("dataset_fingerprint_sha256", ""), confirmation.get("dataset_fingerprint_sha256", ""), baseline_handoff.get("dataset_fingerprint_sha256", ""), baseline_report.get("dataset_fingerprint_sha256", "")],
    )
    if not contract.get("outer_temporal_boundaries", {}).get("train"):
        raise ValueError("Contract thiếu outer-train temporal boundaries.")
    return {
        "dataset_fingerprint_sha256": fingerprint,
        "temporal_boundaries": contract["outer_temporal_boundaries"],
        "fold_count": int(contract["fold_count"]),
        "gap_hours": int(contract["gap_hours"]),
        "forecast_origin_schedule": contract["forecast_origin_schedule"],
        "forecast_mode": contract["forecast_mode"],
        "horizon_hours": int(confirmation["forecast_policy"]["horizon_hours"]),
        "weather_policy": contract.get("weather_policy", {}),
        "label_availability_assumption": contract.get("label_availability_assumption", {}),
        "feature_schema": schema,
        "metric_policy": contract["metric_contract"],
        "baseline_summary": baseline_summary,
        "baseline_targets": baseline_targets,
        "baseline_handoff": baseline_handoff,
        "confirmed_baseline_handoff": confirmed_baseline_handoff,
        "baseline_report": baseline_report,
        "baseline_integrity_check_count": int(len(baseline_checks)),
    }


def _synthetic_fold_fixture(offset: float, *, unseen_validation: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Construct a small explicitly synthetic fold; never reads project data."""
    n = 8
    train = pd.DataFrame(
        {
            "season": [1] * n,
            "mnth": [1, 1, 2, 2, 3, 3, 4, 4],
            "hr": list(range(n)),
            "holiday": [0, 0, 0, 0, 0, 0, 1, 0],
            "weekday": [1, 2, 3, 4, 5, 1, 2, 3],
            "workingday": [1, 1, 1, 1, 1, 0, 0, 1],
            "weathersit": [1, 1, 2, 2, 1, 2, 1, 1],
            "temp": np.arange(n, dtype=float) * 0.03 + offset,
            "atemp": np.arange(n, dtype=float) * 0.025 + offset * 0.8,
            "hum": np.arange(n, dtype=float) * 0.04 + 0.3 + offset * 0.1,
            "windspeed": np.arange(n, dtype=float) * 0.01 + 0.05 + offset * 0.02,
        },
        index=pd.date_range("2011-01-01", periods=n, freq="h", name="synthetic_row"),
    )
    validation = train.iloc[:3].copy(deep=True)
    if unseen_validation:
        validation.loc[:, "season"] = 4
        validation.loc[:, "mnth"] = 12
        validation.loc[:, "hr"] = 23
        validation.loc[:, "weekday"] = 6
        validation.loc[:, "workingday"] = 0
        validation.loc[:, "weathersit"] = 4
    validation.index = pd.date_range("2011-02-01", periods=len(validation), freq="h", name="synthetic_row")
    y_train = pd.Series(np.arange(n, dtype=float) * 5.0 + 20.0 + offset, index=train.index, name="cnt")
    y_validation = pd.Series(np.arange(len(validation), dtype=float) * 4.0 + 25.0 + offset, index=validation.index, name="cnt")
    return train, y_train, validation, y_validation


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_synthetic_pipeline_checks(output_dir: Path = PIPELINE_OUTPUT_DIR) -> dict[str, Any]:
    """Validate contracts and write 7C.1 artifacts using only synthetic rows."""
    context = validate_cv_research_handoff()
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    feature_name_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []

    def record(check_id: str, category: str, expected: str, actual: str, passed: bool, evidence: str) -> None:
        checks.append({"check_id": check_id, "category": category, "expected": expected, "actual": actual, "status": "PASS" if passed else "FAIL", "evidence": evidence})

    record("confirmed_schema", "contract", "18 candidates; 11 raw + 7 derived", str(len(CV_CANDIDATE_FEATURES)), len(CV_CANDIDATE_FEATURES) == 18 and len(set(CV_CANDIDATE_FEATURES)) == 18, "confirmed schema JSON and transformer constants")
    record("feature_groups", "contract", "7 categorical, 3 binary, 8 numeric; disjoint", f"{len(CV_CATEGORICAL_FEATURES)}/{len(CV_BINARY_FEATURES)}/{len(CV_NUMERICAL_FEATURES)}", len(set(CV_CATEGORICAL_FEATURES + CV_BINARY_FEATURES + CV_NUMERICAL_FEATURES)) == 18, "confirmed 7A.1 feature groups")
    record("confirmed_cv_contract", "contract", "five folds, gap=0, daily 00:00, horizon=24", f"{context['fold_count']} folds; gap={context['gap_hours']}; horizon={context['horizon_hours']}", context["fold_count"] == 5 and context["gap_hours"] == 0 and context["horizon_hours"] == 24, "confirmed contract and policy JSON")
    record("baseline_cv_handoff", "contract", "completed, with 7B ML readiness left false", str(context["baseline_handoff"].get("ready_for_ml_cv")), context["baseline_handoff"].get("ready_for_ml_cv") is False and context["baseline_report"].get("baseline_cv_completed") is True, "7B handoff/report; not modified")
    record("leakage_feature_exclusion", "leakage_protection", "forbidden metadata/targets and two target-guided peak flags absent", str(sorted(set(CV_EXCLUDED_FEATURES).intersection(CV_CANDIDATE_FEATURES))), not set(CV_EXCLUDED_FEATURES).intersection(CV_CANDIDATE_FEATURES) and not {"cnt", "casual", "registered", "instant", "dteday", "timestamp", "yr"}.intersection(CV_CANDIDATE_FEATURES), "confirmed candidate schema")
    cloneable = clone(create_cv_linear_preprocessing_pipeline()) is not None and clone(create_cv_tree_preprocessing_pipeline()) is not None and clone(build_linear_regression_cv_pipeline()) is not None
    record("pipeline_cloneability", "synthetic_preprocessing", "linear/tree preprocessing and LR factories clone successfully", str(cloneable), cloneable, "sklearn.base.clone on fresh factory outputs")

    fixture_a = _synthetic_fold_fixture(0.0)
    fixture_b = _synthetic_fold_fixture(1.5, unseen_validation=False)
    fitted: dict[str, dict[str, Any]] = {}
    for fixture_id, fixture in (("synthetic_fold_A", fixture_a), ("synthetic_fold_B", fixture_b)):
        X_train, y_train, X_validation, y_validation = fixture
        for strategy, factory in (("linear", create_cv_linear_preprocessing_pipeline), ("tree", create_cv_tree_preprocessing_pipeline)):
            before_train, before_val = X_train.copy(deep=True), X_validation.copy(deep=True)
            preprocessing = factory()
            assert not hasattr(preprocessing.named_steps["feature_engineering"], "n_features_in_")
            preprocessing.fit(X_train, y_train)
            engineered_train = preprocessing.named_steps["feature_engineering"].transform(X_train)
            validation_matrix = preprocessing.transform(X_validation)
            names = preprocessing.named_steps["preprocessor"].get_feature_names_out()
            if validation_matrix.shape[1] != len(names):
                raise AssertionError("Transformed feature names không khớp matrix width.")
            if not np.isfinite(validation_matrix.data if sp.issparse(validation_matrix) else validation_matrix).all():
                raise AssertionError("Synthetic transform chứa giá trị không hữu hạn.")
            if not X_train.equals(before_train) or not X_validation.equals(before_val):
                raise AssertionError("Preprocessing đã mutate DataFrame nguồn.")

            ct: ColumnTransformer = preprocessing.named_steps["preprocessor"]
            encoder: OneHotEncoder = ct.named_transformers_["categorical"]
            learned_categories = {feature: set(values.tolist()) for feature, values in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True)}
            unknown = []
            for feature in CV_CATEGORICAL_FEATURES:
                if any(value not in learned_categories[feature] for value in engineered_train[feature].astype(object).unique()):
                    raise AssertionError(f"Category train self-check failed: {feature}")
                if any(value not in learned_categories[feature] for value in preprocessing.named_steps["feature_engineering"].transform(X_validation)[feature].astype(object).unique()):
                    unknown.append(feature)
            if strategy == "linear":
                scaler: StandardScaler = ct.named_transformers_["numerical"]
                expected_mean = engineered_train.loc[:, CV_NUMERICAL_FEATURES].to_numpy(dtype=float).mean(axis=0)
                expected_var = engineered_train.loc[:, CV_NUMERICAL_FEATURES].to_numpy(dtype=float).var(axis=0, ddof=0)
                scaler_is_train_only = np.allclose(scaler.mean_, expected_mean) and np.allclose(scaler.var_, expected_var)
            else:
                original_numeric_transformer = next(
                    transformer for name, transformer, _ in ct.transformers if name == "numerical"
                )
                scaler_is_train_only = original_numeric_transformer == "passthrough"
            record(f"{fixture_id}_{strategy}_matrix", "synthetic_preprocessing", "finite matrix with aligned feature names", f"{type(validation_matrix).__name__} {validation_matrix.shape} {validation_matrix.dtype}", validation_matrix.shape == (len(X_validation), len(names)), "synthetic fold train fitted; validation transformed only")
            record(f"{fixture_id}_{strategy}_scaler", "fold_isolation", "linear scaler uses train only; tree has no scaler", str(scaler_is_train_only), bool(scaler_is_train_only), "scaler mean/variance compared with synthetic fold train; tree branch checked")
            if fixture_id == "synthetic_fold_A" and strategy == "linear":
                record("unknown_categories_ignored", "synthetic_preprocessing", "valid unseen validation categories transform without refit", ",".join(unknown), bool(unknown) and validation_matrix.shape[0] == len(X_validation), "OneHotEncoder(handle_unknown='ignore'); encoder categories captured before validation transform")
            feature_name_rows.extend({"fixture_id": fixture_id, "strategy": strategy, "transformed_feature_index": i, "transformed_feature_name": str(name), "feature_scope": "synthetic_only"} for i, name in enumerate(names))
            diagnostic_rows.append({"fixture_id": fixture_id, "strategy": strategy, "input_rows": len(X_validation), "raw_column_count": X_validation.shape[1], "engineered_column_count": engineered_train.shape[1], "transformed_column_count": validation_matrix.shape[1], "matrix_type": type(validation_matrix).__name__, "dtype": str(validation_matrix.dtype), "unknown_validation_categories": ",".join(unknown), "finite_values": True, "input_mutated": False})
            fitted.setdefault(fixture_id, {})[strategy] = preprocessing

        model_a = fit_linear_regression_cv(X_train, y_train)
        state_before_predict = model_a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"].mean_.copy()
        predictions = predict_linear_regression_cv_with_diagnostics(model_a, X_validation)
        evaluation = evaluate_linear_regression_cv_fold(y_validation, predictions["raw_prediction"], predictions["clipped_prediction"], split="synthetic_validation")
        state_after_predict = model_a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"].mean_.copy()
        record(f"{fixture_id}_linear_model_fit_predict", "synthetic_model", "fresh LinearRegression Pipeline fits train and predicts validation", f"n={predictions['diagnostics']['n_samples']}; features={model_a.named_steps['preprocessing'].transform(X_train).shape[1]}", np.array_equal(state_before_predict, state_after_predict), "only synthetic fold fixture; no research rows")
        record(f"{fixture_id}_metric_compatibility", "synthetic_metrics", "finite raw/clipped MAE, RMSE and R2 contract", str(evaluation["clipped_metrics"]), evaluation["n_samples"] == len(y_validation) and evaluation["clipped_metrics"]["r2_status"].startswith("defined"), "src.metrics.calculate_regression_metrics via CV Evaluate helper")

    raw_clip_fixture = np.asarray([-2.0, 1.25, 0.0], dtype=float)
    clipped_fixture = clip_nonnegative_predictions(raw_clip_fixture)
    record("clipping_policy", "synthetic_prediction", "clipped=max(0, raw), raw retained, no rounding", str(clipped_fixture.tolist()), np.array_equal(clipped_fixture, np.asarray([0.0, 1.25, 0.0])), "shared Bước 6 clipping helper")

    model_a = fit_linear_regression_cv(*fixture_a[:2])
    model_b = fit_linear_regression_cv(*fixture_b[:2])
    clone_is_unfitted = not hasattr(clone(model_a).named_steps["estimator"], "coef_")
    independent = model_a is not model_b and model_a.named_steps["preprocessing"] is not model_b.named_steps["preprocessing"]
    scaler_a = model_a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"]
    scaler_b = model_b.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"]
    independent = independent and not np.shares_memory(scaler_a.mean_, scaler_b.mean_) and not np.allclose(scaler_a.mean_, scaler_b.mean_)
    record("clone_fitted_is_unfitted", "synthetic_model", "clone is valid and strips learned state", str(clone_is_unfitted), clone_is_unfitted, "sklearn.clone on fitted synthetic Pipeline")
    record("fold_estimators_independent", "fold_isolation", "fit B does not reuse fold A preprocessing state", str(independent), independent, "two synthetic distributions yield independent scaler state")
    actual_linear_params = model_a.named_steps["estimator"].get_params(deep=False)
    config_matches = all(actual_linear_params.get(name) == value for name, value in EXPECTED_LINEAR_PARAMS.items())
    record("pipeline_configuration", "synthetic_model", "fit_intercept=True, positive=False", str({name: actual_linear_params.get(name) for name in EXPECTED_LINEAR_PARAMS}), config_matches, "scikit-learn estimator actual parameters")

    checks_frame = pd.DataFrame(checks)
    names_frame = pd.DataFrame(feature_name_rows)
    diagnostics_frame = pd.DataFrame(diagnostic_rows)
    failed = checks_frame.loc[checks_frame.status != "PASS"]
    if not failed.empty:
        raise RuntimeError(f"Synthetic pipeline readiness checks failed: {failed['check_id'].tolist()}")

    summary = context["baseline_summary"].sort_values("mean_mae_rank")
    strongest = summary.iloc[0]
    hourly = summary.loc[summary.method == "hourly_mean"].iloc[0]
    targets = context["baseline_targets"].to_dict(orient="records")
    configuration = {
        "confirmed_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "confirmed_temporal_contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "dataset_fingerprint_sha256": context["dataset_fingerprint_sha256"],
        "outer_temporal_boundaries": context["temporal_boundaries"],
        "fold_count": context["fold_count"],
        "gap_hours": context["gap_hours"],
        "forecast_origin_schedule": context["forecast_origin_schedule"],
        "forecast_mode": context["forecast_mode"],
        "forecast_horizon_hours": context["horizon_hours"],
        "raw_input_features": list(CV_RAW_FEATURES),
        "derived_features": list(CV_DERIVED_FEATURES),
        "candidate_features": list(CV_CANDIDATE_FEATURES),
        "feature_groups": {"categorical": list(CV_CATEGORICAL_FEATURES), "binary": list(CV_BINARY_FEATURES), "numerical": list(CV_NUMERICAL_FEATURES)},
        "excluded_features": list(CV_EXCLUDED_FEATURES),
        "linear_preprocessing": {"one_hot_encoder": {"handle_unknown": "ignore", "drop": None, "dtype": "float64", "sparse_output": True}, "numeric": {"transformer": "StandardScaler", "with_mean": True, "with_std": True}, "binary": "passthrough", "remainder": "drop", "sparse_threshold": 1.0},
        "tree_preprocessing": {"one_hot_encoder": {"handle_unknown": "ignore", "drop": None, "dtype": "float64", "sparse_output": True}, "numeric": "passthrough", "binary": "passthrough", "remainder": "drop", "sparse_threshold": 1.0},
        "linear_regression": EXPECTED_LINEAR_PARAMS,
        "linear_estimator_parameters_actual": model_a.named_steps["estimator"].get_params(deep=False),
        "fold_local_fit_policy": "Fresh complete Pipeline.fit(X_fold_train, y_fold_train); validation only transformed/predicted.",
        "random_state": 42,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "transformed_dimension_policy": "Learned from each fold's train categories; dimension can vary by fold.",
        "synthetic_fixtures_only": True,
    }
    checks_frame.to_csv(output_dir / "cv_pipeline_synthetic_checks.csv", index=False, encoding="utf-8")
    names_frame.to_csv(output_dir / "cv_pipeline_synthetic_feature_names.csv", index=False, encoding="utf-8")
    diagnostics_frame.to_csv(output_dir / "cv_pipeline_synthetic_diagnostics.csv", index=False, encoding="utf-8")
    _write_strict_json(output_dir / "cv_pipeline_configuration.json", configuration)
    report = {
        "scope": "Step 7C.1 synthetic technical validation only",
        "dataset_fingerprint_sha256": context["dataset_fingerprint_sha256"],
        "temporal_contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "outer_temporal_boundaries": context["temporal_boundaries"],
        "fold_count": context["fold_count"],
        "gap_hours": context["gap_hours"],
        "forecast_origin_schedule": context["forecast_origin_schedule"],
        "forecast_mode": context["forecast_mode"],
        "forecast_horizon_hours": context["horizon_hours"],
        "weather_policy": context["weather_policy"],
        "label_availability_assumption": context["label_availability_assumption"],
        "research_dataset_loaded": False,
        "research_rows_fit_or_predicted": 0,
        "research_cv_executed": False,
        "ml_cv_completed": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "final_model_selected": False,
        "academic_acceptance": False,
        "synthetic_pipeline_validation_completed": True,
        "synthetic_fold_count": 2,
        "technical_readiness": {"status": "PASS", "ready_for_retrospective_linear_cv": True, "ready_for_operational_forecast": False, "basis": "All confirmed-contract and synthetic pipeline checks passed; actual research CV has not run."},
        "checks": checks_frame.to_dict(orient="records"),
        "check_summary": checks_frame["status"].value_counts().to_dict(),
        "matrix_diagnostics": diagnostics_frame.to_dict(orient="records"),
        "baseline_reference": {"strongest_baseline_method": str(strongest.method), "strongest_baseline_mean_fold_mae": float(strongest.mean_fold_mae), "strongest_baseline_pooled_oof_mae": float(strongest.pooled_oof_mae), "hourly_mean_mean_fold_mae": float(hourly.mean_fold_mae), "hourly_mean_pooled_oof_mae": float(hourly.pooled_oof_mae), "hourly_mean_20pct_thresholds": targets},
        "known_limitations": ["Synthetic fit/predict checks do not establish research CV performance.", "Operational weather forecasts and label publication delay remain unverified.", "Confirmed 18-feature CV policy is not final feature selection.", "Original 7B ready_for_ml_cv=false state is preserved."],
        "pending_items": ["Group must review final feature choices and academic interpretation.", "Step 7C.2 must run actual Linear Regression CV only after its own preflight.", "Weather forecast source and operational label availability remain unverified."],
        "artifact_references": ["cv_pipeline_configuration.json", "cv_pipeline_synthetic_checks.csv", "cv_pipeline_synthetic_feature_names.csv", "cv_pipeline_synthetic_diagnostics.csv", "cv_pipeline_report.json", "step7c2_handoff.json"],
    }
    _write_strict_json(output_dir / "cv_pipeline_report.json", report)
    handoff = {
        "dataset_fingerprint_sha256": context["dataset_fingerprint_sha256"],
        "confirmed_contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "fold_membership_reference": "outputs/cross_validation/temporal_cv_membership.csv",
        "confirmed_feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "candidate_features": list(CV_CANDIDATE_FEATURES),
        "excluded_features": list(CV_EXCLUDED_FEATURES),
        "pipeline_apis": {"feature_engineering": "src.cv_feature_engineering.CVFeatureEngineer", "linear_preprocessing": "src.cv_preprocessing_pipeline.create_cv_linear_preprocessing_pipeline", "tree_preprocessing": "src.cv_preprocessing_pipeline.create_cv_tree_preprocessing_pipeline", "linear_model": "src.linear_regression_cv.build_linear_regression_cv_pipeline", "fit": "src.linear_regression_cv.fit_linear_regression_cv", "predict": "src.linear_regression_cv.predict_linear_regression_cv_with_diagnostics", "evaluate": "src.linear_regression_cv.evaluate_linear_regression_cv_fold"},
        "baseline_cv_reference": {"summary": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv", "strongest_baseline_method": str(strongest.method), "strongest_baseline_mean_fold_mae": float(strongest.mean_fold_mae), "strongest_baseline_pooled_oof_mae": float(strongest.pooled_oof_mae), "hourly_mean_thresholds": targets},
        "synthetic_verification_artifacts": ["cv_pipeline_synthetic_checks.csv", "cv_pipeline_synthetic_feature_names.csv", "cv_pipeline_synthetic_diagnostics.csv", "cv_pipeline_report.json"],
        "preprocessing_fit_per_fold": "Create/clone a new unfitted complete Pipeline and fit only on that fold's training rows; transform validation with the fitted fold pipeline.",
        "prediction_policy": "Preserve raw prediction; primary prediction=max(0, raw_prediction); do not round before metrics.",
        "metric_policy": context["metric_policy"],
        "scope": "Retrospective outer-train temporal CV; not operational forecast readiness.",
        "forecast_policy": {"mode": context["forecast_mode"], "origin_schedule": context["forecast_origin_schedule"], "horizon_hours": context["horizon_hours"], "weather_policy": context["weather_policy"], "label_availability_assumption": context["label_availability_assumption"]},
        "ready_for_retrospective_linear_cv": True,
        "readiness_basis": "Confirmed 7A.1 contract, verified 7B baseline handoff, and all synthetic pipeline checks PASS. Step 7C.2 must still perform its own preflight; no research CV was run here.",
        "ready_for_operational_forecast": False,
        "existing_step7b_ready_for_ml_cv": False,
        "baseline_cv_completed": True,
        "research_cv_executed": False,
        "ml_cv_completed": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "final_model_selected": False,
        "feature_selection_completed": False,
        "academic_acceptance": False,
        "known_limitations": report["known_limitations"],
        "pending_items": report["pending_items"],
    }
    _write_strict_json(output_dir / "step7c2_handoff.json", handoff)
    return {"checks": checks_frame, "feature_names": names_frame, "diagnostics": diagnostics_frame, "report": report, "handoff": handoff}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Linear Regression temporal CV pipeline; no research CV in Step 7C.1.")
    parser.add_argument("--run-synthetic-checks", action="store_true", help="Run only small synthetic pipeline checks and write readiness artifacts.")
    args = parser.parse_args(argv)
    if not args.run_synthetic_checks:
        print("Linear Regression CV pipeline ready; no research data loaded and no fit performed. Use --run-synthetic-checks for synthetic checks.")
        return 0
    result = run_synthetic_pipeline_checks()
    print(f"Synthetic checks: {result['checks'].status.value_counts().to_dict()}; research CV executed: false.")
    print(f"Retrospective Linear Regression CV readiness: {result['handoff']['ready_for_retrospective_linear_cv']}; operational readiness: false.")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI guard
    raise SystemExit(main())
