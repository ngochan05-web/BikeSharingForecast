"""Kiểm tra scaffold và validation độc lập bằng dữ liệu nhỏ dành riêng cho test."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data_splitting import FEATURE_ORDER
from src.feature_engineering import NUMERICAL_FEATURES
from src.metrics import calculate_regression_metrics
from src.linear_regression_model import (
    build_baseline_comparison,
    build_metric_table,
    build_validation_prediction_table,
    build_linear_regression_pipeline,
    clip_nonnegative_predictions,
    collect_changed_feature_evidence_review,
    evaluate_linear_regression,
    fit_linear_regression,
    predict_with_diagnostics,
    run_linear_regression_experiment,
    validate_model_inputs,
    validate_candidate_feature_contract,
)


def _synthetic_features() -> pd.DataFrame:
    """Tạo hai hàng synthetic hợp schema; không phải dữ liệu nghiên cứu."""
    return pd.DataFrame(
        {
            "season": [1, 2],
            "mnth": [1, 2],
            "hr": [8, 17],
            "holiday": [0, 0],
            "weekday": [2, 3],
            "workingday": [1, 1],
            "weathersit": [1, 2],
            "temp": [0.2, 0.4],
            "atemp": [0.2, 0.4],
            "hum": [0.5, 0.6],
            "windspeed": [0.1, 0.2],
        },
        index=pd.Index([10, 11], name="row_id"),
    ).loc[:, list(FEATURE_ORDER)]


def _synthetic_fit_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create valid synthetic rows covering the 48 hour-workingday pairs."""
    rows: list[dict[str, float | int]] = []
    targets: list[float] = []
    row_number = 0
    for workingday in (0, 1):
        for hour in range(24):
            month = row_number % 12 + 1
            rows.append(
                {
                    "season": (month - 1) // 3 + 1,
                    "mnth": month,
                    "hr": hour,
                    "holiday": 0,
                    "weekday": row_number % 7,
                    "workingday": workingday,
                    "weathersit": row_number % 4 + 1,
                    "temp": (row_number % 10) / 10,
                    "atemp": ((row_number + 1) % 10) / 10,
                    "hum": ((row_number + 2) % 10) / 10,
                    "windspeed": ((row_number + 3) % 10) / 10,
                }
            )
            targets.append(float(row_number + 1))
            row_number += 1
    X = pd.DataFrame(rows, index=pd.Index(range(100, 148), name="row_id"))
    X = X.loc[:, list(FEATURE_ORDER)]
    y = pd.Series(targets, index=X.index, name="cnt")
    return X, y


def test_fit_returns_fitted_pipeline_and_supports_csr_sparse_output() -> None:
    X, y = _synthetic_fit_data()
    pipeline = fit_linear_regression(X, y)

    assert isinstance(pipeline, Pipeline)
    check_is_fitted(pipeline.named_steps["preprocessing"].named_steps["feature_engineering"])
    check_is_fitted(pipeline.named_steps["preprocessing"].named_steps["column_transformer"])
    check_is_fitted(pipeline.named_steps["regressor"], attributes=["coef_"])

    transformed = pipeline.named_steps["preprocessing"].transform(X)
    assert sparse.isspmatrix_csr(transformed)
    assert transformed.shape[0] == len(X)
    assert np.isfinite(pipeline.named_steps["regressor"].coef_).all()
    predictions = pipeline.predict(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_fit_creates_independent_estimators_and_learns_only_from_each_fit_data() -> None:
    X, y = _synthetic_fit_data()
    X_first, y_first = X.copy(deep=True), y.copy(deep=True)
    first = fit_linear_regression(X, y)
    second = fit_linear_regression(X.iloc[:24], y.iloc[:24])

    assert first is not second
    assert first.named_steps["preprocessing"] is not second.named_steps["preprocessing"]
    assert first.named_steps["regressor"] is not second.named_steps["regressor"]

    first_preprocessing = first.named_steps["preprocessing"]
    first_engineered = first_preprocessing.named_steps["feature_engineering"].transform(X)
    first_transformer = first_preprocessing.named_steps["column_transformer"]
    encoder = first_transformer.named_transformers_["categorical"]
    for column, learned_categories in zip(encoder.feature_names_in_, encoder.categories_, strict=True):
        np.testing.assert_array_equal(
            learned_categories,
            np.sort(first_engineered[column].unique()),
        )

    scaler = first_transformer.named_transformers_["numerical"]
    expected_scaler_mean = first_engineered.loc[:, list(NUMERICAL_FEATURES)].mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, expected_scaler_mean)

    second_transformer = second.named_steps["preprocessing"].named_steps["column_transformer"]
    second_encoder = second_transformer.named_transformers_["categorical"]
    hour_workingday_position = list(second_encoder.feature_names_in_).index("hour_workingday")
    assert len(second_encoder.categories_[hour_workingday_position]) == 24
    assert len(encoder.categories_[hour_workingday_position]) == 48
    second_engineered = second.named_steps["preprocessing"].named_steps[
        "feature_engineering"
    ].transform(X.iloc[:24])
    second_scaler = second_transformer.named_transformers_["numerical"]
    np.testing.assert_allclose(
        second_scaler.mean_,
        second_engineered.loc[:, list(NUMERICAL_FEATURES)].mean().to_numpy(),
    )

    pd.testing.assert_frame_equal(X, X_first)
    pd.testing.assert_series_equal(y, y_first)


def test_fit_rejects_invalid_schema_alignment_and_target() -> None:
    X, y = _synthetic_fit_data()
    with pytest.raises(ValueError, match="Schema X"):
        fit_linear_regression(X.drop(columns="temp"), y)
    misaligned_target = y.copy()
    misaligned_target.index = misaligned_target.index + 1_000
    with pytest.raises(ValueError, match="Index"):
        fit_linear_regression(X, misaligned_target)
    invalid_target = y.copy()
    invalid_target.iloc[0] = -1
    with pytest.raises(ValueError, match="âm"):
        fit_linear_regression(X, invalid_target)


def test_module_imports_and_factory_returns_fresh_unfitted_pipeline() -> None:
    first = build_linear_regression_pipeline()
    second = build_linear_regression_pipeline()
    assert isinstance(first, Pipeline)
    assert [name for name, _ in first.steps] == ["preprocessing", "regressor"]
    assert isinstance(first.named_steps["regressor"], LinearRegression)
    assert first.named_steps["regressor"].fit_intercept is True
    assert first.named_steps["regressor"].positive is False
    assert not hasattr(first.named_steps["regressor"], "coef_")
    with pytest.raises(NotFittedError):
        check_is_fitted(first.named_steps["preprocessing"].named_steps["feature_engineering"])
    with pytest.raises(NotFittedError):
        check_is_fitted(first.named_steps["preprocessing"].named_steps["column_transformer"])
    assert first is not second
    assert first.named_steps["preprocessing"] is not second.named_steps["preprocessing"]
    cloned = clone(first)
    assert isinstance(cloned, Pipeline)
    assert not hasattr(cloned.named_steps["regressor"], "coef_")


def test_validate_accepts_exact_schema_and_aligned_nonnegative_target() -> None:
    X = _synthetic_features()
    y = pd.Series([3, 7], index=X.index, name="cnt")
    result = validate_model_inputs(X, y)
    assert result["row_count"] == 2
    assert result["feature_count"] == 11
    assert result["feature_order"] == list(FEATURE_ORDER)
    assert result["target_count"] == 2
    assert result["index_aligned"] is True
    assert result["input_mutated"] is False


@pytest.mark.parametrize("change", ["missing", "extra", "wrong_order"])
def test_validate_rejects_missing_extra_or_reordered_columns(change: str) -> None:
    X = _synthetic_features()
    if change == "missing":
        X = X.drop(columns="temp")
    elif change == "extra":
        X["spare"] = 1
    else:
        X = X.loc[:, list(reversed(X.columns))]
    with pytest.raises(ValueError, match="Schema X"):
        validate_model_inputs(X)


@pytest.mark.parametrize("column", ["cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"])
def test_validate_rejects_forbidden_or_leakage_columns(column: str) -> None:
    X = _synthetic_features()
    X[column] = 1
    with pytest.raises(ValueError, match="cấm/leakage"):
        validate_model_inputs(X)


def test_validate_rejects_non_dataframe_and_empty_features() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        validate_model_inputs(np.zeros((2, 11)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rỗng"):
        validate_model_inputs(_synthetic_features().iloc[:0])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_validate_rejects_missing_and_infinite_feature_values(bad_value: float) -> None:
    X = _synthetic_features()
    X.loc[X.index[0], "temp"] = bad_value
    with pytest.raises(ValueError, match="thiếu|NaN|Infinity"):
        validate_model_inputs(X)


def test_validate_rejects_misaligned_or_wrong_length_target() -> None:
    X = _synthetic_features()
    misaligned = pd.Series([3, 7], index=[20, 21], name="cnt")
    with pytest.raises(ValueError, match="Index"):
        validate_model_inputs(X, misaligned)
    short = pd.Series([3], index=X.index[:1], name="cnt")
    with pytest.raises(ValueError, match="Số dòng"):
        validate_model_inputs(X, short)


@pytest.mark.parametrize("bad_target", [np.nan, np.inf, -np.inf, -1])
def test_validate_rejects_invalid_target_values(bad_target: float) -> None:
    X = _synthetic_features()
    y = pd.Series([3.0, bad_target], index=X.index, name="cnt")
    with pytest.raises(ValueError, match="thiếu|Infinity|âm"):
        validate_model_inputs(X, y)


def test_validate_rejects_empty_nonnumeric_and_non_series_target() -> None:
    X = _synthetic_features()
    with pytest.raises(ValueError, match="y không được rỗng"):
        validate_model_inputs(X, pd.Series([], dtype=float, index=pd.Index([], dtype=int)))
    with pytest.raises(TypeError, match="Series"):
        validate_model_inputs(X, np.array([3, 7]))  # type: ignore[arg-type]
    nonnumeric = pd.Series(["a", "b"], index=X.index)
    with pytest.raises(TypeError, match="kiểu số"):
        validate_model_inputs(X, nonnumeric)


def test_validation_does_not_mutate_features_or_target() -> None:
    X = _synthetic_features()
    y = pd.Series([3, 7], index=X.index, name="cnt")
    X_before, y_before = X.copy(deep=True), y.copy(deep=True)
    validate_model_inputs(X, y)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)


def test_candidate_clipping_is_nonnegative_float_and_does_not_mutate_input() -> None:
    raw = np.array([-1.25, 0.0, 4.5], dtype=np.float64)
    before = raw.copy()
    clipped = clip_nonnegative_predictions(raw)
    np.testing.assert_array_equal(clipped, [0.0, 0.0, 4.5])
    np.testing.assert_array_equal(raw, before)
    assert clipped.dtype == np.float64


@pytest.mark.parametrize("invalid", [[], [[1.0]], [np.nan], [np.inf]])
def test_candidate_clipping_rejects_empty_non_1d_or_nonfinite_input(invalid) -> None:
    with pytest.raises(ValueError):
        clip_nonnegative_predictions(invalid)


def test_predict_rejects_pipeline_before_fit() -> None:
    X, _ = _synthetic_fit_data()
    with pytest.raises(NotFittedError):
        predict_with_diagnostics(build_linear_regression_pipeline(), X.iloc[:3])


@pytest.mark.parametrize("invalid_input", ["missing_column", "empty"])
def test_predict_rejects_invalid_feature_input(invalid_input: str) -> None:
    X, y = _synthetic_fit_data()
    pipeline = fit_linear_regression(X, y)
    sample = X.iloc[:3]
    if invalid_input == "missing_column":
        sample = sample.drop(columns="temp")
    else:
        sample = sample.iloc[:0]
    with pytest.raises(ValueError):
        predict_with_diagnostics(pipeline, sample)


@pytest.mark.parametrize(
    ("prediction", "message"),
    [
        (np.array([[1.0, 2.0, 3.0]]), "một chiều"),
        (np.array([1.0, 2.0]), "Số prediction"),
        (np.array([1.0, np.nan, 3.0]), "NaN hoặc Infinity"),
        (np.array([1.0, np.inf, 3.0]), "NaN hoặc Infinity"),
    ],
)
def test_predict_rejects_bad_prediction_output(
    prediction: np.ndarray,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _synthetic_fit_data()
    pipeline = fit_linear_regression(X, y)
    monkeypatch.setattr(pipeline, "predict", lambda _X: prediction)
    with pytest.raises(ValueError, match=message):
        predict_with_diagnostics(pipeline, X.iloc[:3])


def test_predict_preserves_index_clips_and_computes_exact_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _synthetic_fit_data()
    pipeline = fit_linear_regression(X, y)
    X = X.iloc[:3].copy()
    X.index = pd.Index([501, 504, 509], name="validation_row")
    X_before = X.copy(deep=True)
    raw_values = np.array([-1.23456789, 0.0, 2.34567891], dtype=np.float64)
    monkeypatch.setattr(pipeline, "predict", lambda _X: raw_values.copy())

    result = predict_with_diagnostics(pipeline, X)

    assert set(result) == {"raw_prediction", "clipped_prediction", "diagnostics"}
    raw = result["raw_prediction"]
    clipped = result["clipped_prediction"]
    assert isinstance(raw, pd.Series)
    assert isinstance(clipped, pd.Series)
    pd.testing.assert_index_equal(raw.index, X.index)
    pd.testing.assert_index_equal(clipped.index, X.index)
    np.testing.assert_array_equal(raw.to_numpy(), raw_values)
    np.testing.assert_array_equal(clipped.to_numpy(), [0.0, 0.0, 2.34567891])
    pd.testing.assert_frame_equal(X, X_before)

    diagnostics = result["diagnostics"]
    assert diagnostics["n_samples"] == 3
    assert diagnostics["negative_prediction_count"] == 1
    assert diagnostics["negative_prediction_pct"] == pytest.approx(100 / 3)
    assert diagnostics["raw_prediction_min"] == pytest.approx(raw_values.min())
    assert diagnostics["raw_prediction_max"] == pytest.approx(raw_values.max())
    assert diagnostics["raw_prediction_mean"] == pytest.approx(raw_values.mean())
    assert diagnostics["clipped_prediction_min"] == 0.0
    assert diagnostics["clipped_prediction_max"] == pytest.approx(2.34567891)
    assert diagnostics["clipped_prediction_mean"] == pytest.approx(
        np.array([0.0, 0.0, 2.34567891]).mean()
    )
    assert diagnostics["changed_prediction_count"] == 1


def test_predict_does_not_refit_or_change_fitted_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _synthetic_fit_data()
    pipeline = fit_linear_regression(X, y)
    X = X.iloc[:5].copy()
    regressor = pipeline.named_steps["regressor"]
    column_transformer = pipeline.named_steps["preprocessing"].named_steps[
        "column_transformer"
    ]
    coefficients_before = regressor.coef_.copy()
    intercept_before = regressor.intercept_
    scaler_mean_before = column_transformer.named_transformers_["numerical"].mean_.copy()
    categories_before = [
        categories.copy()
        for categories in column_transformer.named_transformers_["categorical"].categories_
    ]

    def fail_if_refit(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("predict_with_diagnostics must not call fit")

    monkeypatch.setattr(pipeline, "fit", fail_if_refit)
    predict_with_diagnostics(pipeline, X)

    np.testing.assert_array_equal(regressor.coef_, coefficients_before)
    assert regressor.intercept_ == intercept_before
    np.testing.assert_array_equal(
        column_transformer.named_transformers_["numerical"].mean_,
        scaler_mean_before,
    )
    for actual, expected in zip(
        column_transformer.named_transformers_["categorical"].categories_,
        categories_before,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_evaluate_perfect_predictions_reuse_metrics_api() -> None:
    y_true = pd.Series([10.0, 20.0, 35.0], index=[4, 8, 12], name="cnt")
    prediction = y_true.copy()
    result = evaluate_linear_regression(
        y_true, prediction, prediction.copy(), split="train"
    )

    assert result["split"] == "train"
    assert result["n_samples"] == 3
    assert result["raw_metrics"] == calculate_regression_metrics(y_true, prediction)
    assert result["clipped_metrics"] == calculate_regression_metrics(y_true, prediction)
    assert result["raw_metrics"]["mae"] == 0.0
    assert result["raw_metrics"]["rmse"] == 0.0
    assert result["raw_metrics"]["r2"] == pytest.approx(1.0)


def test_evaluate_example_raw_and_clipped_metrics_match_hand_calculation() -> None:
    index = pd.Index([0, 1, 2, 3], name="row")
    y_true = pd.Series([10.0, 20.0, 30.0, 40.0], index=index, name="cnt")
    raw = pd.Series([-5.0, 18.0, 35.0, 42.0], index=index)
    clipped = pd.Series([0.0, 18.0, 35.0, 42.0], index=index)
    y_before, raw_before, clipped_before = (
        y_true.copy(deep=True),
        raw.copy(deep=True),
        clipped.copy(deep=True),
    )

    result = evaluate_linear_regression(
        y_true, raw, clipped, split="validation"
    )

    assert result["n_samples"] == 4
    assert result["raw_metrics"]["mae"] == pytest.approx(6.0)
    assert result["raw_metrics"]["rmse"] == pytest.approx(np.sqrt(64.5))
    assert result["raw_metrics"]["r2"] == pytest.approx(1.0 - 258.0 / 500.0)
    assert result["clipped_metrics"]["mae"] == pytest.approx(4.75)
    assert result["clipped_metrics"]["rmse"] == pytest.approx(np.sqrt(33.25))
    assert result["clipped_metrics"]["r2"] == pytest.approx(1.0 - 133.0 / 500.0)
    assert result["raw_metrics"] == calculate_regression_metrics(y_true, raw)
    assert result["clipped_metrics"] == calculate_regression_metrics(y_true, clipped)
    assert result["clipping_policy_status"] == "group_confirmed_primary_for_initial_experiment"
    pd.testing.assert_series_equal(y_true, y_before)
    pd.testing.assert_series_equal(raw, raw_before)
    pd.testing.assert_series_equal(clipped, clipped_before)


def test_evaluate_rejects_test_split_and_misaligned_or_different_lengths() -> None:
    y_true = pd.Series([1.0, 2.0], index=[0, 1])
    prediction = pd.Series([1.0, 2.0], index=[0, 1])
    with pytest.raises(ValueError, match="train hoặc validation"):
        evaluate_linear_regression(y_true, prediction, prediction, split="test")  # type: ignore[arg-type]

    misaligned = prediction.set_axis([1, 2])
    with pytest.raises(ValueError, match="Index"):
        evaluate_linear_regression(y_true, misaligned, prediction, split="train")

    short = prediction.iloc[:1]
    with pytest.raises(ValueError):
        evaluate_linear_regression(y_true, short, short, split="train")


@pytest.mark.parametrize(
    ("actual", "raw", "clipped"),
    [
        ([], [], []),
        ([1.0, np.nan], [1.0, 2.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.inf], [1.0, np.inf]),
        ([1.0, 2.0], [1.0, 2.0], [1.0, np.nan]),
        ([1.0, 2.0], [1.0, 2.0], [1.0, np.inf]),
    ],
)
def test_evaluate_rejects_empty_or_nonfinite_values(
    actual: list[float],
    raw: list[float],
    clipped: list[float],
) -> None:
    index = pd.RangeIndex(len(actual))
    with pytest.raises((ValueError, TypeError)):
        evaluate_linear_regression(
            pd.Series(actual, index=index),
            pd.Series(raw, index=index),
            pd.Series(clipped, index=index),
            split="train",
        )


def test_evaluate_rejects_negative_target_and_invalid_clipped_predictions() -> None:
    index = pd.RangeIndex(2)
    with pytest.raises(ValueError, match="Target"):
        evaluate_linear_regression(
            pd.Series([-1.0, 2.0], index=index),
            pd.Series([0.0, 2.0], index=index),
            pd.Series([0.0, 2.0], index=index),
            split="train",
        )
    with pytest.raises(ValueError, match="clipped_prediction"):
        evaluate_linear_regression(
            pd.Series([1.0, 2.0], index=index),
            pd.Series([1.0, 2.0], index=index),
            pd.Series([-1.0, 2.0], index=index),
            split="train",
        )
    with pytest.raises(ValueError, match="nhất quán"):
        evaluate_linear_regression(
            pd.Series([1.0, 2.0], index=index),
            pd.Series([-1.0, 2.0], index=index),
            pd.Series([0.5, 2.0], index=index),
            split="train",
        )


@pytest.mark.parametrize(
    ("actual_values", "expected_status"),
    [
        ([7.0], "undefined: requires at least two observations"),
        ([3.0, 3.0, 3.0], "undefined: target has zero variance"),
    ],
)
def test_evaluate_preserves_metrics_contract_for_undefined_r2(
    actual_values: list[float],
    expected_status: str,
) -> None:
    index = pd.RangeIndex(len(actual_values))
    actual = pd.Series(actual_values, index=index)
    prediction = pd.Series([value - 1 for value in actual_values], index=index)
    result = evaluate_linear_regression(
        actual, prediction, prediction, split="validation"
    )
    assert result["raw_metrics"]["r2"] is None
    assert result["raw_metrics"]["r2_status"] == expected_status
    assert result["clipped_metrics"]["r2_status"] == expected_status


def test_research_feature_contract_confirms_fixed_schema_and_leakage_guards() -> None:
    contract = validate_candidate_feature_contract()

    assert contract["raw_feature_count"] == 11
    assert contract["engineered_feature_count"] == 9
    assert contract["total_feature_count"] == 20
    assert contract["feature_register_rows"] == 20
    assert contract["feature_decisions_pending"] == 20
    assert contract["review_status_counts"]["pending_student_review_evidence_changed"] == 6
    assert contract["schema_matches_handoff"] is True
    assert contract["student_review_remains_pending"] is True
    assert contract["leakage_checks"]["target_passed_to_feature_functions"] is False
    assert contract["leakage_checks"]["feature_generation_uses_future_or_target"] is False
    assert contract["leakage_checks"]["yr_used"] is False
    assert contract["leakage_checks"]["target_and_components_absent_from_X"] is True
    assert contract["leakage_checks"]["metadata_datetime_absent_from_X"] is True


def test_changed_feature_evidence_review_preserves_pending_group_status() -> None:
    review = collect_changed_feature_evidence_review()

    assert {row["candidate_feature"] for row in review} == {
        "hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"
    }
    assert all(row["current_evidence"] for row in review)
    assert all("not retained" in row["previous_evidence"] for row in review)
    assert all(row["student_decision_preserved"] == "" for row in review)
    assert all(row["review_status_preserved"] == "pending_student_review_evidence_changed" for row in review)
    assert all(row["group_review_still_needed"] is True for row in review)


def test_integrated_experiment_fits_train_and_evaluates_validation_on_synthetic_data() -> None:
    X, y = _synthetic_fit_data()
    X_train, y_train = X.iloc[:36].copy(), y.iloc[:36].copy()
    X_validation, y_validation = X.iloc[36:].copy(), y.iloc[36:].copy()
    train_before, target_before = X_train.copy(deep=True), y_train.copy(deep=True)
    validation_before, validation_target_before = X_validation.copy(deep=True), y_validation.copy(deep=True)

    result = run_linear_regression_experiment(X_train, y_train, X_validation, y_validation)

    assert result["transformed_matrix_type"] == "csr_matrix"
    assert result["transformed_shapes"]["train"][0] == len(X_train)
    assert result["transformed_shapes"]["validation"][0] == len(X_validation)
    assert result["transformed_shapes"]["train"][1] == result["transformed_shapes"]["validation"][1]
    assert result["coefficient_finite"] is True
    assert result["metrics"]["train"]["n_samples"] == len(y_train)
    assert result["metrics"]["validation"]["n_samples"] == len(y_validation)
    assert result["train_input_unchanged"] is True
    assert result["validation_input_unchanged"] is True
    assert X_train.equals(train_before) and y_train.equals(target_before)
    assert X_validation.equals(validation_before) and y_validation.equals(validation_target_before)
    with pytest.raises(ValueError, match="train hoặc validation"):
        evaluate_linear_regression(
            y_validation,
            result["predictions"]["validation"]["raw_prediction"],
            result["predictions"]["validation"]["clipped_prediction"],
            split="test",  # type: ignore[arg-type]
        )


def test_integrated_artifact_tables_align_predictions_and_compare_baselines() -> None:
    X, y = _synthetic_fit_data()
    X_train, y_train = X.iloc[:36], y.iloc[:36]
    X_validation, y_validation = X.iloc[36:], y.iloc[36:]
    experiment = run_linear_regression_experiment(X_train, y_train, X_validation, y_validation)
    metric_table = build_metric_table(experiment)
    timestamp = pd.Series(
        pd.date_range("2020-01-01", periods=len(y_validation), freq="h"),
        index=y_validation.index,
    )
    prediction_table = build_validation_prediction_table(
        timestamp, y_validation, experiment["predictions"]["validation"]
    )
    baseline_rows = [
        {
            "baseline_name": baseline,
            "split": split,
            "n_samples": len(y_train) if split == "train" else len(y_validation),
            "mae": 10.0,
            "fit_scope": "train",
            "evaluation_scope": split,
        }
        for baseline in ("global_mean", "hourly_mean", "hour_workingday_mean")
        for split in ("train", "validation")
    ]
    comparison = build_baseline_comparison(experiment, pd.DataFrame(baseline_rows))

    assert len(metric_table) == 4
    assert metric_table["primary_for_initial_experiment"].tolist() == [False, True, False, True]
    assert len(prediction_table) == len(y_validation)
    assert prediction_table["timestamp"].equals(timestamp)
    assert np.allclose(
        prediction_table["residual"],
        y_validation - experiment["predictions"]["validation"]["clipped_prediction"],
    )
    assert len(comparison) == 12
    assert comparison["baseline_name"].nunique() == 3
    assert set(comparison["split"]) == {"train", "validation"}
