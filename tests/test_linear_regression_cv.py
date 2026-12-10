import json
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.linear_regression_cv import (
    EXPECTED_LINEAR_PARAMS,
    _synthetic_fold_fixture,
    build_linear_regression_cv_pipeline,
    evaluate_linear_regression_cv_fold,
    fit_linear_regression_cv,
    main,
    predict_linear_regression_cv_with_diagnostics,
    run_synthetic_pipeline_checks,
)


def test_factory_is_fresh_cloneable_and_uses_confirmed_linear_regression_params():
    first = build_linear_regression_cv_pipeline()
    second = build_linear_regression_cv_pipeline()
    assert isinstance(first, Pipeline)
    assert first is not second
    cloned = clone(first)
    assert isinstance(cloned, Pipeline)
    assert cloned is not first
    assert cloned.named_steps["preprocessing"] is not first.named_steps["preprocessing"]
    assert cloned.named_steps["estimator"].get_params(deep=False)["fit_intercept"] is True
    assert cloned.named_steps["estimator"].get_params(deep=False)["positive"] is False
    assert not hasattr(first.named_steps["estimator"], "coef_")
    params = first.named_steps["estimator"].get_params(deep=False)
    assert {key: params[key] for key in EXPECTED_LINEAR_PARAMS} == EXPECTED_LINEAR_PARAMS


def test_fit_predict_and_evaluate_use_synthetic_fold_only_and_preserve_index():
    X_train, y_train, X_validation, y_validation = _synthetic_fold_fixture(0.0)
    X_before, y_before = X_train.copy(deep=True), y_train.copy(deep=True)
    pipeline = fit_linear_regression_cv(X_train, y_train)
    fitted_scaler = pipeline.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"]
    scaler_mean = fitted_scaler.mean_.copy()
    result = predict_linear_regression_cv_with_diagnostics(pipeline, X_validation)
    assert result["raw_prediction"].index.equals(X_validation.index)
    assert result["clipped_prediction"].index.equals(X_validation.index)
    assert len(result["raw_prediction"]) == len(X_validation)
    assert np.isfinite(result["raw_prediction"]).all()
    assert (result["clipped_prediction"] >= 0).all()
    np.testing.assert_array_equal(result["clipped_prediction"], np.maximum(0, result["raw_prediction"]))
    assert result["diagnostics"]["n_samples"] == len(X_validation)
    assert result["diagnostics"]["negative_prediction_pct"] == result["diagnostics"]["negative_prediction_count"] / len(X_validation) * 100
    evaluation = evaluate_linear_regression_cv_fold(y_validation, result["raw_prediction"], result["clipped_prediction"], split="synthetic_validation")
    changed_validation_target = y_validation + 10000.0
    repeat_prediction = predict_linear_regression_cv_with_diagnostics(pipeline, X_validation)
    pd.testing.assert_series_equal(result["raw_prediction"], repeat_prediction["raw_prediction"])
    changed_evaluation = evaluate_linear_regression_cv_fold(changed_validation_target, repeat_prediction["raw_prediction"], repeat_prediction["clipped_prediction"], split="synthetic_validation")
    assert not changed_validation_target.equals(y_validation)
    assert changed_evaluation["n_samples"] == len(y_validation)
    assert evaluation["n_samples"] == len(X_validation)
    assert set(evaluation["clipped_metrics"]) >= {"mae", "rmse", "r2", "r2_status"}
    np.testing.assert_array_equal(fitted_scaler.mean_, scaler_mean)
    pd.testing.assert_frame_equal(X_train, X_before)
    pd.testing.assert_series_equal(y_train, y_before)


def test_fit_creates_independent_preprocessing_state_for_each_fold():
    X_a, y_a, _, _ = _synthetic_fold_fixture(0.0)
    X_b, y_b, _, _ = _synthetic_fold_fixture(1.5, unseen_validation=False)
    model_a, model_b = fit_linear_regression_cv(X_a, y_a), fit_linear_regression_cv(X_b, y_b)
    scaler_a = model_a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"]
    scaler_b = model_b.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["numerical"]
    assert model_a is not model_b
    assert model_a.named_steps["preprocessing"] is not model_b.named_steps["preprocessing"]
    assert not np.shares_memory(scaler_a.mean_, scaler_b.mean_)
    assert not np.allclose(scaler_a.mean_, scaler_b.mean_)
    cloned = clone(model_a)
    assert not hasattr(cloned.named_steps["estimator"], "coef_")


def test_predict_rejects_unfitted_and_invalid_schema():
    X_train, _, X_validation, _ = _synthetic_fold_fixture(0.0)
    with pytest.raises((ValueError, AttributeError)):
        predict_linear_regression_cv_with_diagnostics(build_linear_regression_cv_pipeline(), X_validation)
    model = fit_linear_regression_cv(X_train, _synthetic_fold_fixture(0.0)[1])
    with pytest.raises(ValueError):
        predict_linear_regression_cv_with_diagnostics(model, X_validation.assign(cnt=1))


@pytest.mark.parametrize("bad_target", [
    pd.Series([1.0, 2.0]),
    pd.Series([-1.0] * 8),
    pd.Series([np.nan] * 8),
])
def test_fit_rejects_misaligned_negative_or_nonfinite_target(bad_target):
    X_train, _, _, _ = _synthetic_fold_fixture(0.0)
    candidate = bad_target.copy(deep=True)
    if len(candidate) == len(X_train):
        candidate.index = X_train.index
    with pytest.raises((ValueError, TypeError)):
        fit_linear_regression_cv(X_train, candidate)


def test_clipping_diagnostics_keep_raw_values_and_use_max_rule(monkeypatch):
    X_train, y_train, X_validation, _ = _synthetic_fold_fixture(0.0)
    model = fit_linear_regression_cv(X_train, y_train)
    raw = np.array([-3.25, 2.5, -0.1], dtype=float)
    monkeypatch.setattr(model, "predict", lambda X: raw.copy())
    result = predict_linear_regression_cv_with_diagnostics(model, X_validation)
    np.testing.assert_array_equal(result["raw_prediction"].to_numpy(), raw)
    np.testing.assert_array_equal(result["clipped_prediction"].to_numpy(), [0.0, 2.5, 0.0])
    assert result["diagnostics"]["negative_prediction_count"] == 2
    assert result["diagnostics"]["changed_prediction_count"] == 2


def test_evaluate_checks_metrics_alignment_clipping_and_split_scope():
    idx = pd.Index([4, 8, 12], name="row")
    y = pd.Series([1.0, 2.0, 3.0], index=idx)
    raw = pd.Series([-1.0, 1.5, 4.0], index=idx)
    clipped = pd.Series([0.0, 1.5, 4.0], index=idx)
    result = evaluate_linear_regression_cv_fold(y, raw, clipped, split="fold_validation")
    assert result["raw_metrics"]["mae"] == pytest.approx(np.mean([2.0, 0.5, 1.0]))
    assert result["clipped_metrics"]["mae"] == pytest.approx(np.mean([1.0, 0.5, 1.0]))
    with pytest.raises(ValueError, match="Index"):
        evaluate_linear_regression_cv_fold(y, raw.set_axis([5, 8, 12]), clipped, split="fold_validation")
    with pytest.raises(ValueError, match="max"):
        evaluate_linear_regression_cv_fold(y, raw, pd.Series([0.0, 1.5, 4.1], index=idx), split="fold_validation")
    for split in ("train", "validation", "outer_validation", "test"):
        with pytest.raises(ValueError):
            evaluate_linear_regression_cv_fold(y, raw, clipped, split=split)


def test_evaluate_preserves_undefined_r2_as_null_with_reason():
    idx = pd.Index([1], name="row")
    y = pd.Series([2.0], index=idx)
    prediction = pd.Series([1.0], index=idx)
    result = evaluate_linear_regression_cv_fold(y, prediction, prediction, split="synthetic_validation")
    assert result["clipped_metrics"]["r2"] is None
    assert "undefined" in result["clipped_metrics"]["r2_status"]


def test_synthetic_readiness_artifacts_are_strict_and_keep_academic_acceptance_false(tmp_path):
    artifacts = run_synthetic_pipeline_checks(tmp_path)
    assert (artifacts["checks"].status == "PASS").all()
    report = json.loads((tmp_path / "cv_pipeline_report.json").read_text(encoding="utf-8"))
    handoff = json.loads((tmp_path / "step7c2_handoff.json").read_text(encoding="utf-8"))
    assert report["synthetic_pipeline_validation_completed"] is True
    assert report["research_cv_executed"] is False
    assert report["test_evaluated"] is False
    assert report["academic_acceptance"] is False
    assert handoff["ready_for_retrospective_linear_cv"] is True
    assert handoff["ready_for_operational_forecast"] is False
    assert handoff["existing_step7b_ready_for_ml_cv"] is False
    for path in tmp_path.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert set(pd.read_csv(tmp_path / "cv_pipeline_synthetic_feature_names.csv").feature_scope) == {"synthetic_only"}


def test_default_entrypoint_does_not_load_data_or_run_synthetic_work(monkeypatch, capsys):
    called = False

    def unexpected_run():
        nonlocal called
        called = True

    monkeypatch.setattr("src.linear_regression_cv.run_synthetic_pipeline_checks", unexpected_run)
    assert main([]) == 0
    assert called is False
    assert "no research data loaded" in capsys.readouterr().out

