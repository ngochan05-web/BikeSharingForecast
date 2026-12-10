import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.cv_feature_engineering import CV_RAW_FEATURES, CV_CANDIDATE_FEATURES
from src.gradient_boosting_cv import (
    REFERENCE_PARAMS, SEARCH_SPACE, build_gradient_boosting_cv_pipeline,
    evaluate_gradient_boosting_cv, fit_gradient_boosting_cv,
    generate_candidate_proposal, predict_gradient_boosting_cv_with_diagnostics,
    validate_gradient_boosting_cv_parameters,
)


def _raw(index, *, months=(1, 2), weather=(1, 2), temp_scale=1.0):
    n = len(index)
    return pd.DataFrame({
        "season": np.resize([1, 2, 3, 4], n), "mnth": np.resize(months, n),
        "hr": np.arange(n) % 24, "holiday": np.arange(n) % 2,
        "weekday": np.arange(n) % 7, "workingday": np.arange(n) % 2,
        "weathersit": np.resize(weather, n), "temp": np.linspace(0, temp_scale, n),
        "atemp": np.linspace(.1, temp_scale + .1, n), "hum": np.linspace(.2, .8, n),
        "windspeed": np.linspace(.05, .3, n),
    }, index=index).loc[:, CV_RAW_FEATURES]


def test_factory_reference_configuration_and_cloneability():
    first = build_gradient_boosting_cv_pipeline(); second = build_gradient_boosting_cv_pipeline()
    assert isinstance(first, Pipeline) and first is not second
    assert isinstance(first.named_steps["regressor"], GradientBoostingRegressor)
    assert first.named_steps["regressor"].get_params(deep=False)["random_state"] == 42
    assert first.named_steps["regressor"].get_params(deep=False)["criterion"] == "deprecated"
    assert clone(first) is not first
    with pytest.raises(Exception):
        check_is_fitted(first)


def test_reference_has_expected_parameters_and_no_unsupported_arguments():
    assert REFERENCE_PARAMS == {"loss": "squared_error", "learning_rate": .1, "n_estimators": 100,
        "subsample": 1., "max_depth": 3, "min_samples_split": 2, "min_samples_leaf": 1,
        "max_features": None, "random_state": 42, "n_iter_no_change": None}
    assert "criterion" not in REFERENCE_PARAMS and "n_jobs" not in REFERENCE_PARAMS
    assert "warm_start" not in REFERENCE_PARAMS


def test_parameter_validation_rejects_unapproved_or_invalid_parameters():
    with pytest.raises(ValueError):
        validate_gradient_boosting_cv_parameters({"n_jobs": 2})
    with pytest.raises(ValueError):
        validate_gradient_boosting_cv_parameters({"criterion": "friedman_mse"})
    with pytest.raises(ValueError):
        validate_gradient_boosting_cv_parameters({"n_estimators": 0})


def test_search_space_cardinality_and_candidate_proposal_are_deterministic():
    import math
    assert math.prod(len(v) for v in SEARCH_SPACE.values()) == 1944
    one, hash1 = generate_candidate_proposal(); two, hash2 = generate_candidate_proposal()
    assert len(one) == 30 and one == two and hash1 == hash2
    assert one[0]["candidate_role"] == "reference"
    assert one[0]["configuration"]["n_estimators"] == 100
    assert len({r["configuration_fingerprint"] for r in one}) == 30
    assert all(r["configuration"]["random_state"] == 42 for r in one)


def test_fit_and_predict_are_synthetic_fold_local_and_preserve_index():
    train_index = pd.Index([2, 5, 9, 14, 21, 29, 38, 50], name="row")
    valid_index = pd.Index([101, 107, 119], name="row")
    X = _raw(train_index, months=(1, 2)); y = pd.Series(np.arange(8.) * 3 + 2, index=train_index)
    Xv = _raw(valid_index, months=(12,), weather=(4,), temp_scale=8)
    model = fit_gradient_boosting_cv(X, y, estimator_params={"n_estimators": 5, "max_depth": 2})
    result = predict_gradient_boosting_cv_with_diagnostics(model, Xv)
    assert result["raw_prediction"].index.equals(valid_index)
    assert result["clipped_prediction"].index.equals(valid_index)
    assert len(result["raw_prediction"]) == len(Xv)
    assert np.isfinite(result["raw_prediction"]).all()
    assert (result["clipped_prediction"] >= 0).all()
    enc = model.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"]
    assert 12 not in enc.categories_[1] and 4 not in enc.categories_[4]
    mat = model.named_steps["preprocessing"].transform(Xv)
    assert mat.shape[0] == len(Xv) and mat.shape[1] == len(model.named_steps["preprocessing"].get_feature_names_out())
    assert model.named_steps["regressor"].n_estimators_ == 5


def test_different_folds_have_independent_encoder_and_dimensions():
    idx_a = pd.Index(range(8)); idx_b = pd.Index(range(20, 28))
    Xa = _raw(idx_a, months=(1,), weather=(1,), temp_scale=1)
    Xb = _raw(idx_b, months=(1, 4, 8), weather=(1, 2, 3), temp_scale=4)
    ya = pd.Series(np.arange(8.) + 1, index=idx_a); yb = pd.Series(np.arange(8.) * 4 + 1, index=idx_b)
    a = fit_gradient_boosting_cv(Xa, ya, estimator_params={"n_estimators": 3})
    b = fit_gradient_boosting_cv(Xb, yb, estimator_params={"n_estimators": 3})
    names_a = a.named_steps["preprocessing"].get_feature_names_out()
    names_b = b.named_steps["preprocessing"].get_feature_names_out()
    assert len(names_a) != len(names_b)
    assert a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"] is not b.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"]
    assert not np.array_equal(a.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"].categories_[1],
                              b.named_steps["preprocessing"].named_steps["preprocessor"].named_transformers_["categorical"].categories_[1])


def test_prediction_does_not_refit_or_mutate_validation():
    index = pd.Index(range(8)); X = _raw(index); y = pd.Series(np.arange(8.) + 4, index=index)
    model = fit_gradient_boosting_cv(X, y, estimator_params={"n_estimators": 4})
    Xv = _raw(pd.Index([30, 31, 32])); before = Xv.copy(deep=True)
    reg = model.named_steps["regressor"]; trees = reg.estimators_
    predict_gradient_boosting_cv_with_diagnostics(model, Xv)
    assert Xv.equals(before) and reg.estimators_ is trees


def test_unfitted_pipeline_schema_and_target_errors_are_rejected():
    X = _raw(pd.Index(range(5))); y = pd.Series(range(5), index=X.index)
    with pytest.raises(Exception):
        predict_gradient_boosting_cv_with_diagnostics(build_gradient_boosting_cv_pipeline(), X)
    with pytest.raises(ValueError):
        fit_gradient_boosting_cv(X.drop(columns="hum"), y)
    with pytest.raises(ValueError):
        fit_gradient_boosting_cv(X.assign(cnt=y), y)
    with pytest.raises(ValueError):
        fit_gradient_boosting_cv(X, pd.Series(range(5), index=range(10, 15)))
    bad = y.copy(); bad.iloc[0] = -1
    with pytest.raises(ValueError):
        fit_gradient_boosting_cv(X, bad)


def test_evaluate_clipping_metrics_and_scope_contract():
    index = pd.Index([5, 8, 12]); y = pd.Series([1., 2., 3.], index=index)
    raw = pd.Series([-1., 2.5, 4.], index=index); clipped = pd.Series([0., 2.5, 4.], index=index)
    result = evaluate_gradient_boosting_cv(y, raw, clipped, scope="synthetic_validation")
    assert result["raw_metrics"]["mae"] == pytest.approx(7 / 6)
    assert result["clipped_metrics"]["mae"] == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        evaluate_gradient_boosting_cv(y, raw, clipped, scope="test")
    with pytest.raises(ValueError):
        evaluate_gradient_boosting_cv(y, raw, pd.Series([1, 2, 4], index=index), scope="fold_validation")
    with pytest.raises(ValueError):
        evaluate_gradient_boosting_cv(y, raw, clipped.reset_index(drop=True), scope="fold_validation")


def test_default_import_style_entrypoint_does_not_run_synthetic(monkeypatch, capsys):
    from src import gradient_boosting_cv as module
    monkeypatch.setattr(module, "run_synthetic_preparation", lambda: pytest.fail("unexpected execution"))
    module.main([])
    assert "no research data loaded" in capsys.readouterr().out
