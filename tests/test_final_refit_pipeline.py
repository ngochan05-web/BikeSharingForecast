import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.final_refit_pipeline import (
    METHOD_IDS,
    SyntheticExecutionLedger,
    build_final_method,
    build_final_random_forest_pipeline,
    create_synthetic_authorization,
    fit_final_method,
    verify_preconditions,
    validate_method_inputs,
)


def test_locked_factory_is_fresh_unfitted_and_cloneable():
    context = verify_preconditions()
    first = build_final_random_forest_pipeline(context)
    second = build_final_random_forest_pipeline(context)
    assert isinstance(first, Pipeline)
    assert first is not second
    assert clone(first) is not first
    with pytest.raises(Exception):
        check_is_fitted(first)
    assert first.named_steps["regressor"].get_params()["n_estimators"] == 100
    assert first.named_steps["regressor"].get_params()["random_state"] == 42
    assert first.named_steps["regressor"].get_params()["n_jobs"] == 2


def test_only_four_locked_methods_are_available():
    context = verify_preconditions()
    assert tuple(METHOD_IDS) == ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference")
    for name in METHOD_IDS[:3]:
        assert build_final_method(name, context) is not build_final_method(name, context)
    with pytest.raises(ValueError):
        build_final_method("gradient_boosting", context)


def test_research_authorization_cannot_be_enabled():
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    auth["research_execution_authorized"] = True
    from src.final_refit_pipeline import validate_synthetic_authorization
    with pytest.raises(PermissionError):
        validate_synthetic_authorization(auth, "fit", "global_mean", context)


def test_synthetic_budget_cannot_be_expanded_and_no_retry_is_allowed():
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    auth["budgets"]["fit_calls"] = 5
    from src.final_refit_pipeline import canonical_fingerprint, validate_synthetic_authorization
    payload = {key: value for key, value in auth.items() if key != "authorization_fingerprint"}
    auth["authorization_fingerprint"] = canonical_fingerprint(payload)
    with pytest.raises(PermissionError):
        validate_synthetic_authorization(auth, "fit", "global_mean", context)
    auth = create_synthetic_authorization(context)
    ledger = SyntheticExecutionLedger(auth)
    attempt = ledger.begin("fit", "global_mean")
    ledger.finish(attempt, success=False, detail="synthetic injected error")
    with pytest.raises(PermissionError):
        ledger.begin("fit", "global_mean")
    assert ledger.failed_attempts == 1


def test_synthetic_fit_requires_aligned_valid_inputs_and_does_not_mutate():
    from src.final_evaluation_synthetic import make_synthetic_provider
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    ledger = SyntheticExecutionLedger(auth)
    X, y, metadata = make_synthetic_provider().development()
    before = X.copy(deep=True)
    estimator, details = fit_final_method("global_mean", X, y, metadata, auth=auth, ledger=ledger, context=context)
    assert details["fit_scope"] == "synthetic_development_only"
    assert X.equals(before)
    assert ledger.physical_fit_calls == 1
    bad = metadata.copy()
    bad.index = bad.index + 1
    with pytest.raises(ValueError):
        validate_method_inputs(X, bad, y)


def test_target_and_metadata_columns_are_rejected_as_features():
    from src.final_evaluation_synthetic import make_synthetic_provider
    from src.final_refit_pipeline import assert_no_test_target_columns
    X, _, _ = make_synthetic_provider().development()
    with pytest.raises(ValueError):
        assert_no_test_target_columns(X.assign(cnt=0))
    with pytest.raises(ValueError):
        validate_method_inputs(X.assign(timestamp=pd.Timestamp("2024-01-01")), make_synthetic_provider().development()[2])

