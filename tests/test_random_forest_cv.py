"""Synthetic-only tests for the Random Forest temporal-CV preparation module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.random_forest_cv import (
    CLIPPED_MAE_SCORER,
    REFERENCE_PARAMS,
    TUNING_SPACE,
    build_random_forest_cv_pipeline,
    clipped_mae,
    evaluate_random_forest_cv,
    fit_random_forest_cv,
    generate_tuning_candidates,
    membership_to_positional_splits,
    predict_random_forest_cv_with_diagnostics,
)
from src.data_splitting import FEATURE_ORDER


def make_frame(rows: int = 24, *, start: int = 0, season: int = 1) -> pd.DataFrame:
    idx = pd.Index(np.arange(start, start + rows), name="fixture")
    x = np.arange(rows)
    return pd.DataFrame(
        {
            "season": np.full(rows, season),
            "mnth": x % 12 + 1,
            "hr": x % 24,
            "holiday": (x % 10 == 0).astype(int),
            "weekday": x % 7,
            "workingday": (x % 7 < 5).astype(int),
            "weathersit": x % 3 + 1,
            "temp": np.linspace(0.1, 0.9, rows),
            "atemp": np.linspace(0.15, 0.85, rows),
            "hum": np.linspace(0.2, 0.8, rows),
            "windspeed": np.linspace(0.05, 0.4, rows),
        },
        index=idx,
    ).loc[:, list(FEATURE_ORDER)]


def target_for(X: pd.DataFrame) -> pd.Series:
    return pd.Series(10 + X.hr.to_numpy() * 1.7 + X.temp.to_numpy() * 8, index=X.index, name="cnt")


def test_factory_has_reference_params_is_fresh_and_cloneable() -> None:
    first = build_random_forest_cv_pipeline()
    second = build_random_forest_cv_pipeline()
    assert isinstance(first, Pipeline)
    assert isinstance(first.named_steps["regressor"], RandomForestRegressor)
    assert first is not second
    assert first.named_steps["preprocessing"] is not second.named_steps["preprocessing"]
    params = first.named_steps["regressor"].get_params()
    assert {key: params[key] for key in REFERENCE_PARAMS} == REFERENCE_PARAMS
    cloned_params = clone(first).named_steps["regressor"].get_params()
    assert {key: cloned_params[key] for key in REFERENCE_PARAMS} == REFERENCE_PARAMS
    first.set_params(regressor__n_estimators=7)
    assert first.named_steps["regressor"].n_estimators == 7
    assert not hasattr(first.named_steps["regressor"], "estimators_")


def test_factory_allows_only_valid_search_overrides() -> None:
    pipeline = build_random_forest_cv_pipeline(
        estimator_params={"n_estimators": 3, "max_depth": 4, "min_samples_leaf": 2}
    )
    params = pipeline.named_steps["regressor"].get_params()
    assert (params["n_estimators"], params["max_depth"], params["min_samples_leaf"]) == (3, 4, 2)
    with pytest.raises(ValueError, match="Only tuning parameters"):
        build_random_forest_cv_pipeline(estimator_params={"n_jobs": -1})
    with pytest.raises(ValueError, match="n_estimators"):
        build_random_forest_cv_pipeline(estimator_params={"n_estimators": 0})


def test_fit_predict_unknown_category_clipping_and_metrics_are_synthetic() -> None:
    X_train = make_frame(30, season=1)
    y_train = target_for(X_train)
    X_before, y_before = X_train.copy(deep=True), y_train.copy(deep=True)
    fitted = fit_random_forest_cv(X_train, y_train, estimator_params={"n_estimators": 4})
    X_valid = make_frame(5, start=100, season=4)
    predicted = predict_random_forest_cv_with_diagnostics(fitted, X_valid)
    assert predicted["raw_prediction"].index.equals(X_valid.index)
    assert len(predicted["raw_prediction"]) == len(X_valid)
    assert np.isfinite(predicted["raw_prediction"]).all()
    assert (predicted["clipped_prediction"] >= 0).all()
    assert predicted["diagnostics"]["n_samples"] == len(X_valid)
    assert predicted["diagnostics"]["negative_prediction_count"] == int(
        (predicted["raw_prediction"] < 0).sum()
    )
    pd.testing.assert_frame_equal(X_train, X_before)
    pd.testing.assert_series_equal(y_train, y_before)
    actual = target_for(X_valid)
    result = evaluate_random_forest_cv(
        actual, predicted["raw_prediction"], predicted["clipped_prediction"], split="synthetic_validation"
    )
    assert result["n_samples"] == len(X_valid)
    assert result["clipped_metrics"]["mae"] >= 0


def test_random_state_reproduces_predictions_on_same_synthetic_fold() -> None:
    X = make_frame(24, season=2)
    y = target_for(X)
    first = fit_random_forest_cv(X, y, estimator_params={"n_estimators": 5})
    second = fit_random_forest_cv(X, y, estimator_params={"n_estimators": 5})
    p1 = predict_random_forest_cv_with_diagnostics(first, X)["raw_prediction"]
    p2 = predict_random_forest_cv_with_diagnostics(second, X)["raw_prediction"]
    np.testing.assert_allclose(p1.to_numpy(), p2.to_numpy(), rtol=0.0, atol=1e-12)


def test_fit_rejects_leakage_schema_and_misaligned_or_invalid_targets() -> None:
    X = make_frame(10)
    y = target_for(X)
    with pytest.raises(ValueError):
        fit_random_forest_cv(X.assign(cnt=y), y)
    with pytest.raises(ValueError):
        fit_random_forest_cv(X.iloc[:, ::-1], y)
    with pytest.raises(ValueError):
        fit_random_forest_cv(X, y.set_axis(y.index + 100))
    negative = y.copy()
    negative.iloc[0] = -1
    with pytest.raises(ValueError):
        fit_random_forest_cv(X, negative)
    nonfinite = y.copy()
    nonfinite.iloc[0] = np.inf
    with pytest.raises(ValueError):
        fit_random_forest_cv(X, nonfinite)


def test_predict_clips_negative_raw_values_without_refitting() -> None:
    X = make_frame(16)
    fitted = fit_random_forest_cv(X, target_for(X), estimator_params={"n_estimators": 2})
    tree_state = tuple(fitted.named_steps["regressor"].estimators_)
    fitted.predict = lambda _: np.array([-2.0, 3.0])  # a controlled synthetic prediction boundary
    output = predict_random_forest_cv_with_diagnostics(fitted, X.iloc[:2])
    assert output["raw_prediction"].tolist() == [-2.0, 3.0]
    assert output["clipped_prediction"].tolist() == [0.0, 3.0]
    assert output["diagnostics"]["changed_prediction_count"] == 1
    assert tuple(fitted.named_steps["regressor"].estimators_) == tree_state


def test_evaluate_rejects_misalignment_bad_clipping_and_outer_scopes() -> None:
    y = pd.Series([1.0, 3.0], index=[4, 5])
    raw = pd.Series([-1.0, 2.0], index=[4, 5])
    clipped = pd.Series([0.0, 2.0], index=[4, 5])
    result = evaluate_random_forest_cv(y, raw, clipped)
    assert result["raw_metrics"]["mae"] == 1.5
    assert result["clipped_metrics"]["mae"] == 1.0
    with pytest.raises(ValueError, match="aligned indexes"):
        evaluate_random_forest_cv(y, raw, clipped.set_axis([5, 6]))
    with pytest.raises(ValueError, match=r"max\(raw_prediction, 0\)"):
        evaluate_random_forest_cv(y, raw, pd.Series([1.0, 2.0], index=y.index))
    with pytest.raises(ValueError, match="fold_validation"):
        evaluate_random_forest_cv(y, raw, clipped, split="test")


def test_clipped_mae_scorer_uses_sklearn_negative_sign() -> None:
    assert clipped_mae([2.0, 4.0], [-5.0, 5.0]) == pytest.approx(1.5)
    assert CLIPPED_MAE_SCORER._sign == -1


def test_tuning_candidate_proposal_is_reproducible_unique_and_not_search() -> None:
    a = generate_tuning_candidates(seed=42, budget=20)
    b = generate_tuning_candidates(seed=42, budget=20)
    assert a == b
    assert len(a) == len({tuple(sorted(item.items())) for item in a}) == 20
    assert all(candidate.keys() == TUNING_SPACE.keys() for candidate in a)
    assert len(list(__import__("sklearn.model_selection", fromlist=["ParameterGrid"]).ParameterGrid(TUNING_SPACE))) == 324
    assert {key: REFERENCE_PARAMS[key] for key in TUNING_SPACE} not in a
    with pytest.raises(ValueError, match="fixes the search seed"):
        generate_tuning_candidates(seed=7)


def test_membership_adapter_maps_metadata_only_expanding_folds() -> None:
    times = pd.date_range("2020-01-01", periods=8, freq="h")
    rows = []
    for fold, train_end, val_end in [(1, 4, 6), (2, 6, 8)]:
        rows.extend(
            {"fold_id": f"fold_{fold}", "timestamp": times[i], "row_identifier": i, "split_role": "train"}
            for i in range(train_end)
        )
        rows.extend(
            {"fold_id": f"fold_{fold}", "timestamp": times[i], "row_identifier": i, "split_role": "validation"}
            for i in range(train_end, val_end)
        )
    result = membership_to_positional_splits(pd.DataFrame(rows), range(8))
    assert [(len(train), len(valid)) for train, valid in result] == [(4, 2), (6, 2)]
    assert result[0][0].tolist() == [0, 1, 2, 3]
    assert result[1][0].tolist() == [0, 1, 2, 3, 4, 5]
    broken = pd.DataFrame(rows)
    broken.loc[broken.fold_id == "fold_2", "split_role"] = "validation"
    with pytest.raises(ValueError, match="non-empty train"):
        membership_to_positional_splits(broken, range(8))


def test_synthetic_preparation_writes_strict_json_and_keeps_research_disabled(tmp_path) -> None:
    import json

    from src.random_forest_cv import run_synthetic_checks_and_prepare

    report = run_synthetic_checks_and_prepare(tmp_path)
    assert len(report["synthetic_checks"]) == 32
    assert report["random_forest_cv_preparation_completed"] is True
    assert report["research_fit_performed"] is False
    assert report["research_predict_performed"] is False
    assert report["tuning_started"] is False
    assert report["academic_acceptance"] is False
    handoff = json.loads((tmp_path / "step7d2_handoff.json").read_text(encoding="utf-8"))
    assert handoff["ready_for_retrospective_random_forest_reference_cv"] is True
    assert handoff["research_execution_authorized"] is False
    assert handoff["ready_for_random_forest_tuning"] is False
    assert handoff["academic_acceptance"] is False
    proposal = json.loads((tmp_path / "random_forest_cv_tuning_proposal.json").read_text(encoding="utf-8"))
    assert proposal["total_grid_combinations"] == 324
    assert proposal["full_grid_candidate_fold_fit_count"] == 1620
    assert proposal["expected_candidate_fold_fit_count"] == 100
    assert proposal["tuning_plan_approved"] is False
    assert (tmp_path / "random_forest_cv_synthetic_checks.csv").is_file()
