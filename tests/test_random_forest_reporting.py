"""Synthetic checks for Random Forest report builders; never fit research data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.random_forest_reporting import (
    build_feature_importance_frames,
    build_generalization_comparison,
    build_tree_statistics,
    create_random_forest_figures,
    map_transformed_feature_name,
    merge_student_observations,
)


@pytest.fixture
def feature_schema():
    return {
        "all_feature_columns": [
            "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
            "temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos", "month_sin",
            "month_cos", "is_weekend", "is_rush_hour", "is_nonworking_peak", "day_period",
            "hour_workingday",
        ],
        "categorical_features": ["season", "mnth", "hr", "weekday", "weathersit", "day_period", "hour_workingday"],
        "binary_features": ["holiday", "workingday", "is_weekend", "is_rush_hour", "is_nonworking_peak"],
        "numerical_features": ["temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos", "month_sin", "month_cos"],
    }


def test_feature_name_mapping_handles_underscores_without_ambiguous_splitting(feature_schema):
    groups = {key: feature_schema[f"{key}_features"] for key in ("categorical", "binary", "numerical")}
    assert map_transformed_feature_name("categorical__hour_workingday_h08_w1", groups) == ("hour_workingday", "categorical")
    assert map_transformed_feature_name("categorical__day_period_evening", groups) == ("day_period", "categorical")
    assert map_transformed_feature_name("binary__is_nonworking_peak", groups) == ("is_nonworking_peak", "binary")
    assert map_transformed_feature_name("numerical__month_cos", groups) == ("month_cos", "numerical")
    with pytest.raises(ValueError, match="không thuộc schema"):
        map_transformed_feature_name("categorical__not_a_feature_level", groups)


def test_grouped_importance_counts_every_transformed_output_once(feature_schema):
    names = []
    for feature in feature_schema["categorical_features"]:
        names.append(f"categorical__{feature}_level_with_under_score")
    names.extend(f"binary__{feature}" for feature in feature_schema["binary_features"])
    names.extend(f"numerical__{feature}" for feature in feature_schema["numerical_features"])
    values = np.full(len(names), 1.0 / len(names), dtype=float)
    detailed, grouped = build_feature_importance_frames(names, values, feature_schema, feature_schema["all_feature_columns"][:11])
    assert len(detailed) == 20
    assert len(grouped) == 20
    assert grouped["transformed_column_count"].sum() == len(names)
    assert grouped["engineered_feature_name"].is_unique
    assert grouped["total_importance"].sum() == pytest.approx(1.0)
    assert detailed["rank"].tolist() == list(range(1, 21))
    assert detailed["cumulative_importance_pct"].iloc[-1] == pytest.approx(100.0)
    assert set(grouped["feature_origin"]) == {"original", "engineered"}


def test_feature_importance_rejects_invalid_sum(feature_schema):
    names = ["numerical__temp", "numerical__atemp"]
    with pytest.raises(ValueError, match="importance"):
        build_feature_importance_frames(names, np.array([0.2, 0.2]), feature_schema, feature_schema["all_feature_columns"][:11])


def test_tree_statistics_match_fitted_tree_objects():
    def tree(depth, nodes, leaves):
        return SimpleNamespace(tree_=SimpleNamespace(max_depth=depth, node_count=nodes, n_leaves=leaves))
    estimator = SimpleNamespace(estimators_=[tree(2, 5, 3), tree(4, 9, 5), tree(3, 7, 4)])
    result = build_tree_statistics(estimator)
    assert result["tree_index"].tolist() == [0, 1, 2]
    assert result["max_depth"].min() == 2
    assert result["max_depth"].mean() == pytest.approx(3.0)
    assert result["max_depth"].max() == 4
    assert result["leaf_count"].sum() == 12


def test_generalization_comparison_uses_clipped_metrics_and_no_threshold():
    rows = []
    for model, train, val in (("Random Forest", (2.0, 3.0, 0.8), (8.0, 10.0, 0.5)),
                              ("Linear Regression", (4.0, 6.0, 0.7), (7.0, 9.0, 0.6))):
        for split, metrics in (("train", train), ("validation", val)):
            rows.append({"model_name": model, "split": split, "prediction_type": "clipped", "mae": metrics[0], "rmse": metrics[1], "r2": metrics[2]})
            rows.append({"model_name": model, "split": split, "prediction_type": "raw", "mae": 999.0, "rmse": 999.0, "r2": -999.0})
    output = build_generalization_comparison(pd.DataFrame(rows))
    rf = output.loc[output.model_name == "Random Forest"].iloc[0]
    assert rf["mae_gap"] == 6.0
    assert rf["rmse_gap"] == 7.0
    assert rf["r2_gap"] == pytest.approx(0.3)
    assert rf["validation_train_mae_ratio"] == 4.0


def test_observation_regeneration_preserves_student_text_and_status(tmp_path):
    target = tmp_path / "observations.csv"
    generated = pd.DataFrame([{"observation_id": "RF-O01", "topic": "example", "evidence": "new"}])
    first = merge_student_observations(generated, target)
    first["student_observation"] = "nhóm tự ghi"
    first["student_status"] = "reviewed_by_group"
    first.to_csv(target, index=False)
    second = merge_student_observations(generated.assign(evidence="updated"), target)
    assert second.loc[0, "evidence"] == "updated"
    assert second.loc[0, "student_observation"] == "nhóm tự ghi"
    assert second.loc[0, "student_status"] == "reviewed_by_group"


def test_all_report_figures_generate_from_synthetic_frames(tmp_path):
    rows = []
    for model, base in (("Random Forest", 2.0), ("Linear Regression", 3.0)):
        for split, delta in (("train", 0.0), ("validation", 4.0)):
            for kind, offset in (("raw", 0.2), ("clipped", 0.0)):
                rows.append({"model_name": model, "split": split, "prediction_type": kind, "mae": base + delta + offset, "rmse": base + delta + 1.0 + offset, "r2": 0.8 - delta * 0.05})
    metrics = pd.DataFrame(rows)
    baseline = pd.DataFrame([
        {"split": "validation", "reference_baseline": name, "reference_mae": mae}
        for name, mae in (("Global Mean", 20.0), ("Hourly Mean", 15.0), ("Hour × Workingday Mean", 12.0))
    ])
    times = pd.date_range("2012-03-16", periods=30, freq="h")
    predictions = pd.DataFrame({
        "timestamp": times,
        "actual": np.arange(30, dtype=float) + 20,
        "clipped_prediction": np.arange(30, dtype=float) + 19,
        "linear_regression_prediction": np.arange(30, dtype=float) + 18,
        "hourly_mean_prediction": np.arange(30, dtype=float) + 17,
    })
    detailed = pd.DataFrame({
        "transformed_feature_name": [f"feature_{i}" for i in range(20)],
        "importance": np.full(20, 0.05),
        "importance_pct": np.full(20, 5.0),
    })
    grouped = pd.DataFrame({
        "engineered_feature_name": [f"candidate_{i}" for i in range(20)],
        "feature_origin": ["original"] * 11 + ["engineered"] * 9,
        "total_importance": np.full(20, 0.05),
        "importance_pct": np.full(20, 5.0),
    })
    trees = pd.DataFrame({"max_depth": [2, 3, 4], "node_count": [5, 7, 9], "leaf_count": [3, 4, 5]})
    diagnostics = pd.DataFrame([
        {"split": "train", "negative_prediction_count": 0, "negative_prediction_pct": 0.0, "changed_prediction_count": 0},
        {"split": "validation", "negative_prediction_count": 0, "negative_prediction_pct": 0.0, "changed_prediction_count": 0},
    ])
    paths = create_random_forest_figures(
        metrics=metrics,
        baseline_comparison=baseline,
        validation_predictions=predictions,
        importances=detailed,
        grouped_importances=grouped,
        tree_statistics=trees,
        figures_dir=tmp_path,
        validation_start=pd.Timestamp("2012-03-16"),
        diagnostics=diagnostics,
    )
    assert len(paths) == 10
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
