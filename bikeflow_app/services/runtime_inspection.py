"""Read fitted model attributes only; never transform, predict, or mutate."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


IMPORTANCE_RTOL = 1e-10
IMPORTANCE_ATOL = 1e-10


def _walk_fitted_components(value: Any, path: str = "pipeline") -> list[tuple[str, Any]]:
    found = [(path, value)]
    if isinstance(value, Pipeline):
        for name, step in value.steps:
            found.extend(_walk_fitted_components(step, f"{path}.{name}"))
    elif isinstance(value, ColumnTransformer):
        for name, transformer, _columns in getattr(value, "transformers_", value.transformers):
            if transformer not in ("drop", "passthrough"):
                found.extend(_walk_fitted_components(transformer, f"{path}.{name}"))
    return found


def inspect_fitted_pipeline(
    model: Any,
    *,
    canonical_contract: dict[str, Any],
    configuration_lock: dict[str, Any],
    model_sidecar: dict[str, Any],
    transformed_feature_names: list[str],
    transformed_source_features: list[str],
    transformed_importance: list[float],
    parent_importance: dict[str, float],
) -> dict[str, Any]:
    """Return JSON-safe structure/diagnostics and fail on contract mismatches."""
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected fitted sklearn Pipeline; got {type(model).__module__}.{type(model).__qualname__}.")
    components = _walk_fitted_components(model)
    forests = [(path, obj) for path, obj in components if isinstance(obj, RandomForestRegressor)]
    if len(forests) != 1:
        raise ValueError(f"Expected exactly one RandomForestRegressor; found {len(forests)}.")
    forest_path, forest = forests[0]
    expected_config = configuration_lock["estimator_configuration"]
    actual_config = forest.get_params(deep=False)
    config_diff = {key: {"expected": value, "actual": actual_config.get(key)}
                   for key, value in expected_config.items() if key != "estimator" and actual_config.get(key) != value}
    if config_diff:
        raise ValueError(f"Runtime Random Forest configuration differs from locked configuration: {config_diff}.")

    if not hasattr(forest, "estimators_") or not hasattr(forest, "feature_importances_"):
        raise ValueError("RandomForestRegressor does not expose expected fitted attributes.")
    trees = list(forest.estimators_)
    if len(trees) != int(expected_config["n_estimators"]):
        raise ValueError("Fitted tree count differs from the locked n_estimators.")
    importance = np.asarray(forest.feature_importances_, dtype=np.float64)
    if importance.ndim != 1 or not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError("Runtime feature importance must be a finite, nonnegative vector.")
    if not math.isclose(float(importance.sum()), 1.0, rel_tol=IMPORTANCE_RTOL, abs_tol=IMPORTANCE_ATOL):
        raise ValueError("Runtime feature importance does not sum to one within the saved tolerance.")
    depths = [int(tree.tree_.max_depth) for tree in trees]
    node_counts = [int(tree.tree_.node_count) for tree in trees]
    leaf_counts = [int(np.count_nonzero(tree.tree_.children_left == -1)) for tree in trees]

    engineers = [(path, obj) for path, obj in components if type(obj).__name__ == "CVFeatureEngineer"]
    if len(engineers) != 1:
        raise ValueError(f"Expected one fitted CVFeatureEngineer; found {len(engineers)}.")
    engineer_path, engineer = engineers[0]
    raw_expected = canonical_contract["input_schema"]["required_order"]
    raw_runtime = [str(x) for x in getattr(engineer, "feature_names_in_", [])]
    if raw_runtime != raw_expected or getattr(engineer, "n_features_in_", None) != len(raw_expected):
        raise ValueError("Runtime feature engineer raw schema differs from canonical 11-feature input.")
    parent_expected = canonical_contract["feature_engineering_schema"]["ordered_features"]
    # get_feature_names_out reads fitted schema metadata only; it does not transform data.
    parent_runtime = [str(x) for x in engineer.get_feature_names_out(raw_expected)]
    if parent_runtime != parent_expected:
        raise ValueError("Runtime parent feature names/order differ from canonical 18-feature schema.")

    transformers = [(path, obj) for path, obj in components if isinstance(obj, ColumnTransformer)]
    if len(transformers) != 1:
        raise ValueError(f"Expected one fitted ColumnTransformer; found {len(transformers)}.")
    transformer_path, column_transformer = transformers[0]
    if not hasattr(column_transformer, "transformers_"):
        raise ValueError("ColumnTransformer is not fitted.")
    encoder_matches = [(name, obj) for name, obj in column_transformer.named_transformers_.items()
                       if isinstance(obj, OneHotEncoder)]
    if len(encoder_matches) != 1:
        raise ValueError("Fitted ColumnTransformer must contain one OneHotEncoder.")
    encoder_name, encoder = encoder_matches[0]
    categories = {str(name): [str(x) for x in values] for name, values in zip(encoder.feature_names_in_, encoder.categories_)}
    saved_categories = model_sidecar["fitted_state"]["encoder_categories"]
    if categories != saved_categories:
        raise ValueError("Runtime encoder categories do not match the saved refit sidecar.")
    if encoder.handle_unknown != "ignore" or encoder.drop is not None:
        raise ValueError("Runtime OneHotEncoder policy differs from the confirmed contract.")
    if bool(getattr(column_transformer, "sparse_output_", False)) is not True:
        raise ValueError("Runtime ColumnTransformer sparse-output metadata is not true.")

    schema = canonical_contract["feature_engineering_schema"]
    expected_groups = {
        "categorical": schema["groups"]["categorical"],
        "numerical": schema["groups"]["numerical"],
        "binary": schema["groups"]["binary"],
    }
    runtime_groups = {name: [str(c) for c in columns]
                      for name, _transformer, columns in column_transformer.transformers_}
    runtime_groups = {key: runtime_groups.get(key, []) for key in expected_groups}
    if runtime_groups != expected_groups:
        raise ValueError("Runtime ColumnTransformer feature groups/order differ from canonical groups.")
    transformed_runtime = [str(x) for x in column_transformer.get_feature_names_out()]
    if transformed_runtime != transformed_feature_names:
        raise ValueError("Runtime transformed feature names/order differ from the saved final-refit artifact.")
    if len(transformed_runtime) != 114 or len(importance) != len(transformed_runtime):
        raise ValueError("Runtime transformed feature/importance count is not 114.")
    if not np.allclose(importance, np.asarray(transformed_importance, dtype=float),
                       rtol=IMPORTANCE_RTOL, atol=IMPORTANCE_ATOL):
        raise ValueError("Runtime transformed feature importance does not match saved diagnostics.")
    if len(transformed_source_features) != len(transformed_runtime):
        raise ValueError("Saved transformed-to-parent feature mapping has the wrong length.")
    grouped: dict[str, float] = {}
    for parent, value in zip(transformed_source_features, importance):
        grouped[parent] = grouped.get(parent, 0.0) + float(value)
    if set(parent_importance) != set(schema["ordered_features"]):
        raise ValueError("Saved parent importance does not cover all 18 parent features.")
    parent_diff = max(abs(grouped.get(parent, 0.0) - parent_importance[parent]) for parent in parent_importance)
    if not np.allclose([grouped.get(parent, 0.0) for parent in parent_importance],
                       [parent_importance[parent] for parent in parent_importance],
                       rtol=IMPORTANCE_RTOL, atol=IMPORTANCE_ATOL):
        raise ValueError("Runtime grouped feature importance does not match saved parent diagnostics.")

    config_values = {key: actual_config.get(key) for key in expected_config if key != "estimator"}
    return {
        "model_id": "random_forest_reference",
        "object_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "pipeline_steps": [{"name": name, "class": f"{type(step).__module__}.{type(step).__qualname__}"}
                           for name, step in model.steps],
        "component_paths": [{"path": path, "class": f"{type(obj).__module__}.{type(obj).__qualname__}"}
                            for path, obj in components],
        "feature_engineering_path": engineer_path,
        "preprocessor_path": transformer_path,
        "estimator_path": forest_path,
        "estimator_class": f"{type(forest).__module__}.{type(forest).__qualname__}",
        "configuration": config_values,
        "fitted_state": {
            "n_estimators": int(forest.n_estimators), "n_estimators_fitted": len(trees),
            "n_features_in": int(forest.n_features_in_), "fitted": True,
        },
        "raw_feature_count": len(raw_runtime), "raw_feature_names": raw_runtime,
        "parent_feature_count": len(parent_runtime), "parent_feature_names": parent_runtime,
        "transformed_feature_count": len(transformed_runtime), "transformed_feature_names": transformed_runtime,
        "preprocessing": {
            "encoder_name": encoder_name, "handle_unknown": encoder.handle_unknown,
            "drop": encoder.drop, "categories": categories, "sparse_output": bool(column_transformer.sparse_output_),
            "transformer_groups": runtime_groups,
        },
        "feature_importance": {
            "count": int(importance.size), "sum": float(importance.sum()),
            "min": float(importance.min()), "max": float(importance.max()),
            "max_absolute_difference_from_saved": float(np.max(np.abs(importance - np.asarray(transformed_importance, dtype=float)))),
            "max_parent_difference_from_saved": float(parent_diff),
            "comparison_tolerance": {"rtol": IMPORTANCE_RTOL, "atol": IMPORTANCE_ATOL},
        },
        "tree_diagnostics": {
            "tree_count": len(trees), "depth_min": min(depths), "depth_median": float(statistics.median(depths)),
            "depth_mean": float(np.mean(depths)), "depth_max": max(depths),
            "node_count_min": min(node_counts), "node_count_mean": float(np.mean(node_counts)), "node_count_max": max(node_counts),
            "leaf_count_min": min(leaf_counts), "leaf_count_mean": float(np.mean(leaf_counts)), "leaf_count_max": max(leaf_counts),
        },
        "model_mutated": False, "predict_called": False, "transform_called": False,
        "fit_called": False, "fit_transform_called": False, "partial_fit_called": False,
    }
