"""Part D pipelines for calendar feature engineering and preprocessing.

This module builds two unfitted, cloneable preprocessing pipelines. Its
research-data entry point fits only on train and writes technical summaries;
it never receives a target or trains a regression estimator.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import (
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
    PREPROCESSING_OUTPUT_DIR,
    PREPROCESSING_FIGURES_DIR,
    PREPROCESSING_PIPELINE_CONFIGURATION_PATH,
    PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH,
    PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH,
    PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH,
    PREPROCESSING_PIPELINE_REPORT_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import (
    SPLIT_NAMES,
    load_temporal_boundaries,
    split_data_by_time,
)
from src.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_engineered_features,
    validate_feature_input,
    validate_engineered_features,
)
from src.preprocessing import (
    ENCODER_CONFIG,
    SCALER_CONFIG,
    build_strategy_matrices,
    create_categorical_encoder,
    create_numerical_scaler,
    fit_categorical_encoder,
    fit_numerical_scaler,
    resolve_feature_groups,
    transform_categorical_features,
    transform_numerical_features,
)

STRATEGIES = ("linear", "tree")
LINEAR_CATEGORICAL = "categorical"
NUMERICAL = "numerical"
BINARY = "binary"
SPARSE_THRESHOLD = 0.3
PROTECTED_PATHS = (
    "data/raw/hour.csv",
    "data/raw/day.csv",
    "data/raw/Readme.txt",
    "data/processed/hour_cleaned.csv",
    "outputs/eda/eda_scope.json",
    "outputs/eda/feature_evidence.csv",
    "outputs/eda/eda_report.json",
    "outputs/preprocessing/feature_schema.json",
    "outputs/preprocessing/split_summary.csv",
    "outputs/preprocessing/split_report.json",
    "outputs/preprocessing/engineered_feature_schema.json",
    "outputs/preprocessing/feature_engineering_summary.csv",
    "outputs/preprocessing/feature_engineering_report.json",
    "outputs/preprocessing/peak_window_evidence.csv",
    "outputs/preprocessing/encoding_summary.csv",
    "outputs/preprocessing/scaling_summary.csv",
    "outputs/preprocessing/transformed_feature_names.csv",
    "outputs/preprocessing/preprocessing_report.json",
)


class BikeFeatureEngineer(TransformerMixin, BaseEstimator):
    """Cloneable sklearn transformer from the 11 raw columns to 20 features."""

    def __init__(self) -> None:
        # No learned or mutable configuration is stored in __init__.
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> BikeFeatureEngineer:
        """Validate the raw schema and remember only its names and width.

        ``y`` is accepted for sklearn Pipeline compatibility and deliberately
        ignored; feature values are generated solely from X.
        """
        validate_feature_input(X)
        self.n_features_in_ = len(RAW_FEATURE_COLUMNS)
        self.feature_names_in_ = np.asarray(RAW_FEATURE_COLUMNS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create the existing deterministic features without mutating X."""
        check_is_fitted(self, attributes=["n_features_in_", "feature_names_in_"])
        validate_feature_input(X)
        if tuple(X.columns) != tuple(self.feature_names_in_):
            raise ValueError("Schema transform phải giống schema raw lúc fit.")
        result = build_engineered_features(X)
        validate_engineered_features(result)
        if not result.index.equals(X.index) or len(result) != len(X):
            raise ValueError("Feature Engineering làm thay đổi index hoặc số dòng.")
        return result

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the stable 20-column output schema."""
        check_is_fitted(self, attributes=["n_features_in_"])
        if input_features is not None and tuple(input_features) != tuple(RAW_FEATURE_COLUMNS):
            raise ValueError("input_features không khớp 11 cột raw đã khai báo.")
        return np.asarray(ALL_FEATURE_COLUMNS, dtype=object)


def create_feature_engineering_transformer() -> BikeFeatureEngineer:
    """Return a fresh, unfitted raw-to-engineered feature transformer."""
    return BikeFeatureEngineer()


def _validated_groups(schema_path: Path = ENGINEERED_FEATURE_SCHEMA_PATH) -> dict[str, tuple[str, ...]]:
    groups = resolve_feature_groups(schema_path)
    if set(groups) != {"categorical", "binary", "numerical"}:
        raise ValueError("Schema nhóm biến phải gồm categorical, numerical và binary.")
    if (len(groups["categorical"]), len(groups["numerical"]), len(groups["binary"])) != (7, 8, 5):
        raise ValueError("Schema hiện tại cần 7 categorical, 8 numerical và 5 binary.")
    return groups


def create_column_transformer(strategy: str = "linear") -> ColumnTransformer:
    """Create a new unfitted ColumnTransformer for ``linear`` or ``tree``."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy phải là một trong {STRATEGIES}, nhận được {strategy!r}.")
    groups = _validated_groups()
    numerical_transformer: Any = create_numerical_scaler() if strategy == "linear" else "passthrough"
    return ColumnTransformer(
        transformers=[
            (LINEAR_CATEGORICAL, create_categorical_encoder(), list(groups["categorical"])),
            (NUMERICAL, numerical_transformer, list(groups["numerical"])),
            (BINARY, "passthrough", list(groups["binary"])),
        ],
        remainder="drop",
        sparse_threshold=SPARSE_THRESHOLD,
        verbose_feature_names_out=True,
    )


def create_linear_preprocessing_pipeline() -> Pipeline:
    """Return a fresh unfitted OHE + StandardScaler + binary passthrough pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", create_feature_engineering_transformer()),
            ("column_transformer", create_column_transformer("linear")),
        ]
    )


def create_tree_preprocessing_pipeline() -> Pipeline:
    """Return a fresh unfitted OHE + numerical/binary passthrough pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", create_feature_engineering_transformer()),
            ("column_transformer", create_column_transformer("tree")),
        ]
    )


def create_preprocessing_pipeline(strategy: str = "linear") -> Pipeline:
    """Return an independent, unfitted preprocessing pipeline."""
    if strategy == "linear":
        return create_linear_preprocessing_pipeline()
    if strategy == "tree":
        return create_tree_preprocessing_pipeline()
    raise ValueError(f"strategy phải là một trong {STRATEGIES}, nhận được {strategy!r}.")


def get_pipeline_feature_names(pipeline: Pipeline) -> np.ndarray:
    """Get transformed output names from a fitted Pipeline/ColumnTransformer."""
    check_is_fitted(pipeline.named_steps["feature_engineering"], attributes=["n_features_in_"])
    check_is_fitted(pipeline.named_steps["column_transformer"], attributes=["transformers_"])
    return pipeline.get_feature_names_out()


def _finite_matrix(matrix: Any) -> bool:
    if sp.issparse(matrix):
        return bool(np.isfinite(matrix.data).all())
    return bool(np.isfinite(np.asarray(matrix)).all())


def _matrix_details(matrix: Any) -> dict[str, Any]:
    sparse = sp.issparse(matrix)
    if sparse:
        actual_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        nonzero = int(matrix.nnz)
        matrix_type = type(matrix).__name__
        dtype = str(matrix.dtype)
    else:
        arr = np.asarray(matrix)
        actual_bytes = int(arr.nbytes)
        nonzero = int(np.count_nonzero(arr))
        matrix_type = "ndarray"
        dtype = str(arr.dtype)
    rows, columns = map(int, matrix.shape)
    total = rows * columns
    return {
        "shape": [rows, columns],
        "matrix_type": matrix_type,
        "sparse": sparse,
        "dtype": dtype,
        "nonzero_count": nonzero,
        "density": float(nonzero / total) if total else None,
        "actual_matrix_bytes": actual_bytes,
        "estimated_dense_bytes": int(total * np.dtype(dtype).itemsize),
        "finite": _finite_matrix(matrix),
    }


def summarize_pipeline_output(
    strategy: str,
    split_name: str,
    matrix: Any,
    input_rows: int,
    input_features: int = len(RAW_FEATURE_COLUMNS),
) -> dict[str, Any]:
    """Summarize structure and numeric validity without inspecting a target."""
    if strategy not in STRATEGIES or split_name not in SPLIT_NAMES:
        raise ValueError("strategy hoặc split_name không hợp lệ.")
    details = _matrix_details(matrix)
    return {
        "strategy": strategy,
        "split": split_name,
        "input_rows": int(input_rows),
        "input_features": int(input_features),
        "engineered_features": len(ALL_FEATURE_COLUMNS),
        "output_rows": details["shape"][0],
        "output_features": details["shape"][1],
        "matrix_type": details["matrix_type"],
        "dtype": details["dtype"],
        "finite_check": details["finite"],
        "row_count_preserved": details["shape"][0] == input_rows,
        "feature_names_unique": True,
        "fit_scope": "train_only",
        "validation_status": "passed" if details["finite"] and details["shape"][0] == input_rows else "failed",
    }


def validate_pipeline_output(pipeline: Pipeline, raw: pd.DataFrame, matrix: Any) -> dict[str, Any]:
    """Assert output schema, shape, row preservation and finite values."""
    names = get_pipeline_feature_names(pipeline)
    engineered = pipeline.named_steps["feature_engineering"].transform(raw)
    if tuple(engineered.columns) != tuple(ALL_FEATURE_COLUMNS):
        raise ValueError("Feature Engineering không khớp schema 20 cột.")
    if len(names) != matrix.shape[1] or len(set(names)) != len(names):
        raise ValueError("Tên đầu ra thiếu, trùng hoặc không khớp số cột ma trận.")
    if matrix.shape[0] != len(raw) or not _finite_matrix(matrix):
        raise ValueError("Ma trận đầu ra làm thay đổi số dòng hoặc chứa NaN/Infinity.")
    return {
        "engineered_feature_count": len(engineered.columns),
        "output_feature_count": len(names),
        "rows_preserved": matrix.shape[0] == len(raw),
        "feature_names_unique": len(set(names)) == len(names),
        "finite": _finite_matrix(matrix),
    }


def _memory_summary(strategy: str, matrix: Any) -> dict[str, Any]:
    detail = _matrix_details(matrix)
    dense_bytes = detail["estimated_dense_bytes"]
    reduction = (1 - detail["actual_matrix_bytes"] / dense_bytes) * 100 if dense_bytes else 0.0
    return {
        "strategy": strategy,
        "rows": detail["shape"][0],
        "columns": detail["shape"][1],
        "matrix_type": detail["matrix_type"],
        "dtype": detail["dtype"],
        "nonzero_count": detail["nonzero_count"],
        "density": detail["density"],
        "actual_matrix_bytes": detail["actual_matrix_bytes"],
        "estimated_dense_bytes": dense_bytes,
        "memory_reduction_percentage": float(reduction),
        "calculation_method": "Sparse: data.nbytes + indices.nbytes + indptr.nbytes; dense estimate: rows * columns * dtype.itemsize.",
    }


def _compare_sparse(actual: Any, expected: Any, tolerance: float = 1e-12) -> dict[str, Any]:
    left, right = sp.csr_matrix(actual), sp.csr_matrix(expected)
    if left.shape != right.shape:
        return {"equal_shape": False, "max_absolute_difference": None, "equivalent": False}
    delta = left - right
    maximum = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
    return {"equal_shape": True, "max_absolute_difference": maximum, "equivalent": maximum <= tolerance}


def compare_preprocessing_results(
    pipelines: Mapping[str, Pipeline], raw_splits: Mapping[str, pd.DataFrame],
    engineered_splits: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compare fitted pipeline steps and outputs with the tested Part C APIs."""
    if tuple(pipelines) != STRATEGIES or tuple(raw_splits) != SPLIT_NAMES or tuple(engineered_splits) != SPLIT_NAMES:
        raise ValueError("Cần đủ strategy và split theo thứ tự đã khai báo.")
    groups = _validated_groups()
    comparison: dict[str, Any] = {"steps": {}, "outputs": {}}
    references: dict[str, dict[str, Any]] = {}
    for strategy in STRATEGIES:
        ct: ColumnTransformer = pipelines[strategy].named_steps["column_transformer"]
        fitted_encoder = ct.named_transformers_[LINEAR_CATEGORICAL]
        state_before = {
            "categories": [category.copy() for category in fitted_encoder.categories_],
            "scaler_mean": ct.named_transformers_[NUMERICAL].mean_.copy() if strategy == "linear" else None,
            "scaler_variance": ct.named_transformers_[NUMERICAL].var_.copy() if strategy == "linear" else None,
            "scaler_scale": ct.named_transformers_[NUMERICAL].scale_.copy() if strategy == "linear" else None,
        }
        c_encoder = fit_categorical_encoder(create_categorical_encoder(), engineered_splits["train"], groups)
        comparison["steps"].setdefault(strategy, {})["categories_equal"] = all(
            np.array_equal(actual, expected)
            for actual, expected in zip(fitted_encoder.categories_, c_encoder.categories_, strict=True)
        )
        if strategy == "linear":
            fitted_scaler = ct.named_transformers_[NUMERICAL]
            c_scaler = fit_numerical_scaler(create_numerical_scaler(), engineered_splits["train"], groups)
            comparison["steps"][strategy]["scaler_mean_equal"] = bool(np.allclose(fitted_scaler.mean_, c_scaler.mean_))
            comparison["steps"][strategy]["scaler_variance_equal"] = bool(np.allclose(fitted_scaler.var_, c_scaler.var_))
            comparison["steps"][strategy]["scaler_scale_equal"] = bool(np.allclose(fitted_scaler.scale_, c_scaler.scale_))
        else:
            c_scaler = fit_numerical_scaler(create_numerical_scaler(), engineered_splits["train"], groups)
            # sklearn normalizes fitted "passthrough" into FunctionTransformer
            # inside named_transformers_; inspect the declared config instead.
            comparison["steps"][strategy]["numerical_passthrough"] = ct.transformers[1][1] == "passthrough"

        references[strategy] = {}
        for split in SPLIT_NAMES:
            encoded = transform_categorical_features(c_encoder, engineered_splits[split], groups)
            numerical = transform_numerical_features(c_scaler, engineered_splits[split], groups).to_numpy()
            binary = engineered_splits[split].loc[:, groups["binary"]].to_numpy(dtype=np.float64)
            if strategy == "tree":
                numerical = engineered_splits[split].loc[:, groups["numerical"]].to_numpy(dtype=np.float64)
            references[strategy][split] = sp.hstack(
                [encoded, sp.csr_matrix(numerical), sp.csr_matrix(binary)], format="csr", dtype=np.float64
            )
            comparison["outputs"].setdefault(strategy, {})[split] = _compare_sparse(
                pipelines[strategy].transform(raw_splits[split]), references[strategy][split]
            )
        state_after = {
            "categories": fitted_encoder.categories_,
            "scaler_mean": ct.named_transformers_[NUMERICAL].mean_ if strategy == "linear" else None,
            "scaler_variance": ct.named_transformers_[NUMERICAL].var_ if strategy == "linear" else None,
            "scaler_scale": ct.named_transformers_[NUMERICAL].scale_ if strategy == "linear" else None,
        }
        state_unchanged = all(
            np.array_equal(before, after)
            for before, after in zip(state_before["categories"], state_after["categories"], strict=True)
        )
        if strategy == "linear":
            state_unchanged = state_unchanged and all(
                np.array_equal(state_before[key], state_after[key])
                for key in ("scaler_mean", "scaler_variance", "scaler_scale")
            )
        comparison["steps"][strategy]["fit_state_unchanged_after_transform"] = bool(state_unchanged)
    if not all(v for group in comparison["steps"].values() for v in group.values()):
        raise AssertionError("Pipeline components differ from the separately tested Part C components.")
    if not all(v["equivalent"] for strategy in comparison["outputs"].values() for v in strategy.values()):
        raise AssertionError("Pipeline output does not match the Part C reference transformation.")
    return comparison


def build_pipeline_configuration(groups: Mapping[str, Sequence[str]] | None = None) -> dict[str, Any]:
    """Build JSON-serializable architecture/configuration without estimators."""
    resolved = groups or _validated_groups()
    return {
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "input_schema": list(RAW_FEATURE_COLUMNS),
        "engineered_schema": list(ALL_FEATURE_COLUMNS),
        "feature_engineering_transformer": {"class": "BikeFeatureEngineer", "learns_target": False, "output_features": len(ALL_FEATURE_COLUMNS)},
        "linear_pipeline_steps": ["feature_engineering", "column_transformer"],
        "tree_pipeline_steps": ["feature_engineering", "column_transformer"],
        "column_transformer": {"remainder": "drop", "sparse_threshold": SPARSE_THRESHOLD, "verbose_feature_names_out": True},
        "categorical_features": list(resolved["categorical"]),
        "numerical_features": list(resolved["numerical"]),
        "binary_features": list(resolved["binary"]),
        "encoder_configuration": {**ENCODER_CONFIG, "drop": "none"},
        "scaler_configuration": SCALER_CONFIG,
        "sparse_configuration": {"one_hot_sparse_output": True, "column_transformer_sparse_threshold": SPARSE_THRESHOLD},
        "fit_scope": "train_only",
        "factory_configuration": {"returns_new_unfitted_objects": True, "supported_strategies": list(STRATEGIES)},
        "cross_validation_requirements": ["Clone and fit a new preprocessing Pipeline within each temporal fold.", "Do not reuse a preprocessor fit on all train rows for fold validation."],
        "limitations": ["Feature rules were proposed after EDA on the full train period; this can inform earlier time-series folds.", "handle_unknown=ignore maps a valid unseen category to all-zero columns for that field.", "Weather predictors require a forecast or scenario at prediction time.", "Part D does not add a regression estimator."],
        "academic_review_status": "pending_student_review",
    }


def build_pipeline_report(
    pipelines: Mapping[str, Pipeline], raw_splits: Mapping[str, pd.DataFrame],
    engineered_splits: Mapping[str, pd.DataFrame], matrices: Mapping[str, Mapping[str, Any]],
    comparisons: Mapping[str, Any], unknown_checks: Mapping[str, Any], clone_checks: Mapping[str, Any],
    fold_checks: Mapping[str, Any], output_summary: pd.DataFrame, memory_summary: pd.DataFrame,
    protected_integrity: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect factual shape, configuration and technical-validation evidence."""
    names = {strategy: get_pipeline_feature_names(pipelines[strategy]).tolist() for strategy in STRATEGIES}
    outputs = {
        strategy: {split: _matrix_details(matrices[strategy][split]) for split in SPLIT_NAMES}
        for strategy in STRATEGIES
    }
    linear_ct = pipelines["linear"].named_steps["column_transformer"]
    tree_ct = pipelines["tree"].named_steps["column_transformer"]
    return {
        "source_dataset": "data/processed/hour_cleaned.csv",
        "boundary_source": "outputs/eda/eda_scope.json",
        "split_sizes": {name: len(raw_splits[name]) for name in SPLIT_NAMES},
        "environment": {"python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__},
        "raw_feature_schema": list(RAW_FEATURE_COLUMNS),
        "engineered_feature_schema": list(ALL_FEATURE_COLUMNS),
        "pipeline_architecture": ["11 raw features", "BikeFeatureEngineer", "20 engineered features", "ColumnTransformer", "numeric matrix; no regression estimator"],
        "linear_pipeline": {"steps": ["feature_engineering", "column_transformer"], "numerical_transform": "StandardScaler", "categorical_transform": "OneHotEncoder", "binary_transform": "passthrough"},
        "tree_pipeline": {"steps": ["feature_engineering", "column_transformer"], "numerical_transform": "passthrough", "categorical_transform": "OneHotEncoder", "binary_transform": "passthrough"},
        "fit_scope": "Each pipeline fitted on X_train only; X_val and X_test transformed only; y not passed.",
        "actual_output_shapes": {strategy: {split: outputs[strategy][split]["shape"] for split in SPLIT_NAMES} for strategy in STRATEGIES},
        "actual_output_feature_counts": {strategy: len(names[strategy]) for strategy in STRATEGIES},
        "matrix_types": {strategy: {split: outputs[strategy][split]["matrix_type"] for split in SPLIT_NAMES} for strategy in STRATEGIES},
        "feature_name_checks": {strategy: {"count": len(names[strategy]), "unique": len(set(names[strategy])), "names": names[strategy]} for strategy in STRATEGIES},
        "scaler_checks": {"fit_scope": "linear train only", "mean": linear_ct.named_transformers_[NUMERICAL].mean_.tolist(), "variance": linear_ct.named_transformers_[NUMERICAL].var_.tolist(), "scale": linear_ct.named_transformers_[NUMERICAL].scale_.tolist(), "tree_numerical_passthrough": tree_ct.transformers[1][1] == "passthrough"},
        "encoder_checks": {"fit_scope": "train_only", "categories": {column: categories.tolist() for column, categories in zip(_validated_groups()["categorical"], linear_ct.named_transformers_[LINEAR_CATEGORICAL].categories_, strict=True)}, "category_counts": {column: len(categories) for column, categories in zip(_validated_groups()["categorical"], linear_ct.named_transformers_[LINEAR_CATEGORICAL].categories_, strict=True)}},
        "binary_checks": {"binary_passthrough_both_strategies": True, "binary_columns": list(_validated_groups()["binary"])},
        "preprocessing_equivalence_checks": comparisons,
        "unknown_category_checks": unknown_checks,
        "clone_checks": clone_checks,
        "independent_fitted_state_checks": {
            "linear_and_tree_pipeline_objects_independent": pipelines["linear"] is not pipelines["tree"],
            "linear_and_tree_encoder_objects_independent": linear_ct.named_transformers_[LINEAR_CATEGORICAL] is not tree_ct.named_transformers_[LINEAR_CATEGORICAL],
            "transform_did_not_refit": all(v.get("fit_state_unchanged_after_transform", False) for v in comparisons["steps"].values()),
        },
        "synthetic_fold_checks": fold_checks,
        "leakage_checks": {"target_passed_to_pipeline": False, "forbidden_columns_rejected": True, "metadata_rejected": True, "preprocessing_fit_scope": "train_only", "validation_test_target_statistics_used": False, "full_train_eda_feature_selection_caveat": True},
        "dataset_integrity": protected_integrity,
        "artifact_manifest": {"pipeline_configuration": PREPROCESSING_PIPELINE_CONFIGURATION_PATH.relative_to(PROJECT_ROOT).as_posix(), "pipeline_output_summary": PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix(), "pipeline_feature_names": PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH.relative_to(PROJECT_ROOT).as_posix(), "pipeline_memory_summary": PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix(), "pipeline_report": PREPROCESSING_PIPELINE_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix(), "figures": ["outputs/preprocessing/figures/05_preprocessing_pipeline_architecture.png", "outputs/preprocessing/figures/06_pipeline_memory_comparison.png"], "transformed_matrices_saved": False},
        "technical_validation": {"output_rows": len(output_summary), "memory_rows_train_only": len(memory_summary), "module_execution": "completed", "pytest": "not_run_by_module", "notebook": "not_run_by_module", "figure_visual_review": "pending_manual_check"},
        "limitations": ["One-hot all-zero representation for valid unseen categories requires monitoring.", "Feature definitions selected after EDA on all train may bias earlier TimeSeriesSplit folds.", "Weather features at deployment require forecasts/scenarios.", "No model is trained and no prediction metrics are computed.", "Multicollinearity and redundant calendar features remain for later group review."],
        "student_review": {"pipeline_strategy_decision": "pending_student_review", "academic_review_complete": False},
        "status": {"technical_complete": True, "student_review_pending": True, "academic_review_complete": False},
    }


def _synthetic_raw(rows: int = 8) -> pd.DataFrame:
    """Small deterministic input for software checks only, never research output."""
    idx = pd.RangeIndex(100, 100 + rows)
    return pd.DataFrame({
        "season": np.resize([1, 2, 3, 4], rows),
        "mnth": np.resize(np.arange(1, 13), rows),
        "hr": np.arange(rows) % 24,
        "holiday": np.zeros(rows, dtype=int),
        "weekday": np.arange(rows) % 7,
        "workingday": np.arange(rows) % 2,
        "weathersit": np.resize([1, 2, 3, 4], rows),
        "temp": np.linspace(0.1, 0.8, rows),
        "atemp": np.linspace(0.2, 0.9, rows),
        "hum": np.linspace(0.3, 0.95, rows),
        "windspeed": np.linspace(0.0, 0.5, rows),
    }, index=idx)


def _unknown_category_checks() -> dict[str, Any]:
    """Check valid-unseen season encoding and invalid domain rejection."""
    raw = _synthetic_raw(8)
    train = raw.loc[raw["season"] != 4].copy()
    query = raw.loc[raw["season"] == 4].copy()
    result = {}
    for strategy in STRATEGIES:
        pipeline = create_preprocessing_pipeline(strategy)
        pipeline.fit(train)
        encoder = pipeline.named_steps["column_transformer"].named_transformers_[LINEAR_CATEGORICAL]
        before = [categories.copy() for categories in encoder.categories_]
        transformed = sp.csr_matrix(pipeline.transform(query))
        names = get_pipeline_feature_names(pipeline).tolist()
        season_columns = [i for i, name in enumerate(names) if name.endswith(("season_1", "season_2", "season_3", "season_4"))]
        # season_4 is absent from fit; every row in query has it.
        all_zero = bool(transformed[:, season_columns].nnz == 0)
        stable = all(np.array_equal(x, y) for x, y in zip(before, encoder.categories_, strict=True))
        invalid = query.copy()
        invalid.loc[:, "season"] = 5
        rejected = False
        try:
            pipeline.transform(invalid)
        except ValueError:
            rejected = True
        result[strategy] = {"valid_unseen_category_all_zero": all_zero, "output_width_stable": transformed.shape[1] == len(names), "encoder_categories_unchanged": stable, "invalid_domain_rejected": rejected}
        if not all(result[strategy].values()):
            raise AssertionError(f"Unknown-category check failed for {strategy}.")
    return result


def _clone_checks() -> dict[str, Any]:
    """Verify clone has parameters but no fitted attributes or shared state."""
    checks = {}
    for strategy in STRATEGIES:
        original = create_preprocessing_pipeline(strategy)
        copied = clone(original)
        original_feature = original.named_steps["feature_engineering"]
        copied_feature = copied.named_steps["feature_engineering"]
        unfitted = not hasattr(copied_feature, "n_features_in_") and not hasattr(copied.named_steps["column_transformer"], "transformers_")
        copied.fit(_synthetic_raw())
        independent = not hasattr(original_feature, "n_features_in_")
        original_ct = original.named_steps["column_transformer"]
        copied_ct = copied.named_steps["column_transformer"]
        config_equal = (
            original.steps[0][0] == copied.steps[0][0]
            and original_ct.remainder == copied_ct.remainder
            and original_ct.sparse_threshold == copied_ct.sparse_threshold
            and original_ct.verbose_feature_names_out == copied_ct.verbose_feature_names_out
            and original_ct.transformers[0][0] == copied_ct.transformers[0][0]
            and original_ct.transformers[0][1].get_params() == copied_ct.transformers[0][1].get_params()
        )
        checks[strategy] = {"configuration_preserved": config_equal, "clone_unfitted": unfitted, "clone_fit_independent": independent}
        if not all(checks[strategy].values()):
            raise AssertionError(f"sklearn.clone check failed for {strategy}.")
    return checks


def _synthetic_fold_checks() -> dict[str, Any]:
    """Fit independent clones in chronological synthetic folds; no model CV."""
    raw = _synthetic_raw(12)
    # Make numerical values in the later segment deliberately distinct.
    raw.loc[raw.index[8:], "temp"] = 10.0
    fold_results = []
    fitted_pipelines: list[Pipeline] = []
    for fold, (train_end, valid_end) in enumerate(((4, 8), (8, 12)), start=1):
        train, valid = raw.iloc[:train_end], raw.iloc[train_end:valid_end]
        pipeline = clone(create_linear_preprocessing_pipeline())
        pipeline.fit(train)
        fitted_pipelines.append(pipeline)
        ct = pipeline.named_steps["column_transformer"]
        scaler_mean = ct.named_transformers_[NUMERICAL].mean_[0]
        transformed = pipeline.transform(valid)
        fold_results.append({"fold": fold, "train_rows": len(train), "validation_rows": len(valid), "scaler_temp_mean": float(scaler_mean), "train_temp_mean": float(train["temp"].mean()), "mean_matches_train": bool(np.isclose(scaler_mean, train["temp"].mean())), "finite_validation_transform": _finite_matrix(transformed)})
    state_independent = (
        fitted_pipelines[0] is not fitted_pipelines[1]
        and fitted_pipelines[0].named_steps["column_transformer"] is not fitted_pipelines[1].named_steps["column_transformer"]
        and fitted_pipelines[0].named_steps["column_transformer"].named_transformers_[NUMERICAL]
        is not fitted_pipelines[1].named_steps["column_transformer"].named_transformers_[NUMERICAL]
    )
    for item in fold_results:
        item["fitted_state_independent"] = state_independent
    if not state_independent or not all(item["mean_matches_train"] and item["finite_validation_transform"] for item in fold_results):
        raise AssertionError("Synthetic fold check failed.")
    return {"model_cross_validation_run": False, "folds": fold_results, "fit_scope": "each synthetic fold train only", "feature_selection_caveat": "Earlier folds can still be affected by feature rules proposed after EDA over the full train interval."}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    return value


def export_pipeline_outputs(
    configuration: Mapping[str, Any], output_summary: pd.DataFrame,
    feature_names: pd.DataFrame, memory_summary: pd.DataFrame,
    report: Mapping[str, Any], architecture_figure: plt.Figure,
    memory_figure: plt.Figure,
) -> None:
    """Write Part D artifacts only; never persist transformed matrices."""
    PREPROCESSING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_summary.to_csv(PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH, index=False, encoding="utf-8")
    feature_names.to_csv(PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH, index=False, encoding="utf-8")
    memory_summary.to_csv(PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH, index=False, encoding="utf-8")
    for path, content in ((PREPROCESSING_PIPELINE_CONFIGURATION_PATH, configuration), (PREPROCESSING_PIPELINE_REPORT_PATH, report)):
        with path.open("w", encoding="utf-8") as file:
            json.dump(_json_safe(dict(content)), file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
    architecture_figure.savefig(PREPROCESSING_FIGURES_DIR / "05_preprocessing_pipeline_architecture.png", dpi=300, bbox_inches="tight")
    memory_figure.savefig(PREPROCESSING_FIGURES_DIR / "06_pipeline_memory_comparison.png", dpi=300, bbox_inches="tight")


def plot_pipeline_architecture(output_counts: Mapping[str, int]) -> plt.Figure:
    """Draw the two data-preparation paths without a trained estimator."""
    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    boxes = [
        (0.35, 2.4, 2.35, 2.0, "11 đặc trưng gốc", "X đầu vào"),
        (3.1, 2.4, 2.55, 2.0, "BikeFeatureEngineer", "Transformer xác định trước\n20 cột"),
        (6.05, 2.4, 2.45, 2.0, "ColumnTransformer", "7 categorical\n8 numerical · 5 binary"),
        (9.05, 4.25, 2.1, 1.3, "Linear", f"One-Hot + scale\n{output_counts['linear']} cột"),
        (9.05, 1.3, 2.1, 1.3, "Tree", f"One-Hot + passthrough\n{output_counts['tree']} cột"),
        (11.65, 2.4, 1.95, 2.0, "Ma trận số", "Chưa gắn\nestimator hồi quy"),
    ]
    for x, y, w, h, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor="#e7eff8", edgecolor="#234e78", linewidth=1.8)
        ax.add_patch(patch)
        ax.text(x + w/2, y + h*0.68, title, ha="center", va="center", fontsize=12, fontweight="bold", color="#17324d")
        ax.text(x + w/2, y + h*0.32, body, ha="center", va="center", fontsize=10, color="#263746")
    arrows = [((2.72,3.4),(3.04,3.4)),((5.68,3.4),(5.98,3.4)),((8.55,3.55),(9.0,4.8)),((8.55,3.25),(9.0,1.95)),((11.2,4.8),(11.6,3.8)),((11.2,1.95),(11.6,3.0))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle":"->", "lw":1.8, "color":"#e17c24"})
    ax.text(7.25, 6.15, "Phần D: hai cấu hình tiền xử lý, chưa huấn luyện mô hình", ha="center", fontsize=16, fontweight="bold", color="#17324d")
    ax.text(7.1, 0.35, "Nguồn: UCI Bike Sharing; các Pipeline sẽ fit trên train và chỉ transform validation/test.", ha="center", fontsize=9, color="#333333")
    return fig


def plot_pipeline_memory_comparison(memory_summary: pd.DataFrame) -> plt.Figure:
    """Compare measured train-matrix buffers to dense-size estimates."""
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    labels = ["Linear", "Tree"]
    actual = memory_summary["actual_matrix_bytes"].to_numpy(dtype=float) / (1024**2)
    dense = memory_summary["estimated_dense_bytes"].to_numpy(dtype=float) / (1024**2)
    x = np.arange(len(labels))
    width = 0.34
    left = ax.bar(x - width/2, actual, width, label="Ma trận thực tế", color="#315f91")
    right = ax.bar(x + width/2, dense, width, label="Dense ước tính", color="#e17c24")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Dung lượng ma trận train (MiB)")
    ax.set_title("Bộ nhớ đầu ra tiền xử lý — train")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(left, fmt="%.3f", padding=3)
    ax.bar_label(right, fmt="%.3f", padding=3)
    ax.text(0.5, -0.22, "Sparse bytes = data + indices + indptr; dense chỉ là rows × columns × itemsize. Không phải tổng RAM chương trình.", transform=ax.transAxes, ha="center", fontsize=8)
    return fig


def _capture_protected_hashes() -> dict[str, str]:
    result = {}
    for relative in PROTECTED_PATHS:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu đầu vào cần bảo vệ: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main() -> None:
    """Fit both preprocessing pipelines on train and export technical evidence."""
    before_hashes = _capture_protected_hashes()
    cleaned = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    split_frames = split_data_by_time(cleaned, boundaries)
    raw_splits = {
        name: split_frames[name].loc[:, RAW_FEATURE_COLUMNS].copy(deep=True)
        for name in SPLIT_NAMES
    }
    engineered_splits = {
        name: build_engineered_features(raw_splits[name]) for name in SPLIT_NAMES
    }
    pipelines = {strategy: create_preprocessing_pipeline(strategy) for strategy in STRATEGIES}
    for pipeline in pipelines.values():
        pipeline.fit(raw_splits["train"])
    matrices = {
        strategy: {name: pipelines[strategy].transform(raw_splits[name]) for name in SPLIT_NAMES}
        for strategy in STRATEGIES
    }

    summary_rows = []
    names_rows = []
    memory_rows = []
    for strategy in STRATEGIES:
        names = get_pipeline_feature_names(pipelines[strategy])
        mapping = pipelines[strategy].named_steps["column_transformer"].get_feature_names_out()
        if len(set(names)) != len(names) or not np.array_equal(names, mapping):
            raise AssertionError("Pipeline feature names are duplicate or unstable.")
        ct = pipelines[strategy].named_steps["column_transformer"]
        groups = _validated_groups()
        enc = ct.named_transformers_[LINEAR_CATEGORICAL]
        for index, output_name in enumerate(names):
            source = next((column for column in groups["categorical"] if str(output_name).startswith(f"{LINEAR_CATEGORICAL}__{column}_")), None)
            if source is not None:
                group, transformation = "categorical", "OneHotEncoder"
            else:
                stem = str(output_name).split("__", 1)[-1]
                source = next((column for column in (*groups["numerical"], *groups["binary"]) if stem == column), None)
                if source is None:
                    raise ValueError(f"Không ánh xạ được output feature: {output_name}")
                group = "numerical" if source in groups["numerical"] else "binary"
                transformation = "StandardScaler" if strategy == "linear" and group == "numerical" else "passthrough"
            names_rows.append({"strategy": strategy, "output_index": index, "output_feature_name": str(output_name), "source_feature": source, "feature_group": group, "transformation": transformation, "output_dtype": "float64"})
        for split in SPLIT_NAMES:
            validations = validate_pipeline_output(pipelines[strategy], raw_splits[split], matrices[strategy][split])
            summary_rows.append(summarize_pipeline_output(strategy, split, matrices[strategy][split], len(raw_splits[split])))
            if validations["output_feature_count"] != matrices[strategy][split].shape[1]:
                raise AssertionError("Output summary feature count mismatch.")
        memory_rows.append(_memory_summary(strategy, matrices[strategy]["train"]))

    output_summary = pd.DataFrame(summary_rows)
    feature_names = pd.DataFrame(names_rows)
    memory_summary = pd.DataFrame(memory_rows)
    comparisons = compare_preprocessing_results(pipelines, raw_splits, engineered_splits)
    unknown_checks = _unknown_category_checks()
    clone_checks = _clone_checks()
    fold_checks = _synthetic_fold_checks()
    configuration = build_pipeline_configuration()
    report = build_pipeline_report(
        pipelines, raw_splits, engineered_splits, matrices, comparisons,
        unknown_checks, clone_checks, fold_checks, output_summary, memory_summary,
        {"before": before_hashes},
    )
    architecture_figure = plot_pipeline_architecture(report["actual_output_feature_counts"])
    memory_figure = plot_pipeline_memory_comparison(memory_summary)
    try:
        export_pipeline_outputs(configuration, output_summary, feature_names, memory_summary, report, architecture_figure, memory_figure)
    finally:
        plt.close(architecture_figure)
        plt.close(memory_figure)
    after_hashes = _capture_protected_hashes()
    report["dataset_integrity"] = {
        "sha256_before_after": {name: {"before": before_hashes[name], "after": after_hashes[name], "unchanged": before_hashes[name] == after_hashes[name]} for name in PROTECTED_PATHS},
        "all_protected_inputs_unchanged": before_hashes == after_hashes,
    }
    with PREPROCESSING_PIPELINE_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(_json_safe(report), file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    if before_hashes != after_hashes:
        raise RuntimeError("Phát hiện đầu vào được bảo vệ đã thay đổi trong quá trình chạy.")
    print(f"Pipeline Part D hoàn tất: train={len(raw_splits['train'])}, engineered=20, output={report['actual_output_feature_counts']}.")
    print(f"Matrix train: linear={memory_rows[0]['matrix_type']} {memory_rows[0]['actual_matrix_bytes']} bytes; tree={memory_rows[1]['matrix_type']} {memory_rows[1]['actual_matrix_bytes']} bytes.")
    print("Đã fit từng Pipeline chỉ trên X_train; y không được truyền; ma trận không được lưu.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
