"""Train-only encoding and scaling utilities for Step 5, Part C.

This module validates the 20-column engineered feature schema, fits an
OneHotEncoder and StandardScaler on train only, and transforms the other
splits without inspecting their targets. It does not train a model or persist
transformed feature matrices or fitted estimators.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import (
    CLEANED_HOUR_DATA_PATH,
    DAY_DATA_PATH,
    EDA_SCOPE_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
    ENCODING_SUMMARY_PATH,
    FEATURE_ENGINEERING_REPORT_PATH,
    FEATURE_ENGINEERING_SUMMARY_PATH,
    FEATURE_EVIDENCE_PATH,
    FEATURE_SCHEMA_PATH,
    HOUR_DATA_PATH,
    PEAK_WINDOW_EVIDENCE_PATH,
    PREPROCESSING_FIGURES_DIR,
    PREPROCESSING_OUTPUT_DIR,
    PREPROCESSING_REPORT_PATH,
    README_DATA_PATH,
    SCALING_SUMMARY_PATH,
    SPLIT_REPORT_PATH,
    SPLIT_SUMMARY_PATH,
    TRANSFORMED_FEATURE_NAMES_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import (
    METADATA_COLUMNS,
    SPLIT_NAMES,
    TARGET_COLUMN,
    load_temporal_boundaries,
    separate_features_target,
    split_data_by_time,
)
from src.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DAY_PERIOD_LABELS,
    FEATURE_ORDER,
    NUMERICAL_FEATURES,
    build_engineered_features,
    validate_engineered_features,
)
from src.eda import configure_plot_style

ENCODER_CONFIG = {
    "handle_unknown": "ignore",
    "drop": None,
    "dtype": "float64",
    "sparse_output": True,
}
SCALER_CONFIG = {"with_mean": True, "with_std": True}
STRATEGY_NAMES = ("linear", "tree")
FORBIDDEN_COLUMNS = (
    "cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"
)
EXPECTED_DOMAINS: dict[str, set[Any]] = {
    "season": {1, 2, 3, 4},
    "mnth": set(range(1, 13)),
    "hr": set(range(24)),
    "weekday": set(range(7)),
    "weathersit": {1, 2, 3, 4},
    "day_period": set(DAY_PERIOD_LABELS),
    "hour_workingday": {f"h{hour:02d}_w{workingday}" for hour in range(24) for workingday in (0, 1)},
}


def resolve_feature_groups(
    schema_path: Path = ENGINEERED_FEATURE_SCHEMA_PATH,
) -> dict[str, tuple[str, ...]]:
    """Read and validate the disjoint categorical, binary and numeric groups."""
    if not schema_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy engineered feature schema: {schema_path}")
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        groups = {
            "categorical": tuple(schema["categorical_features"]),
            "binary": tuple(schema["binary_features"]),
            "numerical": tuple(schema["numerical_features"]),
        }
        ordered = tuple(schema["feature_order"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("Engineered feature schema thiếu hoặc sai cấu trúc nhóm.") from exc

    flattened = [column for group in groups.values() for column in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError("Các nhóm đặc trưng categorical/binary/numerical bị giao nhau.")
    if set(flattened) != set(ALL_FEATURE_COLUMNS) or set(ordered) != set(ALL_FEATURE_COLUMNS):
        missing = sorted(set(ALL_FEATURE_COLUMNS) - set(flattened))
        extra = sorted(set(flattened) - set(ALL_FEATURE_COLUMNS))
        raise ValueError(f"Nhóm đặc trưng không phủ đúng 20 cột; thiếu={missing}, thừa={extra}.")
    if ordered != ALL_FEATURE_COLUMNS:
        raise ValueError("feature_order không khớp thứ tự 20 cột của Feature Engineering.")
    if len(flattened) != 20:
        raise ValueError(f"Cần đúng 20 đặc trưng, nhận được {len(flattened)}.")
    return groups


def validate_binary_features(features: pd.DataFrame, columns: Sequence[str] = BINARY_FEATURES) -> None:
    """Require binary columns to contain only finite 0/1 values."""
    for column in columns:
        if column not in features:
            raise KeyError(f"Thiếu biến binary: {column}")
        values = features[column]
        if values.isna().any() or not values.isin((0, 1)).all():
            raise ValueError(f"{column} chỉ được chứa giá trị 0 hoặc 1, không thiếu.")


def validate_preprocessing_input(
    features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Validate schema, domains, finite values and leakage controls without mutation."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features phải là pandas DataFrame.")
    if features.empty:
        raise ValueError("features không được rỗng.")
    if tuple(features.columns) != ALL_FEATURE_COLUMNS:
        missing = sorted(set(ALL_FEATURE_COLUMNS) - set(features.columns))
        extra = sorted(set(features.columns) - set(ALL_FEATURE_COLUMNS))
        forbidden = sorted(set(features.columns).intersection(FORBIDDEN_COLUMNS))
        raise ValueError(
            "Schema đầu vào phải đúng 20 đặc trưng theo thứ tự; "
            f"thiếu={missing}, thừa={extra}, cột_cấm={forbidden}."
        )
    if set(features.columns).intersection(FORBIDDEN_COLUMNS):
        raise ValueError("Đầu vào chứa target/leakage/metadata bị cấm.")
    if groups is not None:
        flat_groups = [column for values in groups.values() for column in values]
        if set(flat_groups) != set(ALL_FEATURE_COLUMNS) or len(flat_groups) != len(set(flat_groups)):
            raise ValueError("Các nhóm đầu vào phải phủ 20 cột và không giao nhau.")

    for column in (*NUMERICAL_FEATURES, *BINARY_FEATURES):
        if not pd.api.types.is_numeric_dtype(features[column]):
            raise TypeError(f"{column} phải là biến số.")
        if features[column].isna().any():
            raise ValueError(f"{column} có giá trị thiếu.")
        if not np.isfinite(features[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{column} có NaN hoặc Infinity.")
    validate_binary_features(features)

    for column, allowed in EXPECTED_DOMAINS.items():
        if column not in features:
            raise KeyError(f"Thiếu biến categorical: {column}")
        values = set(features[column].dropna().tolist())
        if features[column].isna().any() or not values.issubset(allowed):
            invalid = sorted(values - allowed, key=str)
            raise ValueError(f"{column} có category sai miền hoặc thiếu: {invalid}.")
    for column in ("season", "mnth", "hr", "weekday", "weathersit"):
        values = features[column].to_numpy(dtype=np.float64)
        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} phải chứa mã nguyên.")


def create_categorical_encoder() -> OneHotEncoder:
    """Return a new, unfitted sparse encoder with unknown-category tolerance."""
    return OneHotEncoder(**ENCODER_CONFIG)


def create_numerical_scaler() -> StandardScaler:
    """Return a new, unfitted StandardScaler for numerical columns only."""
    return StandardScaler(**SCALER_CONFIG)


def fit_categorical_encoder(
    encoder: OneHotEncoder,
    train_features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> OneHotEncoder:
    """Fit the supplied encoder on train categorical columns only."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(train_features, resolved)
    if not isinstance(encoder, OneHotEncoder):
        raise TypeError("encoder phải là sklearn.preprocessing.OneHotEncoder.")
    if encoder.handle_unknown != "ignore" or encoder.drop is not None:
        raise ValueError('Encoder phải dùng handle_unknown="ignore" và drop=None.')
    if not getattr(encoder, "sparse_output", False):
        raise ValueError("Encoder phải dùng sparse_output=True.")
    encoder.fit(train_features.loc[:, resolved["categorical"]])
    return encoder


def transform_categorical_features(
    encoder: OneHotEncoder,
    features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> sp.csr_matrix:
    """Transform known or valid-unseen categories using a fitted train encoder."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(features, resolved)
    check_is_fitted(encoder, attributes=["categories_"])
    transformed = encoder.transform(features.loc[:, resolved["categorical"]])
    matrix = sp.csr_matrix(transformed, dtype=np.float64)
    if matrix.shape[0] != len(features) or not np.isfinite(matrix.data).all():
        raise ValueError("One-Hot output has invalid row count or non-finite values.")
    if not np.isin(matrix.data, (0.0, 1.0)).all():
        raise ValueError("One-Hot output contains values outside {0, 1}.")
    return matrix


def fit_numerical_scaler(
    scaler: StandardScaler,
    train_features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> StandardScaler:
    """Fit StandardScaler on train numerical columns only."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(train_features, resolved)
    if not isinstance(scaler, StandardScaler):
        raise TypeError("scaler phải là sklearn.preprocessing.StandardScaler.")
    if not scaler.with_mean or not scaler.with_std:
        raise ValueError("Scaler yêu cầu with_mean=True và with_std=True.")
    scaler.fit(train_features.loc[:, resolved["numerical"]])
    return scaler


def transform_numerical_features(
    scaler: StandardScaler,
    features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Scale numerical columns without refitting and preserve index/column order."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(features, resolved)
    check_is_fitted(scaler, attributes=["mean_", "var_", "scale_"])
    values = scaler.transform(features.loc[:, resolved["numerical"]])
    result = pd.DataFrame(values, index=features.index, columns=resolved["numerical"])
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("StandardScaler produced NaN or Infinity.")
    return result


def _encoder_category_names(encoder: OneHotEncoder, columns: Sequence[str]) -> dict[str, list[str]]:
    check_is_fitted(encoder, attributes=["categories_"])
    names = list(encoder.get_feature_names_out(columns))
    result: dict[str, list[str]] = {}
    for column in columns:
        prefix = f"{column}_"
        result[column] = [name for name in names if name.startswith(prefix)]
        if not result[column]:
            raise ValueError(f"Không lấy được tên One-Hot cho {column}.")
    if sum(map(len, result.values())) != len(names):
        raise ValueError("Không ánh xạ được toàn bộ tên One-Hot về biến nguồn.")
    return result


def get_encoded_feature_names(
    encoder: OneHotEncoder,
    categorical_columns: Sequence[str] = CATEGORICAL_FEATURES,
) -> np.ndarray:
    """Expose encoded output names from sklearn's fitted encoder."""
    check_is_fitted(encoder, attributes=["categories_"])
    return encoder.get_feature_names_out(categorical_columns)


def build_encoding_summary(
    encoder: OneHotEncoder,
    train_features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Build category counts and names from the encoder actually fit on train."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(train_features, resolved)
    check_is_fitted(encoder, attributes=["categories_"])
    names = _encoder_category_names(encoder, resolved["categorical"])
    rows = []
    for index, column in enumerate(resolved["categorical"]):
        categories = encoder.categories_[index].tolist()
        observed = train_features[column].nunique(dropna=True)
        if observed != len(categories):
            raise ValueError(f"Encoder categories của {column} không khớp categories train.")
        rows.append(
            {
                "feature_name": column,
                "expected_domain": ";".join(str(item) for item in sorted(EXPECTED_DOMAINS[column], key=str)),
                "observed_train_categories": json.dumps(categories, ensure_ascii=False),
                "observed_train_category_count": len(categories),
                "encoded_column_count": len(names[column]),
                "encoded_feature_names": json.dumps(names[column], ensure_ascii=False),
                "handle_unknown": encoder.handle_unknown,
                "drop_strategy": "none",
                "output_dtype": str(encoder.dtype),
                "sparse_output": bool(encoder.sparse_output),
                "train_missing_count": int(train_features[column].isna().sum()),
                "fit_scope": "train_only",
                "limitation": "Category mới hợp lệ được mã hóa toàn 0 cho nhóm đó; cần theo dõi khi vận hành.",
            }
        )
    return pd.DataFrame(rows)


def build_scaling_summary(
    scaler: StandardScaler,
    train_features: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Compare train numerical statistics before/after scaling (ddof=0)."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(train_features, resolved)
    check_is_fitted(scaler, attributes=["mean_", "var_", "scale_", "n_samples_seen_"])
    scaled = transform_numerical_features(scaler, train_features, resolved)
    rows = []
    for index, column in enumerate(resolved["numerical"]):
        before = train_features[column].to_numpy(dtype=np.float64)
        after = scaled[column].to_numpy(dtype=np.float64)
        rows.append(
            {
                "feature_name": column,
                "train_count": int(len(before)),
                "train_mean_before": float(np.mean(before)),
                "train_std_before": float(np.std(before, ddof=0)),
                "scaler_mean": float(scaler.mean_[index]),
                "scaler_variance": float(scaler.var_[index]),
                "scaler_scale": float(scaler.scale_[index]),
                "train_mean_after": float(np.mean(after)),
                "train_std_after": float(np.std(after, ddof=0)),
                "constant_feature": bool(scaler.var_[index] == 0.0),
                "fit_scope": "train_only",
                "finite_check": bool(np.isfinite(after).all()),
                "limitation": "Scaling không biến dữ liệu thành phân phối chuẩn và không loại đa cộng tuyến.",
            }
        )
    return pd.DataFrame(rows)


def build_transformed_feature_names(
    encoder: OneHotEncoder,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Create the two strategy mappings using sklearn's actual OHE names."""
    resolved = groups or resolve_feature_groups()
    by_source = _encoder_category_names(encoder, resolved["categorical"])
    rows: list[dict[str, Any]] = []
    for column in resolved["categorical"]:
        for name in by_source[column]:
            rows.append(
                {
                    "output_feature_name": name,
                    "source_feature": column,
                    "feature_group": "categorical_one_hot",
                    "transformation_linear": "OneHotEncoder",
                    "transformation_tree": "OneHotEncoder",
                    "output_dtype": "float64",
                }
            )
    for column in resolved["numerical"]:
        rows.append(
            {
                "output_feature_name": column,
                "source_feature": column,
                "feature_group": "numerical",
                "transformation_linear": "StandardScaler",
                "transformation_tree": "passthrough",
                "output_dtype": "float64",
            }
        )
    for column in resolved["binary"]:
        rows.append(
            {
                "output_feature_name": column,
                "source_feature": column,
                "feature_group": "binary",
                "transformation_linear": "passthrough",
                "transformation_tree": "passthrough",
                "output_dtype": "float64",
            }
        )
    result = pd.DataFrame(rows)
    result.insert(0, "output_index", np.arange(len(result), dtype=int))
    if result["output_feature_name"].duplicated().any():
        raise ValueError("Tên transformed feature bị trùng.")
    return result


def _to_csr(values: Any) -> sp.csr_matrix:
    return sp.csr_matrix(values, dtype=np.float64)


def build_strategy_matrices(
    encoder: OneHotEncoder,
    scaler: StandardScaler,
    split_features: Mapping[str, pd.DataFrame],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, dict[str, sp.csr_matrix]], dict[str, Any]]:
    """Build transient sparse matrices for linear/tree preprocessing examples."""
    resolved = groups or resolve_feature_groups()
    if tuple(split_features) != SPLIT_NAMES:
        raise ValueError(f"Cần đúng ba tập theo thứ tự {SPLIT_NAMES}.")
    check_is_fitted(encoder, attributes=["categories_"])
    check_is_fitted(scaler, attributes=["mean_", "var_", "scale_"])
    state_before = {
        "mean": scaler.mean_.copy(), "var": scaler.var_.copy(),
        "scale": scaler.scale_.copy(),
        "n_samples_seen": np.asarray(scaler.n_samples_seen_).copy(),
        "categories": [category.copy() for category in encoder.categories_],
    }

    matrices: dict[str, dict[str, sp.csr_matrix]] = {"linear": {}, "tree": {}}
    binary_checks: dict[str, dict[str, bool]] = {}
    for split_name in SPLIT_NAMES:
        features = split_features[split_name]
        validate_preprocessing_input(features, resolved)
        encoded = transform_categorical_features(encoder, features, resolved)
        raw_numeric = features.loc[:, resolved["numerical"]].to_numpy(dtype=np.float64)
        scaled_numeric = transform_numerical_features(scaler, features, resolved).to_numpy(dtype=np.float64)
        raw_binary = features.loc[:, resolved["binary"]].to_numpy(dtype=np.float64)
        binary_sparse = _to_csr(raw_binary)

        matrices["linear"][split_name] = sp.hstack(
            [encoded, _to_csr(scaled_numeric), binary_sparse], format="csr", dtype=np.float64
        )
        matrices["tree"][split_name] = sp.hstack(
            [encoded, _to_csr(raw_numeric), binary_sparse], format="csr", dtype=np.float64
        )
        binary_start = encoded.shape[1] + len(resolved["numerical"])
        binary_checks[split_name] = {
            "linear_binary_unchanged": bool(
                np.array_equal(matrices["linear"][split_name][:, binary_start:].toarray(), raw_binary)
            ),
            "tree_binary_unchanged": bool(
                np.array_equal(matrices["tree"][split_name][:, binary_start:].toarray(), raw_binary)
            ),
            "row_count_preserved": matrices["linear"][split_name].shape[0] == len(features)
            and matrices["tree"][split_name].shape[0] == len(features),
            "finite": bool(
                np.isfinite(matrices["linear"][split_name].data).all()
                and np.isfinite(matrices["tree"][split_name].data).all()
            ),
        }
        if not all(binary_checks[split_name].values()):
            raise ValueError(f"Kiểm tra đầu ra biến đổi không đạt ở tập {split_name}.")

    state_after = {
        "mean": scaler.mean_, "var": scaler.var_, "scale": scaler.scale_,
        "n_samples_seen": np.asarray(scaler.n_samples_seen_),
        "categories": encoder.categories_,
    }
    estimator_state_unchanged = all(
        np.array_equal(state_before[key], state_after[key])
        if key != "categories"
        else all(np.array_equal(left, right) for left, right in zip(state_before[key], state_after[key], strict=True))
        for key in state_before
    )
    if not estimator_state_unchanged:
        raise ValueError("Estimator đã thay đổi trạng thái trong transform.")
    details = {
        "binary_preservation_checks": binary_checks,
        "estimator_state_unchanged_after_transform": estimator_state_unchanged,
        "sparse_output": {
            strategy: {
                name: {
                    "shape": list(matrix.shape),
                    "nnz": int(matrix.nnz),
                    "density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
                }
                for name, matrix in by_split.items()
            }
            for strategy, by_split in matrices.items()
        },
    }
    return matrices, details


def _train_category_diagnostics(
    encoder: OneHotEncoder,
    split_features: Mapping[str, pd.DataFrame],
    groups: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for index, column in enumerate(groups["categorical"]):
        trained = set(encoder.categories_[index].tolist())
        diagnostics[column] = {}
        for split_name in SPLIT_NAMES:
            values = split_features[split_name][column]
            unseen_mask = ~values.isin(trained)
            diagnostics[column][split_name] = {
                "unseen_valid_category_rows": int(unseen_mask.sum()),
                "valid_domain_rows": int(len(values)),
                "unknown_encoding": "all_zero_for_this_feature_group",
            }
    return diagnostics


def build_preprocessing_report(
    encoder: OneHotEncoder,
    scaler: StandardScaler,
    train_features: pd.DataFrame,
    split_features: Mapping[str, pd.DataFrame],
    matrices: Mapping[str, Mapping[str, sp.csr_matrix]],
    transform_checks: Mapping[str, Any],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Assemble strict-JSON-ready evidence from fitted train-only components."""
    resolved = groups or resolve_feature_groups()
    encoding = build_encoding_summary(encoder, train_features, resolved)
    scaling = build_scaling_summary(scaler, train_features, resolved)
    output_features = build_transformed_feature_names(encoder, resolved)
    encoded_count = int(sum(len(category) for category in encoder.categories_))
    expected_count = encoded_count + len(resolved["numerical"]) + len(resolved["binary"])
    shapes = {
        strategy: {name: list(matrix.shape) for name, matrix in values.items()}
        for strategy, values in matrices.items()
    }
    if any(shape[1] != expected_count for by_split in shapes.values() for shape in by_split.values()):
        raise ValueError("Số cột ma trận transformed không khớp số cột đã tổng hợp.")
    if not math.isclose(float(scaling["train_mean_after"].abs().max()), 0.0, abs_tol=1e-10):
        raise ValueError("Mean của biến numerical train sau StandardScaler chưa gần 0.")
    variable_rows = scaling.loc[~scaling["constant_feature"]]
    if not np.allclose(variable_rows["train_std_after"].to_numpy(), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("Std ddof=0 của numerical train sau StandardScaler chưa gần 1.")

    return {
        "source_dataset": "data/processed/hour_cleaned.csv",
        "boundary_source": "outputs/eda/eda_scope.json",
        "sklearn_version": sklearn.__version__,
        "split_sizes": {name: int(len(split_features[name])) for name in SPLIT_NAMES},
        "input_feature_count": len(ALL_FEATURE_COLUMNS),
        "categorical_features": list(resolved["categorical"]),
        "numerical_features": list(resolved["numerical"]),
        "binary_features": list(resolved["binary"]),
        "encoder_configuration": {
            "handle_unknown": encoder.handle_unknown,
            "drop": "none" if encoder.drop is None else encoder.drop,
            "dtype": str(encoder.dtype),
            "sparse_output": bool(encoder.sparse_output),
        },
        "encoder_fit_scope": "train_only",
        "observed_train_categories": {
            column: [value.item() if isinstance(value, np.generic) else value for value in encoder.categories_[index].tolist()]
            for index, column in enumerate(resolved["categorical"])
        },
        "encoded_feature_count": encoded_count,
        "encoded_feature_names": get_encoded_feature_names(encoder, resolved["categorical"]).tolist(),
        "scaler_configuration": {**SCALER_CONFIG},
        "scaler_fit_scope": "train_only",
        "scaler_parameters": {
            column: {
                "mean": float(scaler.mean_[index]),
                "variance": float(scaler.var_[index]),
                "scale": float(scaler.scale_[index]),
                "n_samples_seen": int(np.asarray(scaler.n_samples_seen_).reshape(-1)[0]),
            }
            for index, column in enumerate(resolved["numerical"])
        },
        "linear_preprocessing_strategy": {
            "categorical": "OneHotEncoder",
            "numerical": "StandardScaler",
            "binary": "passthrough",
        },
        "tree_preprocessing_strategy": {
            "categorical": "OneHotEncoder",
            "numerical": "passthrough",
            "binary": "passthrough",
        },
        "expected_output_feature_count": expected_count,
        "actual_output_feature_count": len(output_features),
        "transformed_shapes": shapes,
        "sparse_output_information": transform_checks["sparse_output"],
        "unknown_category_checks": _train_category_diagnostics(encoder, split_features, resolved),
        "binary_preservation_checks": transform_checks["binary_preservation_checks"],
        "scaling_checks": {
            "train_mean_approximately_zero": bool(np.allclose(scaling["train_mean_after"], 0.0, atol=1e-10)),
            "train_std_ddof0_approximately_one_for_nonconstant": bool(
                np.allclose(variable_rows["train_std_after"], 1.0, atol=1e-10)
            ),
            "constant_columns_scale_is_one": bool(
                (scaling.loc[scaling["constant_feature"], "scaler_scale"] == 1.0).all()
            ),
            "parameters_fit_on_train_only": True,
            "estimator_state_unchanged_after_transform": transform_checks[
                "estimator_state_unchanged_after_transform"
            ],
        },
        "feature_name_checks": {
            "names_from_get_feature_names_out": True,
            "unique_names": not bool(output_features["output_feature_name"].duplicated().any()),
            "mapping_rows": int(len(output_features)),
        },
        "leakage_checks": {
            "encoder_fit_only_on_train": True,
            "scaler_fit_only_on_train": True,
            "target_passed_to_preprocessing": False,
            "forbidden_columns_absent": True,
            "validation_test_targets_not_inspected": True,
            "target_scaling": False,
            "binary_scaling": False,
            "one_hot_scaling": False,
        },
        "multicollinearity_limitations": [
            "temp và atemp có khả năng dư thừa; Phần C không tự loại cột.",
            "Mã giờ/tháng và đặc trưng chu kỳ có quan hệ xác định; StandardScaler không loại đa cộng tuyến.",
            "drop=None tạo đủ mức One-Hot; với mô hình tuyến tính có intercept có thể xuất hiện phụ thuộc tuyến tính.",
        ],
        "cross_validation_requirements": [
            "Khi TimeSeriesSplit, encoder và scaler phải nằm trong Pipeline chưa fit để fit lại riêng ở mỗi fold.",
            "Các quy tắc Feature Engineering đã tham khảo toàn bộ train EDA trước đó; cần ghi nhận khi diễn giải CV.",
        ],
        "dataset_integrity": {},
        "technical_validation": {
            "module_execution": "completed",
            "pytest": "not_run_by_module",
            "notebook": "not_run_by_module",
            "figures_visual_review": "pending_manual_check",
        },
        "student_review": {
            "preprocessing_strategy_decisions": "pending_student_review",
            "academic_review_complete": False,
        },
        "status": {
            "technical_complete": True,
            "student_review_pending": True,
            "academic_review_complete": False,
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def export_preprocessing_outputs(
    encoding_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    feature_names: pd.DataFrame,
    report: Mapping[str, Any],
) -> None:
    """Write summaries and strict UTF-8 JSON, never transformed X matrices."""
    PREPROCESSING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    encoding_summary.to_csv(ENCODING_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    scaling_summary.to_csv(SCALING_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    feature_names.to_csv(TRANSFORMED_FEATURE_NAMES_PATH, index=False, encoding="utf-8-sig")
    with PREPROCESSING_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(_json_safe(dict(report)), file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def plot_scaling_before_after(
    train_features: pd.DataFrame,
    scaler: StandardScaler,
    path: Path = PREPROCESSING_FIGURES_DIR / "03_scaling_before_after.png",
    groups: Mapping[str, Sequence[str]] | None = None,
) -> plt.Figure:
    """Plot train numerical distributions before/after scaling, for illustration only."""
    resolved = groups or resolve_feature_groups()
    validate_preprocessing_input(train_features, resolved)
    scaled = transform_numerical_features(scaler, train_features, resolved)
    configure_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharey=False)
    axes[0].boxplot(
        [train_features[column].to_numpy(dtype=float) for column in resolved["numerical"]],
        tick_labels=list(resolved["numerical"]), patch_artist=True,
        boxprops={"facecolor": "#dbe8f5", "color": "#315a8e"},
        medianprops={"color": "#e97824", "linewidth": 1.6},
    )
    axes[1].boxplot(
        [scaled[column].to_numpy(dtype=float) for column in resolved["numerical"]],
        tick_labels=list(resolved["numerical"]), patch_artist=True,
        boxprops={"facecolor": "#dbe8f5", "color": "#315a8e"},
        medianprops={"color": "#e97824", "linewidth": 1.6},
    )
    axes[0].set_title("Trước StandardScaler")
    axes[0].set_ylabel("Giá trị gốc")
    axes[1].set_title("Sau StandardScaler")
    axes[1].set_ylabel("Giá trị đã chuẩn hóa")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20, labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlabel("Đặc trưng số", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_title("Trước StandardScaler", fontsize=13)
    axes[1].set_title("Sau StandardScaler", fontsize=13)
    fig.suptitle("So sánh đặc trưng số trước và sau scaling — train", fontsize=14)
    fig.text(
        0.01, 0.01,
        f"Nguồn: UCI Bike Sharing; train n={len(train_features):,}, 2011-01-01 00:00 đến 2012-03-15 23:00. "
        "Scaling không làm dữ liệu trở thành phân phối chuẩn.",
        ha="left", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94), h_pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


def plot_encoded_feature_counts(
    encoding_summary: pd.DataFrame,
    path: Path = PREPROCESSING_FIGURES_DIR / "04_encoded_feature_counts.png",
) -> plt.Figure:
    """Plot actual One-Hot column counts learned from training categories."""
    required = {"feature_name", "encoded_column_count"}
    if not required.issubset(encoding_summary.columns) or encoding_summary.empty:
        raise ValueError("encoding_summary thiếu cột hoặc rỗng.")
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(
        encoding_summary["feature_name"], encoding_summary["encoded_column_count"],
        color="#315a8e", edgecolor="#18324f",
    )
    ax.bar_label(bars, padding=3, fontsize=9)
    total = int(encoding_summary["encoded_column_count"].sum())
    ax.set_title(f"Số cột One-Hot theo biến categorical — train (tổng {total})")
    ax.set_xlabel("Biến categorical")
    ax.set_ylabel("Số cột được tạo")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.text(
        0.01, 0.01,
        "Categories chỉ được học từ train; category hợp lệ chưa gặp dùng nhóm all-zero. "
        "Nguồn: UCI Bike Sharing; train 2011-01-01 00:00 đến 2012-03-15 23:00.",
        ha="left", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


def prepare_preprocessing(
    split_features: Mapping[str, pd.DataFrame],
    schema_path: Path = ENGINEERED_FEATURE_SCHEMA_PATH,
) -> dict[str, Any]:
    """Fit train-only components, transform splits, and build evidence in memory."""
    groups = resolve_feature_groups(schema_path)
    if tuple(split_features) != SPLIT_NAMES:
        raise ValueError(f"Cần đúng ba tập theo thứ tự {SPLIT_NAMES}.")
    for name in SPLIT_NAMES:
        validate_preprocessing_input(split_features[name], groups)
    train = split_features["train"]
    encoder = fit_categorical_encoder(create_categorical_encoder(), train, groups)
    scaler = fit_numerical_scaler(create_numerical_scaler(), train, groups)
    matrices, transform_checks = build_strategy_matrices(encoder, scaler, split_features, groups)
    encoding_summary = build_encoding_summary(encoder, train, groups)
    scaling_summary = build_scaling_summary(scaler, train, groups)
    feature_names = build_transformed_feature_names(encoder, groups)
    report = build_preprocessing_report(
        encoder, scaler, train, split_features, matrices, transform_checks, groups
    )
    return {
        "groups": groups,
        "encoder": encoder,
        "scaler": scaler,
        "matrices": matrices,
        "transform_checks": transform_checks,
        "encoding_summary": encoding_summary,
        "scaling_summary": scaling_summary,
        "feature_names": feature_names,
        "report": report,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_paths() -> tuple[Path, ...]:
    return (
        HOUR_DATA_PATH,
        DAY_DATA_PATH,
        README_DATA_PATH,
        CLEANED_HOUR_DATA_PATH,
        EDA_SCOPE_PATH,
        FEATURE_EVIDENCE_PATH,
        FEATURE_SCHEMA_PATH,
        SPLIT_SUMMARY_PATH,
        SPLIT_REPORT_PATH,
        ENGINEERED_FEATURE_SCHEMA_PATH,
        FEATURE_ENGINEERING_SUMMARY_PATH,
        FEATURE_ENGINEERING_REPORT_PATH,
        PEAK_WINDOW_EVIDENCE_PATH,
    )


def main() -> None:
    """Run Part C on the approved temporal splits; export reports and figures only."""
    original = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    split_frames = split_data_by_time(original, boundaries)
    split_xy = separate_features_target(split_frames)
    split_features: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        split_features[name] = build_engineered_features(
            split_xy[name]["X"], split_xy[name]["metadata"]
        )
        validate_engineered_features(split_features[name])
    artifacts = prepare_preprocessing(split_features)
    report = artifacts["report"]

    # Compare protected inputs around report/figure generation.
    protected = _protected_paths()
    missing_protected = [path.relative_to(PROJECT_ROOT).as_posix() for path in protected if not path.is_file()]
    if missing_protected:
        raise FileNotFoundError(f"Thiếu đầu vào cần bảo vệ: {missing_protected}")
    before = {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in protected}
    export_preprocessing_outputs(
        artifacts["encoding_summary"], artifacts["scaling_summary"],
        artifacts["feature_names"], report,
    )
    fig1 = plot_scaling_before_after(split_features["train"], artifacts["scaler"])
    plt.close(fig1)
    fig2 = plot_encoded_feature_counts(artifacts["encoding_summary"])
    plt.close(fig2)
    after = {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in protected}
    report["dataset_integrity"] = {
        "protected_input_sha256": {
            name: {"before": before[name], "after": after[name], "unchanged": before[name] == after[name]}
            for name in before
        },
        "protected_inputs_unchanged": before == after,
    }
    report["technical_validation"]["figures"] = [
        {"path": "outputs/preprocessing/figures/03_scaling_before_after.png", "exists": True,
         "bytes": (PREPROCESSING_FIGURES_DIR / "03_scaling_before_after.png").stat().st_size,
         "visual_review": "pending_manual_check"},
        {"path": "outputs/preprocessing/figures/04_encoded_feature_counts.png", "exists": True,
         "bytes": (PREPROCESSING_FIGURES_DIR / "04_encoded_feature_counts.png").stat().st_size,
         "visual_review": "pending_manual_check"},
    ]
    # Re-export once checksums for the protected inputs are included.
    with PREPROCESSING_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(_json_safe(report), file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print(
        "Preprocessing hoàn tất: "
        f"categorical={artifacts['report']['encoded_feature_count']}, "
        f"numerical={len(artifacts['groups']['numerical'])}, "
        f"binary={len(artifacts['groups']['binary'])}, "
        f"output={artifacts['report']['actual_output_feature_count']}."
    )
    print(f"Đã fit encoder/scaler chỉ trên train; sklearn={sklearn.__version__}.")
    print("Ma trận transformed chỉ tồn tại trong bộ nhớ; không xuất bản sao X.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
