"""Tạo đặc trưng lịch xác định trước cho Bước 5, Phần B.

Các phép biến đổi chỉ dựa trên 11 cột X gốc và metadata lịch. Không hàm nào
nhận ``cnt``; module không mã hóa, scale, fit tham số hay huấn luyện mô hình.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_HOUR_DATA_PATH,
    EDA_OBSERVATIONS_PATH,
    EDA_REPORT_PATH,
    EDA_SCOPE_PATH,
    FEATURE_ENGINEERING_REPORT_PATH,
    FEATURE_ENGINEERING_SUMMARY_PATH,
    FEATURE_EVIDENCE_PATH,
    FEATURE_SCHEMA_PATH,
    PEAK_WINDOW_EVIDENCE_PATH,
    PREPROCESSING_FIGURES_DIR,
    PREPROCESSING_OUTPUT_DIR,
    PROJECT_ROOT,
    SPLIT_REPORT_PATH,
    SPLIT_SUMMARY_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
)
from src.data_splitting import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_ORDER as RAW_FEATURE_COLUMNS,
    METADATA_COLUMNS,
    NUMERICAL_FEATURES as RAW_NUMERICAL_FEATURES,
    SPLIT_NAMES,
    TARGET_COLUMN,
    load_temporal_boundaries,
    separate_features_target,
    split_data_by_time,
    validate_data_splits,
    validate_no_target_leakage,
)

HOUR_CYCLE_FEATURES = ("hour_sin", "hour_cos")
MONTH_CYCLE_FEATURES = ("month_sin", "month_cos")
BINARY_DERIVED_FEATURES = ("is_weekend", "is_rush_hour", "is_nonworking_peak")
CATEGORICAL_DERIVED_FEATURES = ("day_period", "hour_workingday")
ENGINEERED_FEATURES = (
    *HOUR_CYCLE_FEATURES,
    *MONTH_CYCLE_FEATURES,
    *BINARY_DERIVED_FEATURES,
    *CATEGORICAL_DERIVED_FEATURES,
)
ALL_FEATURE_COLUMNS = (*RAW_FEATURE_COLUMNS, *ENGINEERED_FEATURES)
FEATURE_ORDER = ALL_FEATURE_COLUMNS
CATEGORICAL_FEATURES = (*CATEGORICAL_FEATURES, *CATEGORICAL_DERIVED_FEATURES)
BINARY_FEATURES = (*BINARY_FEATURES, "is_weekend", "is_rush_hour", "is_nonworking_peak")
NUMERICAL_FEATURES = (*RAW_NUMERICAL_FEATURES, *HOUR_CYCLE_FEATURES, *MONTH_CYCLE_FEATURES)
DAY_PERIOD_LABELS = ("night", "morning", "afternoon", "evening")
DAY_PERIOD_RULE = ((0, 5, "night"), (6, 11, "morning"), (12, 17, "afternoon"), (18, 23, "evening"))
RUSH_HOUR_WINDOWS = ((7, 9), (16, 19))
NONWORKING_PEAK_WINDOW = (12, 16)
WEEKEND_WEEKDAY_CODES = (0, 6)
SUMMARY_COLUMNS = (
    "feature_name", "source_columns", "feature_type", "formula_or_rule", "eda_evidence",
    "available_at_prediction_time", "expected_domain", "train_dtype", "train_missing_count",
    "train_unique_count", "leakage_risk", "limitation", "student_decision", "review_status",
)
PEAK_COLUMNS = (
    "group_name", "workingday", "hour_range", "observation_count", "mean_cnt",
    "median_cnt", "std_cnt", "min_cnt", "max_cnt",
)
PROTECTED_INPUT_PATHS = (
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    EDA_OBSERVATIONS_PATH,
    FEATURE_EVIDENCE_PATH,
    EDA_REPORT_PATH,
    FEATURE_SCHEMA_PATH,
    SPLIT_SUMMARY_PATH,
    SPLIT_REPORT_PATH,
)

FEATURE_RULES: dict[str, dict[str, str]] = {
    "hour_sin": {"source_columns": "hr", "feature_type": "numerical_cyclical", "formula_or_rule": "sin(2*pi*hr/24)", "expected_domain": "[-1, 1]"},
    "hour_cos": {"source_columns": "hr", "feature_type": "numerical_cyclical", "formula_or_rule": "cos(2*pi*hr/24)", "expected_domain": "[-1, 1]"},
    "month_sin": {"source_columns": "mnth", "feature_type": "numerical_cyclical", "formula_or_rule": "sin(2*pi*(mnth-1)/12)", "expected_domain": "[-1, 1]"},
    "month_cos": {"source_columns": "mnth", "feature_type": "numerical_cyclical", "formula_or_rule": "cos(2*pi*(mnth-1)/12)", "expected_domain": "[-1, 1]"},
    "is_weekend": {"source_columns": "weekday", "feature_type": "binary", "formula_or_rule": "1 nếu weekday thuộc {0, 6}; ngược lại 0", "expected_domain": "{0, 1}"},
    "is_rush_hour": {"source_columns": "workingday, hr", "feature_type": "binary", "formula_or_rule": "workingday=1 và hr thuộc [07,09] hoặc [16,19] (hai đầu mút gồm cả hai)", "expected_domain": "{0, 1}"},
    "is_nonworking_peak": {"source_columns": "workingday, hr", "feature_type": "binary", "formula_or_rule": "workingday=0 và hr thuộc [12,16] (hai đầu mút gồm cả hai)", "expected_domain": "{0, 1}"},
    "day_period": {"source_columns": "hr", "feature_type": "categorical", "formula_or_rule": "00-05 night; 06-11 morning; 12-17 afternoon; 18-23 evening", "expected_domain": "{night, morning, afternoon, evening}"},
    "hour_workingday": {"source_columns": "hr, workingday", "feature_type": "categorical_interaction", "formula_or_rule": "h{hr:02d}_w{workingday}; tối đa 48 nhãn", "expected_domain": "h00_w0 đến h23_w1"},
}

EDA_EVIDENCE_MAP = {
    "hour_sin": "hour_sin/hour_cos", "hour_cos": "hour_sin/hour_cos",
    "month_sin": "month_sin/month_cos", "month_cos": "month_sin/month_cos",
    "is_weekend": "is_weekend", "is_rush_hour": "is_rush_hour",
    "is_nonworking_peak": "is_rush_hour", "day_period": "day_period",
    "hour_workingday": "hr_workingday_interaction",
}


def validate_feature_input(features: pd.DataFrame) -> None:
    """Kiểm tra allowlist, miền lịch và giá trị hữu hạn; không sửa đầu vào."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features phải là pandas DataFrame.")
    if features.empty:
        raise ValueError("features không được rỗng.")
    if tuple(features.columns) != RAW_FEATURE_COLUMNS:
        raise ValueError(
            "Input phải gồm đúng 11 đặc trưng gốc theo allowlist; "
            f"thực tế={tuple(features.columns)}"
        )
    validate_no_target_leakage(features)
    for column in RAW_FEATURE_COLUMNS:
        if features[column].isna().any():
            raise ValueError(f"Cột {column} có giá trị thiếu.")
        if not pd.api.types.is_numeric_dtype(features[column]):
            raise TypeError(f"Cột {column} phải có kiểu số trước khi tạo đặc trưng.")
        if not np.isfinite(features[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Cột {column} có NaN hoặc Infinity.")
    _validate_integer_domain(features, "hr", 0, 23)
    _validate_integer_domain(features, "mnth", 1, 12)
    _validate_integer_domain(features, "weekday", 0, 6)
    _validate_integer_domain(features, "workingday", 0, 1)
    _validate_integer_domain(features, "holiday", 0, 1)
    _validate_integer_domain(features, "season", 1, 4)
    _validate_integer_domain(features, "weathersit", 1, 4)


def _validate_integer_domain(frame: pd.DataFrame, column: str, lower: int, upper: int) -> None:
    values = frame[column].to_numpy(dtype=float)
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{column} phải gồm số nguyên trong miền [{lower}, {upper}].")
    if not ((values >= lower) & (values <= upper)).all():
        raise ValueError(f"{column} nằm ngoài miền [{lower}, {upper}].")


def validate_calendar_consistency(features: pd.DataFrame, metadata: pd.DataFrame) -> int:
    """Đối chiếu weekday với dteday và hr với timestamp bằng metadata riêng."""
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata phải là pandas DataFrame.")
    required = {"dteday", "timestamp"}
    if not required.issubset(metadata.columns):
        raise KeyError(f"metadata thiếu cột: {sorted(required - set(metadata.columns))}")
    if not features.index.equals(metadata.index):
        raise ValueError("Index features và metadata không khớp.")
    dates = pd.to_datetime(metadata["dteday"], errors="raise")
    timestamps = pd.to_datetime(metadata["timestamp"], errors="raise")
    if dates.isna().any() or timestamps.isna().any():
        raise ValueError("metadata có ngày/giờ không hợp lệ.")
    expected_weekday = (dates.dt.day_of_week + 1) % 7  # UCI: Chủ nhật=0.
    weekday_mismatch = int((expected_weekday.to_numpy() != features["weekday"].to_numpy()).sum())
    hour_mismatch = int((timestamps.dt.hour.to_numpy() != features["hr"].to_numpy()).sum())
    date_mismatch = int((dates.dt.normalize().to_numpy() != timestamps.dt.normalize().to_numpy()).sum())
    if weekday_mismatch or hour_mismatch or date_mismatch:
        raise ValueError(
            "Lịch không nhất quán với metadata: "
            f"weekday={weekday_mismatch}, hr={hour_mismatch}, date={date_mismatch}."
        )
    return weekday_mismatch + hour_mismatch + date_mismatch


def add_hour_cyclical_features(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm hour_sin/hour_cos bằng công thức chu kỳ 24 giờ; giữ hr gốc."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    angle = 2.0 * np.pi * result["hr"].to_numpy(dtype=float) / 24.0
    result["hour_sin"] = np.sin(angle)
    result["hour_cos"] = np.cos(angle)
    return result


def add_month_cyclical_features(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm month_sin/month_cos theo chu kỳ 12 tháng; giữ mnth gốc."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    angle = 2.0 * np.pi * (result["mnth"].to_numpy(dtype=float) - 1.0) / 12.0
    result["month_sin"] = np.sin(angle)
    result["month_cos"] = np.cos(angle)
    return result


def add_weekend_feature(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm is_weekend theo mã UCI 0=Chủ nhật và 6=Thứ bảy."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    result["is_weekend"] = features["weekday"].isin(WEEKEND_WEEKDAY_CODES).astype("int8")
    return result


def add_rush_hour_feature(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm cờ giờ cao điểm ứng viên chỉ cho workingday=1."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    hr = features["hr"]
    in_window = hr.between(*RUSH_HOUR_WINDOWS[0]) | hr.between(*RUSH_HOUR_WINDOWS[1])
    result["is_rush_hour"] = (features["workingday"].eq(1) & in_window).astype("int8")
    return result


def add_nonworking_peak_feature(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm cờ giờ nhu cầu cao ứng viên cho workingday=0, 12-16h."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    lower, upper = NONWORKING_PEAK_WINDOW
    result["is_nonworking_peak"] = (
        features["workingday"].eq(0) & features["hr"].between(lower, upper)
    ).astype("int8")
    return result


def add_day_period_feature(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm day_period thành biến category, không mã hóa thứ tự số."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    labels = np.select(
        [features["hr"].between(start, end) for start, end, _ in DAY_PERIOD_RULE],
        [label for _, _, label in DAY_PERIOD_RULE],
        default="invalid",
    )
    if (labels == "invalid").any():
        raise ValueError("Có giờ chưa được gán vào day_period.")
    result["day_period"] = pd.Categorical(labels, categories=DAY_PERIOD_LABELS, ordered=False)
    return result


def add_hour_workingday_interaction(features: pd.DataFrame) -> pd.DataFrame:
    """Thêm nhãn tương tác hHH_wD, tránh trùng mã do phép nhân số."""
    validate_feature_input(features)
    result = features.copy(deep=True)
    labels = [f"h{int(hour):02d}_w{int(day)}" for hour, day in zip(features["hr"], features["workingday"], strict=True)]
    categories = [f"h{hour:02d}_w{day}" for hour in range(24) for day in (0, 1)]
    result["hour_workingday"] = pd.Categorical(labels, categories=categories, ordered=False)
    return result


def build_engineered_features(
    features: pd.DataFrame, metadata: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Tạo đủ 9 cột mới từ X lịch gốc; không nhận target và không mutate."""
    validate_feature_input(features)
    if metadata is not None:
        validate_calendar_consistency(features, metadata)
    result = features.copy(deep=True)
    hour_angle = 2.0 * np.pi * result["hr"].to_numpy(dtype=float) / 24.0
    month_angle = 2.0 * np.pi * (result["mnth"].to_numpy(dtype=float) - 1.0) / 12.0
    result["hour_sin"] = np.sin(hour_angle)
    result["hour_cos"] = np.cos(hour_angle)
    result["month_sin"] = np.sin(month_angle)
    result["month_cos"] = np.cos(month_angle)
    result["is_weekend"] = result["weekday"].isin(WEEKEND_WEEKDAY_CODES).astype("int8")
    rush_hours = result["hr"].between(*RUSH_HOUR_WINDOWS[0]) | result["hr"].between(*RUSH_HOUR_WINDOWS[1])
    result["is_rush_hour"] = (result["workingday"].eq(1) & rush_hours).astype("int8")
    result["is_nonworking_peak"] = (
        result["workingday"].eq(0) & result["hr"].between(*NONWORKING_PEAK_WINDOW)
    ).astype("int8")
    labels = np.select(
        [result["hr"].between(start, end) for start, end, _ in DAY_PERIOD_RULE],
        [label for _, _, label in DAY_PERIOD_RULE],
        default="invalid",
    )
    if (labels == "invalid").any():
        raise ValueError("Có giờ chưa được gán vào day_period.")
    result["day_period"] = pd.Categorical(labels, categories=DAY_PERIOD_LABELS, ordered=False)
    interaction = [f"h{int(hour):02d}_w{int(day)}" for hour, day in zip(result["hr"], result["workingday"], strict=True)]
    interaction_categories = [f"h{hour:02d}_w{day}" for hour in range(24) for day in (0, 1)]
    result["hour_workingday"] = pd.Categorical(interaction, categories=interaction_categories, ordered=False)
    result = result.loc[:, ALL_FEATURE_COLUMNS]
    validate_engineered_features(result, metadata)
    return result


def validate_engineered_features(
    features: pd.DataFrame, metadata: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Kiểm tra schema/domains, chu kỳ, cờ và giá trị hữu hạn của X mới."""
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("Engineered features phải là DataFrame không rỗng.")
    if tuple(features.columns) != ALL_FEATURE_COLUMNS:
        raise ValueError("Schema sau biến đổi phải có đúng 20 cột theo thứ tự đã định.")
    if features.isna().any().any():
        raise ValueError("Engineered features phát sinh giá trị thiếu.")
    numeric = features.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Engineered features có NaN hoặc Infinity.")
    for name in (*HOUR_CYCLE_FEATURES, *MONTH_CYCLE_FEATURES):
        if not features[name].between(-1.0 - 1e-12, 1.0 + 1e-12).all():
            raise ValueError(f"{name} ngoài miền [-1, 1].")
    hour_norm = features["hour_sin"] ** 2 + features["hour_cos"] ** 2
    month_norm = features["month_sin"] ** 2 + features["month_cos"] ** 2
    if not np.allclose(hour_norm, 1.0, rtol=0, atol=1e-12):
        raise ValueError("hour_sin^2 + hour_cos^2 không xấp xỉ 1.")
    if not np.allclose(month_norm, 1.0, rtol=0, atol=1e-12):
        raise ValueError("month_sin^2 + month_cos^2 không xấp xỉ 1.")
    expected_weekend = features["weekday"].isin(WEEKEND_WEEKDAY_CODES).astype("int8")
    if not expected_weekend.equals(features["is_weekend"]):
        raise ValueError("is_weekend không khớp weekday.")
    expected_rush = (
        features["workingday"].eq(1)
        & (features["hr"].between(*RUSH_HOUR_WINDOWS[0]) | features["hr"].between(*RUSH_HOUR_WINDOWS[1]))
    ).astype("int8")
    expected_nonworking = (
        features["workingday"].eq(0) & features["hr"].between(*NONWORKING_PEAK_WINDOW)
    ).astype("int8")
    if not expected_rush.equals(features["is_rush_hour"]):
        raise ValueError("is_rush_hour không khớp quy tắc đã cấu hình.")
    if not expected_nonworking.equals(features["is_nonworking_peak"]):
        raise ValueError("is_nonworking_peak không khớp quy tắc đã cấu hình.")
    if (features["is_rush_hour"].astype(bool) & features["is_nonworking_peak"].astype(bool)).any():
        raise ValueError("Hai cờ giờ cao điểm không được cùng bằng 1.")
    expected_period = _day_period_values(features["hr"])
    if not np.array_equal(expected_period, features["day_period"].astype(object).to_numpy()):
        raise ValueError("day_period không bao phủ đúng các khoảng giờ.")
    expected_interaction = np.array([
        f"h{int(hour):02d}_w{int(day)}"
        for hour, day in zip(features["hr"], features["workingday"], strict=True)
    ], dtype=object)
    if not np.array_equal(expected_interaction, features["hour_workingday"].astype(object).to_numpy()):
        raise ValueError("hour_workingday có nhãn sai định dạng.")
    if metadata is not None:
        validate_calendar_consistency(features, metadata)
    return {
        "row_count": int(len(features)),
        "feature_count": int(features.shape[1]),
        "missing_values": 0,
        "finite_numeric_values": True,
        "hour_cycle_unit_circle": True,
        "month_cycle_unit_circle": True,
        "peak_flags_mutually_exclusive": True,
        "target_columns_absent": True,
    }


def _day_period_values(hours: pd.Series) -> np.ndarray:
    return np.select(
        [hours.between(start, end) for start, end, _ in DAY_PERIOD_RULE],
        [label for _, _, label in DAY_PERIOD_RULE],
        default="invalid",
    )


def _feature_evidence_lookup(path: Path = FEATURE_EVIDENCE_PATH) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy EDA feature evidence: {path}")
    evidence = pd.read_csv(path, keep_default_na=False)
    required = {"candidate_feature", "statistical_evidence", "related_figures"}
    if not required.issubset(evidence.columns):
        raise ValueError("feature_evidence.csv thiếu cột để truy dấu căn cứ EDA.")
    return {
        str(row.candidate_feature): f"Biểu đồ {row.related_figures}; {row.statistical_evidence}"
        for row in evidence.itertuples(index=False)
    }


def _summary_definitions(evidence: dict[str, str]) -> list[dict[str, str]]:
    availability = "Tính từ lịch/giờ và thông tin calendar đã biết; không phụ thuộc dự báo thời tiết."
    limitations = {
        "hour_sin": "Biểu diễn giờ theo vòng 24 giờ; không mang ý nghĩa giờ lớn hơn/nhỏ hơn theo tuyến tính.",
        "hour_cos": "Dùng cùng hour_sin để giữ vị trí pha trên vòng 24 giờ.",
        "month_sin": "Chu kỳ tháng được giả định đều nhau; chưa tối ưu theo mô hình.",
        "month_cos": "Dùng cùng month_sin; không tạo chu kỳ năm bằng yr.",
        "is_weekend": "Theo mã UCI Chủ nhật=0, Thứ bảy=6; ngày lễ trong tuần không phải cuối tuần.",
        "is_rush_hour": "Khoảng 07-09 và 16-19 là giả thuyết từ train; chưa được xác nhận tối ưu.",
        "is_nonworking_peak": "Khoảng 12-16 là giả thuyết từ train; workingday=0 còn gồm ngày lễ trong tuần.",
        "day_period": "Các khoảng là quy ước mô tả do nhóm đề xuất, không được tối ưu hóa bằng mô hình.",
        "hour_workingday": "Tối đa 48 tổ hợp; biểu diễn categorical, chưa mã hóa One-Hot.",
    }
    source_evidence = {
        "hour_sin": evidence.get("hour_sin/hour_cos", ""),
        "hour_cos": evidence.get("hour_sin/hour_cos", ""),
        "month_sin": evidence.get("month_sin/month_cos", ""),
        "month_cos": evidence.get("month_sin/month_cos", ""),
        "is_weekend": evidence.get("is_weekend", ""),
        "is_rush_hour": evidence.get("is_rush_hour", ""),
        "is_nonworking_peak": evidence.get("is_rush_hour", ""),
        "day_period": evidence.get("day_period", ""),
        "hour_workingday": evidence.get("hr_workingday_interaction", ""),
    }
    return [
        {
            "feature_name": name,
            **FEATURE_RULES[name],
            "eda_evidence": source_evidence[name],
            "available_at_prediction_time": availability,
            "leakage_risk": "Thấp nếu chỉ tạo từ các cột lịch nguồn; không dùng cnt/casual/registered.",
            "limitation": limitations[name],
        }
        for name in ENGINEERED_FEATURES
    ]


def _merge_preserved_summary(new: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Bảo toàn quyết định nhóm theo feature_name và yêu cầu review nếu rule đổi."""
    if not path.is_file():
        return new
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "feature_name" not in old.columns:
        raise ValueError("Bảng feature engineering hiện có không có khóa feature_name.")
    old = old.drop_duplicates("feature_name").set_index("feature_name")
    for index, row in new.iterrows():
        name = str(row["feature_name"])
        if name not in old.index:
            continue
        previous = old.loc[name]
        for preserved in ("student_decision", "review_status"):
            if preserved in old.columns:
                new.at[index, preserved] = previous[preserved]
        rule_changed = any(
            column in old.columns and str(previous[column]) != str(row[column])
            for column in ("formula_or_rule", "source_columns", "eda_evidence")
        )
        if rule_changed and str(new.at[index, "review_status"]).strip() not in ("", "pending_student_review"):
            new.at[index, "review_status"] = "pending_student_review_evidence_changed"
    return new


def build_feature_engineering_summary(
    train_features: pd.DataFrame,
    evidence_path: Path = FEATURE_EVIDENCE_PATH,
    existing_path: Path = FEATURE_ENGINEERING_SUMMARY_PATH,
) -> pd.DataFrame:
    """Tạo 9 dòng đặc tả, với dtype/thiếu/unique đo từ train בלבד."""
    validate_engineered_features(train_features)
    evidence = _feature_evidence_lookup(evidence_path)
    frame = pd.DataFrame(_summary_definitions(evidence))
    frame["train_dtype"] = [str(train_features[name].dtype) for name in ENGINEERED_FEATURES]
    frame["train_missing_count"] = [int(train_features[name].isna().sum()) for name in ENGINEERED_FEATURES]
    frame["train_unique_count"] = [int(train_features[name].nunique(dropna=True)) for name in ENGINEERED_FEATURES]
    frame["student_decision"] = ""
    frame["review_status"] = "pending_student_review"
    frame = frame.loc[:, SUMMARY_COLUMNS]
    return _merge_preserved_summary(frame, existing_path)


def build_engineered_schema(train_features: pd.DataFrame) -> dict[str, Any]:
    """Mô tả schema 20 cột và quy tắc, không xác nhận thay nhóm."""
    validate_engineered_features(train_features)
    return {
        "raw_features": list(RAW_FEATURE_COLUMNS),
        "engineered_features": list(ENGINEERED_FEATURES),
        "all_feature_columns": list(ALL_FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "binary_features": list(BINARY_FEATURES),
        "numerical_features": list(NUMERICAL_FEATURES),
        "feature_order": list(ALL_FEATURE_COLUMNS),
        "expected_dtypes": {column: str(train_features[column].dtype) for column in ALL_FEATURE_COLUMNS},
        "expected_domains": {name: FEATURE_RULES[name]["expected_domain"] for name in ENGINEERED_FEATURES},
        "feature_rules": FEATURE_RULES,
        "feature_availability": {
            "calendar_features": "Các đặc trưng dẫn xuất dùng lịch/giờ; cần lịch phù hợp Washington D.C.",
            "weather_features": "Bốn biến thời tiết gốc vẫn cần dự báo thời tiết/kịch bản trong dự báo vận hành.",
        },
        "excluded_columns": ["cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"],
        "leakage_controls": {
            "feature_functions_accept_target": False,
            "cnt_casual_registered_absent_from_X": True,
            "instant_and_datetime_kept_as_metadata": True,
            "yr_used_for_cyclical_features": False,
        },
        "review_status": "pending_student_review",
        "student_decision": "",
        "encoding_applied": False,
        "scaling_applied": False,
    }


def summarize_peak_windows(train_features: pd.DataFrame, train_target: pd.Series) -> pd.DataFrame:
    """Tổng hợp năm nhóm khung giờ chỉ trên train; target chỉ dùng làm bằng chứng."""
    validate_feature_input(train_features.loc[:, RAW_FEATURE_COLUMNS])
    if not isinstance(train_target, pd.Series) or not train_features.index.equals(train_target.index):
        raise ValueError("train_features và train_target cần là Series/DataFrame cùng index.")
    if train_target.isna().any() or not np.isfinite(pd.to_numeric(train_target, errors="raise").to_numpy(dtype=float)).all():
        raise ValueError("Target train có giá trị thiếu hoặc không hữu hạn.")
    target = pd.to_numeric(train_target, errors="raise")
    hr = train_features["hr"]
    workingday = train_features["workingday"]
    rush_union = hr.between(*RUSH_HOUR_WINDOWS[0]) | hr.between(*RUSH_HOUR_WINDOWS[1])
    masks = [
        ("workingday_morning_07_09", 1, hr.between(*RUSH_HOUR_WINDOWS[0]), "07-09"),
        ("workingday_evening_16_19", 1, hr.between(*RUSH_HOUR_WINDOWS[1]), "16-19"),
        ("workingday_other_hours", 1, ~rush_union, "ngoài 07-09 và 16-19"),
        ("nonworking_peak_12_16", 0, hr.between(*NONWORKING_PEAK_WINDOW), "12-16"),
        ("nonworking_other_hours", 0, ~hr.between(*NONWORKING_PEAK_WINDOW), "ngoài 12-16"),
    ]
    rows = []
    for name, day_type, hour_mask, hour_range in masks:
        selected = workingday.eq(day_type) & hour_mask
        values = target.loc[selected]
        rows.append({
            "group_name": name,
            "workingday": day_type,
            "hour_range": hour_range,
            "observation_count": int(values.count()),
            "mean_cnt": values.mean(),
            "median_cnt": values.median(),
            "std_cnt": values.std(ddof=1),
            "min_cnt": values.min(),
            "max_cnt": values.max(),
        })
    return pd.DataFrame(rows, columns=PEAK_COLUMNS)


def _train_feature_statistics(features: pd.DataFrame) -> list[dict[str, Any]]:
    """Mô tả feature train-only, không đưa target vào thống kê."""
    records = []
    for column in ALL_FEATURE_COLUMNS:
        series = features[column]
        record: dict[str, Any] = {
            "feature": column,
            "dtype": str(series.dtype),
            "count": int(series.count()),
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            record.update({"min": series.min(), "max": series.max()})
        records.append(record)
    return records


def _cyclic_checks(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, frame in splits.items():
        hour_norm = frame["hour_sin"] ** 2 + frame["hour_cos"] ** 2
        month_norm = frame["month_sin"] ** 2 + frame["month_cos"] ** 2
        checks[name] = {
            "hour_values_in_minus1_plus1": bool(frame["hour_sin"].abs().le(1 + 1e-12).all() and frame["hour_cos"].abs().le(1 + 1e-12).all()),
            "month_values_in_minus1_plus1": bool(frame["month_sin"].abs().le(1 + 1e-12).all() and frame["month_cos"].abs().le(1 + 1e-12).all()),
            "hour_unit_circle_max_abs_error": float((hour_norm - 1).abs().max()),
            "month_unit_circle_max_abs_error": float((month_norm - 1).abs().max()),
        }
    # Kề vòng được kiểm tra bằng hai góc biên liền kề theo modulo chu kỳ.
    hour_23 = np.array([np.sin(2 * np.pi * 23 / 24), np.cos(2 * np.pi * 23 / 24)])
    hour_0 = np.array([np.sin(0.0), np.cos(0.0)])
    hour_12 = np.array([np.sin(2 * np.pi * 12 / 24), np.cos(2 * np.pi * 12 / 24)])
    month_12 = np.array([np.sin(2 * np.pi * 11 / 12), np.cos(2 * np.pi * 11 / 12)])
    month_1 = np.array([np.sin(0.0), np.cos(0.0)])
    month_7 = np.array([np.sin(2 * np.pi * 6 / 12), np.cos(2 * np.pi * 6 / 12)])
    checks["boundary_continuity"] = {
        "hours_23_to_0_sin_delta": float(abs(np.sin(2 * np.pi * 23 / 24) - np.sin(0.0))),
        "hours_23_to_0_cos_delta": float(abs(np.cos(2 * np.pi * 23 / 24) - np.cos(0.0))),
        "months_12_to_1_sin_delta": float(abs(np.sin(2 * np.pi * 11 / 12) - np.sin(0.0))),
        "months_12_to_1_cos_delta": float(abs(np.cos(2 * np.pi * 11 / 12) - np.cos(0.0))),
        "hours_23_to_0_distance": float(np.linalg.norm(hour_23 - hour_0)),
        "hours_23_to_0_closer_than_opposite_phase": bool(np.linalg.norm(hour_23 - hour_0) < np.linalg.norm(hour_12 - hour_0)),
        "months_12_to_1_distance": float(np.linalg.norm(month_12 - month_1)),
        "months_12_to_1_closer_than_opposite_phase": bool(np.linalg.norm(month_12 - month_1) < np.linalg.norm(month_7 - month_1)),
        "interpretation": "Cặp sin/cos đặt hai đầu chu kỳ lân cận trên đường tròn; sai khác biên là bước góc rời rạc, không phải phép đồng nhất 23 với 0.",
    }
    return checks


def build_feature_engineering_report(
    original_splits: dict[str, pd.DataFrame],
    engineered_splits: dict[str, pd.DataFrame],
    metadata_splits: dict[str, pd.DataFrame],
    target_splits: dict[str, pd.Series],
    summary: pd.DataFrame,
    peak_evidence: pd.DataFrame,
    schema: dict[str, Any],
    checksum_records: dict[str, dict[str, str | bool]],
) -> dict[str, Any]:
    """Tạo báo cáo nghiêm ngặt; chỉ mô tả target trên train."""
    alignments = {}
    validations = {}
    for name in SPLIT_NAMES:
        source = original_splits[name]
        engineered = engineered_splits[name]
        metadata = metadata_splits[name]
        target = target_splits[name]
        alignments[name] = bool(source.index.equals(engineered.index) and engineered.index.equals(metadata.index) and engineered.index.equals(target.index))
        validations[name] = validate_engineered_features(engineered, metadata)
    if not all(alignments.values()):
        raise ValueError("Phát hiện index X/y/metadata không đồng nhất sau Feature Engineering.")

    train = engineered_splits["train"]
    peak_evidence_records = peak_evidence.replace({np.nan: None}).to_dict(orient="records")
    return {
        "source_dataset": "data/processed/hour_cleaned.csv",
        "boundary_source": "outputs/eda/eda_scope.json",
        "split_sizes": {name: int(len(engineered_splits[name])) for name in SPLIT_NAMES},
        "original_feature_count": len(RAW_FEATURE_COLUMNS),
        "engineered_feature_count": len(ENGINEERED_FEATURES),
        "total_feature_count": len(ALL_FEATURE_COLUMNS),
        "engineered_feature_shapes": {name: list(engineered_splits[name].shape) for name in SPLIT_NAMES},
        "feature_rules": FEATURE_RULES,
        "train_feature_statistics": _train_feature_statistics(train),
        "train_peak_window_evidence": peak_evidence_records,
        "cyclic_encoding_checks": _cyclic_checks(engineered_splits),
        "calendar_consistency_checks": {
            name: {"mismatch_count": 0, "checked_against": ["dteday", "timestamp"]}
            for name in SPLIT_NAMES
        },
        "feature_target_alignment": alignments,
        "feature_validation": validations,
        "missing_value_checks": {
            name: {column: int(engineered_splits[name][column].isna().sum()) for column in ALL_FEATURE_COLUMNS}
            for name in SPLIT_NAMES
        },
        "finite_value_checks": {name: validations[name]["finite_numeric_values"] for name in SPLIT_NAMES},
        "leakage_checks": {
            "target_passed_to_feature_functions": False,
            "target_and_components_absent_from_X": True,
            "metadata_datetime_absent_from_X": True,
            "yr_used": False,
            "feature_generation_uses_future_or_target": False,
        },
        "dataset_integrity": {"protected_input_sha256": checksum_records, "protected_inputs_unchanged": all(item["unchanged"] for item in checksum_records.values())},
        "limitations": [
            "Giờ cao điểm 07-09, 16-19 và nonworking 12-16 là quy tắc ứng viên lấy cảm hứng từ train, chưa được xác nhận tối ưu.",
            "workingday=0 bao gồm ngày nghỉ cuối tuần và ngày lễ trong tuần; is_weekend được suy ra riêng từ weekday.",
            "Cyclical encoding giả định các bước giờ/tháng cách đều trên vòng; chưa so sánh bằng mô hình.",
            "Thời tiết quan sát lịch sử vẫn phải được thay bằng forecast/kịch bản khi dự đoán vận hành.",
            "Các đặc trưng không gian theo trạm, lag và rolling chưa thuộc phạm vi này.",
        ],
        "technical_validation": {"module_execution": "completed", "pytest": "not_run_by_module", "notebook": "not_run_by_module", "figures_visual_review": "pending_manual_check"},
        "student_review": {"feature_decisions": "pending_student_review", "academic_review_complete": False, "student_decision_count": int(summary["student_decision"].fillna("").astype(str).str.strip().ne("").sum())},
        "status": {"technical_complete": True, "student_review_pending": True, "academic_review_complete": False},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def export_feature_engineering_outputs(
    summary: pd.DataFrame,
    schema: dict[str, Any],
    peak_evidence: pd.DataFrame,
    report: dict[str, Any],
    output_dir: Path = PREPROCESSING_OUTPUT_DIR,
) -> None:
    """Xuất CSV/JSON UTF-8; không lưu các bản sao X/y."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / FEATURE_ENGINEERING_SUMMARY_PATH.name
    peak_path = output_dir / PEAK_WINDOW_EVIDENCE_PATH.name
    schema_path = output_dir / ENGINEERED_FEATURE_SCHEMA_PATH.name
    report_path = output_dir / FEATURE_ENGINEERING_REPORT_PATH.name
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    peak_evidence.to_csv(peak_path, index=False, encoding="utf-8-sig")
    schema_path.write_text(
        json.dumps(_json_safe(schema), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    _load_strict_json(schema_path)
    _load_strict_json(report_path)


def _load_strict_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"JSON constant không hợp lệ: {value}")),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _capture_checksums(paths: tuple[Path, ...] = PROTECTED_INPUT_PATHS) -> dict[Path, str]:
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu file cần kiểm tra toàn vẹn: {missing}")
    return {path: _sha256(path) for path in paths}


def _checksum_records(before: dict[Path, str], after: dict[Path, str]) -> dict[str, dict[str, str | bool]]:
    return {
        path.resolve().relative_to(PROJECT_ROOT).as_posix(): {
            "before": before[path], "after": after[path], "unchanged": before[path] == after[path]
        }
        for path in before
    }


def plot_cyclical_encoding(path: Path) -> plt.Figure:
    """Minh họa công thức chu kỳ; chỉ dùng lưới toán học, không phải dữ liệu nhu cầu."""
    hours = np.arange(25)  # Điểm cuối 24 lặp lại giờ 0 chỉ để khép đường minh họa.
    months = np.arange(13)  # Điểm cuối 13 lặp lại tháng 1.
    hour_angle = 2 * np.pi * hours / 24
    month_angle = 2 * np.pi * months / 12
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    axes[0].plot(hours, np.sin(hour_angle), marker="o", ms=3, color="#2563EB", label="hour_sin")
    axes[0].plot(hours, np.cos(hour_angle), marker="o", ms=3, color="#F97316", label="hour_cos")
    axes[0].axvline(23, color="#64748B", linestyle="--", linewidth=0.9)
    axes[0].set(title="Mã hóa chu kỳ 24 giờ", xlabel="Vị trí chu kỳ (giờ 24 lặp giờ 0 để khép đường)", ylabel="Giá trị sin/cos", xticks=range(0, 25, 2), ylim=(-1.15, 1.15))
    axes[0].legend()
    axes[1].plot(months, np.sin(month_angle), marker="o", color="#2563EB", label="month_sin")
    axes[1].plot(months, np.cos(month_angle), marker="o", color="#F97316", label="month_cos")
    axes[1].axvline(12, color="#64748B", linestyle="--", linewidth=0.9)
    axes[1].set(title="Mã hóa chu kỳ 12 tháng", xlabel="Vị trí chu kỳ (tháng 13 lặp tháng 1 để khép đường)", ylabel="Giá trị sin/cos", xticks=range(13), ylim=(-1.15, 1.15))
    axes[1].legend()
    fig.suptitle("Minh họa công thức cyclical encoding — không phải số liệu nhu cầu", fontsize=14)
    fig.text(0.5, 0.005, "Cặp sin/cos đặt thời điểm lên đường tròn đơn vị; không có target hoặc dữ liệu thuê xe trong hình.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


def plot_peak_hour_features(
    train_features: pd.DataFrame, train_target: pd.Series, path: Path
) -> plt.Figure:
    """Vẽ mean theo giờ/workingday từ train thực tế và tô các khoảng ứng viên."""
    validate_feature_input(train_features)
    if not train_features.index.equals(train_target.index):
        raise ValueError("train_target không cùng index với train_features.")
    frame = train_features.loc[:, ["hr", "workingday"]].copy()
    frame["cnt"] = pd.to_numeric(train_target, errors="raise")
    grouped = frame.groupby(["workingday", "hr"], observed=False)["cnt"].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(12, 6))
    styles = {0: ("Ngày không làm việc", "#F97316"), 1: ("Ngày làm việc", "#2563EB")}
    for day_type, (label, color) in styles.items():
        series = grouped.loc[day_type].reindex(range(24))
        n = int(frame["workingday"].eq(day_type).sum())
        ax.plot(range(24), series["mean"], marker="o", ms=4, color=color, label=f"{label} (n={n:,})")
    ax.axvspan(6.5, 9.5, color="#93C5FD", alpha=0.22, label="Ứng viên ngày làm việc 07-09")
    ax.axvspan(15.5, 19.5, color="#2563EB", alpha=0.12, label="Ứng viên ngày làm việc 16-19")
    ax.axvspan(11.5, 16.5, color="#FDBA74", alpha=0.22, label="Ứng viên ngày không làm việc 12-16")
    ax.set(title="Nhu cầu trung bình theo giờ và loại ngày — train", xlabel="Giờ trong ngày", ylabel="Số lượt thuê trung bình mỗi giờ", xticks=range(24))
    # Keep the legend outside the plotting area so it cannot cover later-hour
    # demand curves; reserve room below for both legend and source note.
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=8,
        frameon=True,
    )
    ax.grid(axis="y", alpha=0.25)
    fig.text(
        0.02,
        0.025,
        "Nguồn: UCI Bike Sharing; train 2011-01-01 00:00 đến 2012-03-15 23:00. "
        "Các vùng tô là giả thuyết, không phải ranh giới tối ưu.",
        ha="left",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.12, right=0.78, bottom=0.12, top=0.90)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


def main() -> None:
    """Chia theo mốc hiện có, tạo 9 đặc trưng trên bộ nhớ và xuất minh chứng."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    before = _capture_checksums()
    if not FEATURE_SCHEMA_PATH.is_file() or not SPLIT_SUMMARY_PATH.is_file() or not SPLIT_REPORT_PATH.is_file():
        raise FileNotFoundError("Thiếu một trong ba báo cáo Phần A; cần chạy src.data_splitting trước.")
    existing_split_report = _load_strict_json(SPLIT_REPORT_PATH)
    raw_schema = _load_strict_json(FEATURE_SCHEMA_PATH)
    raw_summary = pd.read_csv(SPLIT_SUMMARY_PATH)
    if raw_schema.get("raw_feature_columns") != list(RAW_FEATURE_COLUMNS):
        raise ValueError("feature_schema.json không khớp allowlist 11 cột đã chốt.")

    source = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    boundaries = load_temporal_boundaries()
    original_splits = split_data_by_time(source, boundaries)
    split_checks = validate_data_splits(source, original_splits, boundaries)
    separated = separate_features_target(original_splits)
    engineered: dict[str, pd.DataFrame] = {}
    metadata_splits: dict[str, pd.DataFrame] = {}
    target_splits: dict[str, pd.Series] = {}
    for name in SPLIT_NAMES:
        X = separated[name]["X"]
        metadata = separated[name]["metadata"]
        y = separated[name]["y"]
        engineered[name] = build_engineered_features(X, metadata)
        metadata_splits[name] = metadata
        target_splits[name] = y
        if not X.index.equals(engineered[name].index) or not X.index.equals(y.index) or not X.index.equals(metadata.index):
            raise ValueError(f"Index không còn khớp ở {name} sau khi tạo đặc trưng.")

    # Thống kê nhu cầu chỉ tính trên train, để đối chiếu giả thuyết khung giờ.
    train_peak = summarize_peak_windows(original_splits["train"].loc[:, RAW_FEATURE_COLUMNS], target_splits["train"])
    eda_evidence = _feature_evidence_lookup()
    summary = build_feature_engineering_summary(engineered["train"])
    schema = build_engineered_schema(engineered["train"])

    cyc_path = PREPROCESSING_FIGURES_DIR / "01_cyclical_encoding.png"
    peak_path = PREPROCESSING_FIGURES_DIR / "02_peak_hour_features.png"
    cyc_figure = plot_cyclical_encoding(cyc_path)
    plt.close(cyc_figure)
    peak_figure = plot_peak_hour_features(original_splits["train"].loc[:, RAW_FEATURE_COLUMNS], target_splits["train"], peak_path)
    plt.close(peak_figure)

    checksum_after = _capture_checksums()
    checksums = _checksum_records(before, checksum_after)
    if not all(value["unchanged"] for value in checksums.values()):
        raise RuntimeError("Một file đầu vào được bảo vệ đã thay đổi trong quá trình chạy.")
    report = build_feature_engineering_report(
        original_splits,
        engineered,
        metadata_splits,
        target_splits,
        summary,
        train_peak,
        schema,
        checksums,
    )
    report["split_integrity"] = split_checks
    report["eda_evidence_source"] = {
        "figure10": "outputs/eda/feature_evidence.csv; train-only workingday/hour statistics",
        "evidence_rows_available": sorted(eda_evidence),
        "source_scope": existing_split_report.get("temporal_boundaries", {}),
        "split_summary_rows": int(len(raw_summary)),
    }
    # Record image existence without claiming a manual visual review.
    report["technical_validation"]["figures"] = [
        {"path": path.relative_to(PROJECT_ROOT).as_posix(), "exists": path.is_file(), "bytes": path.stat().st_size, "visual_review": "pending_manual_check"}
        for path in (cyc_path, peak_path)
    ]
    # Summary/report are new outputs; protected data and prior-step reports are read-only.
    export_feature_engineering_outputs(summary, schema, train_peak, report)
    sizes = ", ".join(f"{name}={engineered[name].shape[0]}x{engineered[name].shape[1]}" for name in SPLIT_NAMES)
    print(f"Đã tạo 9 đặc trưng từ lịch/giờ trên ba tập: {sizes}.")
    print(f"Đã xuất summary, schema, report, bằng chứng khung giờ và 2 PNG trong {PREPROCESSING_OUTPUT_DIR.relative_to(PROJECT_ROOT)}.")
    print("Target chỉ được dùng để lập bảng bằng chứng khung giờ của train; không được truyền vào hàm tạo đặc trưng.")
    print("Các file dữ liệu, EDA và Phần A được giữ nguyên; trạng thái review học thuật vẫn chờ nhóm.")


if __name__ == "__main__":
    main()
