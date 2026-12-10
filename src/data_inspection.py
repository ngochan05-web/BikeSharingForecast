"""Khảo sát cấu trúc và chất lượng dữ liệu cho Bước 2.

Mô-đun chỉ đọc dữ liệu gốc và ghi báo cáo dẫn xuất. Không làm sạch, điền thiếu,
nội suy hay thay đổi ``data/raw``.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_SUMMARY_PATH,
    DATA_QUALITY_REPORT_PATH,
    DESCRIPTIVE_STATISTICS_PATH,
    OUTPUT_DIR,
)
from src.data_loader import load_hour_data


def build_timestamp(dataframe: pd.DataFrame) -> pd.Series:
    """Ghép ``dteday`` và ``hr`` thành timestamp tạm, giữ nguyên index.

    Ngày hoặc giờ không hợp lệ được biểu diễn bằng ``NaT`` để báo cáo chất
    lượng có thể đếm chúng. Hàm không sửa ``dataframe`` và không gắn múi giờ.
    """
    required = {"dteday", "hr"}
    missing_columns = required.difference(dataframe.columns)
    if missing_columns:
        raise KeyError(f"Thiếu cột để tạo timestamp: {sorted(missing_columns)}")

    dates = pd.to_datetime(dataframe["dteday"], format="%Y-%m-%d", errors="coerce")
    hours = pd.to_numeric(dataframe["hr"], errors="coerce")
    valid_hours = hours.notna() & hours.between(0, 23) & (hours % 1 == 0)
    safe_hours = hours.where(valid_hours)
    timestamps = dates + pd.to_timedelta(safe_hours, unit="h")
    timestamps.name = "timestamp"
    return timestamps


def build_column_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng thống kê thiếu và số giá trị duy nhất theo từng cột."""
    total_rows = int(dataframe.shape[0])
    non_null = dataframe.count().astype("int64")
    missing = dataframe.isna().sum().astype("int64")
    if total_rows == 0:
        missing_percentage = pd.Series(0.0, index=dataframe.columns)
    else:
        missing_percentage = missing.div(total_rows).mul(100.0)

    return pd.DataFrame(
        {
            "column_name": dataframe.columns,
            "data_type": dataframe.dtypes.astype(str).to_numpy(),
            "total_rows": total_rows,
            "non_null_count": non_null.to_numpy(),
            "missing_count": missing.to_numpy(),
            "missing_percentage": missing_percentage.to_numpy(),
            "unique_count": dataframe.nunique(dropna=True).astype("int64").to_numpy(),
        }
    )


def build_descriptive_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Tạo thống kê cho cột số và gắn nhóm biến để tránh diễn giải sai."""
    numeric = dataframe.select_dtypes(include="number")
    statistic_columns = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    if numeric.shape[1] == 0:
        return pd.DataFrame(
            columns=["variable_group", *statistic_columns,
                     "zero_count", "negative_count", "missing_count"]
        )

    statistics = numeric.describe(percentiles=[0.25, 0.5, 0.75]).T
    statistics = statistics.reindex(columns=statistic_columns)

    categorical = {
        "season", "yr", "mnth", "hr", "holiday", "weekday",
        "workingday", "weathersit",
    }
    identifier = {"instant"}
    target = {"cnt"}

    def variable_group(column: str) -> str:
        if column in identifier:
            return "identifier"
        if column in target:
            return "target_quantitative"
        if column in categorical:
            return "categorical_code"
        return "quantitative"

    statistics.insert(
        0, "variable_group", [variable_group(column) for column in statistics.index]
    )
    statistics["zero_count"] = (numeric == 0).sum().astype("int64")
    statistics["negative_count"] = (numeric < 0).sum().astype("int64")
    statistics["missing_count"] = numeric.isna().sum().astype("int64")
    statistics.index.name = "column_name"
    return statistics


def _serializable(value: Any) -> Any:
    """Chuyển kiểu Pandas/NumPy thành JSON chuẩn, không phát sinh NaN/Infinity."""
    if isinstance(value, dict):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, pd.Index, np.ndarray)):
        return [_serializable(item) for item in value]
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _consecutive_ranges(timestamps: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Gom các timestamp thiếu liền nhau thành khoảng giờ."""
    if timestamps.empty:
        return []
    ordered = timestamps.sort_values()
    ranges: list[dict[str, Any]] = []
    start = previous = ordered[0]
    for current in ordered[1:]:
        if current - previous != pd.Timedelta(hours=1):
            ranges.append(
                {"start": str(start), "end": str(previous),
                 "missing_hour_count": int((previous - start) / pd.Timedelta(hours=1)) + 1}
            )
            start = current
        previous = current
    ranges.append(
        {"start": str(start), "end": str(previous),
         "missing_hour_count": int((previous - start) / pd.Timedelta(hours=1)) + 1}
    )
    return ranges


def _domain_check(
    series: pd.Series,
    *,
    allowed: set[int] | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
) -> dict[str, Any]:
    """Đếm giá trị ngoài miền; giá trị thiếu được báo riêng, không coi là ngoài miền."""
    non_null = series.dropna()
    invalid = pd.Series(False, index=non_null.index)
    if allowed is not None:
        invalid |= ~non_null.isin(allowed)
    numeric = pd.to_numeric(non_null, errors="coerce")
    invalid |= numeric.isna()
    if minimum is not None:
        invalid |= numeric < minimum
    if maximum is not None:
        invalid |= numeric > maximum
    invalid_values = non_null[invalid]
    return {
        "invalid_count": int(invalid.sum()),
        "invalid_values": sorted(str(value) for value in invalid_values.unique()),
        "missing_count": int(series.isna().sum()),
    }


def build_quality_report(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Phát hiện vấn đề chất lượng, không sửa hoặc xóa bản ghi."""
    timestamps = build_timestamp(dataframe)
    valid_timestamps = pd.DatetimeIndex(timestamps.dropna())
    invalid_timestamp_count = int(timestamps.isna().sum())

    if valid_timestamps.empty:
        expected_grid = pd.DatetimeIndex([])
        missing_timestamps = pd.DatetimeIndex([])
        timestamp_min = timestamp_max = None
    else:
        timestamp_min = valid_timestamps.min()
        timestamp_max = valid_timestamps.max()
        expected_grid = pd.date_range(timestamp_min, timestamp_max, freq="h")
        missing_timestamps = expected_grid.difference(valid_timestamps.unique())

    expected_hour_count = len(expected_grid)
    missing_hour_count = len(missing_timestamps)
    missing_hour_percentage = (
        missing_hour_count / expected_hour_count * 100.0
        if expected_hour_count else 0.0
    )

    domain_rules = {
        "season": {"allowed": {1, 2, 3, 4}},
        "yr": {"allowed": {0, 1}},
        "mnth": {"allowed": set(range(1, 13))},
        "hr": {"allowed": set(range(24))},
        "holiday": {"allowed": {0, 1}},
        "weekday": {"allowed": set(range(7))},
        "workingday": {"allowed": {0, 1}},
        "weathersit": {"allowed": {1, 2, 3, 4}},
        "temp": {"minimum": 0.0, "maximum": 1.0},
        "atemp": {"minimum": 0.0, "maximum": 1.0},
        "hum": {"minimum": 0.0, "maximum": 1.0},
        "windspeed": {"minimum": 0.0, "maximum": 1.0},
        "casual": {"minimum": 0.0},
        "registered": {"minimum": 0.0},
        "cnt": {"minimum": 0.0},
    }
    domain_checks = {
        column: _domain_check(dataframe[column], **rules)
        if column in dataframe.columns
        else {"error": "missing_column"}
        for column, rules in domain_rules.items()
    }

    target_columns = {"cnt", "casual", "registered"}
    if target_columns.issubset(dataframe.columns):
        checkable = dataframe[list(target_columns)].notna().all(axis=1)
        identity = dataframe["cnt"].eq(dataframe["casual"] + dataframe["registered"])
        identity_match_count = int((checkable & identity).sum())
        identity_mismatch_count = int((checkable & ~identity).sum())
        identity_uncheckable_count = int((~checkable).sum())
        cnt_negative_count = int(dataframe["cnt"].lt(0).sum())
        cnt_zero_count = int(dataframe["cnt"].eq(0).sum())
        cnt_missing_count = int(dataframe["cnt"].isna().sum())
    else:
        identity_match_count = identity_mismatch_count = 0
        identity_uncheckable_count = len(dataframe)
        cnt_negative_count = cnt_zero_count = cnt_missing_count = None

    instant_duplicates = (
        int(dataframe["instant"].duplicated(keep="first").sum())
        if "instant" in dataframe.columns else None
    )
    report = {
        "report_scope": {
            "step": "Bước 2 - phát hiện và báo cáo, không làm sạch",
            "time_convention": (
                "Timestamp naive tạo từ dteday + hr; lưới giờ lịch liên tục. "
                "Không gắn múi giờ và không điều chỉnh daylight saving time vì nguồn "
                "không cung cấp căn cứ múi giờ trong các trường dữ liệu."
            ),
        },
        "overview": {
            "row_count": int(dataframe.shape[0]),
            "column_count": int(dataframe.shape[1]),
            "total_missing_values": int(dataframe.isna().sum().sum()),
            "data_types": dataframe.dtypes.astype(str).to_dict(),
            "memory_bytes_deep": int(dataframe.memory_usage(index=True, deep=True).sum()),
        },
        "duplicates": {
            "counting_convention": (
                "duplicated(keep='first'): bản ghi xuất hiện sau bản đầu tiên được đếm là trùng."
            ),
            "fully_duplicated_rows": int(dataframe.duplicated(keep="first").sum()),
            "duplicated_instant": instant_duplicates,
            "duplicated_timestamp": int(timestamps.dropna().duplicated(keep="first").sum()),
        },
        "time_series": {
            "timestamp_min": timestamp_min,
            "timestamp_max": timestamp_max,
            "invalid_timestamp_count": invalid_timestamp_count,
            "unique_timestamp_count": int(valid_timestamps.nunique()),
            "expected_calendar_hour_count": expected_hour_count,
            "observed_valid_timestamp_count": int(timestamps.notna().sum()),
            "missing_hour_count": missing_hour_count,
            "missing_hour_percentage": missing_hour_percentage,
            "missing_timestamps": list(missing_timestamps),
            "consecutive_missing_ranges": _consecutive_ranges(missing_timestamps),
            "is_chronologically_sorted": bool(timestamps.dropna().is_monotonic_increasing),
        },
        "domain_checks": domain_checks,
        "target_checks": {
            "identity": "cnt = casual + registered",
            "identity_match_count": identity_match_count,
            "identity_mismatch_count": identity_mismatch_count,
            "identity_uncheckable_missing_count": identity_uncheckable_count,
            "cnt_negative_count": cnt_negative_count,
            "cnt_zero_count": cnt_zero_count,
            "cnt_missing_count": cnt_missing_count,
            "leakage_warning": (
                "casual và registered là thành phần trực tiếp của cnt, không dùng làm đầu vào."
            ),
        },
    }
    return _serializable(report)


def save_outputs(
    column_summary: pd.DataFrame,
    descriptive_statistics: pd.DataFrame,
    quality_report: dict[str, Any],
) -> None:
    """Lưu ba báo cáo dẫn xuất ngoài data/raw."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    column_summary.to_csv(COLUMN_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    descriptive_statistics.to_csv(
        DESCRIPTIVE_STATISTICS_PATH, index=True, encoding="utf-8-sig"
    )
    DATA_QUALITY_REPORT_PATH.write_text(
        json.dumps(quality_report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def main() -> None:
    """Đọc dữ liệu, tạo ba báo cáo và không thay đổi dữ liệu gốc."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dataframe = load_hour_data()
    print(f"Đã đọc hour.csv: {dataframe.shape[0]} dòng x {dataframe.shape[1]} cột")
    column_summary = build_column_summary(dataframe)
    descriptive_statistics = build_descriptive_statistics(dataframe)
    quality_report = build_quality_report(dataframe)
    save_outputs(column_summary, descriptive_statistics, quality_report)
    print(f"Đã lưu báo cáo tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

