"""Làm sạch có kiểm soát cho UCI Bike Sharing - Bước 3.

Quy trình không sửa ``data/raw``; không điền giờ thiếu, không nội suy, không xóa
ngoại lai hợp lệ. Nếu phát hiện lỗi mới cần quyết định nghiệp vụ, chương trình dừng
thay vì tự động sửa hoặc loại bỏ dữ liệu.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import (
    BEFORE_AFTER_SUMMARY_PATH,
    CLEANED_HOUR_DATA_PATH,
    CLEANING_DECISIONS_PATH,
    CLEANING_OUTPUT_DIR,
    CLEANING_REPORT_PATH,
    DAY_DATA_PATH,
    EXPECTED_HOUR_COLUMNS,
    HOUR_DATA_PATH,
    MISSING_TIMESTAMPS_PATH,
    OUTLIER_SUMMARY_PATH,
    README_DATA_PATH,
    TARGET_OUTLIER_CANDIDATES_PATH,
)
from src.data_inspection import build_quality_report, build_timestamp
from src.data_loader import load_hour_data


CATEGORICAL_CODE_COLUMNS = (
    "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit",
)
COUNT_COLUMNS = ("instant", "casual", "registered", "cnt")
FLOAT_COLUMNS = ("temp", "atemp", "hum", "windspeed")
OUTLIER_COLUMNS = ("cnt", "temp", "atemp", "hum", "windspeed")


def sha256_file(path: Path) -> str:
    """Tính SHA-256 theo từng khối, không thay đổi tệp."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def raw_checksums() -> dict[str, str]:
    """Tính checksum của ba tệp raw cần bảo vệ."""
    return {
        path.name: sha256_file(path)
        for path in (HOUR_DATA_PATH, DAY_DATA_PATH, README_DATA_PATH)
    }


def validate_input_data(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Kiểm tra schema và trả báo cáo chất lượng mà không sửa đầu vào."""
    actual = tuple(dataframe.columns)
    if actual != EXPECTED_HOUR_COLUMNS:
        raise ValueError(
            "Schema đầu vào không đúng 17 cột raw theo thứ tự dự kiến. "
            f"Thực tế: {actual}"
        )
    return build_quality_report(dataframe)


def standardize_data_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Tạo bản sao có ngày/timestamp đúng kiểu và sắp xếp theo thời gian.

    Không ép giá trị lỗi thành thiếu. Mọi chuyển đổi không hợp lệ đều làm hàm
    phát sinh ``ValueError`` để nhóm xem xét thay vì âm thầm sửa dữ liệu.
    """
    result = dataframe.copy(deep=True)
    timestamps = build_timestamp(result)
    if timestamps.isna().any():
        raise ValueError(
            f"Có {int(timestamps.isna().sum())} timestamp không hợp lệ; chưa tự động sửa."
        )

    parsed_dates = pd.to_datetime(result["dteday"], format="%Y-%m-%d", errors="raise")
    result["dteday"] = parsed_dates

    for column in (*CATEGORICAL_CODE_COLUMNS, *COUNT_COLUMNS):
        numeric = pd.to_numeric(result[column], errors="raise")
        if numeric.isna().any() or not (numeric % 1 == 0).all():
            raise ValueError(f"Cột {column} phải là số nguyên không thiếu.")
        result[column] = numeric.astype("int64")

    for column in FLOAT_COLUMNS:
        numeric = pd.to_numeric(result[column], errors="raise").astype("float64")
        if not np.isfinite(numeric.to_numpy()).all():
            raise ValueError(f"Cột {column} chứa NaN hoặc Infinity.")
        result[column] = numeric

    result["timestamp"] = timestamps
    result = result.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return result


def inspect_missing_timestamps(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Liệt kê giờ thiếu trên lưới naive và thống kê phân bố, không thêm dòng."""
    timestamps = (
        pd.to_datetime(dataframe["timestamp"], errors="coerce")
        if "timestamp" in dataframe.columns
        else build_timestamp(dataframe)
    )
    valid = pd.DatetimeIndex(timestamps.dropna())
    if valid.empty:
        missing = pd.DatetimeIndex([])
        expected_count = 0
    else:
        grid = pd.date_range(valid.min(), valid.max(), freq="h")
        missing = grid.difference(valid.unique())
        expected_count = len(grid)

    missing_table = pd.DataFrame({"timestamp": missing})
    if missing_table.empty:
        for name in ("year", "month", "hour"):
            missing_table[name] = pd.Series(dtype="int64")
    else:
        missing_table["year"] = missing_table["timestamp"].dt.year
        missing_table["month"] = missing_table["timestamp"].dt.month
        missing_table["hour"] = missing_table["timestamp"].dt.hour

    ranges: list[dict[str, Any]] = []
    if len(missing):
        start = previous = missing[0]
        for current in missing[1:]:
            if current - previous != pd.Timedelta(hours=1):
                ranges.append(_range_record(start, previous))
                start = current
            previous = current
        ranges.append(_range_record(start, previous))

    def distribution(column: str) -> list[dict[str, int]]:
        if missing_table.empty:
            return []
        counts = missing_table[column].value_counts().sort_index()
        return [
            {column: int(value), "missing_hour_count": int(count)}
            for value, count in counts.items()
        ]

    summary = {
        "time_convention": (
            "Naive calendar-hour grid from dteday + hr; no timezone or DST adjustment."
        ),
        "expected_hour_count": int(expected_count),
        "observed_unique_hour_count": int(valid.nunique()),
        "missing_hour_count": int(len(missing)),
        "missing_hour_percentage": (
            float(len(missing) / expected_count * 100) if expected_count else 0.0
        ),
        "consecutive_missing_ranges": ranges,
        "longest_consecutive_missing_hours": max(
            (item["missing_hour_count"] for item in ranges), default=0
        ),
        "distribution_by_year": distribution("year"),
        "distribution_by_month": distribution("month"),
        "distribution_by_hour": distribution("hour"),
    }
    return missing_table, summary


def _range_record(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    return {
        "start": str(start),
        "end": str(end),
        "missing_hour_count": int((end - start) / pd.Timedelta(hours=1)) + 1,
    }


def inspect_duplicates(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Đếm duplicate theo quy ước mọi lần xuất hiện sau dòng đầu tiên."""
    timestamps = (
        pd.to_datetime(dataframe["timestamp"], errors="coerce")
        if "timestamp" in dataframe.columns
        else build_timestamp(dataframe)
    )
    original_columns = [column for column in EXPECTED_HOUR_COLUMNS if column in dataframe]
    return {
        "counting_convention": "duplicated(keep='first')",
        "fully_duplicated_rows": int(
            dataframe.duplicated(subset=original_columns, keep="first").sum()
        ),
        "duplicated_instant": int(
            dataframe["instant"].duplicated(keep="first").sum()
        ),
        "duplicated_timestamp": int(timestamps.duplicated(keep="first").sum()),
    }


def validate_value_domains(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Tái sử dụng miền đã kiểm chứng ở Bước 2 và kiểm tra số đếm nguyên."""
    report = build_quality_report(dataframe)
    checks = report["domain_checks"]
    for column in ("casual", "registered", "cnt"):
        numeric = pd.to_numeric(dataframe[column], errors="coerce")
        non_integer = numeric.notna() & (numeric % 1 != 0)
        checks[column]["non_integer_count"] = int(non_integer.sum())
        checks[column]["invalid_count"] += int(non_integer.sum())
    return checks


def detect_outliers_iqr(
    dataframe: pd.DataFrame,
    columns: Iterable[str] = OUTLIER_COLUMNS,
) -> pd.DataFrame:
    """Đánh dấu mô tả theo IQR; không xóa, cắt ngưỡng hay biến đổi giá trị."""
    records: list[dict[str, Any]] = []
    for column in columns:
        if column not in dataframe.columns:
            raise KeyError(f"Không tìm thấy cột khảo sát ngoại lai: {column}")
        numeric = pd.to_numeric(dataframe[column], errors="coerce")
        finite = numeric[np.isfinite(numeric)]
        if finite.empty:
            record = {
                "column_name": column,
                "valid_count": 0,
                "q1": None,
                "q3": None,
                "iqr": None,
                "lower_bound": None,
                "upper_bound": None,
                "below_lower_count": 0,
                "above_upper_count": 0,
                "outlier_count": 0,
                "outlier_percentage": 0.0,
            }
        else:
            q1 = float(finite.quantile(0.25))
            q3 = float(finite.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            below = int((finite < lower).sum())
            above = int((finite > upper).sum())
            record = {
                "column_name": column,
                "valid_count": int(len(finite)),
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "below_lower_count": below,
                "above_upper_count": above,
                "outlier_count": below + above,
                "outlier_percentage": float((below + above) / len(finite) * 100),
            }
        records.append(record)
    return pd.DataFrame(records)


def clean_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Áp dụng quyết định Bước 3: chỉ chuẩn hóa kiểu và thêm timestamp.

    Các vấn đề cần phán đoán (missing value, duplicate, sai miền, sai quan hệ
    mục tiêu) làm quy trình dừng; nhu cầu cao hợp lệ không bị xóa.
    """
    quality = validate_input_data(dataframe)
    blocking_counts = {
        "missing_values": quality["overview"]["total_missing_values"],
        "invalid_timestamps": quality["time_series"]["invalid_timestamp_count"],
        "full_duplicates": quality["duplicates"]["fully_duplicated_rows"],
        "instant_duplicates": quality["duplicates"]["duplicated_instant"],
        "timestamp_duplicates": quality["duplicates"]["duplicated_timestamp"],
        "domain_errors": sum(
            item.get("invalid_count", 0) for item in quality["domain_checks"].values()
        ),
        "target_identity_errors": quality["target_checks"]["identity_mismatch_count"],
    }
    detected = {key: value for key, value in blocking_counts.items() if value}
    if detected:
        raise ValueError(
            "Phát hiện vấn đề cần nhóm quyết định; chưa tự động sửa/xóa: "
            f"{detected}"
        )
    return standardize_data_types(dataframe)


def build_cleaning_decisions(
    missing_summary: dict[str, Any],
    outlier_summary: pd.DataFrame,
    observed_row_count: int,
) -> pd.DataFrame:
    """Ghi đúng hành động thực tế, không tuyên bố xử lý chưa thực hiện."""
    outlier_counts = outlier_summary.set_index("column_name")["outlier_count"].to_dict()
    rows = [
        ("D001", "Không có null trong bản ghi", "all", "isna", 0,
         "Giữ nguyên", "Không fillna/dropna", "Không có giá trị cần xử lý", 0, "applied"),
        ("D002", "Giờ không xuất hiện trên lưới naive", "timestamp", "date_range difference",
         missing_summary["missing_hour_count"], "Giữ nguyên quan sát", "Không thêm/nội suy",
         "Vắng bản ghi không đồng nghĩa cnt=0; tránh dùng tương lai", 0, "applied"),
        ("D003", "Không có duplicate", "all", "duplicated", 0,
         "Giữ nguyên", "Không xóa", "Không có bằng chứng trùng", 0, "applied"),
        ("D004", "Ngày đang là chuỗi trong CSV", "dteday,timestamp", "dtype/timestamp validation",
         observed_row_count, "Chuẩn hóa kiểu", "Chuyển datetime và thêm timestamp",
         "Quản lý thời gian nhất quán; CSV cần parse_dates khi đọc lại", observed_row_count, "applied"),
        ("D005", "Ứng viên ngoại lai IQR", "cnt,temp,atemp,hum,windspeed", "IQR 1.5",
         int(sum(outlier_counts.values())), "Giữ lại nếu hợp lệ", "Không xóa/cắt/biến đổi",
         "Ngoại lai thống kê không tự động là lỗi dữ liệu", 0, "applied"),
        ("D006", "Leakage", "casual,registered,cnt,instant", "quan hệ/ý nghĩa cột", 4,
         "Giữ để đối chiếu", "Không tạo X ở Bước 3",
         "Sẽ loại khỏi tập đặc trưng phù hợp ở Bước 5", 0, "documented"),
    ]
    return pd.DataFrame(
        rows,
        columns=("decision_id", "issue", "affected_column", "detection_method",
                 "detected_count", "proposed_action", "applied_action", "reason",
                 "affected_rows", "status"),
    )


def build_before_after_summary(
    before: pd.DataFrame,
    after: pd.DataFrame,
    before_quality: dict[str, Any],
    after_quality: dict[str, Any],
) -> pd.DataFrame:
    """So sánh các chỉ số quan trọng trước và sau."""
    metrics = [
        ("row_count", len(before), len(after), "Không xóa hoặc thêm bản ghi"),
        ("column_count", before.shape[1], after.shape[1], "Bổ sung timestamp"),
        ("missing_values", before_quality["overview"]["total_missing_values"],
         after_quality["overview"]["total_missing_values"], "Không điền thiếu"),
        ("full_duplicates", before_quality["duplicates"]["fully_duplicated_rows"],
         after_quality["duplicates"]["fully_duplicated_rows"], "Không xóa duplicate"),
        ("invalid_timestamps", before_quality["time_series"]["invalid_timestamp_count"],
         after_quality["time_series"]["invalid_timestamp_count"], "Timestamp hợp lệ"),
        ("missing_calendar_hours", before_quality["time_series"]["missing_hour_count"],
         after_quality["time_series"]["missing_hour_count"], "Không thêm 165 giờ"),
        ("target_identity_mismatches",
         before_quality["target_checks"]["identity_mismatch_count"],
         after_quality["target_checks"]["identity_mismatch_count"],
         "Bảo toàn cnt = casual + registered"),
    ]
    table = pd.DataFrame(
        metrics,
        columns=("metric", "before_cleaning", "after_cleaning", "explanation"),
    )
    table.insert(
        3,
        "difference",
        pd.to_numeric(table["after_cleaning"]) - pd.to_numeric(table["before_cleaning"]),
    )
    return table


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, pd.Index, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def build_cleaning_report(
    before: pd.DataFrame,
    after: pd.DataFrame,
    before_quality: dict[str, Any],
    after_quality: dict[str, Any],
    missing_summary: dict[str, Any],
    outlier_summary: pd.DataFrame,
    decisions: pd.DataFrame,
    checksums_before: dict[str, str],
    checksums_after: dict[str, str],
) -> dict[str, Any]:
    """Tạo báo cáo JSON truy vết đầy đủ quyết định và giới hạn."""
    report = {
        "scope": "Bước 3 - làm sạch có kiểm soát, không tạo đặc trưng/mô hình",
        "shape_before": list(before.shape),
        "shape_after": list(after.shape),
        "rows_removed": int(len(before) - len(after)),
        "rows_added": int(max(len(after) - len(before), 0)),
        "values_modified": 0,
        "columns_added": [column for column in after.columns if column not in before.columns],
        "data_types_before": before.dtypes.astype(str).to_dict(),
        "data_types_after": after.dtypes.astype(str).to_dict(),
        "missing_before": int(before.isna().sum().sum()),
        "missing_after": int(after.isna().sum().sum()),
        "duplicates_before": before_quality["duplicates"],
        "duplicates_after": after_quality["duplicates"],
        "invalid_timestamps_before": before_quality["time_series"]["invalid_timestamp_count"],
        "invalid_timestamps_after": after_quality["time_series"]["invalid_timestamp_count"],
        "missing_timestamps": missing_summary,
        "invalid_domain_values_before": int(sum(
            item.get("invalid_count", 0) for item in before_quality["domain_checks"].values()
        )),
        "invalid_domain_values_after": int(sum(
            item.get("invalid_count", 0) for item in after_quality["domain_checks"].values()
        )),
        "outlier_analysis": outlier_summary.to_dict(orient="records"),
        "target_checks_before": before_quality["target_checks"],
        "target_checks_after": after_quality["target_checks"],
        "decisions": decisions.to_dict(orient="records"),
        "unresolved_issues": [
            "Metadata UCI hiện tại khác README cục bộ về 17379/17389 instance.",
            "Ánh xạ tên season khác nhau giữa nguồn; giữ mã số trung tính.",
            "Công thức chuyển temp/atemp về Celsius chưa thống nhất; không chuyển đổi.",
            "weekday được đối chiếu thực nghiệm; README không ghi ánh xạ chi tiết.",
            "165 giờ vắng mặt chưa rõ nguyên nhân; không thêm hoặc nội suy.",
        ],
        "leakage_notes": {
            "exclude_from_X": ["instant", "casual", "registered", "cnt"],
            "review_for_long_horizon": ["yr"],
            "rule": "Không tạo X/y hoặc đặc trưng từ cnt ở Bước 3.",
        },
        "raw_checksums_before": checksums_before,
        "raw_checksums_after": checksums_after,
        "raw_checksums_match": checksums_before == checksums_after,
    }
    return _json_safe(report)


def save_cleaned_data(dataframe: pd.DataFrame, path: Path = CLEANED_HOUR_DATA_PATH) -> None:
    """Lưu CSV processed; ngày và timestamp dùng định dạng rõ ràng, không có index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    to_save = dataframe.copy()
    to_save["dteday"] = pd.to_datetime(to_save["dteday"]).dt.strftime("%Y-%m-%d")
    to_save["timestamp"] = pd.to_datetime(to_save["timestamp"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    to_save.to_csv(path, index=False, encoding="utf-8")


def save_outputs(
    cleaned: pd.DataFrame,
    missing_table: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    target_candidates: pd.DataFrame,
    before_after: pd.DataFrame,
    decisions: pd.DataFrame,
    cleaning_report: dict[str, Any],
) -> None:
    """Lưu dữ liệu processed và sáu báo cáo Bước 3."""
    CLEANING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_cleaned_data(cleaned)
    missing_table.to_csv(MISSING_TIMESTAMPS_PATH, index=False, encoding="utf-8-sig")
    outlier_summary.to_csv(OUTLIER_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    target_candidates.to_csv(
        TARGET_OUTLIER_CANDIDATES_PATH, index=False, encoding="utf-8-sig"
    )
    before_after.to_csv(BEFORE_AFTER_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    decisions.to_csv(CLEANING_DECISIONS_PATH, index=False, encoding="utf-8-sig")
    CLEANING_REPORT_PATH.write_text(
        json.dumps(cleaning_report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def main() -> None:
    """Chạy quy trình hoàn chỉnh và tự kiểm tra dữ liệu đã ghi lại."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    checksums_before = raw_checksums()
    raw = load_hour_data()
    before_quality = validate_input_data(raw)
    cleaned = clean_data(raw)
    after_quality = build_quality_report(cleaned)
    missing_table, missing_summary = inspect_missing_timestamps(cleaned)
    outliers = detect_outliers_iqr(cleaned)

    cnt_upper = float(
        outliers.loc[outliers["column_name"] == "cnt", "upper_bound"].iloc[0]
    )
    target_columns = (
        "timestamp", "hr", "workingday", "season", "weathersit", "temp", "cnt"
    )
    target_candidates = cleaned.loc[cleaned["cnt"] > cnt_upper, target_columns].copy()
    decisions = build_cleaning_decisions(missing_summary, outliers, len(raw))
    before_after = build_before_after_summary(
        raw, cleaned, before_quality, after_quality
    )

    checksums_after = raw_checksums()
    report = build_cleaning_report(
        raw, cleaned, before_quality, after_quality, missing_summary, outliers,
        decisions, checksums_before, checksums_after,
    )
    save_outputs(
        cleaned, missing_table, outliers, target_candidates,
        before_after, decisions, report,
    )

    reloaded = pd.read_csv(
        CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"]
    )
    if reloaded.shape != cleaned.shape:
        raise AssertionError("Kích thước dữ liệu đọc lại không khớp.")
    if not reloaded["timestamp"].is_monotonic_increasing:
        raise AssertionError("Dữ liệu processed chưa sắp xếp theo timestamp.")
    raw_cnt = raw.set_index("instant")["cnt"].sort_index()
    cleaned_cnt = reloaded.set_index("instant")["cnt"].sort_index()
    pd.testing.assert_series_equal(raw_cnt, cleaned_cnt, check_names=False)
    if checksums_before != checksums_after:
        raise AssertionError("Checksum raw thay đổi trong lần chạy.")

    print(f"Đã làm sạch có kiểm soát: {raw.shape} -> {cleaned.shape}")
    print(
        f"Giữ {len(cleaned)} bản ghi; thêm cột timestamp; "
        f"không thêm {missing_summary['missing_hour_count']} giờ khuyết."
    )
    print(f"Đã lưu dữ liệu: {CLEANED_HOUR_DATA_PATH}")
    print(f"Đã lưu báo cáo: {CLEANING_OUTPUT_DIR}")


if __name__ == "__main__":
    main()

