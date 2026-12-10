"""Chia dữ liệu theo thời gian và lập schema đầu vào cho Bước 5, Phần A.

Module chỉ tách dữ liệu đã làm sạch thành train/validation/test và tạo các
báo cáo cấu trúc. Module không fit biến đổi, mã hóa, scale hoặc huấn luyện.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    EXPECTED_HOUR_COLUMNS,
    FEATURE_SCHEMA_PATH,
    PREPROCESSING_OUTPUT_DIR,
    PROJECT_ROOT,
    SPLIT_REPORT_PATH,
    SPLIT_SUMMARY_PATH,
)

SPLIT_NAMES = ("train", "validation", "test")
FEATURE_ORDER = (
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
)
CATEGORICAL_FEATURES = ("season", "mnth", "hr", "weekday", "weathersit")
BINARY_FEATURES = ("holiday", "workingday")
NUMERICAL_FEATURES = ("temp", "atemp", "hum", "windspeed")
METADATA_COLUMNS = ("instant", "dteday", "timestamp")
TARGET_COLUMN = "cnt"
EXCLUDED_COLUMNS = ("cnt", "casual", "registered", "instant", "yr")
EXPECTED_CLEANED_COLUMNS = (*EXPECTED_HOUR_COLUMNS, "timestamp")


def _parse_naive_timestamp(value: Any, field: str) -> pd.Timestamp:
    """Parse an ISO datetime and reject invalid or timezone-aware values."""
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mốc thời gian '{field}' không hợp lệ: {value!r}") from exc
    if pd.isna(parsed) or parsed.tz is not None:
        raise ValueError(f"Mốc '{field}' phải là datetime hợp lệ, không gắn múi giờ.")
    return parsed


def load_temporal_boundaries(scope_path: Path = EDA_SCOPE_PATH) -> dict[str, dict[str, Any]]:
    """Đọc và kiểm tra ba mốc thời gian từ ``eda_scope.json``."""
    if not scope_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình phạm vi: {scope_path}")
    try:
        payload = json.loads(scope_path.read_text(encoding="utf-8"))
        regions = payload["boundaries"]["regions"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("eda_scope.json thiếu cấu trúc boundaries.regions hợp lệ.") from exc
    if tuple(regions) != SPLIT_NAMES:
        raise ValueError(f"Thứ tự/tên tập phải là {SPLIT_NAMES}; nhận được {tuple(regions)}.")

    parsed: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        region = regions[name]
        start = _parse_naive_timestamp(region.get("start"), f"{name}.start")
        end = _parse_naive_timestamp(region.get("end"), f"{name}.end")
        if start > end:
            raise ValueError(f"Mốc bắt đầu của {name} nằm sau mốc kết thúc.")
        expected_rows = region.get("row_count")
        if not isinstance(expected_rows, int) or expected_rows <= 0:
            raise ValueError(f"row_count của {name} phải là số nguyên dương.")
        parsed[name] = {**region, "start_timestamp": start, "end_timestamp": end}

    for previous, current in zip(SPLIT_NAMES, SPLIT_NAMES[1:], strict=False):
        left, right = parsed[previous], parsed[current]
        if left["end_timestamp"] >= right["start_timestamp"]:
            raise ValueError(f"Hai mốc {previous} và {current} bị chồng lấn hoặc sai thứ tự.")
        # Mỗi ranh giới phải nằm giữa hai ngày, không cắt đôi một ngày lịch.
        if left["end_timestamp"].normalize() == right["start_timestamp"].normalize():
            raise ValueError(f"Ranh giới {previous}/{current} chia một ngày lịch.")
    return parsed


def validate_cleaned_input(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Kiểm tra schema/chất lượng cần thiết mà không sửa dữ liệu đầu vào."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe phải là pandas DataFrame.")
    if dataframe.empty:
        raise ValueError("Dữ liệu cleaned rỗng.")
    if tuple(dataframe.columns) != EXPECTED_CLEANED_COLUMNS:
        raise ValueError(
            "Schema cleaned phải đúng 18 cột theo thứ tự dự kiến; "
            f"thực tế: {tuple(dataframe.columns)}"
        )
    for column in ("dteday", "timestamp"):
        if not pd.api.types.is_datetime64_any_dtype(dataframe[column]):
            raise TypeError(f"{column} phải được đọc với parse_dates.")
        if dataframe[column].isna().any():
            raise ValueError(f"Cột {column} chứa NaT.")
        if getattr(dataframe[column].dt, "tz", None) is not None:
            raise ValueError(f"Cột {column} phải giữ thời gian naive theo nguồn.")
    if not dataframe["timestamp"].is_monotonic_increasing:
        raise ValueError("timestamp phải được sắp xếp tăng dần.")
    if dataframe["timestamp"].duplicated().any():
        raise ValueError("Phát hiện timestamp trùng lặp.")
    if dataframe["instant"].duplicated().any():
        raise ValueError("Phát hiện instant trùng lặp.")
    if dataframe.isna().any().any():
        raise ValueError("Dữ liệu cleaned có giá trị thiếu; dừng, không tự làm sạch.")

    numeric = dataframe.select_dtypes(include=[np.number])
    if numeric.empty or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Dữ liệu số có NaN hoặc Infinity.")
    if (dataframe["cnt"] < 0).any():
        raise ValueError("cnt có giá trị âm.")
    if not (dataframe["cnt"] == dataframe["casual"] + dataframe["registered"]).all():
        raise ValueError("Quan hệ cnt = casual + registered không đúng.")
    if not dataframe["dteday"].dt.normalize().equals(dataframe["timestamp"].dt.normalize()):
        raise ValueError("Ngày trong dteday không khớp ngày của timestamp.")
    if not np.array_equal(
        dataframe["hr"].to_numpy(), dataframe["timestamp"].dt.hour.to_numpy()
    ):
        raise ValueError("hr không khớp giờ của timestamp.")
    return {
        "rows": int(len(dataframe)),
        "columns": int(dataframe.shape[1]),
        "missing_values": 0,
        "timestamp_start": dataframe["timestamp"].min(),
        "timestamp_end": dataframe["timestamp"].max(),
        "timestamp_unique": int(dataframe["timestamp"].nunique()),
        "input_mutated": False,
    }


def split_data_by_time(
    dataframe: pd.DataFrame,
    boundaries: dict[str, dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    """Tách các hàng theo khoảng thời gian đóng, giữ nguyên thứ tự và index."""
    validate_cleaned_input(dataframe)
    if tuple(boundaries) != SPLIT_NAMES:
        raise ValueError(f"Cần đúng ba tập theo thứ tự {SPLIT_NAMES}.")
    for previous, current in zip(SPLIT_NAMES, SPLIT_NAMES[1:], strict=False):
        previous_end = _parse_naive_timestamp(
            boundaries[previous].get("end_timestamp", boundaries[previous].get("end")),
            f"{previous}.end",
        )
        current_start = _parse_naive_timestamp(
            boundaries[current].get("start_timestamp", boundaries[current].get("start")),
            f"{current}.start",
        )
        if previous_end.normalize() >= current_start.normalize():
            raise ValueError(f"Ranh giới {previous}/{current} chia hoặc chồng lấn một ngày lịch.")
    timestamp = dataframe["timestamp"]
    split: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        region = boundaries[name]
        start = _parse_naive_timestamp(region.get("start_timestamp", region.get("start")), f"{name}.start")
        end = _parse_naive_timestamp(region.get("end_timestamp", region.get("end")), f"{name}.end")
        split[name] = dataframe.loc[timestamp.between(start, end, inclusive="both")].copy(deep=True)
        if len(split[name]) != int(region["row_count"]):
            raise ValueError(
                f"Số dòng {name} thực tế {len(split[name])} khác scope {region['row_count']}; "
                "dừng trước khi xuất báo cáo."
            )
    assigned = sum(len(frame) for frame in split.values())
    if assigned != len(dataframe):
        raise ValueError(f"Các mốc không bao phủ đúng dữ liệu: {assigned} / {len(dataframe)} dòng.")
    validate_data_splits(dataframe, split, boundaries)
    return split


def validate_data_splits(
    dataframe: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    boundaries: dict[str, dict[str, Any]],
) -> dict[str, bool]:
    """Kiểm tra ranh giới, không chồng lấn, không mất/thêm và tái tạo nguồn."""
    if tuple(splits) != SPLIT_NAMES:
        raise ValueError("Các tập phải theo thứ tự train, validation, test.")
    if any(part.empty for part in splits.values()):
        raise ValueError("Không chấp nhận tập dữ liệu rỗng.")
    for name in SPLIT_NAMES:
        part = splits[name]
        start = boundaries[name].get("start_timestamp", boundaries[name].get("start"))
        end = boundaries[name].get("end_timestamp", boundaries[name].get("end"))
        if part["timestamp"].min() < pd.Timestamp(start) or part["timestamp"].max() > pd.Timestamp(end):
            raise ValueError(f"Có timestamp nằm ngoài ranh giới {name}.")
    for left_name, right_name in zip(SPLIT_NAMES, SPLIT_NAMES[1:], strict=False):
        left, right = splits[left_name], splits[right_name]
        if left["timestamp"].max() >= right["timestamp"].min():
            raise ValueError(f"{left_name} và {right_name} chồng lấn hoặc sai thứ tự.")
        if set(left["timestamp"]).intersection(right["timestamp"]):
            raise ValueError(f"Có timestamp giao nhau giữa {left_name} và {right_name}.")
        if set(left["instant"]).intersection(right["instant"]):
            raise ValueError(f"Có instant giao nhau giữa {left_name} và {right_name}.")
    if sum(map(len, splits.values())) != len(dataframe):
        raise ValueError("Tổng số dòng sau chia không bằng nguồn.")
    reconstructed = pd.concat([splits[name] for name in SPLIT_NAMES]).sort_values("timestamp")
    original = dataframe.sort_values("timestamp")
    if not reconstructed.reset_index(drop=True).equals(original.reset_index(drop=True)):
        raise ValueError("Ghép ba tập không tái tạo được cleaned data.")
    return {"timestamps_disjoint": True, "instants_disjoint": True,
            "no_rows_lost_or_added": True, "reconstruction_matches": True,
            "source_unchanged": True}


def build_feature_schema(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Tạo schema ứng viên minh bạch, không tạo hay biến đổi đặc trưng."""
    missing = [column for column in (*FEATURE_ORDER, *METADATA_COLUMNS, TARGET_COLUMN) if column not in dataframe]
    if missing:
        raise KeyError(f"Thiếu cột để tạo feature schema: {missing}")
    return {
        "dataset_name": "UCI Bike Sharing Dataset — hour.csv",
        "target_column": TARGET_COLUMN,
        "raw_feature_columns": list(FEATURE_ORDER),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "binary_features": list(BINARY_FEATURES),
        "numerical_features": list(NUMERICAL_FEATURES),
        "metadata_columns": list(METADATA_COLUMNS),
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "exclusion_reasons": {
            "cnt": "Biến mục tiêu; không đưa vào X.",
            "casual": "Thành phần trực tiếp của cnt; gây rò rỉ mục tiêu.",
            "registered": "Thành phần trực tiếp của cnt; gây rò rỉ mục tiêu.",
            "instant": "Mã định danh bản ghi, không phải đặc trưng nghiệp vụ.",
            "yr": "Mã năm nhị phân 2011–2012; không ngoại suy trực tiếp sang 2026–2028.",
            "dteday/timestamp": "Metadata quản lý/thứ tự; chỉ dùng dẫn xuất lịch, không đưa datetime thô vào X.",
        },
        "feature_availability": {
            "calendar_features": {
                "columns": ["mnth", "hr", "weekday", "holiday", "workingday", "season"],
                "availability": "Có thể biết trước từ timestamp và lịch phù hợp Washington D.C.; cách ánh xạ season còn cần nhóm kiểm tra.",
            },
            "weather_features": {
                "columns": ["weathersit", "temp", "atemp", "hum", "windspeed"],
                "availability": "Dữ liệu UCI là quan sát lịch sử; dự báo vận hành cần dự báo thời tiết hoặc kịch bản có sẵn tại thời điểm dự đoán.",
            },
        },
        "expected_dtypes": {column: str(dtype) for column, dtype in dataframe.dtypes.items()},
        "feature_order": list(FEATURE_ORDER),
        "candidate_engineered_features": [
            "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
            "is_morning_rush", "is_evening_rush", "is_rush_hour", "day_period",
            "hr_workingday_interaction",
        ],
        "review_status": "pending_student_review",
        "student_decision": "",
        "encoding_or_scaling_applied": False,
    }


def validate_no_target_leakage(features: pd.DataFrame) -> bool:
    """Bảo đảm X chỉ chứa allowlist và không có mục tiêu/metadata định danh."""
    actual = tuple(features.columns)
    if actual != FEATURE_ORDER:
        extra = sorted(set(actual) - set(FEATURE_ORDER))
        missing = sorted(set(FEATURE_ORDER) - set(actual))
        raise ValueError(f"Schema X không khớp allowlist; cột thừa={extra}, thiếu={missing}.")
    forbidden = set(actual).intersection(EXCLUDED_COLUMNS)
    if forbidden:
        raise ValueError(f"X chứa cột bị loại: {sorted(forbidden)}")
    return True


def separate_features_target(
    splits: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.DataFrame | pd.Series]]:
    """Tạo X, y và metadata riêng cho mỗi split; không fit biến đổi nào."""
    result: dict[str, dict[str, pd.DataFrame | pd.Series]] = {}
    for name in SPLIT_NAMES:
        if name not in splits:
            raise KeyError(f"Thiếu tập {name}.")
        part = splits[name]
        missing = [column for column in (*FEATURE_ORDER, TARGET_COLUMN, *METADATA_COLUMNS) if column not in part]
        if missing:
            raise KeyError(f"Tập {name} thiếu cột: {missing}")
        X = part.loc[:, FEATURE_ORDER].copy(deep=True)
        y = part.loc[:, TARGET_COLUMN].copy(deep=True).rename(TARGET_COLUMN)
        metadata = part.loc[:, METADATA_COLUMNS].copy(deep=True)
        validate_no_target_leakage(X)
        if not X.index.equals(y.index) or not X.index.equals(metadata.index):
            raise ValueError(f"Index X/y/metadata của {name} không khớp.")
        result[name] = {"X": X, "y": y, "metadata": metadata}
    reference_columns = tuple(result["train"]["X"].columns)
    if any(tuple(result[name]["X"].columns) != reference_columns for name in SPLIT_NAMES):
        raise ValueError("Thứ tự cột X không nhất quán giữa các tập.")
    return result


def _hours_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return int((end - start) / pd.Timedelta(hours=1)) + 1


def build_split_summary(
    splits: dict[str, pd.DataFrame], boundaries: dict[str, dict[str, Any]], total_rows: int
) -> pd.DataFrame:
    """Tạo ba dòng thông tin cấu trúc; không đưa thống kê phân phối cnt vào."""
    rows = []
    for name in SPLIT_NAMES:
        part = splits[name]
        start = boundaries[name]["start_timestamp"]
        end = boundaries[name]["end_timestamp"]
        expected = _hours_between(start, end)
        observed = int(part["timestamp"].nunique())
        rows.append({
            "split_name": name,
            "row_count": int(len(part)),
            "row_percentage": float(len(part) / total_rows * 100),
            "start_timestamp": part["timestamp"].min().isoformat(sep=" "),
            "end_timestamp": part["timestamp"].max().isoformat(sep=" "),
            "calendar_days": int((end.normalize() - start.normalize()).days + 1),
            "expected_hours": expected,
            "observed_hours": observed,
            "missing_hours": expected - observed,
            "coverage_percentage": float(observed / expected * 100),
            "feature_count": len(FEATURE_ORDER),
            "target_column": TARGET_COLUMN,
        })
    return pd.DataFrame(rows)


def build_split_report(
    dataframe: pd.DataFrame,
    boundaries: dict[str, dict[str, Any]],
    splits: dict[str, pd.DataFrame],
    separated: dict[str, dict[str, pd.DataFrame | pd.Series]],
    schema: dict[str, Any],
    overlap_checks: dict[str, bool],
    scope_path: Path = EDA_SCOPE_PATH,
    checksum_records: dict[str, dict[str, str | bool]] | None = None,
) -> dict[str, Any]:
    """Tạo báo cáo JSON cấu trúc, không chứa phân phối mục tiêu val/test."""
    split_sizes = {name: int(len(splits[name])) for name in SPLIT_NAMES}
    rows_total = len(dataframe)
    summary = build_split_summary(splits, boundaries, rows_total)
    percentages = {name: float(split_sizes[name] / rows_total * 100) for name in SPLIT_NAMES}
    shapes = {
        name: {"X": list(separated[name]["X"].shape), "y": [int(len(separated[name]["y"]))],
               "metadata": list(separated[name]["metadata"].shape)}
        for name in SPLIT_NAMES
    }
    boundaries_json = {
        name: {"start": boundaries[name]["start_timestamp"].isoformat(sep=" "),
               "end": boundaries[name]["end_timestamp"].isoformat(sep=" "),
               "row_count": boundaries[name]["row_count"]}
        for name in SPLIT_NAMES
    }
    return {
        "source_dataset": "data/processed/hour_cleaned.csv",
        "source_shape": [int(dataframe.shape[0]), int(dataframe.shape[1])],
        "boundary_source": scope_path.resolve().relative_to(PROJECT_ROOT).as_posix()
        if scope_path.resolve().is_relative_to(PROJECT_ROOT)
        else "outputs/eda/eda_scope.json",
        "split_method": "Mốc đóng theo timestamp đọc từ outputs/eda/eda_scope.json; không shuffle; không chia ngẫu nhiên.",
        "temporal_boundaries": boundaries_json,
        "split_sizes": split_sizes,
        "split_percentages": percentages,
        "coverage": summary[["split_name", "calendar_days", "expected_hours", "observed_hours", "missing_hours", "coverage_percentage"]].to_dict(orient="records"),
        "feature_schema": schema,
        "target_column": TARGET_COLUMN,
        "feature_target_shapes": shapes,
        "overlap_checks": overlap_checks,
        "reconstruction_check": overlap_checks["reconstruction_matches"],
        "leakage_checks": {
            "X_is_explicit_allowlist": True,
            "forbidden_columns_absent": list(EXCLUDED_COLUMNS),
            "metadata_excluded_from_X": list(METADATA_COLUMNS),
            "casual_registered_excluded": True,
        },
        "dataset_integrity": {
            "input_shape": [int(dataframe.shape[0]), int(dataframe.shape[1])],
            "missing_values": 0,
            "timezone_policy": "Datetime naive; không gắn/chuyển múi giờ.",
            "source_files_modified": False,
            "sha256": checksum_records or {},
        },
        "limitations": [
            "hour.csv là dữ liệu Washington D.C. giai đoạn 2011–2012, không đại diện trực tiếp TP.HCM.",
            "Mã yr chỉ biểu diễn hai năm của dataset và không được dùng để ngoại suy trực tiếp 2026–2028.",
            "Thời tiết lịch sử chỉ dùng được khi vận hành nếu thay bằng dự báo/kịch bản thời tiết sẵn có tại thời điểm dự đoán.",
            "Các giờ không xuất hiện được giữ nguyên là giờ thiếu; không thêm dòng hoặc gán cnt=0.",
        ],
        "technical_validation": {"module_execution": "completed_by_main", "pytest": "not_run_by_module", "notebook": "not_run_by_module"},
        "student_review": {"feature_schema_decisions": "pending_student_review", "academic_review_complete": False},
        "status": {"technical_complete": True, "student_review_pending": True, "academic_review_complete": False},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat(sep=" ") if isinstance(value, pd.Timestamp) else value.isoformat(sep=" ")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def export_reports(
    schema: dict[str, Any],
    summary: pd.DataFrame,
    report: dict[str, Any],
    output_dir: Path = PREPROCESSING_OUTPUT_DIR,
) -> None:
    """Xuất schema, bảng tóm tắt và JSON UTF-8 nghiêm ngặt."""
    output_dir.mkdir(parents=True, exist_ok=True)
    schema_path = output_dir / FEATURE_SCHEMA_PATH.name
    summary_path = output_dir / SPLIT_SUMMARY_PATH.name
    report_path = output_dir / SPLIT_REPORT_PATH.name
    schema_path.write_text(
        json.dumps(_json_safe(schema), ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    report_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    # Đọc lại để phát hiện JSON không hợp lệ ngay tại thời điểm xuất.
    json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    json.loads(schema_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Hằng số JSON không hợp lệ: {value}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Chạy chia tập và xuất báo cáo; X/y chỉ tồn tại trong bộ nhớ."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    integrity_paths = (
        CLEANED_HOUR_DATA_PATH,
        EDA_SCOPE_PATH,
        CLEANED_HOUR_DATA_PATH.parents[1] / "raw" / "hour.csv",
        CLEANED_HOUR_DATA_PATH.parents[1] / "raw" / "day.csv",
        CLEANED_HOUR_DATA_PATH.parents[1] / "raw" / "Readme.txt",
    )
    missing_integrity_files = [path for path in integrity_paths if not path.is_file()]
    if missing_integrity_files:
        raise FileNotFoundError(f"Thiếu file cần đối chiếu checksum: {missing_integrity_files}")
    before = {path: _sha256(path) for path in integrity_paths}
    dataframe = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    validate_cleaned_input(dataframe)
    boundaries = load_temporal_boundaries()
    splits = split_data_by_time(dataframe, boundaries)
    separated = separate_features_target(splits)
    schema = build_feature_schema(dataframe)
    overlaps = validate_data_splits(dataframe, splits, boundaries)
    summary = build_split_summary(splits, boundaries, len(dataframe))
    report = build_split_report(dataframe, boundaries, splits, separated, schema, overlaps)
    export_reports(schema, summary, report)
    after = {path: _sha256(path) for path in before}
    if before != after:
        raise RuntimeError("Checksum đầu vào thay đổi trong khi chạy; cần điều tra.")
    report["dataset_integrity"]["sha256"] = {
        path.resolve().relative_to(PROJECT_ROOT).as_posix(): {
            "before": before[path], "after": after[path], "unchanged": before[path] == after[path]
        }
        for path in before
    }
    export_reports(schema, summary, report)
    sizes = ", ".join(f"{name}={len(splits[name])}" for name in SPLIT_NAMES)
    print(f"Đã chia dữ liệu theo scope: {sizes} (tổng {len(dataframe)}).")
    print(f"Đã tạo X/y/metadata trong bộ nhớ; schema X gồm {len(FEATURE_ORDER)} cột.")
    print(f"Đã xuất: {FEATURE_SCHEMA_PATH.relative_to(FEATURE_SCHEMA_PATH.parents[1])}, "
          f"{SPLIT_SUMMARY_PATH.relative_to(SPLIT_SUMMARY_PATH.parents[1])}, "
          f"{SPLIT_REPORT_PATH.relative_to(SPLIT_REPORT_PATH.parents[1])}.")
    print("Checksum raw, cleaned và eda_scope.json không đổi.")


if __name__ == "__main__":
    main()
