"""Fail-closed validation of the ordered 11-field application input contract."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd

from bikeflow_app.exceptions import DecisionPendingError, InputValidationError


FORBIDDEN_FIELDS = {
    "cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period",
    "hour_workingday", "is_rush_hour", "is_nonworking_peak",
}


class InputValidator:
    def __init__(self, contract: dict[str, Any]):
        self.contract = contract
        self.features = contract["input_schema"]["ordered_raw_features"]
        self.names = [item["name"] for item in self.features]
        self.by_name = {item["name"]: item for item in self.features}
        if len(self.names) != 11 or len(set(self.names)) != 11:
            raise InputValidationError("Canonical input schema không hợp lệ.")

    def _validate_row(self, row: Mapping[str, Any], *, allow_reorder: bool) -> dict[str, int | float]:
        if not isinstance(row, Mapping):
            raise InputValidationError("Mỗi input phải là object gồm các raw features.")
        keys = list(row.keys())
        if len(keys) != len(set(keys)):
            raise InputValidationError("Input có tên field trùng lặp.")
        forbidden = sorted(FORBIDDEN_FIELDS.intersection(map(str, keys)))
        if forbidden:
            raise InputValidationError(f"Model input chứa field bị cấm: {forbidden}.")
        missing = [name for name in self.names if name not in row]
        unexpected = [str(name) for name in keys if name not in self.names]
        if missing or unexpected:
            raise InputValidationError(
                f"Sai schema raw input; thiếu={missing}, field ngoài schema={unexpected}."
            )
        if not allow_reorder and keys != self.names:
            raise InputValidationError("Raw feature order phải khớp canonical order.")

        result: dict[str, int | float] = {}
        for item in self.features:
            name = item["name"]
            value = row[name]
            if value is None:
                raise InputValidationError(f"{name} không được thiếu.")
            if isinstance(value, bool) or not isinstance(value, Real):
                raise InputValidationError(f"{name} phải là giá trị số theo contract.")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise InputValidationError(f"{name} phải hữu hạn.")
            if item["dtype"] == "int64":
                if not numeric.is_integer():
                    raise InputValidationError(f"{name} chỉ nhận mã nguyên, không nhận số thập phân.")
                domain = item.get("domain", {})
                lower, upper = domain.get("minimum"), domain.get("maximum")
                if lower is not None and numeric < lower or upper is not None and numeric > upper:
                    raise InputValidationError(f"{name} nằm ngoài domain đã xác nhận.")
                result[name] = int(numeric)
            elif item["dtype"] == "float64":
                domain = item.get("domain", {})
                lower, upper = domain.get("minimum"), domain.get("maximum")
                if lower is not None and numeric < lower or upper is not None and numeric > upper:
                    raise InputValidationError(f"{name} nằm ngoài domain đã xác nhận.")
                result[name] = numeric
            else:
                raise InputValidationError(f"Data type trong contract không hỗ trợ: {name}.")
        return result

    def validate_single_input(self, row: Mapping[str, Any], *, allow_reorder: bool = False) -> dict[str, int | float]:
        return self._validate_row(row, allow_reorder=allow_reorder)

    def validate_batch_input(
        self, rows: Iterable[Mapping[str, Any]] | pd.DataFrame, *, allow_reorder: bool = False
    ) -> list[dict[str, int | float]]:
        if isinstance(rows, pd.DataFrame):
            if rows.columns.duplicated().any():
                raise InputValidationError("Batch DataFrame có duplicate column names.")
            records = rows.to_dict(orient="records")
            if list(rows.columns) != self.names and not allow_reorder:
                raise InputValidationError("Batch DataFrame columns phải đúng canonical order.")
        else:
            if isinstance(rows, (str, bytes, Mapping)):
                raise InputValidationError("Batch input phải là iterable các row objects.")
            records = list(rows)
        if not records:
            raise InputValidationError("Batch input không được rỗng.")
        return [self._validate_row(row, allow_reorder=allow_reorder) for row in records]

    def build_ordered_input_dataframe(
        self, rows: Iterable[Mapping[str, Any]] | pd.DataFrame, *, allow_reorder: bool = False
    ) -> pd.DataFrame:
        validated = self.validate_batch_input(rows, allow_reorder=allow_reorder)
        frame = pd.DataFrame(validated, columns=self.names)
        if list(frame.columns) != self.names or len(frame) != len(validated):
            raise InputValidationError("Không thể tạo DataFrame theo canonical schema.")
        return frame

    @staticmethod
    def validate_calendar_consistency(
        timestamp: str | datetime,
        raw_row: Mapping[str, Any],
        *,
        weekday_code_convention: str | None = None,
    ) -> None:
        """Check only explicit calendar fields; never infer season or hidden codes."""
        try:
            moment = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(timestamp)
        except (TypeError, ValueError) as exc:
            raise InputValidationError("Timestamp metadata phải là ISO datetime hợp lệ.") from exc
        if raw_row.get("mnth") != moment.month or raw_row.get("hr") != moment.hour:
            raise InputValidationError("Timestamp month/hour không khớp raw calendar fields.")
        if weekday_code_convention is None:
            raise DecisionPendingError("Weekday consistency cần policy lịch đã xác nhận.")
        if weekday_code_convention == "sunday_zero":
            expected = (moment.weekday() + 1) % 7
        elif weekday_code_convention == "monday_zero":
            expected = moment.weekday()
        else:
            raise DecisionPendingError("Weekday code convention chưa được đặc tả trong contract.")
        if raw_row.get("weekday") != expected:
            raise InputValidationError("Timestamp weekday không khớp raw weekday code.")

