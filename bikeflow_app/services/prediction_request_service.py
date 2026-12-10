"""Calendar-to-raw-input adapter for prediction request previews.

This module validates and prepares requests only. It never loads a model or
executes prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Mapping, Sequence

import pandas as pd

from bikeflow_app.exceptions import InputValidationError
from bikeflow_app.services.input_validator import InputValidator
from bikeflow_app.services.prediction_service import PredictionService


@dataclass(frozen=True)
class PreparedPredictionRequest:
    mode: str
    raw_inputs: pd.DataFrame
    metadata: list[dict[str, Any]]
    validation_status: str = "VALIDATED_PREVIEW_ONLY"


class PredictionRequestService:
    """Build canonical 11-column frames from explicit calendar/weather input."""

    def __init__(self, contract: dict[str, Any]):
        self.contract = contract
        self.validator = InputValidator(contract)

    @staticmethod
    def _date(value: date | datetime) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        raise InputValidationError("Vui lòng chọn một ngày hợp lệ.")

    @staticmethod
    def _calendar_fields(day: date, hour: int, season: int, holiday: int,
                         workingday: int) -> dict[str, int]:
        if isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour <= 23:
            raise InputValidationError("Giờ phải là số nguyên từ 0 đến 23.")
        # Python weekday is Monday=0; the accepted application contract is Sunday=0.
        weekday = (day.weekday() + 1) % 7
        return {
            "season": season,
            "mnth": day.month,
            "hr": hour,
            "holiday": holiday,
            "weekday": weekday,
            "workingday": workingday,
        }

    @staticmethod
    def _metadata(timestamp: datetime, origin: datetime, index: int,
                  scenario: str, assumption: str, row_identity: str) -> dict[str, Any]:
        return {
            "timestamp": timestamp.isoformat(timespec="seconds"),
            "forecast_origin": origin.isoformat(timespec="seconds"),
            "forecast_hour_index": index,
            "weather_source_or_scenario": scenario,
            "assumption_label": assumption,
            "row_identity": row_identity,
        }

    def prepare_single_hour(
        self, *, selected_date: date | datetime, hour: int, season: int,
        holiday: int, workingday: int, weather: Mapping[str, Any],
        scenario_label: str, assumption_label: str,
    ) -> PreparedPredictionRequest:
        day = self._date(selected_date)
        if not scenario_label.strip() or not assumption_label.strip():
            raise InputValidationError("Cần ghi nhãn kịch bản và giả định đầu vào.")
        row = self._calendar_fields(day, hour, season, holiday, workingday) | dict(weather)
        timestamp = datetime.combine(day, time(hour=hour))
        raw = self.validator.build_ordered_input_dataframe([row])
        self.validator.validate_calendar_consistency(
            timestamp, raw.iloc[0].to_dict(), weekday_code_convention="sunday_zero"
        )
        metadata = [self._metadata(
            timestamp, timestamp, hour, scenario_label.strip(), assumption_label.strip(),
            f"request_single_{timestamp:%Y%m%dT%H%M}",
        )]
        PredictionService.validate_request_shape("single_hour", metadata)
        return PreparedPredictionRequest("single_hour", raw, metadata)

    def prepare_fixed_origin_24_hour(
        self, *, selected_date: date | datetime, season: int, holiday: int,
        workingday: int, hourly_weather: Sequence[Mapping[str, Any]],
        scenario_label: str, assumption_label: str,
    ) -> PreparedPredictionRequest:
        day = self._date(selected_date)
        if len(hourly_weather) != 24:
            raise InputValidationError("Cần nhập đủ 24 bộ weather input, mỗi giờ một bộ.")
        if not scenario_label.strip() or not assumption_label.strip():
            raise InputValidationError("Cần ghi nhãn kịch bản và giả định đầu vào.")
        origin = datetime.combine(day, time.min)
        rows: list[dict[str, Any]] = []
        metadata: list[dict[str, Any]] = []
        for hour, weather in enumerate(hourly_weather):
            timestamp = origin + timedelta(hours=hour)
            rows.append(self._calendar_fields(day, hour, season, holiday, workingday) | dict(weather))
            metadata.append(self._metadata(
                timestamp, origin, hour, scenario_label.strip(), assumption_label.strip(),
                f"request_daily_{timestamp:%Y%m%dT%H%M}",
            ))
        raw = self.validator.build_ordered_input_dataframe(rows)
        for (_, row), meta in zip(raw.iterrows(), metadata):
            self.validator.validate_calendar_consistency(
                meta["timestamp"], row.to_dict(), weekday_code_convention="sunday_zero"
            )
        PredictionService.validate_request_shape("fixed_origin_24_hour", metadata)
        return PreparedPredictionRequest("fixed_origin_24_hour", raw, metadata)
