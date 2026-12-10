"""Map plain-language calendar and weather choices to the locked raw schema."""

from __future__ import annotations

from datetime import date
import math
from typing import Any

from bikeflow_app.exceptions import InputValidationError


# Season codes follow the Readme.txt shipped with the dataset used by this
# project. It explicitly gives 1=spring, 2=summer, 3=fall, 4=winter.
SEASON_CODES = {
    "Mùa xuân": 1,
    "Mùa hạ": 2,
    "Mùa thu": 3,
    "Mùa đông": 4,
}

WEATHER_CODES = {
    "Trời quang, ít mây": 1,
    "Nhiều mây, sương mù": 2,
    "Mưa nhẹ hoặc tuyết nhẹ": 3,
    "Thời tiết khắc nghiệt": 4,
}

# The local dataset README reports normalized fields but temp/atemp conversion
# provenance conflicts with other documentation. These are disclosed,
# relative source-scale assumptions, not physical-unit conversions.
TEMPERATURE_LEVEL_VALUES = {"Mát": 0.25, "Ôn hòa": 0.50, "Ấm": 0.75}
WIND_LEVEL_VALUES = {"Nhẹ": 0.25, "Vừa": 0.50, "Mạnh": 0.75}


def season_code(name: str) -> int:
    try:
        return SEASON_CODES[name]
    except KeyError as exc:
        raise InputValidationError("Vui lòng chọn một mùa trong năm.") from exc


def workingday_code(selected_date: date, holiday: bool) -> int:
    if not isinstance(holiday, bool):
        raise InputValidationError("Thông tin ngày lễ không hợp lệ.")
    # Python is Monday=0; the project convention is Sunday=0, Saturday=6.
    weekday_sunday_zero = (selected_date.weekday() + 1) % 7
    is_weekend = weekday_sunday_zero in {0, 6}
    return int(not is_weekend and not holiday)


def weekday_name(selected_date: date) -> str:
    names = ("Chủ nhật", "Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy")
    return names[(selected_date.weekday() + 1) % 7]


def weather_inputs(
    *,
    condition: str,
    temperature: str,
    feels_like: str,
    humidity: float,
    wind: str,
) -> dict[str, Any]:
    try:
        weather_code = WEATHER_CODES[condition]
        return {
            "weathersit": weather_code,
            "temp": TEMPERATURE_LEVEL_VALUES[temperature],
            "atemp": TEMPERATURE_LEVEL_VALUES[feels_like],
            "hum": _humidity_fraction(humidity),
            "windspeed": WIND_LEVEL_VALUES[wind],
        }
    except KeyError as exc:
        raise InputValidationError("Hãy chọn đầy đủ các điều kiện thời tiết.") from exc


def _humidity_fraction(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputValidationError("Độ ẩm phải nằm trong khoảng 0–100%.")
    if not 0 <= value <= 100:
        raise InputValidationError("Độ ẩm phải nằm trong khoảng 0–100%.")
    return float(value) / 100.0

