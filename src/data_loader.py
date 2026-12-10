"""Hàm đọc dữ liệu gốc ở chế độ không chỉnh sửa tệp nguồn."""

from pathlib import Path

import pandas as pd

from src.config import EXPECTED_HOUR_COLUMNS, HOUR_DATA_PATH


def load_hour_data(path: Path = HOUR_DATA_PATH) -> pd.DataFrame:
    """Đọc hour.csv và kiểm tra nhanh schema, không biến đổi dữ liệu gốc."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    dataframe = pd.read_csv(path)
    actual_columns = tuple(dataframe.columns)
    if actual_columns != EXPECTED_HOUR_COLUMNS:
        raise ValueError(
            "Schema hour.csv không đúng như dự kiến. "
            f"Thực tế: {actual_columns}"
        )
    return dataframe

