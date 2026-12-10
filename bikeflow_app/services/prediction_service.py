"""Prediction interfaces. Production use remains authorization-gated."""

from __future__ import annotations

from datetime import datetime, timedelta
from numbers import Real
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from bikeflow_app.contracts.contract_loader import OUTPUT_CONTRACT_PATH, strict_json_load
from bikeflow_app.exceptions import InputValidationError, PredictionOutputError
from bikeflow_app.services.input_validator import InputValidator


class PredictionAuthorizer(Protocol):
    def require(self, capability: str) -> None: ...


class Predictor(Protocol):
    def predict_raw(self, ordered_raw_inputs: pd.DataFrame) -> Any: ...


class PredictionOutputService:
    def __init__(self, output_columns: list[str], configuration_fingerprint: str):
        self.columns = output_columns
        self.configuration_fingerprint = configuration_fingerprint

    def build(self, raw: Any, metadata: list[dict[str, Any]]) -> pd.DataFrame:
        values = np.asarray(raw)
        if values.ndim != 1 or len(values) != len(metadata):
            raise PredictionOutputError("Model output phải là vector một chiều, cùng số dòng input.")
        if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            raise PredictionOutputError("Model output phải gồm giá trị số hữu hạn.")
        frame = pd.DataFrame(metadata)
        required = {"timestamp", "forecast_origin", "forecast_hour_index", "weather_source_or_scenario", "assumption_label"}
        if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
            raise PredictionOutputError("Prediction metadata thiếu trường bắt buộc.")
        try:
            for value in frame["timestamp"]:
                datetime.fromisoformat(str(value))
            for value in frame["forecast_origin"]:
                datetime.fromisoformat(str(value))
        except (TypeError, ValueError) as exc:
            raise PredictionOutputError("Timestamp/origin output metadata must be ISO datetimes.") from exc
        indices = frame["forecast_hour_index"].tolist()
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value <= 23 for value in indices):
            raise PredictionOutputError("forecast_hour_index must be an integer in 0-23.")
        frame["method_id"] = "random_forest_reference"
        frame["configuration_fingerprint"] = self.configuration_fingerprint
        frame["raw_prediction"] = values.astype(float)
        frame["clipped_prediction"] = np.maximum(values.astype(float), 0.0)
        if frame["timestamp"].duplicated().any():
            raise PredictionOutputError("Timestamp prediction bị trùng.")
        output_columns = list(self.columns)
        # Keep request identity explicit when the caller supplied it. The saved
        # output contract predates row_identity; this application-only extension
        # does not alter the research or canonical contract.
        if "row_identity" in frame.columns:
            if frame["row_identity"].isna().any() or frame["row_identity"].duplicated().any():
                raise PredictionOutputError("row_identity phải đầy đủ và duy nhất.")
            if "row_identity" in output_columns:
                raise PredictionOutputError("row_identity không được khai báo hai lần trong output contract.")
            output_columns.append("row_identity")
        if set(output_columns) != set(frame.columns) or len(output_columns) != len(frame.columns):
            raise PredictionOutputError("Output schema không khớp application output contract.")
        return frame.loc[:, output_columns]


class PredictionService:
    def __init__(self, contract: dict[str, Any], authorizer: PredictionAuthorizer,
                 predictor: Predictor, output_service: PredictionOutputService):
        self.contract = contract
        self.validator = InputValidator(contract)
        self.authorizer = authorizer
        self.predictor = predictor
        self.output_service = output_service

    @staticmethod
    def validate_request_shape(mode: str, metadata: list[dict[str, Any]]) -> None:
        if mode == "single_hour":
            if len(metadata) != 1:
                raise InputValidationError("Single-hour request phải có đúng một dòng.")
            return
        if mode != "fixed_origin_24_hour" or len(metadata) != 24:
            raise InputValidationError("Request phải là single-hour hoặc đủ 24 giờ.")
        try:
            stamps = [datetime.fromisoformat(str(row["timestamp"])) for row in metadata]
            origins = [datetime.fromisoformat(str(row["forecast_origin"])) for row in metadata]
            indices = [row["forecast_hour_index"] for row in metadata]
        except (KeyError, TypeError, ValueError) as exc:
            raise InputValidationError("Timestamp/origin metadata phải là ISO datetime hợp lệ.") from exc
        if origins[0].hour != 0 or any(origin != origins[0] for origin in origins):
            raise InputValidationError("24-hour request cần một forecast origin lúc 00:00 thống nhất.")
        if [stamp for stamp in stamps] != [stamps[0] + timedelta(hours=i) for i in range(24)]:
            raise InputValidationError("24-hour timestamps phải liên tiếp, bắt đầu tại forecast origin.")
        if indices != list(range(24)):
            raise InputValidationError("forecast_hour_index phải theo thứ tự 0–23.")
        if stamps[0] != origins[0]:
            raise InputValidationError("Giờ đầu tiên phải trùng forecast origin.")

    def predict(self, rows: Any, metadata: list[dict[str, Any]], *, mode: str) -> pd.DataFrame:
        self.authorizer.require("demo_prediction")
        self.validate_request_shape(mode, metadata)
        ordered = self.validator.build_ordered_input_dataframe(rows, allow_reorder=False)
        if len(ordered) != len(metadata):
            raise InputValidationError("Số hàng raw input và metadata không khớp.")
        for (_, raw_row), meta in zip(ordered.iterrows(), metadata):
            self.validator.validate_calendar_consistency(
                str(meta["timestamp"]), raw_row.to_dict(), weekday_code_convention="sunday_zero"
            )
        raw = self.predictor.predict_raw(ordered)
        return self.output_service.build(raw, metadata)


def build_output_service(workspace_root: Path) -> PredictionOutputService:
    contract = strict_json_load(workspace_root / OUTPUT_CONTRACT_PATH)
    columns = contract.get("columns")
    if not isinstance(columns, list) or not contract.get("no_actual_target_in_prediction_output"):
        raise PredictionOutputError("Application output contract không hợp lệ.")
    canonical_path = workspace_root / "outputs/application/preparation/reconciliation/canonical_application_input_contract.json"
    canonical = strict_json_load(canonical_path)
    return PredictionOutputService(columns, canonical["model"]["configuration_fingerprint"])
