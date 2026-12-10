"""CSV bytes export for app-only prediction results; never writes files."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from bikeflow_app.contracts.contract_loader import OUTPUT_CONTRACT_PATH, strict_json_load
from bikeflow_app.exceptions import ExportPolicyPending


CONFIRMATION_PATH = Path("outputs/application/model_service/preparation/application_decision_confirmation_9b1.json")


class CsvExportService:
    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()
        self.contract = strict_json_load(self.root / OUTPUT_CONTRACT_PATH)
        confirmation = strict_json_load(self.root / CONFIRMATION_PATH)
        confirmed = set(confirmation.get("confirmed_decision_ids", []))
        if "DEC14" not in confirmed or confirmation.get("csv_export_app_only") is not True:
            raise ExportPolicyPending("CSV export chưa được xác nhận là app-only.")
        self.columns = self.contract["columns"]

    @staticmethod
    def _safe_text(value: object) -> object:
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value

    def to_csv_bytes(self, predictions: pd.DataFrame) -> bytes:
        permitted_columns = [self.columns]
        if "row_identity" not in self.columns:
            permitted_columns.append([*self.columns, "row_identity"])
        if list(predictions.columns) not in permitted_columns:
            raise ValueError("Prediction table không khớp output contract.")
        if "actual" in predictions.columns or "cnt" in predictions.columns:
            raise ValueError("Không được xuất actual target trong prediction CSV.")
        safe = predictions.copy(deep=True)
        for name in ("weather_source_or_scenario", "assumption_label", "method_id", "configuration_fingerprint"):
            safe[name] = safe[name].map(self._safe_text)
        buffer = io.StringIO(newline="")
        safe.to_csv(buffer, index=False, quoting=csv.QUOTE_MINIMAL, float_format="%.17g", lineterminator="\n")
        return buffer.getvalue().encode("utf-8")
