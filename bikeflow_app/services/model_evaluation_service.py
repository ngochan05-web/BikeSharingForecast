"""Read-only access to explicitly allowlisted model-evaluation summaries."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from bikeflow_app.exceptions import ArtifactError


SOURCE_REGISTRY = Path("outputs/application/submission_integrity/model_evaluation_registry.json")
PINNED_SOURCE_REGISTRY_SHA256 = "c010069b13059ed81e675027a9e57c01bd0a06e3112fe75c32693070f9f5ebe8"
SCOPE = "application:model_evaluation"
_FORBIDDEN_NAMES = (
    "daily_demand.csv", "oof_predictions", "test_predictions", "residual_analysis_records",
    "residual_analysis_observations", "grouped_error_analysis_records",
    "grouped_error_analysis_observations", "top20", "largest_errors", "actual_targets",
    "frozen_predictions",
)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _strict_json(content: bytes) -> Any:
    return json.loads(
        content.decode("utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


class ModelEvaluationService:
    """Fail-closed loader for the approved aggregate evidence used by page 9E."""

    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()
        self.audit: list[dict[str, Any]] = []
        registry_path = (self.root / SOURCE_REGISTRY).resolve()
        if self.root not in registry_path.parents or not registry_path.is_file():
            raise ArtifactError("Allowlist Model Evaluation không tồn tại trong workspace tin cậy.")
        registry_bytes = registry_path.read_bytes()
        if _sha256(registry_bytes) != PINNED_SOURCE_REGISTRY_SHA256:
            raise ArtifactError("Allowlist Model Evaluation không khớp SHA-256 đã ghim.")
        try:
            self.registry = _strict_json(registry_bytes)
        except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Allowlist Model Evaluation không phải strict JSON hợp lệ.") from exc
        if (
            self.registry.get("contract_id") != "bikeflow_model_evaluation_artifact_sources"
            or self.registry.get("contract_version") != "1.0"
            or self.registry.get("status") != "ALLOWLIST_PREPARED"
            or self.registry.get("research_execution_authorized") is not False
        ):
            raise ArtifactError("Allowlist Model Evaluation thiếu trạng thái hoặc định danh hợp lệ.")
        self.sources: dict[str, dict[str, Any]] = {}
        for entry in self.registry.get("sources", []):
            source_id = entry.get("source_id")
            if not isinstance(source_id, str) or not source_id or source_id in self.sources:
                raise ArtifactError("Allowlist có source ID trống hoặc trùng.")
            rel = entry.get("relative_path", "")
            path = PurePosixPath(rel)
            if (
                path.is_absolute() or ".." in path.parts or "\\" in rel or not rel.startswith("outputs/")
                or any(token in rel.lower() for token in _FORBIDDEN_NAMES)
                or entry.get("allowed_operation") not in {"read_json", "read_csv", "read_figure"}
            ):
                raise ArtifactError(f"Source bị loại theo policy 9E: {source_id}.")
            expected_kind = {"read_json": "json", "read_csv": "csv", "read_figure": "png"}[entry["allowed_operation"]]
            if entry.get("file_kind") != expected_kind or entry.get("expected_sha256", "") == "":
                raise ArtifactError(f"Source thiếu checksum hoặc file kind hợp lệ: {source_id}.")
            self.sources[source_id] = entry

    def source_registry(self) -> list[dict[str, Any]]:
        """Return safe provenance metadata without reading source artifact content."""
        return [
            {key: value for key, value in item.items() if key not in {"expected_sha256"}}
            | {"checksum_verification": "pinned; checked on each authorized read"}
            for item in self.sources.values()
        ]

    def read(self, source_id: str, *, scope: str | None = None) -> Any:
        entry = self.sources.get(source_id)
        operation = entry.get("allowed_operation") if entry else "unknown"
        accepted_scope = scope or SCOPE
        event = {
            "source_id": source_id,
            "relative_path": entry.get("relative_path") if entry else None,
            "requested_operation": operation,
            "authorization_decision": "ALLOW" if entry and accepted_scope == SCOPE else "DENY",
            "access_scope": accepted_scope,
            "content_io_attempted": False,
            "content_io_completed": False,
            "checksum_verified": False,
        }
        self.audit.append(event)
        if not entry or accepted_scope != SCOPE:
            event["reason"] = "unknown_source_or_scope_mismatch"
            raise ArtifactError("Nguồn artifact Model Evaluation không được cấp quyền.")
        path = PurePosixPath(entry["relative_path"])
        resolved = (self.root / Path(*path.parts)).resolve()
        if self.root not in resolved.parents or not resolved.is_file():
            event["authorization_decision"] = "DENY"
            event["reason"] = "path_escape_or_missing"
            raise ArtifactError(f"Artifact không tồn tại hoặc đường dẫn không hợp lệ: {source_id}.")
        expected_suffix = {"json": ".json", "csv": ".csv", "png": ".png"}[entry["file_kind"]]
        if resolved.suffix.lower() != expected_suffix:
            event["authorization_decision"] = "DENY"
            event["reason"] = "file_kind_mismatch"
            raise ArtifactError(f"Loại file không khớp contract: {source_id}.")
        event["content_io_attempted"] = True
        try:
            raw = resolved.read_bytes()
        except OSError as exc:
            event["reason"] = "authorized_read_failed"
            raise ArtifactError(f"Không thể đọc artifact được duyệt: {source_id}.") from exc
        event["content_io_completed"] = True
        if _sha256(raw) != entry["expected_sha256"]:
            event["reason"] = "checksum_mismatch"
            raise ArtifactError(f"SHA-256 không khớp manifest: {source_id}.")
        event["checksum_verified"] = True
        event["reason"] = "authorized_and_verified"
        if entry["file_kind"] == "json":
            try:
                return _strict_json(raw)
            except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
                raise ArtifactError(f"JSON không hợp lệ: {source_id}.") from exc
        if entry["file_kind"] == "csv":
            try:
                frame = pd.read_csv(io.BytesIO(raw))
            except (UnicodeError, ValueError, pd.errors.ParserError) as exc:
                raise ArtifactError(f"CSV không hợp lệ: {source_id}.") from exc
            if frame.empty or frame.columns.duplicated().any():
                raise ArtifactError(f"CSV rỗng hoặc có tên cột trùng: {source_id}.")
            numeric = frame.select_dtypes(include="number")
            # Some accepted fold summaries encode undefined R² as a blank/NaN.
            # Preserve that as unavailable; reject infinities instead of inventing a value.
            if not numeric.empty and numeric.map(
                lambda value: False if pd.isna(value) else math.isinf(float(value))
            ).any().any():
                raise ArtifactError(f"CSV có giá trị vô cực: {source_id}.")
            return frame
        return raw

    def read_available(self, source_ids: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
        values: dict[str, Any] = {}
        unavailable: dict[str, str] = {}
        for source_id in source_ids:
            if source_id not in self.sources:
                unavailable[source_id] = "Nguồn summary chưa được xác minh hoặc không nằm trong allowlist 9E."
                continue
            try:
                values[source_id] = self.read(source_id)
            except ArtifactError as exc:
                unavailable[source_id] = str(exc)
        return values, unavailable
