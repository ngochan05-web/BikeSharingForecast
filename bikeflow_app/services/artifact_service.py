"""Read-only, registry-based access to application artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from bikeflow_app.exceptions import ArtifactError


REGISTRY_PATH = Path("outputs/application/preparation/application_artifact_registry.csv")
PROTECTED_SNAPSHOT_PATH = Path("outputs/verification/application_9a1_protected_sha256_after.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"),
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ArtifactError(f"Artifact JSON không hợp lệ: {path.name}.") from exc


class ArtifactService:
    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()

    def _safe_path(self, relative_path: str) -> Path:
        candidate = PurePosixPath(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative_path:
            raise ArtifactError("Artifact path không phải đường dẫn tương đối an toàn.")
        if candidate.parts and candidate.parts[0].lower() == "data":
            raise ArtifactError("Artifact service không cấp quyền truy cập dataset.")
        resolved = (self.root / Path(*candidate.parts)).resolve()
        if self.root not in resolved.parents:
            raise ArtifactError("Artifact path nằm ngoài workspace trusted.")
        return resolved

    def _pinned_registry_hash(self) -> str:
        snapshot_path = self.root / PROTECTED_SNAPSHOT_PATH
        snapshot = _strict_json(snapshot_path)
        for entry in snapshot.get("files", []):
            if entry.get("path") == REGISTRY_PATH.as_posix():
                return entry.get("sha256", "")
        for entry in snapshot.get("new_path_checksums", []):
            if entry.get("path") == REGISTRY_PATH.as_posix():
                return entry.get("sha256", "")
        raise ArtifactError("Không tìm thấy checksum đã bảo vệ cho artifact registry.")

    def _registry(self) -> dict[str, dict[str, str]]:
        registry_path = self.root / REGISTRY_PATH
        expected_registry_hash = self._pinned_registry_hash()
        if not expected_registry_hash or _sha256(registry_path) != expected_registry_hash:
            raise ArtifactError("Application artifact registry không khớp SHA-256 đã bảo vệ.")
        try:
            with registry_path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except (OSError, csv.Error) as exc:
            raise ArtifactError("Không thể đọc application artifact registry.") from exc
        if not rows or not {"artifact_id", "relative_path", "exists", "sha256", "access_mode"}.issubset(rows[0]):
            raise ArtifactError("Application artifact registry thiếu cột bắt buộc.")
        result: dict[str, dict[str, str]] = {}
        for row in rows:
            artifact_id = row.get("artifact_id", "")
            if not artifact_id or artifact_id in result:
                raise ArtifactError("Artifact registry có ID trống hoặc trùng.")
            result[artifact_id] = row
        return result

    def _entry(self, artifact_id: str) -> tuple[dict[str, str], Path]:
        entries = self._registry()
        if artifact_id not in entries:
            raise ArtifactError(f"Artifact ID không được đăng ký: {artifact_id}.")
        entry = entries[artifact_id]
        path = self._safe_path(entry["relative_path"])
        if entry.get("exists", "").lower() != "true" or not path.is_file():
            raise ArtifactError(f"Artifact không tồn tại: {artifact_id}.")
        return entry, path

    def _verify_entry(self, entry: dict[str, str], path: Path) -> None:
        if path.stat().st_size != int(entry.get("size_bytes", "-1")):
            raise ArtifactError("Artifact size không khớp registry.")
        if _sha256(path) != entry.get("sha256"):
            raise ArtifactError("Artifact SHA-256 không khớp registry.")

    def read_json(self, artifact_id: str) -> Any:
        entry, path = self._entry(artifact_id)
        if path.suffix.lower() != ".json":
            raise ArtifactError("Artifact không phải JSON.")
        self._verify_entry(entry, path)
        return _strict_json(path)

    def read_csv(self, artifact_id: str, *, expected_columns: tuple[str, ...] | None = None) -> pd.DataFrame:
        entry, path = self._entry(artifact_id)
        if path.suffix.lower() != ".csv":
            raise ArtifactError("Artifact không phải CSV.")
        self._verify_entry(entry, path)
        try:
            frame = pd.read_csv(path)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            raise ArtifactError("Không thể đọc CSV theo cấu trúc hợp lệ.") from exc
        if frame.columns.duplicated().any():
            raise ArtifactError("CSV có column names bị trùng.")
        if expected_columns is not None and tuple(frame.columns) != expected_columns:
            raise ArtifactError("CSV schema không khớp contract được yêu cầu.")
        return frame

    def verify_registered_bytes(self, artifact_id: str) -> dict[str, Any]:
        """Hash a registered file without deserializing or interpreting its content."""
        entry, path = self._entry(artifact_id)
        self._verify_entry(entry, path)
        return {"artifact_id": artifact_id, "relative_path": entry["relative_path"],
                "size_bytes": path.stat().st_size, "sha256": entry["sha256"],
                "deserialized": False}

