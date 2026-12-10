"""Persistence helpers restricted to explicitly labelled synthetic models."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise ValueError(f"Invalid JSON constant: {token}")
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(value, dict):
        raise TypeError("model metadata must be a JSON object")
    return value


def persist_synthetic_model(estimator: Any, method_id: str, metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    if metadata.get("scope") != "synthetic" or metadata.get("complete") is not True:
        raise PermissionError("Only complete synthetic model artifacts may be persisted")
    if not method_id or Path(method_id).name != method_id:
        raise ValueError("method_id must be a simple identifier")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    final_model = root / f"{method_id}.joblib"
    final_meta = root / f"{method_id}.json"
    if final_model.exists() or final_meta.exists():
        raise FileExistsError(f"Refusing to overwrite synthetic model artifact for {method_id}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{method_id}.", suffix=".tmp", dir=root)
    os.close(fd)
    temp_model = Path(temp_name)
    temp_meta = root / f".{method_id}.json.tmp"
    try:
        joblib.dump(estimator, temp_model)
        model_digest = sha256_file(temp_model)
        payload = {**metadata, "method_id": method_id, "model_sha256": model_digest, "model_file": final_model.name}
        temp_meta.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp_model, final_model)
        os.replace(temp_meta, final_meta)
    except Exception:
        temp_model.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
        final_model.unlink(missing_ok=True)
        final_meta.unlink(missing_ok=True)
        raise
    return {"method_id": method_id, "model_path": str(final_model), "metadata_path": str(final_meta), "model_sha256": model_digest, "metadata_sha256": sha256_file(final_meta), "scope": "synthetic"}


def load_verified_synthetic_model(method_id: str, root: Path, *, expected_configuration_fingerprint: str) -> tuple[Any, dict[str, Any]]:
    root = root.resolve()
    model_path = (root / f"{method_id}.joblib").resolve()
    meta_path = (root / f"{method_id}.json").resolve()
    if model_path.parent != root or meta_path.parent != root:
        raise PermissionError("Model artifact path escaped synthetic root")
    metadata = _strict_json(meta_path)
    if metadata.get("scope") != "synthetic" or metadata.get("complete") is not True:
        raise PermissionError("Refusing to load a non-synthetic or incomplete model")
    if metadata.get("method_id") != method_id or metadata.get("model_file") != model_path.name:
        raise ValueError("Synthetic model identity metadata mismatch")
    if metadata.get("configuration_fingerprint") != expected_configuration_fingerprint:
        raise ValueError("Synthetic model configuration fingerprint mismatch")
    digest = sha256_file(model_path)
    if digest != metadata.get("model_sha256"):
        raise ValueError("Synthetic model checksum mismatch")
    return joblib.load(model_path), metadata


def write_prediction_checkpoint(rows, path: Path, *, provenance: dict[str, Any]) -> dict[str, Any]:
    import pandas as pd
    if provenance.get("scope") != "synthetic" or provenance.get("complete") is not True:
        raise PermissionError("Prediction checkpoint requires complete synthetic provenance")
    required = {"method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "raw_prediction", "clipped_prediction", "clipping_applied"}
    if not isinstance(rows, pd.DataFrame) or set(rows.columns) != required or rows.empty:
        raise ValueError("Prediction checkpoint schema mismatch or empty rows")
    if rows.duplicated(["method_id", "row_identifier"]).any() or rows["row_identifier"].duplicated().any():
        raise ValueError("Prediction row identity must be unique")
    if not (rows["clipped_prediction"] == rows["raw_prediction"].clip(lower=0)).all():
        raise ValueError("Prediction checkpoint violates clipping contract")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    payload = rows.copy()
    payload["timestamp"] = pd.to_datetime(payload["timestamp"]).map(lambda x: x.isoformat(timespec="minutes"))
    payload["forecast_origin"] = pd.to_datetime(payload["forecast_origin"]).map(lambda x: x.isoformat(timespec="minutes"))
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        payload.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    digest = sha256_file(path)
    meta_path = path.with_suffix(path.suffix + ".json")
    fd_meta, meta_temp_name = tempfile.mkstemp(prefix=f".{path.stem}.metadata.", suffix=".tmp", dir=path.parent)
    os.close(fd_meta)
    meta_temp = Path(meta_temp_name)
    try:
        meta_temp.write_text(json.dumps({**provenance, "sha256": digest, "row_count": len(rows), "artifact": path.name}, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(meta_temp, meta_path)
    except Exception:
        meta_temp.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise
    return {"path": str(path), "metadata_path": str(meta_path), "sha256": digest, "row_count": len(rows)}


def read_prediction_checkpoint(path: Path, *, expected_sha256: str, expected_rows: int):
    import pandas as pd
    path = path.resolve()
    if sha256_file(path) != expected_sha256:
        raise ValueError("Prediction checkpoint checksum mismatch")
    metadata = _strict_json(path.with_suffix(path.suffix + ".json"))
    if metadata.get("scope") != "synthetic" or metadata.get("complete") is not True or metadata.get("row_count") != expected_rows:
        raise ValueError("Prediction checkpoint provenance/row count mismatch")
    rows = pd.read_csv(path)
    if len(rows) != expected_rows:
        raise ValueError("Prediction checkpoint physical row count mismatch")
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], errors="raise")
    rows["forecast_origin"] = pd.to_datetime(rows["forecast_origin"], errors="raise")
    if rows["row_identifier"].duplicated().any() or not (rows["clipped_prediction"] == rows["raw_prediction"].clip(lower=0)).all():
        raise ValueError("Prediction checkpoint identity or clipping invalid")
    return rows, metadata
