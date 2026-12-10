"""Strict serialization helpers for temporal-CV prediction/checkpoint artifacts.

Timestamp fields accept datetime-like values only. Integer row identifiers and
positional indices remain separate metadata and are never parsed as dates.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


CHECKPOINT_SCHEMA_VERSION = "1.0"


def _strict_json_value(value: Any) -> Any:
    """Convert numpy scalars/containers to JSON values and reject nonfinite floats."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("Strict JSON does not allow NaN or Infinity")
        return number
    if isinstance(value, Mapping):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
        return [_strict_json_value(item) for item in list(value)]
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        return value.isoformat() if not isinstance(value, np.datetime64) else pd.Timestamp(value).isoformat()
    raise TypeError(f"Unsupported strict JSON value: {type(value).__name__}")


def _timestamp(value: Any, *, field_name: str) -> pd.Timestamp:
    """Parse a datetime-like scalar while refusing integer positions/IDs."""
    if isinstance(value, (bool, int, np.integer, float, np.floating)):
        raise TypeError(f"{field_name} requires a datetime-like value, not a numeric identifier")
    if not isinstance(value, (str, pd.Timestamp, datetime, date, np.datetime64)):
        raise TypeError(f"{field_name} requires a datetime-like value")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} is not a valid timestamp") from exc
    if pd.isna(parsed):
        raise ValueError(f"{field_name} cannot be missing")
    if parsed.tzinfo is not None:
        raise ValueError(f"{field_name} must be timezone-naive under the confirmed CV contract")
    return parsed


def timestamp_iso(value: Any, *, field_name: str = "timestamp") -> str:
    """Return a timezone-naive ISO timestamp; integer inputs are rejected."""
    return _timestamp(value, field_name=field_name).isoformat(sep=" ")


def serialize_timestamp_values(values: Sequence[Any] | pd.Series | pd.Index) -> list[str]:
    """Serialize timestamps in caller order without interpreting integer indexes as dates."""
    if isinstance(values, (pd.Series, pd.Index)) and pd.api.types.is_integer_dtype(values.dtype):
        raise TypeError("Integer series/index cannot be serialized as timestamps")
    return [timestamp_iso(value) for value in list(values)]


def serialize_fold_boundary(value: Any, *, field_name: str) -> str:
    """Serialize a fold date boundary as ISO datetime, never as row position."""
    return timestamp_iso(value, field_name=field_name)


def _numeric_vector(values: Any, name: str, *, nonnegative: bool = False) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values") from exc
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and (array < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    return array


def build_prediction_records(
    *,
    candidate_id: str,
    fold_id: str,
    row_identifiers: Sequence[int],
    timestamps: Sequence[Any],
    actual: Any,
    raw_prediction: Any,
    clipped_prediction: Any | None = None,
) -> list[dict[str, Any]]:
    """Create aligned long-form OOF records with explicit identity/time fields."""
    if not candidate_id or not fold_id:
        raise ValueError("candidate_id and fold_id must be non-empty")
    identifiers = list(row_identifiers)
    if not identifiers or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)) for item in identifiers):
        raise TypeError("row_identifiers must be non-empty integers, separate from timestamps")
    identifiers = [int(item) for item in identifiers]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("row_identifiers must be unique within the checkpoint")
    stamps = serialize_timestamp_values(timestamps)
    if len(set(stamps)) != len(stamps):
        raise ValueError("timestamps must be unique within the checkpoint")
    y = _numeric_vector(actual, "actual", nonnegative=True)
    raw = _numeric_vector(raw_prediction, "raw_prediction")
    clipped = np.maximum(raw, 0.0) if clipped_prediction is None else _numeric_vector(clipped_prediction, "clipped_prediction", nonnegative=True)
    if not (len(identifiers) == len(stamps) == len(y) == len(raw) == len(clipped)):
        raise ValueError("row identifiers, timestamps, actual and predictions must have equal lengths")
    if not np.array_equal(clipped, np.maximum(raw, 0.0)):
        raise ValueError("clipped_prediction must equal max(raw_prediction, 0)")

    records: list[dict[str, Any]] = []
    for row_id, stamp, target, raw_value, clipped_value in zip(identifiers, stamps, y, raw, clipped, strict=True):
        timestamp = pd.Timestamp(stamp)
        origin = timestamp.normalize()
        records.append({
            "candidate_id": candidate_id,
            "fold_id": fold_id,
            "row_identifier": row_id,
            "timestamp": timestamp.isoformat(sep=" "),
            "forecast_origin": origin.isoformat(sep=" "),
            "forecast_hour_index": int(timestamp.hour),
            "actual": float(target),
            "raw_prediction": float(raw_value),
            "clipped_prediction": float(clipped_value),
            "residual": float(target - clipped_value),
            "absolute_error": float(abs(target - clipped_value)),
            "squared_error": float((target - clipped_value) ** 2),
        })
    return records


def validate_prediction_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_row_identifiers: Sequence[int],
    expected_timestamps: Sequence[Any],
    fold_start: Any,
    fold_end: Any,
) -> None:
    """Verify row order, row/time pairing, uniqueness, and fold bounds.

    Expected identity and timestamps must come from independent membership
    metadata; row count alone is deliberately insufficient evidence.
    """
    expected_ids = list(expected_row_identifiers)
    expected_ts = serialize_timestamp_values(expected_timestamps)
    if len(records) != len(expected_ids) or len(records) != len(expected_ts):
        raise ValueError("Prediction records do not match expected membership length")
    if len(set(expected_ids)) != len(expected_ids) or len(set(expected_ts)) != len(expected_ts):
        raise ValueError("Expected membership identifiers and timestamps must be unique")
    start = _timestamp(fold_start, field_name="fold_start")
    end = _timestamp(fold_end, field_name="fold_end")
    if start > end:
        raise ValueError("fold_start must not be after fold_end")
    for position, (record, row_id, timestamp) in enumerate(zip(records, expected_ids, expected_ts, strict=True)):
        if record.get("row_identifier") != int(row_id) or record.get("timestamp") != timestamp:
            raise ValueError(f"Prediction row alignment/order mismatch at position {position}")
        observed = _timestamp(record["timestamp"], field_name="timestamp")
        if not start <= observed <= end:
            raise ValueError("Prediction timestamp falls outside fold validation bounds")
        if int(record.get("forecast_hour_index", -1)) != observed.hour:
            raise ValueError("forecast_hour_index does not match timestamp hour")
        if record.get("forecast_origin") != observed.normalize().isoformat(sep=" "):
            raise ValueError("forecast_origin must be midnight of timestamp calendar date")


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    safe = _strict_json_value(payload)
    encoded = json.dumps(safe, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_checkpoint_payload(
    *,
    candidate_id: str,
    fold_id: str,
    configuration_fingerprint: str,
    dataset_fingerprint: str,
    contract_fingerprint: str,
    candidate_proposal_fingerprint: str,
    attempt_id: str,
    rows: list[dict[str, Any]],
    fold_metrics: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a synthetic/research-ready checkpoint envelope with an embedded digest."""
    if not rows:
        raise ValueError("Checkpoint requires at least one prediction row")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "fold_id": fold_id,
        "configuration_fingerprint": configuration_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "contract_fingerprint": contract_fingerprint,
        "candidate_proposal_fingerprint": candidate_proposal_fingerprint,
        "attempt_id": attempt_id,
        "row_identity_field": "row_identifier",
        "timestamp_field_type": "ISO-8601 timezone-naive datetime; never positional index",
        "rows": rows,
        "fold_metrics": dict(fold_metrics),
        "diagnostics": dict(diagnostics),
        "status": "complete",
    }
    safe = _strict_json_value(payload)
    safe["checkpoint_sha256"] = canonical_sha256(safe)
    validate_checkpoint_payload(safe)
    return safe


def validate_checkpoint_payload(payload: Mapping[str, Any], *, expected: Mapping[str, Any] | None = None) -> None:
    """Validate identity, temporal fields, prediction math and optional provenance."""
    required = {
        "schema_version", "candidate_id", "fold_id", "configuration_fingerprint", "dataset_fingerprint",
        "contract_fingerprint", "candidate_proposal_fingerprint", "attempt_id", "row_identity_field",
        "timestamp_field_type", "rows", "fold_metrics", "diagnostics", "status", "checkpoint_sha256",
    }
    if not required.issubset(payload):
        raise ValueError(f"Checkpoint lacks fields: {sorted(required-set(payload))}")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION or payload["status"] != "complete":
        raise ValueError("Unsupported checkpoint schema or incomplete status")
    if payload["row_identity_field"] != "row_identifier":
        raise ValueError("Checkpoint must retain row_identifier separately from timestamp")
    if expected:
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Checkpoint provenance mismatch for {key}")
    rows = payload["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Checkpoint rows must be a non-empty list")
    seen_ids: set[int] = set()
    seen_timestamps: set[str] = set()
    for row in rows:
        for key in ("candidate_id", "fold_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction"):
            if key not in row:
                raise ValueError(f"Checkpoint row lacks {key}")
        if row["candidate_id"] != payload["candidate_id"] or row["fold_id"] != payload["fold_id"]:
            raise ValueError("Checkpoint row candidate/fold differs from envelope")
        row_id = row["row_identifier"]
        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id in seen_ids:
            raise ValueError("Checkpoint row identifiers must be unique integers")
        seen_ids.add(row_id)
        stamp = _timestamp(row["timestamp"], field_name="timestamp")
        if stamp.isoformat(sep=" ") != row["timestamp"] or row["timestamp"] in seen_timestamps:
            raise ValueError("Checkpoint timestamps must be canonical ISO values and unique")
        seen_timestamps.add(row["timestamp"])
        origin = _timestamp(row["forecast_origin"], field_name="forecast_origin")
        if origin != stamp.normalize() or origin.hour != 0 or origin.minute != 0 or int(row["forecast_hour_index"]) != stamp.hour:
            raise ValueError("Checkpoint forecast origin/hour index is inconsistent with timestamp")
        y, raw, clipped = (float(row[k]) for k in ("actual", "raw_prediction", "clipped_prediction"))
        if not np.isfinite([y, raw, clipped]).all() or y < 0 or clipped < 0 or clipped != max(raw, 0.0):
            raise ValueError("Checkpoint values are nonfinite, negative, or violate clipping")
        residual = y - clipped
        if "residual" in row and not np.isclose(float(row["residual"]), residual, rtol=0.0, atol=1e-12):
            raise ValueError("Checkpoint residual does not match actual and clipped prediction")
    unsigned = dict(payload)
    digest = unsigned.pop("checkpoint_sha256")
    if not isinstance(digest, str) or digest.lower() != canonical_sha256(unsigned).lower():
        raise ValueError("Checkpoint embedded SHA-256 does not match payload")


def write_checkpoint_atomic(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Atomically create a checkpoint without overwriting an existing file."""
    target = Path(path)
    validate_checkpoint_payload(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {target}")
    safe = _strict_json_value(payload)
    text = json.dumps(safe, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        # os.rename on Windows fails when target exists; this preserves no-overwrite behavior.
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {target}")
        os.rename(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(target.read_bytes()).hexdigest()


def read_checkpoint(path: str | Path, *, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read a strict JSON checkpoint and validate its digest/provenance."""
    source = Path(path)
    def reject(value: str) -> None:
        raise ValueError(f"Strict checkpoint JSON rejected {value}")
    payload = json.loads(source.read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint JSON root must be an object")
    validate_checkpoint_payload(payload, expected=expected)
    return payload
