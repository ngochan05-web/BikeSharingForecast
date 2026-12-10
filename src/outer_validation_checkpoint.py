"""Checkpoint helpers for synthetic outer-validation pipeline preparation.

Research checkpoint execution is intentionally not enabled by this module.
It reuses the project's typed timestamp and atomic checkpoint primitives.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    canonical_sha256,
    read_checkpoint,
    validate_checkpoint_payload,
    validate_prediction_records,
    write_checkpoint_atomic,
)


def build_synthetic_checkpoint(
    *, method_id: str, configuration_fingerprint: str, row_identifiers: list[int], timestamps: list[Any],
    actual: Any, raw_prediction: Any, clipped_prediction: Any, metrics: Mapping[str, Any],
    diagnostics: Mapping[str, Any], synthetic_fingerprint: str,
) -> dict[str, Any]:
    rows = build_prediction_records(
        candidate_id=method_id, fold_id="synthetic_validation", row_identifiers=row_identifiers,
        timestamps=timestamps, actual=actual, raw_prediction=raw_prediction,
        clipped_prediction=clipped_prediction,
    )
    if not rows:
        raise ValueError("Synthetic checkpoint cannot be empty")
    validate_prediction_records(
        rows, expected_row_identifiers=row_identifiers, expected_timestamps=timestamps,
        fold_start=timestamps[0], fold_end=timestamps[-1],
    )
    return build_checkpoint_payload(
        candidate_id=method_id, fold_id="synthetic_validation",
        configuration_fingerprint=configuration_fingerprint,
        dataset_fingerprint=synthetic_fingerprint,
        contract_fingerprint=canonical_sha256({"scope": "synthetic", "policy": "clip=max(raw,0)"}),
        candidate_proposal_fingerprint=canonical_sha256({"method_id": method_id, "scope": "synthetic-only"}),
        attempt_id=f"synthetic-{method_id}", rows=rows, fold_metrics=dict(metrics), diagnostics=dict(diagnostics),
    )


def write_synthetic_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> str:
    if payload.get("dataset_fingerprint", "").startswith("e921"):
        raise ValueError("Research dataset fingerprint is not valid for a synthetic checkpoint")
    return write_checkpoint_atomic(path, payload)


def load_verified_checkpoint(path: str | Path, *, expected: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    payload = read_checkpoint(path, expected=expected)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return payload, digest


__all__ = [
    "build_synthetic_checkpoint", "load_verified_checkpoint", "validate_checkpoint_payload",
    "write_synthetic_checkpoint",
]
