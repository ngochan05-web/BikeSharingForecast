"""Pure metadata helpers for reconciling saved SHA-256 inventories.

This module never opens files. Callers provide already-approved snapshot JSON
objects; restricted paths can only be compared using digests already recorded
in those snapshots and are always marked as not freshly reverified.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Mapping


_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_SNAPSHOT_NAMES = ("A_9d3_reference", "B_9d3_1_late_before", "C_9d3_1_after", "D_9d3_2_before")


class SnapshotEvidenceError(ValueError):
    """Raised when a saved checksum inventory is malformed or ambiguous."""


def snapshot_entries(snapshot: Mapping[str, Any]) -> tuple[dict[str, str], set[str]]:
    """Return saved path digests and path-only creations; perform no I/O."""
    rows = snapshot.get("files")
    if not isinstance(rows, list):
        raise SnapshotEvidenceError("Snapshot must contain a files list.")
    digests: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise SnapshotEvidenceError("Snapshot file entries must be objects.")
        path, digest = row.get("path"), row.get("sha256")
        if not isinstance(path, str) or not _safe_relative_path(path):
            raise SnapshotEvidenceError("Snapshot contains an invalid relative path.")
        if path in digests:
            raise SnapshotEvidenceError(f"Duplicate snapshot path: {path}")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise SnapshotEvidenceError(f"Invalid SHA-256 digest for {path}.")
        digests[path] = digest.lower()

    created_paths: set[str] = set()
    for item in snapshot.get("newly_created_paths", []):
        path = item.get("path") if isinstance(item, Mapping) else item
        if not isinstance(path, str) or not _safe_relative_path(path):
            raise SnapshotEvidenceError("Snapshot contains an invalid newly-created path.")
        created_paths.add(path)
    return digests, created_paths


def _safe_relative_path(path: str) -> bool:
    candidate = PurePosixPath(path)
    return bool(path) and not candidate.is_absolute() and ".." not in candidate.parts and "\\" not in path


def _is_restricted(path: str, excluded: set[str]) -> bool:
    if path in excluded:
        return True
    return any(
        (pattern.endswith("/**") and path.startswith(pattern[:-3].rstrip("/") + "/"))
        for pattern in excluded
    )


def reconcile_four_snapshots(
    snapshots: Mapping[str, Mapping[str, Any]],
    *,
    excluded_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Compare A/B/C/D saved digest metadata without reading any artifact bytes."""
    if set(snapshots) != set(_SNAPSHOT_NAMES):
        raise SnapshotEvidenceError("Exactly the named A, B, C, and D snapshots are required.")
    excluded = set(excluded_paths or ())
    parsed = {name: snapshot_entries(snapshots[name]) for name in _SNAPSHOT_NAMES}
    paths = set().union(*(set(parsed[name][0]) | parsed[name][1] for name in _SNAPSHOT_NAMES))
    result: list[dict[str, Any]] = []
    for path in sorted(paths):
        digests = {name: parsed[name][0].get(path) for name in _SNAPSHOT_NAMES}
        created_a = path in parsed[_SNAPSHOT_NAMES[0]][1]
        transitions: dict[str, str] = {}
        for left, right, label in zip(_SNAPSHOT_NAMES, _SNAPSHOT_NAMES[1:], ("A_to_B", "B_to_C", "C_to_D")):
            old, new = digests[left], digests[right]
            if old is not None and new is not None:
                transitions[label] = "UNCHANGED" if old == new else "CHANGED"
            elif old is None and new is not None:
                transitions[label] = "FIRST_DIGEST_RECORDED" if (left == _SNAPSHOT_NAMES[0] and created_a) else "NEWLY_CREATED_OR_FIRST_RECORDED"
            elif old is not None:
                transitions[label] = "MISSING_IN_LATER_SNAPSHOT"
            else:
                transitions[label] = "NO_DIGEST_IN_EITHER_SNAPSHOT"
        result.append({
            "path": path,
            "A_digest": digests[_SNAPSHOT_NAMES[0]],
            "B_digest": digests[_SNAPSHOT_NAMES[1]],
            "C_digest": digests[_SNAPSHOT_NAMES[2]],
            "D_digest": digests[_SNAPSHOT_NAMES[3]],
            "A_created_path_only": created_a and digests[_SNAPSHOT_NAMES[0]] is None,
            **transitions,
            "status": "NOT_REVERIFIED_DUE_TO_ACCESS_SCOPE" if _is_restricted(path, excluded) else "SAVED_DIGESTS_RECONCILED",
        })
    return result


def summarize_reconciliation(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    """Count transition categories without promoting missing evidence to a digest."""
    transitions = ("A_to_B", "B_to_C", "C_to_D")
    summary = {f"{name.lower()}_{state.lower()}": 0 for name in transitions for state in ("UNCHANGED", "CHANGED", "FIRST_DIGEST_RECORDED", "NEWLY_CREATED_OR_FIRST_RECORDED", "MISSING_IN_LATER_SNAPSHOT", "NO_DIGEST_IN_EITHER_SNAPSHOT")}
    summary["restricted_not_reverified"] = 0
    for row in rows:
        if row.get("status") == "NOT_REVERIFIED_DUE_TO_ACCESS_SCOPE":
            summary["restricted_not_reverified"] += 1
        for name in transitions:
            state = row.get(name)
            key = f"{name.lower()}_{str(state).lower()}"
            if key in summary:
                summary[key] += 1
    return summary
