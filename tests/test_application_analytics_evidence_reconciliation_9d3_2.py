"""Synthetic checks for four-way saved-snapshot reconciliation."""

import pytest

from src.analytics_evidence_reconciliation import (
    SnapshotEvidenceError,
    reconcile_four_snapshots,
    snapshot_entries,
    summarize_reconciliation,
)


NAMES = ("A_9d3_reference", "B_9d3_1_late_before", "C_9d3_1_after", "D_9d3_2_before")


def _digest(char: str) -> str:
    return char * 64


def _snapshots(entries):
    return {name: {"files": entries.get(name, []), "newly_created_paths": entries.get(f"{name}_created", [])} for name in NAMES}


def test_four_way_reconciliation_marks_all_identical_digests_unchanged():
    rows = reconcile_four_snapshots(_snapshots({name: [{"path": "docs/a.md", "sha256": _digest("a")}] for name in NAMES}))
    assert rows == [{"path": "docs/a.md", "A_digest": _digest("a"), "B_digest": _digest("a"), "C_digest": _digest("a"), "D_digest": _digest("a"), "A_created_path_only": False, "A_to_B": "UNCHANGED", "B_to_C": "UNCHANGED", "C_to_D": "UNCHANGED", "status": "SAVED_DIGESTS_RECONCILED"}]


def test_late_baseline_does_not_fabricate_a_missing_a_digest():
    snapshots = _snapshots({"A_9d3_reference_created": ["bikeflow_app/services/analytics_service.py"], "B_9d3_1_late_before": [{"path": "bikeflow_app/services/analytics_service.py", "sha256": _digest("b")}], "C_9d3_1_after": [{"path": "bikeflow_app/services/analytics_service.py", "sha256": _digest("c")}], "D_9d3_2_before": [{"path": "bikeflow_app/services/analytics_service.py", "sha256": _digest("c")}]})
    row = reconcile_four_snapshots(snapshots)[0]
    assert row["A_digest"] is None
    assert row["A_created_path_only"] is True
    assert row["A_to_B"] == "FIRST_DIGEST_RECORDED"
    assert row["B_to_C"] == "CHANGED"
    assert row["C_to_D"] == "UNCHANGED"


def test_unexplained_b_to_c_change_is_visible_for_review():
    entries = {name: [{"path": "src/module.py", "sha256": _digest(char)}] for name, char in zip(NAMES, "abbb")}
    row = reconcile_four_snapshots(_snapshots(entries))[0]
    assert (row["A_to_B"], row["B_to_C"], row["C_to_D"]) == ("CHANGED", "UNCHANGED", "UNCHANGED")


def test_missing_later_digest_is_not_replaced_with_current_or_inferred_value():
    entries = {"A_9d3_reference": [{"path": "outputs/x.json", "sha256": _digest("a")}], "B_9d3_1_late_before": [{"path": "outputs/x.json", "sha256": _digest("a")}], "C_9d3_1_after": [{"path": "outputs/x.json", "sha256": _digest("a")}]}
    row = reconcile_four_snapshots(_snapshots(entries))[0]
    assert row["D_digest"] is None
    assert row["C_to_D"] == "MISSING_IN_LATER_SNAPSHOT"


def test_restricted_saved_digest_can_be_compared_but_is_not_reverified():
    entries = {name: [{"path": "outputs/eda/tables/daily_demand.csv", "sha256": _digest("d")}] for name in NAMES[:2]}
    row = reconcile_four_snapshots(_snapshots(entries), excluded_paths={"outputs/eda/tables/daily_demand.csv", "data/raw/**", "data/processed/**"})[0]
    assert row["A_to_B"] == "UNCHANGED"
    assert row["C_to_D"] == "NO_DIGEST_IN_EITHER_SNAPSHOT"
    assert row["status"] == "NOT_REVERIFIED_DUE_TO_ACCESS_SCOPE"
    assert summarize_reconciliation([row])["restricted_not_reverified"] == 1


@pytest.mark.parametrize("bad", ["g" * 64, "a" * 63, "", None])
def test_invalid_saved_digest_is_rejected(bad):
    with pytest.raises(SnapshotEvidenceError):
        snapshot_entries({"files": [{"path": "safe/file.txt", "sha256": bad}]})


def test_duplicate_paths_and_traversal_are_rejected():
    with pytest.raises(SnapshotEvidenceError, match="Duplicate"):
        snapshot_entries({"files": [{"path": "safe/file.txt", "sha256": _digest("a")}, {"path": "safe/file.txt", "sha256": _digest("b")}]})
    with pytest.raises(SnapshotEvidenceError):
        snapshot_entries({"files": [{"path": "../daily_demand.csv", "sha256": _digest("a")}]})


def test_four_named_snapshots_are_required():
    with pytest.raises(SnapshotEvidenceError, match="Exactly"):
        reconcile_four_snapshots({"A_9d3_reference": {"files": []}})
