from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.temporal_cv import _audit_features, build_membership, create_expanding_window_folds


def hourly_index(days: int = 40, missing: tuple[int, int] | None = None) -> pd.DatetimeIndex:
    values = pd.date_range("2020-01-01", periods=days * 24, freq="h")
    if missing is not None:
        start, count = missing
        values = values.delete(np.arange(start, start + count))
    return values


def test_five_folds_are_chronological_and_expanding():
    timestamps = hourly_index()
    folds = create_expanding_window_folds(timestamps, n_splits=5)
    assert len(folds) == 5
    prior_train_size = 0
    for fold in folds:
        assert len(fold["train_indices"]) > prior_train_size
        assert timestamps[fold["train_indices"]].max() < timestamps[fold["validation_indices"]].min()
        prior_train_size = len(fold["train_indices"])


def test_calendar_dates_are_not_split_between_roles():
    timestamps = hourly_index(missing=(200, 18))
    for fold in create_expanding_window_folds(timestamps):
        train_days = set(timestamps[fold["train_indices"]].normalize())
        validation_days = set(timestamps[fold["validation_indices"]].normalize())
        assert train_days.isdisjoint(validation_days)


def test_validation_windows_do_not_overlap_and_cover_after_initial_window():
    timestamps = hourly_index()
    folds = create_expanding_window_folds(timestamps)
    validation_positions = np.concatenate([fold["validation_indices"] for fold in folds])
    assert len(np.unique(validation_positions)) == len(validation_positions)
    assert np.all(np.diff([fold["validation_start"] for fold in folds]) > pd.Timedelta(0))


@pytest.mark.parametrize(
    "timestamps, message",
    [
        (pd.DatetimeIndex([]), "rỗng"),
        (pd.DatetimeIndex(["2020-01-01", "2020-01-01"]), "duy nhất"),
        (pd.DatetimeIndex(["2020-01-02", "2020-01-01"]), "tăng dần"),
        (pd.DatetimeIndex(["2020-01-01", "NaT"]), "NaT"),
        (pd.date_range("2020-01-01", periods=48, freq="h", tz="UTC"), "múi giờ"),
    ],
)
def test_invalid_timestamp_inputs_are_rejected(timestamps, message):
    with pytest.raises(ValueError, match=message):
        create_expanding_window_folds(timestamps)


@pytest.mark.parametrize("n_splits", [0, 1, -2])
def test_invalid_fold_count_is_rejected(n_splits):
    with pytest.raises(ValueError, match="n_splits"):
        create_expanding_window_folds(hourly_index(), n_splits=n_splits)


def test_too_few_calendar_days_and_invalid_gap_are_rejected():
    with pytest.raises(ValueError, match="Không đủ ngày"):
        create_expanding_window_folds(hourly_index(days=8), n_splits=5)
    with pytest.raises(ValueError, match="chia hết cho 24"):
        create_expanding_window_folds(hourly_index(), gap_hours=1)


def test_gap_excludes_whole_calendar_days_without_splitting_validation_days():
    timestamps = hourly_index(days=60)
    folds = create_expanding_window_folds(timestamps, gap_hours=24)
    first = folds[0]
    last_train_day = timestamps[first["train_indices"]].max().normalize()
    first_val_day = timestamps[first["validation_indices"]].min().normalize()
    assert (first_val_day - last_train_day).days == 2
    assert first["gap_hours"] == 24


def test_membership_contains_metadata_only_and_is_unique_per_fold_row():
    timestamps = hourly_index(days=20)
    folds = create_expanding_window_folds(timestamps, n_splits=3)
    membership = build_membership(timestamps, folds, row_identifiers=np.arange(len(timestamps)) + 100)
    assert list(membership.columns) == ["fold_id", "timestamp", "row_identifier", "split_role"]
    assert not membership.duplicated(["fold_id", "row_identifier"]).any()
    assert set(membership["split_role"]) == {"train", "validation"}
    assert membership["timestamp"].str.contains("2020-").all()


def test_membership_rejects_misaligned_or_duplicate_row_identifiers():
    timestamps = hourly_index(days=20)
    folds = create_expanding_window_folds(timestamps, n_splits=3)
    with pytest.raises(ValueError, match="cùng số lượng"):
        build_membership(timestamps, folds, row_identifiers=[1])
    identifiers = np.zeros(len(timestamps), dtype=int)
    with pytest.raises(ValueError, match="duy nhất"):
        build_membership(timestamps, folds, row_identifiers=identifiers)


def test_fold_design_does_not_accept_or_depend_on_target_values():
    # The API only accepts timestamps; target data are intentionally absent.
    timestamps = hourly_index(days=20)
    first = create_expanding_window_folds(timestamps, n_splits=3)
    second = create_expanding_window_folds(timestamps.copy(), n_splits=3)
    assert [(f["train_indices"].tolist(), f["validation_indices"].tolist()) for f in first] == [
        (f["train_indices"].tolist(), f["validation_indices"].tolist()) for f in second
    ]


def test_missing_hours_are_not_imputed_and_fold_row_counts_reflect_observations():
    timestamps = hourly_index(days=40, missing=(500, 3))
    folds = create_expanding_window_folds(timestamps)
    assert sum(f["validation_rows"] for f in folds) < sum(f["validation_calendar_days"] * 24 for f in folds)


def test_repeated_call_is_deterministic():
    timestamps = hourly_index()
    a = create_expanding_window_folds(timestamps)
    b = create_expanding_window_folds(timestamps)
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left["train_indices"], right["train_indices"])
        np.testing.assert_array_equal(left["validation_indices"], right["validation_indices"])


def test_feature_audit_keeps_prior_evidence_unknown_and_peak_flags_pending():
    audit, _ = _audit_features()
    assert len(audit) == 20
    assert audit.feature_name.is_unique
    assert audit.student_decision.eq("").all()
    assert audit.review_status.eq("PENDING").all()
    changed = audit[audit.feature_name.isin(["hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"])]
    assert len(changed) == 6
    assert changed.previous_evidence.str.contains("No archived prior snapshot").all()
    peaks = audit[audit.feature_name.isin(["is_rush_hour", "is_nonworking_peak"])]
    assert peaks.proposed_cv_action.eq("temporarily_exclude_pending_review").all()
    assert peaks.current_evidence.str.contains("mean").all()
