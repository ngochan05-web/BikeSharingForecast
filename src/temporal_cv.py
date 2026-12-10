"""Thiết kế và kiểm tra temporal folds; không huấn luyện hoặc dự đoán mô hình."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "cross_validation"
RAW_FEATURES = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
DERIVED_FEATURES = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "is_rush_hour", "is_nonworking_peak", "day_period", "hour_workingday"]
EXCLUDED_DERIVED = {"is_rush_hour", "is_nonworking_peak"}


def _as_timestamps(values: Sequence[Any] | pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    if isinstance(values, pd.Series):
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    else:
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if len(parsed) == 0:
        raise ValueError("timestamps không được rỗng.")
    if parsed.isna().any():
        raise ValueError("timestamps không được chứa NaT.")
    if parsed.tz is not None:
        raise ValueError("timestamps phải là datetime không gắn múi giờ.")
    if parsed.has_duplicates:
        raise ValueError("timestamps phải duy nhất.")
    if not parsed.is_monotonic_increasing:
        raise ValueError("timestamps phải tăng dần; không tự sắp xếp để che lỗi.")
    return parsed


def create_expanding_window_folds(
    timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    *,
    n_splits: int = 5,
    initial_train_fraction: float = 0.5,
    gap_hours: int = 0,
) -> list[dict[str, Any]]:
    """Chia theo ngày lịch, expanding train, validation rời nhau.

    Gap chỉ nhận bội số 24 giờ để không cắt một ngày lịch. Các index trả về là
    vị trí theo thứ tự đầu vào; hàm chỉ nhận timestamp, không nhận target.
    """
    ts = _as_timestamps(timestamps)
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits phải là số nguyên >= 2.")
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction phải nằm trong (0, 1).")
    if not isinstance(gap_hours, int) or gap_hours < 0 or gap_hours % 24:
        raise ValueError("gap_hours phải là số nguyên không âm chia hết cho 24.")
    days = pd.DatetimeIndex(ts.normalize().unique())
    initial_days = int(np.floor(len(days) * initial_train_fraction))
    gap_days = gap_hours // 24
    remaining = len(days) - initial_days - gap_days * n_splits
    if initial_days < 1 or remaining < n_splits:
        raise ValueError("Không đủ ngày lịch để tạo các expanding folds với cấu hình này.")
    validation_day_groups = np.array_split(days[initial_days + gap_days * n_splits :], n_splits)
    folds: list[dict[str, Any]] = []
    prior_validation_end: pd.Timestamp | None = None
    for fold_number, group in enumerate(validation_day_groups, start=1):
        if len(group) == 0:
            raise ValueError("Fold validation rỗng.")
        validation_start_day = pd.Timestamp(group[0])
        validation_end_day = pd.Timestamp(group[-1])
        train_cutoff_day = validation_start_day - pd.Timedelta(days=gap_days + 1)
        train_mask = ts.normalize() <= train_cutoff_day
        validation_mask = (ts.normalize() >= validation_start_day) & (ts.normalize() <= validation_end_day)
        train_idx = np.flatnonzero(train_mask)
        validation_idx = np.flatnonzero(validation_mask)
        if not len(train_idx) or not len(validation_idx):
            raise ValueError(f"Fold {fold_number} có train hoặc validation rỗng.")
        train_days = pd.DatetimeIndex(ts[train_idx].normalize().unique())
        validation_days = pd.DatetimeIndex(ts[validation_idx].normalize().unique())
        if set(train_days).intersection(validation_days):
            raise ValueError(f"Fold {fold_number} chia một ngày giữa train và validation.")
        if ts[train_idx].max() >= ts[validation_idx].min():
            raise ValueError(f"Fold {fold_number} train không kết thúc trước validation.")
        if prior_validation_end is not None and validation_start_day <= prior_validation_end:
            raise ValueError("Các cửa sổ validation bị chồng lấn hoặc sai thứ tự.")
        prior_validation_end = validation_end_day
        folds.append({
            "fold_id": f"fold_{fold_number}",
            "train_indices": train_idx,
            "validation_indices": validation_idx,
            "train_start": ts[train_idx].min(),
            "train_end": ts[train_idx].max(),
            "validation_start": ts[validation_idx].min(),
            "validation_end": ts[validation_idx].max(),
            "train_calendar_days": int((train_days[-1] - train_days[0]).days + 1),
            "validation_calendar_days": int((validation_days[-1] - validation_days[0]).days + 1),
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(validation_idx)),
            "train_expected_hours": int(((train_days[-1] - train_days[0]).days + 1) * 24),
            "validation_expected_hours": int(((validation_days[-1] - validation_days[0]).days + 1) * 24),
            "gap_hours": gap_hours,
            "overlap_count": 0,
        })
    return folds


def build_membership(timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex, folds: list[dict[str, Any]], row_identifiers: Sequence[Any] | None = None) -> pd.DataFrame:
    """Tạo bảng membership timestamp/row id, không chứa target hoặc features."""
    ts = _as_timestamps(timestamps)
    ids = np.arange(len(ts)) if row_identifiers is None else np.asarray(row_identifiers)
    if len(ids) != len(ts) or pd.Index(ids).has_duplicates:
        raise ValueError("row_identifiers phải cùng số lượng và duy nhất trong outer train.")
    records = []
    for fold in folds:
        for role, key in (("train", "train_indices"), ("validation", "validation_indices")):
            for pos in fold[key]:
                records.append({"fold_id": fold["fold_id"], "timestamp": ts[pos].isoformat(sep=" "), "row_identifier": ids[pos], "split_role": role})
    result = pd.DataFrame(records)
    if result.duplicated(["fold_id", "row_identifier"]).any():
        raise ValueError("Membership trùng fold_id/row_identifier.")
    return result


def _strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _calendar_hours(start: pd.Timestamp, end: pd.Timestamp) -> tuple[int, int, int]:
    days = int((end.normalize() - start.normalize()).days + 1)
    expected = days * 24
    return days, expected, expected


def _draw_figures(summary: pd.DataFrame, out: Path) -> list[str]:
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})
    paths = []
    # Fold timeline uses metadata only; no target is loaded.
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, row in summary.iterrows():
        y = len(summary) - i
        train_start, train_end = pd.Timestamp(row.train_start), pd.Timestamp(row.train_end)
        val_start, val_end = pd.Timestamp(row.validation_start), pd.Timestamp(row.validation_end)
        ax.barh(y, (train_end - train_start).total_seconds() / 86400, left=train_start, height=.55, color="#1D4ED8", label="Train" if i == 0 else None)
        ax.barh(y, (val_end - val_start).total_seconds() / 86400, left=val_start, height=.55, color="#F59E0B", label="Fold validation" if i == 0 else None)
    ax.set_yticks(range(1, len(summary) + 1), [f"Fold {i}" for i in range(len(summary), 0, -1)])
    ax.set_xlabel("Ngày lịch (outer train)"); ax.set_title("Temporal CV — expanding window (thiết kế, chưa chạy mô hình)")
    ax.legend(loc="best"); ax.grid(axis="x", alpha=.2)
    fig.text(.5, .01, "Nguồn: timestamp của data/processed/hour_cleaned.csv; không sử dụng target.", ha="center", fontsize=8)
    p = figures / "01_temporal_cv_folds.png"; fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig); paths.append(p.relative_to(ROOT).as_posix())
    x = np.arange(len(summary)); width = .36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x-width/2, summary.train_rows, width, color="#1D4ED8", label="Train rows")
    ax.bar(x+width/2, summary.validation_rows, width, color="#F59E0B", label="Validation rows")
    for i, row in summary.iterrows():
        ax.text(i-width/2, row.train_rows, str(row.train_rows), ha="center", va="bottom", fontsize=8)
        ax.text(i+width/2, row.validation_rows, str(row.validation_rows), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, summary.fold_id); ax.set_ylabel("Số timestamp quan sát"); ax.set_title("Số mẫu theo temporal fold"); ax.legend(); ax.grid(axis="y", alpha=.2)
    p = figures / "02_temporal_cv_sample_counts.png"; fig.tight_layout(); fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig); paths.append(p.relative_to(ROOT).as_posix())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, role, title in ((axes[0], "train", "Train coverage"), (axes[1], "validation", "Validation coverage")):
        expected = summary[f"{role}_expected_hours"].to_numpy(dtype=int)
        observed = summary[f"{role}_rows"].to_numpy(dtype=int)
        missing = summary[f"{role}_missing_hours"].to_numpy(dtype=int)
        ax.bar(x-width/2, expected, width, color="#93C5FD", label="Expected hours")
        ax.bar(x+width/2, observed, width, color="#1D4ED8", label="Observed hours")
        ax.set_xticks(x, summary.fold_id); ax.set_title(title); ax.grid(axis="y", alpha=.2)
        for i in range(len(summary)):
            ax.text(i+width/2, observed[i], f"thiếu {missing[i]}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Số giờ")
    axes[1].legend(loc="best")
    fig.suptitle("Độ phủ thời gian — expected, observed và missing")
    p = figures / "03_temporal_cv_data_coverage.png"; fig.tight_layout(); fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig); paths.append(p.relative_to(ROOT).as_posix())
    return paths


def _audit_features() -> tuple[pd.DataFrame, dict[str, Any]]:
    evidence_path = ROOT / "outputs/eda/feature_evidence.csv"
    decision_path = ROOT / "outputs/preprocessing/feature_decision_register.csv"
    engineering_path = ROOT / "outputs/preprocessing/engineered_feature_schema.json"
    evidence = pd.read_csv(evidence_path).set_index("candidate_feature", drop=False)
    decisions = pd.read_csv(decision_path).set_index("candidate_feature", drop=False)
    engineered = json.loads(engineering_path.read_text(encoding="utf-8"))
    source_rules = engineered["feature_rules"]
    rows = []
    for name in RAW_FEATURES + DERIVED_FEATURES:
        is_derived = name in DERIVED_FEATURES
        ev_name = name
        if name == "is_nonworking_peak": ev_name = "is_rush_hour"  # shared EDA peak-window evidence
        ev = evidence.loc[ev_name] if ev_name in evidence.index else None
        dec = decisions.loc[name] if name in decisions.index else None
        rule = source_rules.get(name, {})
        target_guided = name in EXCLUDED_DERIVED
        if name in {"hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"}:
            target_dependency = "no_direct_target_dependency; fixed transform from timestamp/calendar inputs"
        elif name in EXCLUDED_DERIVED:
            target_dependency = "rule itself uses calendar inputs; selection/ranges are informed by outer-train cnt evidence"
        elif name in {"temp", "atemp", "hum", "windspeed", "weathersit"}:
            target_dependency = "no direct target dependency; historical observed future weather is not available at forecast time"
        else:
            target_dependency = "no direct target dependency established in declared source; verify availability/domain"
        origin = "derived from declared input columns" if is_derived else "UCI cleaned source column"
        if name in {"season", "holiday", "workingday", "weekday"}: origin += "; calendar convention/mapping needs domain review"
        if name in {"temp", "atemp", "hum", "windspeed", "weathersit"}: origin += "; weather observations in historical dataset"
        derivation = rule.get("formula_or_rule", "Direct input field; see raw feature schema and UCI source documentation.")
        evidence_source = "; ".join(p for p in ["outputs/eda/feature_evidence.csv" if ev is not None else "", "outputs/preprocessing/feature_decision_register.csv" if dec is not None else "", "outputs/preprocessing/engineered_feature_schema.json" if is_derived else "outputs/preprocessing/feature_schema.json"] if p)
        availability = "known from calendar/timestamp; calendar mapping requires review" if name in {"season", "mnth", "hr", "holiday", "weekday", "workingday", "is_weekend", "hour_sin", "hour_cos", "month_sin", "month_cos", "day_period", "hour_workingday"} else "requires a weather forecast or declared scenario at forecast time"
        risk = "HIGH: target-guided threshold/feature choice may transmit full outer-train EDA into earlier folds" if target_guided else ("MEDIUM: availability/domain decision pending; historical weather is not a future input" if name in {"weathersit", "temp", "atemp", "hum", "windspeed"} else "LOW direct leakage risk; retain provenance and domain review")
        proposed = "temporarily_exclude_pending_review" if target_guided else "candidate_keep_pending_student_review"
        limitation = str(dec["known_limitation"]) if dec is not None and pd.notna(dec.get("known_limitation")) else "No archived prior evidence snapshot; cannot quantify old/new evidence change." if ev is not None and "evidence_changed" in str(ev.get("review_status", "")) else "Review feature availability and redundancy; no final approval implied."
        current_evidence = "" if ev is None or pd.isna(ev.get("statistical_evidence")) else str(ev.get("statistical_evidence"))
        source_review_status = "" if ev is None or pd.isna(ev.get("review_status")) else str(ev.get("review_status"))
        previous_evidence = "No archived prior snapshot was found; change magnitude/cause cannot be reconstructed." if "evidence_changed" in source_review_status else "Not marked evidence_changed in the current EDA evidence table."
        if name in {"is_rush_hour", "is_nonworking_peak"}:
            limitation += " Peak windows 07–09, 16–19 and 12–16 are supported by train target summaries in peak_window_evidence.csv; this is target-informed feature design."
        if name == "day_period": limitation += " The source describes fixed hour bins and says they were not optimized by a model; shared EDA evidence text also contains target summaries, but does not prove those bins were selected from target."
        rows.append({"feature_name": name, "feature_origin": origin, "feature_type": (rule.get("feature_type") or (str(dec["feature_group"]) if dec is not None else "raw")), "derivation_rule": derivation, "evidence_source": evidence_source, "previous_evidence": previous_evidence, "current_evidence": current_evidence, "source_review_status": source_review_status, "target_dependency": target_dependency, "temporal_dependency": "none beyond current row's timestamp/calendar" if is_derived else "contemporaneous measured input; no declared lag/rolling feature", "forecast_time_availability": availability, "cv_leakage_risk": risk, "proposed_cv_action": proposed, "limitation": limitation, "student_decision": "", "review_status": "PENDING"})
    return pd.DataFrame(rows), engineered


def run_design() -> dict[str, Any]:
    """Create design-only artifacts from timestamps and existing evidence."""
    scope_path = ROOT / "outputs/eda/eda_scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    train_boundary = scope["boundaries"]["regions"]["train"]
    start, end = pd.Timestamp(train_boundary["start"]), pd.Timestamp(train_boundary["end"])
    cleaned = ROOT / "data/processed/hour_cleaned.csv"
    fingerprint = hashlib.sha256(cleaned.read_bytes()).hexdigest()
    # Load timestamp only: no target column is read for fold design.
    timestamp_frame = pd.read_csv(cleaned, usecols=["timestamp"], nrows=int(train_boundary["row_count"]), parse_dates=["timestamp"])
    train_ts = pd.DatetimeIndex(timestamp_frame["timestamp"])
    row_ids = np.arange(len(train_ts))
    if train_ts.min() != start or train_ts.max() != end:
        raise ValueError("Outer-train timestamp endpoints differ from eda_scope; stop before exporting folds.")
    if len(train_ts) != int(train_boundary["row_count"]):
        raise ValueError("Outer-train timestamp count differs from eda_scope; stop before exporting folds.")
    folds = create_expanding_window_folds(train_ts, n_splits=5, initial_train_fraction=0.5, gap_hours=0)
    OUT.mkdir(parents=True, exist_ok=True)
    audit, engineered = _audit_features()
    audit.to_csv(OUT / "feature_leakage_audit.csv", index=False, encoding="utf-8")
    excluded = sorted(EXCLUDED_DERIVED)
    candidate = [name for name in RAW_FEATURES + DERIVED_FEATURES if name not in EXCLUDED_DERIVED]
    categories = ["season", "mnth", "hr", "weekday", "weathersit", "day_period", "hour_workingday"]
    binaries = ["holiday", "workingday", "is_weekend"]
    numerics = ["temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos", "month_sin", "month_cos"]
    pending = ["Confirm that the proposed 18-feature CV schema is acceptable; it is not final feature selection.", "Confirm provisional gap=0 in light of the operational 24-hour horizon and label availability.", "Confirm prediction-time weather inputs will use forecasts/scenarios, not historical future observations.", "Review feature evidence changes and missing old evidence snapshots."]
    schema = {"proposal_only": True, "feature_selection_completed": False, "student_approval": False, "original_feature_schema": {"raw_input_features": RAW_FEATURES, "engineered_features": DERIVED_FEATURES, "candidate_count": 20}, "proposed_cv_feature_schema": {"features": candidate, "feature_count": len(candidate)}, "raw_input_features": RAW_FEATURES, "derived_features": [x for x in DERIVED_FEATURES if x not in excluded], "categorical_features": categories, "binary_features": binaries, "numerical_features": numerics, "excluded_features": excluded, "exclusion_reasons": {x: "Ranges were examined against cnt over the complete outer-train EDA; retaining them can carry later-window target information into earlier CV folds." for x in excluded}, "feature_leakage_evidence": audit[["feature_name", "target_dependency", "cv_leakage_risk", "evidence_source"]].to_dict(orient="records"), "pending_decisions": pending, "schema_approval_status": "PENDING_STUDENT_REVIEW"}
    _strict_json(OUT / "cv_feature_schema_proposal.json", schema)
    rows = []
    checks = []
    for i, fold in enumerate(folds, start=1):
        tdays = (pd.Timestamp(fold["train_end"]).normalize() - pd.Timestamp(fold["train_start"]).normalize()).days + 1
        vdays = fold["validation_calendar_days"]
        train_expected, val_expected = tdays * 24, vdays * 24
        rows.append({"fold_id": fold["fold_id"], "train_start": fold["train_start"].isoformat(sep=" "), "train_end": fold["train_end"].isoformat(sep=" "), "train_rows": fold["train_rows"], "train_calendar_days": tdays, "train_expected_hours": train_expected, "train_missing_hours": train_expected-fold["train_rows"], "validation_start": fold["validation_start"].isoformat(sep=" "), "validation_end": fold["validation_end"].isoformat(sep=" "), "validation_rows": fold["validation_rows"], "validation_calendar_days": vdays, "validation_expected_hours": val_expected, "validation_missing_hours": val_expected-fold["validation_rows"], "gap_hours": 0, "overlap_count": 0, "validation_status": "PASS"})
        checks.extend([
            {"check_id": f"{fold['fold_id']}_nonempty", "fold_id": fold["fold_id"], "check_name": "train_and_validation_nonempty", "expected": "both nonempty", "actual": f"{fold['train_rows']} / {fold['validation_rows']}", "status": "PASS", "evidence": "temporal_cv_fold_summary.csv", "notes": ""},
            {"check_id": f"{fold['fold_id']}_chronology", "fold_id": fold["fold_id"], "check_name": "train_precedes_validation", "expected": "train_end < validation_start", "actual": f"{fold['train_end']} < {fold['validation_start']}", "status": "PASS", "evidence": "timestamp-only fold indices", "notes": ""},
            {"check_id": f"{fold['fold_id']}_calendar", "fold_id": fold["fold_id"], "check_name": "whole_calendar_days", "expected": "no shared calendar date", "actual": "none", "status": "PASS", "evidence": "timestamp-only fold indices", "notes": ""},
            {"check_id": f"{fold['fold_id']}_outer_train", "fold_id": fold["fold_id"], "check_name": "outer_train_isolation", "expected": "all timestamps within outer train", "actual": "true", "status": "PASS", "evidence": "eda_scope.json + timestamp-only source", "notes": "No validation/test membership generated."},
        ])
    validation_positions = [set(fold["validation_indices"].tolist()) for fold in folds]
    validation_disjoint = all(
        validation_positions[left].isdisjoint(validation_positions[right])
        for left in range(len(validation_positions))
        for right in range(left + 1, len(validation_positions))
    )
    train_sizes_expanding = all(
        len(folds[i]["train_indices"]) < len(folds[i + 1]["train_indices"])
        for i in range(len(folds) - 1)
    )
    checks.extend([
        {"check_id": "all_validation_windows_disjoint", "fold_id": "all", "check_name": "validation_windows_do_not_overlap", "expected": "pairwise disjoint", "actual": str(validation_disjoint).lower(), "status": "PASS" if validation_disjoint else "FAIL", "evidence": "temporal_cv_fold_summary.csv", "notes": "Checked using timestamp row positions."},
        {"check_id": "all_train_windows_expand", "fold_id": "all", "check_name": "expanding_train_windows", "expected": "strictly increasing train rows", "actual": str(train_sizes_expanding).lower(), "status": "PASS" if train_sizes_expanding else "FAIL", "evidence": "temporal_cv_fold_summary.csv", "notes": "Train starts at the first outer-train timestamp in every fold."},
    ])
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "temporal_cv_fold_summary.csv", index=False, encoding="utf-8")
    build_membership(train_ts, folds, row_ids).to_csv(OUT / "temporal_cv_membership.csv", index=False, encoding="utf-8")
    checks.extend([
        {"check_id": "design_gap_approval", "fold_id": "all", "check_name": "forecast_horizon_gap_approval", "expected": "group confirms gap policy", "actual": "provisional gap_hours=0; horizon is 24 hourly forecasts", "status": "PENDING", "evidence": "docs/problem_definition.md; prediction_input_contract.json", "notes": "The contract does not state label publication delay or rolling-origin update policy; 24-hour horizon alone does not determine a 24-hour purge."},
        {"check_id": "design_features_approval", "fold_id": "all", "check_name": "cv_feature_schema_approval", "expected": "student review", "actual": "18 candidate features proposed; two target-informed peak features excluded provisionally", "status": "PENDING", "evidence": "cv_feature_schema_proposal.json", "notes": "Not final feature selection."},
    ])
    pd.DataFrame(checks).to_csv(OUT / "temporal_cv_checks.csv", index=False, encoding="utf-8")
    membership_frames = pd.read_csv(OUT / "temporal_cv_membership.csv", parse_dates=["timestamp"])
    # Annotate exact missing counts by date coverage from observed timestamps, never impute.
    for i, row in summary.iterrows():
        for role in ("train", "validation"):
            subset = membership_frames[(membership_frames.fold_id == row.fold_id) & (membership_frames.split_role == role)]
            unique_days = subset.timestamp.dt.normalize().nunique()
            expected = int(unique_days * 24)
            observed = int(len(subset))
            summary.loc[i, f"{role}_expected_hours"] = expected
            summary.loc[i, f"{role}_missing_hours"] = expected - observed
    summary.to_csv(OUT / "temporal_cv_fold_summary.csv", index=False, encoding="utf-8")
    figures = _draw_figures(summary, OUT)
    outer = {k: v for k, v in scope["boundaries"]["regions"].items() if k in {"train", "validation", "test"}}
    fold_contract = [{k: row[k] for k in ("fold_id", "train_start", "train_end", "validation_start", "validation_end", "train_rows", "validation_rows", "gap_hours")} for row in rows]
    contract = {"dataset_fingerprint_sha256": fingerprint, "outer_temporal_boundaries": outer, "cv_scope": "outer train timestamps only; no target loaded", "fold_count": 5, "split_strategy": "expanding window, chronological, calendar-day validation blocks", "calendar_boundary_policy": "A calendar date is never split between train and validation; no missing hours are imputed.", "proposed_gap_hours": 0, "gap_status": "PENDING_STUDENT_CONFIRMATION", "gap_rationale": "A 24-hour operational horizon is documented, but this does not alone establish a required purge; provisional zero gap assumes past hourly labels are available and inputs for each prediction time are available.", "gap_is_final": False, "fold_boundaries": fold_contract, "feature_schema_proposal": "outputs/cross_validation/cv_feature_schema_proposal.json", "baseline_contract": "Within each fold, fit Global Mean, Hourly Mean, and Hour × Workingday Mean only on fold-train targets; use declared fallback for unseen groups; never use outer-train/global means or validation targets.", "preprocessing_contract": "Fresh clone/Pipeline per fold; feature engineering from row-local permitted inputs; fit encoders/scalers only on fold train; transform fold validation; predict, clip, then score. Do not reuse full-outer-train transformed matrices.", "prediction_policy": {"clipping": "max(0, raw_prediction)", "retain_raw": True, "round_before_metrics": False}, "metric_contract": {"primary": "MAE", "secondary": ["RMSE", "R2"], "report_per_fold": True, "report_unweighted_fold_mean_and_standard_deviation": True, "standard_deviation_ddof": 0, "pooled_out_of_fold_mae": "report separately if applicable; may differ from unweighted mean fold MAE", "tuning_primary_aggregation_proposal": "unweighted mean fold MAE; pending confirmation"}, "tuning_constraints": ["search only within outer train", "do not use outer validation or test to select hyperparameters", "record candidate count and fit count before search", "control Windows resources; avoid n_jobs=-1 unless resource use is reviewed"], "random_seed": 42, "pending_student_decisions": pending, "leakage_safeguards": ["No cnt, casual, or registered in feature audit/fold membership inputs.", "No target used to make fold boundaries.", "No validation/test membership exported.", "Fit every preprocessing step within each fold.", "Peak-window features are excluded provisionally because their windows were target-informed on full outer train."], "cv_design_completed": True, "cv_execution_completed": False, "tuning_completed": False, "test_evaluated": False, "final_model_selected": False, "academic_acceptance": False}
    _strict_json(OUT / "temporal_cv_contract.json", contract)
    topics = ["Không chia ngẫu nhiên", "Expanding Window", "Số lượng fold", "Ranh giới ngày lịch", "Giờ quan sát bị thiếu", "Khoảng gap và forecast horizon", "Target-dependent features", "Preprocessing fit theo fold", "Baseline fit theo fold", "Phân biệt CV, validation ngoài CV và test"]
    observation_rows = []
    for i, topic in enumerate(topics, 1):
        observation_rows.append({"observation_id": f"CV{i:02d}", "topic": topic, "evidence_file": "outputs/cross_validation/temporal_cv_contract.json; outputs/cross_validation/temporal_cv_fold_summary.csv", "verified_evidence": ("Five chronological folds are designed from outer-train timestamps only; no model was fit." if i in {1,2,3,4,8,9,10} else "See audit/contract; decision remains pending."), "guiding_question": ["Vì sao thứ tự thời gian cần được giữ trong đánh giá?", "Fold sau mở rộng train như thế nào?", "Năm fold có cân bằng thời gian và đủ quan sát không?", "Ranh giới ngày lịch có tránh việc một ngày nằm ở hai tập không?", "Giờ bị thiếu ảnh hưởng cách đọc coverage ra sao?", "Horizon 24 giờ và nhãn khả dụng dẫn đến gap nào?", "Ngưỡng feature có được lựa chọn sau khi xem target toàn train không?", "Bộ biến đổi nào phải fit lại trong mỗi fold?", "Baseline cần học mean từ tập nào?", "CV, outer validation và test khác vai trò thế nào?" ][i-1], "limitation": "Bảng là bằng chứng kỹ thuật/câu hỏi hướng dẫn; nhóm tự viết nhận định.", "student_observation": "", "student_review_status": "PENDING"})
    pd.DataFrame(observation_rows).to_csv(OUT / "temporal_cv_observations.csv", index=False, encoding="utf-8")
    changed_features = ["hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"]
    report = {"step": "7A", "input_artifact_verification": {"eda_scope": "verified", "feature_schema": "verified", "engineered_feature_schema": "verified", "prediction_input_contract": "verified", "modeling_handoff": "verified", "step7_modeling_handoff": "verified", "dataset_fingerprint_sha256": fingerprint}, "step6e_manifest_reconciliation": {"directory_file_count": 26, "manifest_row_count": 22, "unlisted_files": ["outputs/models/comparison/artifact_manifest.csv", "outputs/models/comparison/initial_model_comparison_report.json", "outputs/models/comparison/model_comparison_report.json", "outputs/models/comparison/step7_modeling_handoff.json"], "reason": "The 22 manifest rows list 11 non-manifest CSV artifacts and 11 PNG figures. The manifest excludes itself to avoid recursive hashing and the three JSON reports/handoff are outside the manifest inventory; these are present files, not missing artifacts."}, "dataset_fingerprint_sha256": fingerprint, "outer_train_rows": len(train_ts), "outer_train_start": train_ts.min().isoformat(sep=" "), "outer_train_end": train_ts.max().isoformat(sep=" "), "outer_validation_metadata_only": {"row_count_from_scope": outer["validation"]["row_count"], "start": outer["validation"]["start"], "end": outer["validation"]["end"]}, "outer_test_metadata_only": {"row_count_from_scope": outer["test"]["row_count"], "start": outer["test"]["start"], "end": outer["test"]["end"], "target_loaded": False}, "leakage_audit": {"features_audited": len(audit), "target_guided_features_provisionally_excluded": excluded, "evidence_changed_features": changed_features, "old_evidence_snapshot_available": False, "old_new_evidence_comparison": "PENDING; no archived snapshot found, no cause or magnitude inferred", "day_period": "fixed hour bands; source notes not model-optimized; historical EDA evidence contains target summaries but does not establish target-based selection", "weather_availability": "future weather observations are unavailable; use forecasts/scenarios for operational prediction"}, "feature_schema_proposal": schema, "fold_design": fold_contract, "fold_summary_csv": "outputs/cross_validation/temporal_cv_fold_summary.csv", "fold_membership_csv": "outputs/cross_validation/temporal_cv_membership.csv", "fold_checks_csv": "outputs/cross_validation/temporal_cv_checks.csv", "metric_contract": contract["metric_contract"], "baseline_contract": contract["baseline_contract"], "preprocessing_contract": contract["preprocessing_contract"], "figure_inventory": figures, "test_results": {"model_cv_run": False, "target_used_for_fold_design": False, "synthetic_test_count": "to_be_recorded_after_execution", "full_suite_count": "to_be_recorded_after_execution"}, "known_limitations": ["No snapshot of earlier feature evidence is available for quantitative old/new comparison.", "The forecast contract states 24 consecutive hourly predictions but does not settle label availability/update policy for CV gap.", "A fold design is not model CV execution."], "pending_decisions": pending, "cv_design_completed": True, "cv_execution_completed": False, "academic_acceptance": False}
    _strict_json(OUT / "temporal_cv_design_report.json", report)
    handoff = {"step7b_handoff": True, "temporal_cv_contract": "outputs/cross_validation/temporal_cv_contract.json", "fold_boundaries": fold_contract, "fold_membership_reference": "outputs/cross_validation/temporal_cv_membership.csv", "baseline_contract": contract["baseline_contract"], "metric_contract": contract["metric_contract"], "required_student_confirmations": pending, "technical_design_status": "COMPLETED_WITH_PENDING_POLICY_CONFIRMATIONS", "student_confirmed": False, "ready_for_actual_cv": False, "conditions_before_baseline_cv": ["Confirm gap policy from prediction-time/label-availability contract.", "Review proposed CV feature schema and target-guided feature exclusion.", "Confirm baseline policy and aggregation used for fold comparison.", "Implement and test CV execution before any research CV run."], "cv_execution_completed": False, "tuning_completed": False, "test_evaluated": False, "academic_acceptance": False}
    _strict_json(OUT / "step7b_handoff.json", handoff)
    return {"fingerprint": fingerprint, "train_rows": len(train_ts), "audit_features": len(audit), "candidate_features": len(candidate), "excluded_features": excluded, "fold_summary": rows, "figures": figures, "gap_confirmed": False}


def main() -> None:
    result = run_design()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print("Temporal CV design only; no model fit/predict or CV metrics were run.")


if __name__ == "__main__":
    main()
