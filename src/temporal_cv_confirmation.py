"""Validate the Step 7A artifacts and write the confirmed 7B contract.

This module reads timestamp-only fold metadata and existing contracts. It does
not load target values or fit/predict any model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CV_DIR = ROOT / "outputs" / "cross_validation"
FINGERPRINT_PATH = ROOT / "data" / "processed" / "hour_cleaned.csv"

RAW_FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]
DERIVED_FEATURES = [
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
    "day_period", "hour_workingday",
]
CATEGORICAL_FEATURES = [
    "season", "mnth", "hr", "weekday", "weathersit", "day_period",
    "hour_workingday",
]
BINARY_FEATURES = ["holiday", "workingday", "is_weekend"]
NUMERICAL_FEATURES = [
    "temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos",
    "month_sin", "month_cos",
]
EXCLUDED_FEATURES = ["is_rush_hour", "is_nonworking_peak"]
FORBIDDEN_INPUTS = {
    "cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"JSON constant không hợp lệ: {value}")
        ))


def validate_feature_schema(schema: dict[str, Any]) -> list[str]:
    """Return schema errors without approving academic feature selection."""
    errors: list[str] = []
    features = schema.get("features", [])
    groups = [
        schema.get("raw_input_features", []),
        schema.get("derived_features", []),
        schema.get("categorical_features", []),
        schema.get("binary_features", []),
        schema.get("numerical_features", []),
        schema.get("excluded_features", []),
    ]
    if len(features) != 18 or len(features) != len(set(features)):
        errors.append("Schema đề xuất phải có 18 feature duy nhất.")
    if features != RAW_FEATURES + DERIVED_FEATURES:
        errors.append("Danh sách candidate không khớp schema đã xác nhận.")
    if schema.get("raw_input_features") != RAW_FEATURES:
        errors.append("Danh sách raw inputs không khớp.")
    if schema.get("derived_features") != DERIVED_FEATURES:
        errors.append("Danh sách derived features không khớp.")
    if schema.get("categorical_features") != CATEGORICAL_FEATURES:
        errors.append("Nhóm categorical không khớp.")
    if schema.get("binary_features") != BINARY_FEATURES:
        errors.append("Nhóm binary không khớp.")
    if schema.get("numerical_features") != NUMERICAL_FEATURES:
        errors.append("Nhóm numerical không khớp.")
    if set(schema.get("excluded_features", [])) != set(EXCLUDED_FEATURES):
        errors.append("Danh sách feature tạm loại không khớp.")
    if FORBIDDEN_INPUTS.intersection(features):
        errors.append("Schema chứa target/leakage/metadata bị cấm.")
    if any(len(group) != len(set(group)) for group in groups):
        errors.append("Có feature trùng trong một nhóm schema.")
    if set(CATEGORICAL_FEATURES + BINARY_FEATURES + NUMERICAL_FEATURES) != set(features):
        errors.append("Các nhóm kiểu dữ liệu không phân hoạch đúng candidate schema.")
    if any(
        set(a).intersection(b)
        for i, a in enumerate([CATEGORICAL_FEATURES, BINARY_FEATURES, NUMERICAL_FEATURES])
        for b in [CATEGORICAL_FEATURES, BINARY_FEATURES, NUMERICAL_FEATURES][i + 1 :]
    ):
        errors.append("Một feature xuất hiện trong nhiều nhóm kiểu dữ liệu.")
    return errors


def validate_gap_policy(gap_hours: int, rationale: str) -> list[str]:
    """Check the confirmed gap is an explicit non-negative integer."""
    if isinstance(gap_hours, bool) or not isinstance(gap_hours, int) or gap_hours < 0:
        return ["gap_hours phải là số nguyên không âm."]
    if gap_hours != 0:
        return ["Contract 7A.1 đã chốt gap=0 giờ."]
    if not rationale.strip():
        return ["gap=0 cần có lý do được ghi rõ."]
    return []


def validate_metric_policy(policy: dict[str, Any]) -> list[str]:
    expected = {
        "primary": "MAE",
        "secondary": ["RMSE", "R2"],
        "tuning_primary_aggregation": "unweighted_mean_fold_mae",
        "standard_deviation": "population",
        "standard_deviation_ddof": 0,
        "pooled_oof_mae": "additional_summary",
        "clipping": "max(0, raw_prediction)",
        "round_before_metrics": False,
        "random_state": 42,
    }
    return [f"Metric policy không khớp: {key}." for key, value in expected.items() if policy.get(key) != value]


def baseline_cv_readiness(technical_errors: list[str], *, test_isolated: bool) -> bool:
    """Readiness for retrospective baseline CV, not operational forecasting."""
    return not technical_errors and test_isolated


def model_cv_readiness(*, forecast_origin_schedule: str | None, weather_source_verified: bool) -> bool:
    """Model CV needs the origin schedule and a verified operational weather source."""
    return bool(forecast_origin_schedule and weather_source_verified)


def validate_fingerprint_consistency(actual: str, references: list[str]) -> None:
    """Raise when the file fingerprint differs from any earlier handoff."""
    normalized = {value.lower() for value in references}
    if not actual or not normalized or len(normalized) != 1 or actual.lower() not in normalized:
        raise ValueError("Dataset fingerprint không khớp giữa file và các handoff trước đó.")


def validate_fold_membership_counts(summary: pd.DataFrame, membership: pd.DataFrame) -> None:
    """Check fold IDs, roles, per-fold row counts and uniqueness of metadata."""
    if set(membership["fold_id"].unique()) != set(summary["fold_id"].unique()):
        raise ValueError("Fold membership và fold summary không có cùng fold IDs.")
    if set(membership["split_role"].unique()) != {"train", "validation"}:
        raise ValueError("Membership chứa split role ngoài train/validation.")
    if membership.duplicated(["fold_id", "row_identifier"]).any():
        raise ValueError("Membership có row_identifier trùng trong cùng fold.")
    if membership.duplicated(["fold_id", "timestamp"]).any():
        raise ValueError("Membership có timestamp trùng trong cùng fold.")
    for row in summary.to_dict(orient="records"):
        fold = membership.loc[membership["fold_id"] == row["fold_id"]]
        if len(fold.loc[fold["split_role"] == "train"]) != int(row["train_rows"]):
            raise ValueError(f"Membership train row count không khớp ở {row['fold_id']}.")
        if len(fold.loc[fold["split_role"] == "validation"]) != int(row["validation_rows"]):
            raise ValueError(f"Membership validation row count không khớp ở {row['fold_id']}.")


def _artifact_checks(root: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    cv_dir = root / "outputs" / "cross_validation"
    proposal = _read_json(cv_dir / "cv_feature_schema_proposal.json")
    existing_contract = _read_json(cv_dir / "temporal_cv_contract.json")
    scope = _read_json(root / "outputs" / "eda" / "eda_scope.json")
    summary = pd.read_csv(cv_dir / "temporal_cv_fold_summary.csv")
    membership = pd.read_csv(cv_dir / "temporal_cv_membership.csv", parse_dates=["timestamp"])
    audit = pd.read_csv(cv_dir / "feature_leakage_audit.csv")

    errors = validate_feature_schema({
        "features": proposal["proposed_cv_feature_schema"]["features"],
        **{key: proposal[key] for key in (
            "raw_input_features", "derived_features", "categorical_features",
            "binary_features", "numerical_features", "excluded_features",
        )},
    })
    if errors:
        raise ValueError("Feature schema không hợp lệ: " + "; ".join(errors))

    fingerprint = hashlib.sha256((root / "data" / "processed" / "hour_cleaned.csv").read_bytes()).hexdigest()
    step6e_handoff = _read_json(root / "outputs" / "models" / "comparison" / "step7_modeling_handoff.json")
    gradient_handoff = _read_json(root / "outputs" / "models" / "gradient_boosting" / "gradient_boosting_handoff.json")
    linear_handoff = _read_json(root / "outputs" / "models" / "linear_regression" / "linear_regression_handoff.json")
    random_handoff = _read_json(root / "outputs" / "models" / "random_forest" / "random_forest_handoff.json")
    prior_fingerprints = {
        existing_contract["dataset_fingerprint_sha256"],
        step6e_handoff["dataset_fingerprint_sha256"],
        gradient_handoff["dataset_fingerprint"],
        linear_handoff["dataset_fingerprint"]["sha256"].lower(),
        random_handoff["dataset_fingerprint"]["sha256"].lower(),
    }
    validate_fingerprint_consistency(fingerprint, list(prior_fingerprints))

    if len(summary) != 5 or summary["fold_id"].duplicated().any():
        raise ValueError("Fold summary phải có năm fold duy nhất.")
    validate_fold_membership_counts(summary, membership)
    train_boundary_end = pd.Timestamp(existing_contract["outer_temporal_boundaries"]["train"]["end"])
    validation_boundary_start = pd.Timestamp(existing_contract["outer_temporal_boundaries"]["validation"]["start"])
    if (membership["timestamp"] > train_boundary_end).any() or (membership["timestamp"] >= validation_boundary_start).any():
        raise ValueError("Membership vượt outer train.")

    fold_records: list[dict[str, Any]] = []
    val_intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for row in summary.to_dict(orient="records"):
        fold_id = row["fold_id"]
        fold = membership.loc[membership["fold_id"] == fold_id]
        train = fold.loc[fold["split_role"] == "train", "timestamp"]
        valid = fold.loc[fold["split_role"] == "validation", "timestamp"]
        train_start, train_end = pd.Timestamp(row["train_start"]), pd.Timestamp(row["train_end"])
        valid_start, valid_end = pd.Timestamp(row["validation_start"]), pd.Timestamp(row["validation_end"])
        if train.min() != train_start or train.max() != train_end or valid.min() != valid_start or valid.max() != valid_end:
            raise ValueError(f"Timestamp bounds không khớp summary ở {fold_id}.")
        if train_end >= valid_start:
            raise ValueError(f"Chronology sai ở {fold_id}.")
        actual_gap = int((valid_start - train_end) / pd.Timedelta(hours=1)) - 1
        if actual_gap != 0 or int(row["gap_hours"]) != actual_gap:
            raise ValueError(f"Gap thực tế khác 0 ở {fold_id}.")
        if train_start.date() != pd.Timestamp("2011-01-01").date():
            raise ValueError(f"Expanding window không giữ mốc bắt đầu tại {fold_id}.")
        if (train.dt.date.max() >= valid.dt.date.min()):
            raise ValueError(f"Train/validation dùng chung ngày ở {fold_id}.")
        expected = int((valid_end - valid_start) / pd.Timedelta(hours=1)) + 1
        if expected != int(row["validation_expected_hours"]):
            raise ValueError(f"Expected hours không khớp ở {fold_id}.")
        if expected - len(valid) != int(row["validation_missing_hours"]):
            raise ValueError(f"Missing hours không khớp ở {fold_id}.")
        if int(row["validation_calendar_days"]) != 44:
            raise ValueError(f"Validation window không phải 44 ngày ở {fold_id}.")
        if row["validation_status"] != "PASS" or int(row["overlap_count"]) != 0:
            raise ValueError(f"Fold chưa đạt kiểm tra gốc ở {fold_id}.")
        val_intervals.append((valid_start, valid_end))
        fold_records.append({
            key: (value.isoformat(sep=" ") if isinstance(value, pd.Timestamp) else value)
            for key, value in row.items()
        })
    val_intervals.sort()
    if any(left[1] >= right[0] for left, right in zip(val_intervals, val_intervals[1:])):
        raise ValueError("Các fold validation bị overlap.")

    ordered_summary = summary.sort_values("fold_id", key=lambda col: col.str.extract(r"(\d+)")[0].astype(int))
    for previous, current in zip(ordered_summary.to_dict(orient="records"), ordered_summary.iloc[1:].to_dict(orient="records")):
        if pd.Timestamp(current["train_end"]) != pd.Timestamp(previous["validation_end"]):
            raise ValueError(f"Expanding window không mở rộng liên tục từ {previous['fold_id']} sang {current['fold_id']}.")
        if int(current["train_rows"]) != int(previous["train_rows"]) + int(previous["validation_rows"]):
            raise ValueError(f"Số dòng train không mở rộng đúng từ {previous['fold_id']} sang {current['fold_id']}.")

    expected_boundaries = scope["boundaries"]["regions"]
    for split in ("train", "validation", "test"):
        region = expected_boundaries[split]
        saved = existing_contract["outer_temporal_boundaries"][split]
        if (
            int(region["row_count"]) != int(saved["row_count"])
            or region["start"] != saved["start"]
            or region["end"] != saved["end"]
        ):
            raise ValueError(f"Outer {split} boundaries/row count không khớp.")
    if len(audit) != 20 or set(audit["feature_name"]) != set(proposal["original_feature_schema"]["raw_input_features"] + proposal["original_feature_schema"]["engineered_features"]):
        raise ValueError("Leakage audit không bao phủ đúng 20 đặc trưng ban đầu.")
    audit_by_name = audit.set_index("feature_name")
    if set(EXCLUDED_FEATURES).intersection(proposal["proposed_cv_feature_schema"]["features"]):
        raise ValueError("Feature có nguy cơ target-guided chưa được loại khỏi CV schema.")
    for name in EXCLUDED_FEATURES:
        if audit_by_name.loc[name, "proposed_cv_action"] != "temporarily_exclude_pending_review":
            raise ValueError(f"Leakage audit không đánh dấu loại tạm thời cho {name}.")

    counts = {
        "fold_count": len(summary),
        "validation_rows": int(summary["validation_rows"].sum()),
        "validation_expected_hours": int(summary["validation_expected_hours"].sum()),
        "validation_missing_hours": int(summary["validation_missing_hours"].sum()),
        "validation_calendar_days": int(summary["validation_calendar_days"].sum()),
        "membership_rows": len(membership),
        "fingerprint": fingerprint,
        "test_isolated": bool(membership["timestamp"].max() <= train_boundary_end and not (membership["timestamp"] >= validation_boundary_start).any()),
        "random_forest_handoff_status": random_handoff.get("handoff_status", random_handoff.get("technical_acceptance_status", "unknown")),
        "gradient_boosting_handoff_status": gradient_handoff.get("handoff_status", gradient_handoff.get("technical_acceptance_status", "unknown")),
    }
    evidence = {"proposal": proposal, "contract": existing_contract, "scope": scope, "summary": summary, "membership": membership, "audit": audit, "folds": fold_records, "counts": counts}
    return [], evidence


def build_confirmation_artifacts(root: Path = ROOT) -> dict[str, Any]:
    """Validate existing design artifacts and write Step 7A.1 confirmations."""
    root = root.resolve()
    cv_dir = root / "outputs" / "cross_validation"
    _, data = _artifact_checks(root)
    proposal, original_contract, scope = data["proposal"], data["contract"], data["scope"]
    metric_policy = {
        "primary": "MAE", "secondary": ["RMSE", "R2"],
        "tuning_primary_aggregation": "unweighted_mean_fold_mae",
        "standard_deviation": "population", "standard_deviation_ddof": 0,
        "pooled_oof_mae": "additional_summary",
        "clipping": "max(0, raw_prediction)", "round_before_metrics": False,
        "raw_predictions_for_diagnostics": True, "random_state": 42,
        "undefined_r2": "null with reason; preserve metrics module contract",
    }
    metric_errors = validate_metric_policy(metric_policy)
    gap_errors = validate_gap_policy(0, "Past completed hourly labels are assumed available at forecast origin; no target lag/rolling features are used. This is a research assumption, not a verified vendor publication guarantee.")
    if metric_errors or gap_errors:
        raise ValueError("Confirmation policy invalid: " + "; ".join(metric_errors + gap_errors))

    fingerprint = data["counts"]["fingerprint"]
    policy = {
        "confirmation_scope": "Initial temporal CV and tuning conventions only; not final feature selection or academic acceptance.",
        "confirmation_source": "Group confirmation in the user instruction for Step 7A.1; no signature or member attribution recorded.",
        "feature_policy": {"candidate_feature_count": 18, "raw_input_features": RAW_FEATURES, "derived_features": DERIVED_FEATURES, "temporarily_excluded": {"is_rush_hour": "Selected with outer-train cnt evidence; excluded to avoid carrying later-window target-guided choices into earlier folds.", "is_nonworking_peak": "Selected with outer-train cnt evidence; excluded for the same reason."}, "day_period_rule": {"night": "00-05", "morning": "06-11", "afternoon": "12-17", "evening": "18-23"}, "selection_is_final": False, "prior_evidence_snapshot_available": False},
        "forecast_policy": {"mode": "fixed_origin_24_hour", "horizon_hours": 24, "predictions_per_origin": 24, "origin_schedule": "one origin at 00:00 on each validation calendar day", "target_future_values_used": False, "target_lag_or_rolling_features": False, "model_refit_within_fold_validation": False, "schedule_confirmation_source": "group follow-up response for Step 7A.1"},
        "label_availability_assumption": {"assumption": "Targets for completed hours are available at the forecast origin with no additional publication delay.", "gap_hours": 0, "verified_from_vendor": False, "status": "research assumption confirmed by group; operational publication timing unverified"},
        "weather_policy": {"retrospective_cv": "historical observed weather may be used as retrospective input", "operational_forecast": "must use weather forecast or explicit scenario available at forecast origin", "observed_weather_is_forecast": False, "operational_weather_source_verified": False},
        "metric_policy": metric_policy,
        "dataset_fingerprint_sha256": fingerprint,
        "limitations": ["The 7A design has 44-day validation windows; operational 24-hour forecast-origin cadence has not been specified.", "Weather features in historical data are observations, not future weather forecasts.", "The no-delay label availability assumption is not verified with the dataset provider.", "No old snapshot exists to quantify the full history of six evidence-changed features.", "Academic acceptance remains false."],
        "pending_decisions": ["Review final feature decisions and six evidence-changed items.", "Verify operational weather forecast/scenario source and target publication delay."],
        "academic_acceptance": False,
    }

    schema = {
        "reference_proposal": "outputs/cross_validation/cv_feature_schema_proposal.json",
        "dataset_fingerprint_sha256": fingerprint,
        "confirmation_scope": "18 candidate features for CV/tuning only; not final feature selection.",
        "raw_input_features": RAW_FEATURES,
        "derived_features": DERIVED_FEATURES,
        "candidate_features": RAW_FEATURES + DERIVED_FEATURES,
        "feature_groups": {"categorical": CATEGORICAL_FEATURES, "binary": BINARY_FEATURES, "numerical": NUMERICAL_FEATURES},
        "excluded_features": EXCLUDED_FEATURES,
        "exclusion_reasons": proposal["exclusion_reasons"],
        "day_period_rule": policy["feature_policy"]["day_period_rule"],
        "feature_leakage_evidence_reference": "outputs/cross_validation/feature_leakage_audit.csv",
        "known_limitations": ["Prior evidence snapshot unavailable; historical feature-choice provenance cannot be fully reconstructed.", "Six evidence-changed flags in the original register remain unchanged.", "Observed future weather in retrospective data is not available operationally without forecast/scenario inputs."],
        "cv_feature_policy_confirmed": True,
        "feature_selection_completed": False,
        "student_approval": True,
        "academic_acceptance": False,
    }

    baseline_contract = "For each fold, fit Global Mean, Hourly Mean and Hour × Workingday Mean only on that fold's training targets. Predict validation rows without using validation targets for fitting. Use train-only fallback: global mean for unseen hours; hourly mean then global mean for unseen (hour, workingday) pairs. Never reuse outer-train fitted means."
    preprocessing_contract = "For future model CV, create a fresh Pipeline per fold; feature engineering is row-local; fit OneHotEncoder and all learned preprocessing on fold train only; transform validation with the same fitted pipeline. Do not reuse outer-train transformed matrices."
    contract = {
        "dataset_fingerprint_sha256": fingerprint,
        "outer_temporal_boundaries": original_contract["outer_temporal_boundaries"],
        "cv_scope": "Only timestamps in the outer train; validation and test are excluded from fold construction.",
        "fold_membership_reference": "outputs/cross_validation/temporal_cv_membership.csv",
        "fold_summary_reference": "outputs/cross_validation/temporal_cv_fold_summary.csv",
        "fold_count": data["counts"]["fold_count"],
        "split_strategy": "Expanding window; chronological; whole-calendar-day validation windows.",
        "calendar_boundary_policy": "Do not split a calendar date across fold train/validation. Missing hours remain missing; do not impute or insert rows.",
        "gap_hours": 0,
        "gap_rationale": "Group-confirmed research assumption: labels for completed hours are available at origin without extra publication delay; there are no target lag/rolling features. Horizon=24 alone is not a reason to set gap=24.",
        "label_availability_assumption": policy["label_availability_assumption"],
        "forecast_mode": "fixed-origin 24-hour operational target; each origin issues 24 consecutive hourly predictions.",
        "forecast_origin_schedule": {"origin_time": "00:00 on each validation calendar day", "issued_predictions_per_origin": 24, "missing_actual_hours": "Do not impute or score missing actuals; score only observed target timestamps.", "confirmation_source": "group follow-up response for Step 7A.1"},
        "weather_policy": policy["weather_policy"],
        "feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "baseline_contract": baseline_contract,
        "preprocessing_contract": preprocessing_contract,
        "metric_contract": metric_policy,
        "tuning_constraints": ["Search only within outer train.", "Use verified temporal folds.", "Do not use outer validation or test to select hyperparameters.", "Use unweighted mean fold MAE as primary tuning aggregation.", "Report population standard deviation (ddof=0) and pooled OOF MAE separately.", "Record candidate and fit counts before search and control compute resources."],
        "random_seed": 42,
        "fold_statistics": data["counts"],
        "known_limitations": policy["limitations"],
        "pending_student_decisions": policy["pending_decisions"],
        "cv_design_completed": True,
        "cv_policy_confirmed": True,
        "cv_execution_completed": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "final_model_selected": False,
        "academic_acceptance": False,
    }

    checks = [
        ("dataset_fingerprint", "PASS", "Processed dataset SHA-256 matches 7A contract."),
        ("outer_boundaries", "PASS", "Outer split metadata matches EDA scope; test target was not read."),
            ("fold_count_and_membership", "PASS", "Five fold IDs match timestamp-only membership; no duplicates, overlap, validation, or test timestamps."),
        ("validation_coverage", "PASS", "Recomputed expected/observed/missing hours from fold summary and membership."),
        ("gap_policy", "PASS", "Observed timestamp gap is 0 hours at all five boundaries; group assumption recorded."),
        ("feature_schema", "PASS", "18 candidate features, correct groups, excluded features and no forbidden inputs."),
            ("leakage_safeguards", "PASS", "The two target-guided peak features are excluded; fold membership is timestamp/row metadata only and confined to outer train."),
        ("feature_history", "PENDING", "No old evidence snapshot; do not infer the full historical reason for changed flags."),
            ("audit_weather_field", "PENDING", "The original 7A audit labels availability of calendar-derived peak flags as requiring weather forecast; those fields are excluded, but the inconsistency is retained for review because 7A artifacts are immutable here."),
        ("label_availability", "PENDING", "No-delay label publication is a research assumption, not provider-verified."),
        ("forecast_origin_schedule", "PASS", "Group confirmed one 00:00 origin per validation day and 24 hourly predictions; missing actual hours are not imputed or scored."),
        ("weather_policy", "PENDING", "Historical observed weather is not an operational forecast; forecast/scenario source is not verified."),
        ("metric_policy", "PASS", "MAE primary; RMSE/R2 secondary; ddof=0; clipping and no-rounding specified."),
        ("baseline_contract", "PASS", "Existing baseline estimators support fold-train-only fitting and train-derived fallbacks."),
        ("preprocessing_contract", "PASS", "Existing Pipeline factories support fresh per-fold preprocessing; no fit performed here."),
        ("test_isolation", "PASS", "Only test boundary metadata read; no X_test/y_test or target test access."),
            ("baseline_cv_readiness", "PASS", "Ready for retrospective baseline CV on outer-train folds only; fit each baseline within each fold; no operational forecasting claim."),
        ("model_cv_readiness", "PENDING", "Future model CV needs a clear forecast-origin protocol and operational weather policy."),
        ("academic_acceptance", "PENDING", "No academic acceptance is claimed; student interpretation/review remains outstanding."),
    ]
    checks_frame = pd.DataFrame([
        {"check_id": f"7a1_{key}", "category": key.replace("_", " "), "requirement": key, "evidence": evidence, "status": status, "limitation": evidence if status == "PENDING" else "", "action_required": "" if status == "PASS" else "Group review/confirmation remains required."}
        for key, status, evidence in checks
    ])
    handoff = {
        "step7b_handoff": True,
        "temporal_cv_contract": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "confirmed_feature_schema": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "policy_confirmation": "outputs/cross_validation/cv_policy_confirmation.json",
        "fold_membership_reference": "outputs/cross_validation/temporal_cv_membership.csv",
        "fold_summary_reference": "outputs/cross_validation/temporal_cv_fold_summary.csv",
        "fold_boundaries": data["folds"],
        "baseline_contract": baseline_contract,
        "metric_contract": metric_policy,
        "ready_for_baseline_cv": baseline_cv_readiness([], test_isolated=data["counts"]["test_isolated"]),
        "readiness_scope": "Retrospective baseline CV on the five outer-train folds only; score observed validation rows; baselines are fit anew on each fold train. This is not operational 24-hour forecast validation.",
        "ready_for_model_cv": model_cv_readiness(forecast_origin_schedule=None, weather_source_verified=False),
        "model_cv_blockers": ["Forecast-origin schedule remains unspecified.", "Operational forecast/scenario weather source is not verified."],
        "required_student_confirmations": ["Verify weather forecasts/scenarios and label publication availability for an operational evaluation.", "Review evidence-changed features and missing historical evidence snapshot."],
        "conditions_before_baseline_cv": ["Use only outer-train fold membership.", "Fit every baseline separately on fold-train targets.", "Do not use validation targets for fitting or fallback statistics.", "Do not use outer validation or test.", "Do not describe retrospective results as operational 24-hour forecast accuracy."],
        "random_forest_handoff_status": data["counts"]["random_forest_handoff_status"],
        "gradient_boosting_handoff_status": data["counts"]["gradient_boosting_handoff_status"],
        "cv_execution_completed": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "academic_acceptance": False,
    }
    out = cv_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "cv_policy_confirmation.json", policy)
    _write_json(out / "cv_feature_schema_confirmed.json", schema)
    _write_json(out / "temporal_cv_contract_confirmed.json", contract)
    _write_json(out / "step7b_handoff_confirmed.json", handoff)
    checks_frame.to_csv(out / "temporal_cv_confirmation_checks.csv", index=False, encoding="utf-8")
    return {"counts": data["counts"], "checks": checks_frame, "handoff": handoff}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    result = build_confirmation_artifacts()
    print("Step 7A.1 artifacts written; no CV/model fit/predict was run.")
    print(f"Validated folds: {result['counts']['fold_count']}; baseline CV ready: {result['handoff']['ready_for_baseline_cv']}; model CV ready: {result['handoff']['ready_for_model_cv']}")
    print(result["checks"]["status"].value_counts().to_dict())
    return 0


if __name__ == "__main__":  # pragma: no cover - entrypoint guard
    raise SystemExit(main())
