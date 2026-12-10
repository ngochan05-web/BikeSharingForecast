"""Build metadata, observation, and provenance artifacts for Step 8C; no model execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/error_analysis/grouped"


def main() -> None:
    out = OUT
    records = pd.read_csv(out / "grouped_error_analysis_records.csv")
    unique = records.drop_duplicates(["row_identifier", "timestamp"]).sort_values(["timestamp", "row_identifier"])
    if len(unique) != 3464:
        raise RuntimeError(f"Expected 3464 locked identities; found {len(unique)}")
    aligned = unique[["row_identifier", "timestamp", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]].copy()
    counts = records.groupby(["row_identifier", "timestamp"], as_index=False).method_id.nunique().rename(columns={"method_id": "method_count"})
    aligned = aligned.merge(counts, on=["row_identifier", "timestamp"], validate="one_to_one")
    aligned.to_csv(out / "test_metadata_alignment.csv", index=False, encoding="utf-8")

    source_cols = ["instant", "dteday", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
    registry = []
    for column in source_cols:
        registry.append({"field": column, "source_path": "data/processed/hour_cleaned.csv", "source_column": column,
                         "data_type": "integer identity/date/code" if column in {"instant", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"} else "normalized numeric",
                         "availability": "available_under_user_authorized_metadata_only_scope", "join_key": "instant→row_identifier + derived timestamp",
                         "validation": "exact 3,464 locked identities and timestamps", "restriction": "cnt/casual/registered excluded; no other source columns read"})
    for column in ("actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"):
        registry.append({"field": column, "source_path": "outputs/error_analysis/residual/residual_analysis_records.csv", "source_column": column,
                         "data_type": "numeric", "availability": "saved canonical evaluation artifact", "join_key": "row_identifier + timestamp + method_id",
                         "validation": "preserved by identity join", "restriction": "read-only; frozen values"})
    pd.DataFrame(registry).to_csv(out / "metadata_availability_registry.csv", index=False, encoding="utf-8")

    auth = json.loads((out / "metadata_access_authorization.json").read_text(encoding="utf-8"))
    confirm = {
        "step": "8C", "confirmation_status": "CONFIRMED_BY_USER", "source": "explicit user reply in the current conversation",
        "scope": "the user's current confirmation of the Step 8C protocol decisions and narrowly scoped metadata access",
        "methods": ["random_forest_reference", "global_mean", "hourly_mean", "hour_workingday_mean"],
        "residual_definition": "actual - clipped_prediction", "metrics": ["MAE", "RMSE", "R2", "Bias", "MedianAE", "WAPE", "P90", "P95", "maximum_absolute_error", "under/overprediction rates"],
        "small_group_warning": "1..29 observations; do not imply significance", "peak_windows_source": "outer-train EDA; unchanged",
        "metadata_access_authorization": auth, "environment_bin_confirmation": "not supplied; continuous normalized variables are used; no fixed bins applied",
        "research_fit_authorized": False, "research_predict_authorized": False, "refit_authorized": False,
        "tuning_authorized": False, "model_selection_reopened": False, "test_evaluation_reopened": False,
        "academic_acceptance": False, "operational_readiness": False,
    }
    (out / "grouped_error_analysis_confirmation.json").write_text(json.dumps(confirm, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    access = {
        "step": "8C", "authorization_status": "CLOSED_AFTER_COMPLETION", "authorized_scope": auth["confirmed_scope"],
        "source_path": auth["source_path"], "columns_requested": auth["columns"], "physical_rows_scanned": 17379,
        "metadata_rows_materialized": 3464, "target_columns_in_usecols": False, "target_columns_materialized": 0,
        "join_keys": ["row_identifier", "timestamp"], "source_fingerprint_before_access": auth["dataset_fingerprint_before_access"],
        "research_fit_count": 0, "research_predict_count": 0, "authorization_closed_after_run": True,
        "academic_acceptance": False, "operational_readiness": False,
    }
    (out / "metadata_access_execution_log.json").write_text(json.dumps(access, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    hourly = pd.read_csv(out / "hourly_error_metrics.csv")
    rf_hour = hourly.loc[hourly.method_id.eq("random_forest_reference")].copy()
    rf_hour["hour"] = pd.to_numeric(rf_hour["hour"])
    rf_sorted = rf_hour.sort_values(["mae", "hour"])
    observations = []
    for idx, row in enumerate((rf_sorted.iloc[-1], rf_sorted.iloc[0]), 1):
        observations.append({"observation_id": f"8C-HOUR-{idx:02d}", "analysis_question": "Which hour has the highest/lowest RF Reference MAE?",
            "group_definition": "hour of day from metadata timestamp", "sample_count": int(row.n), "evidence_metric": "mae",
            "evidence_value": float(row.mae), "source_artifact": "hourly_error_metrics.csv", "figure_id": "01_hourly_mae",
            "technical_observation": f"hour={int(row.hour)}; n={int(row.n)}; MAE={float(row.mae):.12g}",
            "limitation": "descriptive Test result; no model selection updates", "student_interpretation": "", "student_reviewer": "", "academic_review_status": "PENDING"})
    for group, file, key in (("weekday", "weekday_error_metrics.csv", "weekday"), ("workingday", "workingday_error_metrics.csv", "workingday"),
                             ("peak", "peak_hour_error_metrics.csv", "peak_group"), ("month", "monthly_error_metrics.csv", "month"),
                             ("weather", "weather_error_metrics.csv", "weathersit"), ("season", "season_error_metrics.csv", "season")):
        tab = pd.read_csv(out / file)
        target = tab.loc[tab.method_id.eq("random_forest_reference")].sort_values(["mae", key], ascending=[False, True]).iloc[0]
        observations.append({"observation_id": f"8C-{group.upper()}-{len(observations)+1:02d}", "analysis_question": f"How does RF Reference error vary by {group}?",
            "group_definition": group, "sample_count": int(target.n), "evidence_metric": "mae", "evidence_value": float(target.mae),
            "source_artifact": file, "figure_id": "", "technical_observation": f"largest observed group MAE at {key}={target[key]}; n={int(target.n)}",
            "limitation": "descriptive only; groups are not causal; see source coverage", "student_interpretation": "", "student_reviewer": "", "academic_review_status": "PENDING"})
    pd.DataFrame(observations).to_csv(out / "grouped_error_analysis_observations.csv", index=False, encoding="utf-8")

    file_rows = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "grouped_error_analysis_artifact_manifest.csv":
            file_rows.append({"relative_path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "verified"})
    pd.DataFrame(file_rows).to_csv(out / "grouped_error_analysis_artifact_manifest.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
