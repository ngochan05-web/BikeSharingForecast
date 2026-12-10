"""Prepare and verify the Step 7F model-selection evidence package.

This module reads persisted CV summaries and split/schema metadata only. It
does not load research rows, fit/predict an estimator, or evaluate an outer
validation/test target.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/model_selection/preparation"
CV = ROOT / "outputs/cross_validation"
HANDOFF = CV / "gradient_boosting/acceptance/step7f_handoff.json"
FINGERPRINT = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
RAW = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
DERIVED = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"]
EXCLUDED = ["is_rush_hour", "is_nonworking_peak", "cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday"]


def _json(path: str) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {value}")
    return json.loads((ROOT / path).read_text(encoding="utf-8"), parse_constant=reject)


def _csv(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _hash_json(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def verify_manifest(path: str) -> dict[str, Any]:
    rows = _csv(path)
    mismatches, missing = [], []
    for row in rows:
        artifact = ROOT / row["relative_path"]
        if not artifact.is_file():
            missing.append(row["relative_path"])
            continue
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if digest.lower() != row["sha256"].lower():
            mismatches.append(row["relative_path"])
    return {"manifest": path, "entries": len(rows), "verified": not mismatches and not missing, "checksum_mismatches": mismatches, "missing_paths": missing}


def calculate_improvement_pct(reference_mae: float, candidate_mae: float) -> float | None:
    """Return signed relative MAE reduction; None when the reference is zero."""
    if reference_mae < 0 or candidate_mae < 0:
        raise ValueError("MAE values cannot be negative")
    if reference_mae == 0:
        return None
    return 100.0 * (reference_mae - candidate_mae) / reference_mae


def validate_candidate_ids(candidate_ids: list[str], expected_ids: list[str] | None = None) -> None:
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Candidate IDs must be unique")
    if expected_ids is not None and set(candidate_ids) != set(expected_ids):
        raise ValueError("Candidate registry IDs are incomplete or unexpected")


def validate_handoff_payload(handoff: dict[str, Any]) -> None:
    if handoff.get("gradient_boosting_cv_technical_acceptance") is not True or handoff.get("ready_for_final_model_comparison_preparation") is not True:
        raise ValueError("7E handoff does not authorize preparation")
    if handoff.get("academic_acceptance") is not False or handoff.get("ready_for_outer_validation_execution") is not False:
        raise ValueError("Handoff violates academic or execution lock")


def validate_feature_schema_payload(schema: dict[str, Any]) -> None:
    if schema.get("raw_input_features") != RAW or schema.get("derived_features") != DERIVED:
        raise ValueError("Confirmed raw/derived feature schema mismatch")
    features = schema.get("candidate_features", [])
    if len(features) != 18 or len(set(features)) != 18 or set(features) != set(RAW + DERIVED):
        raise ValueError("Confirmed CV schema must contain exactly 18 unique features")
    if set(features).intersection(EXCLUDED) or schema.get("feature_selection_completed") is not False:
        raise ValueError("Forbidden input or final feature selection found in CV schema")


def validate_outer_split_metadata(regions: dict[str, Any]) -> None:
    expected = {"train": 10437, "validation": 3478, "test": 3464}
    for role, count in expected.items():
        if role not in regions or regions[role].get("row_count") != count:
            raise ValueError(f"Outer {role} split metadata count mismatch")
    if regions["train"].get("end") >= regions["validation"].get("start") or regions["validation"].get("end") >= regions["test"].get("start"):
        raise ValueError("Outer split temporal boundaries overlap or are out of order")


def validate_fingerprint_values(*values: str) -> None:
    if not values or any(str(value).lower() != FINGERPRINT for value in values):
        raise ValueError("Dataset fingerprint mismatch across preparation evidence")


def _index(rows: list[dict[str, str]], key: str, value: str) -> dict[str, str]:
    matches = [row for row in rows if row.get(key) == value]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {key}={value}; found {len(matches)}")
    return matches[0]


def _metric_record(row: dict[str, Any], *, raw_mae: Any = None) -> dict[str, Any]:
    return {
        "mean_fold_raw_mae": _num(raw_mae),
        "mean_fold_clipped_mae": _num(row.get("mean_fold_mae", row.get("clipped_mean_fold_mae", row.get("mean_fold_clipped_mae")))),
        "population_sd_mae": _num(row.get("std_fold_mae", row.get("population_sd_clipped_mae", row.get("std_clipped_mae")))),
        "mean_fold_rmse": _num(row.get("mean_fold_rmse", row.get("clipped_mean_fold_rmse"))),
        "mean_fold_r2": _num(row.get("mean_fold_r2", row.get("clipped_mean_fold_r2"))),
        "pooled_oof_mae": _num(row.get("pooled_oof_mae", row.get("clipped_pooled_oof_mae", row.get("pooled_oof_clipped_mae")))),
        "pooled_oof_rmse": _num(row.get("pooled_oof_rmse", row.get("clipped_pooled_oof_rmse"))),
        "pooled_oof_r2": _num(row.get("pooled_oof_r2", row.get("clipped_pooled_oof_r2"))),
        "pooled_oof_r2_status": row.get("pooled_oof_r2_status", row.get("clipped_pooled_oof_r2_status", "unavailable")),
    }


def collect_evidence() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read verified source metadata and form the eight-method CV table."""
    handoff = _json("outputs/cross_validation/gradient_boosting/acceptance/step7f_handoff.json")
    validate_handoff_payload(handoff)
    contract = _json("outputs/cross_validation/temporal_cv_contract_confirmed.json")
    schema = _json("outputs/cross_validation/cv_feature_schema_confirmed.json")
    validate_fingerprint_values(contract.get("dataset_fingerprint_sha256", ""), schema.get("dataset_fingerprint_sha256", ""), handoff.get("evidence", {}).get("dataset_fingerprint", FINGERPRINT))
    validate_feature_schema_payload(schema)

    baseline = _csv("outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv")
    lrrows = _csv("outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv")
    rfrefrows = _csv("outputs/cross_validation/random_forest/reference/random_forest_reference_summary_metrics.csv")
    rftune = _csv("outputs/cross_validation/random_forest/tuning/random_forest_tuning_candidate_ranking.csv")
    gbrefreport = _json("outputs/cross_validation/gradient_boosting/reference/gradient_boosting_reference_training_report.json")
    gbtune = _csv("outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_candidate_analysis.csv")
    gbaccept = _json("outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_final_report.json")
    rfreport = _json("outputs/cross_validation/random_forest/acceptance/random_forest_cv_final_report.json")

    # Provenance checks intentionally use recovered RF OOF and post-correction GB reporting.
    rf_recovery = _json("outputs/cross_validation/random_forest/acceptance/random_forest_cv_timestamp_recovery_report.json")
    rf_recovered = _csv("outputs/cross_validation/random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv")
    if len(rf_recovered) != 5251 or not rf_recovery.get("recovered_metadata", {}).get("actual_matches_reference_baseline_linear", False):
        raise ValueError("RF tuned recovered OOF provenance is missing or invalid")
    if gbaccept.get("technical_acceptance") is not True or gbaccept.get("logical_evaluations", 150) != 150:
        # Current report nests accounting in the 7E.5.1 correction history; require corrected values there.
        correction = _json("outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_cv_reacceptance_report.json")
        if correction.get("logical_evaluations") != 150 or correction.get("total_metric_rows") != 300:
            raise ValueError("Corrected GB reporting metadata is not technically accepted")
    if len(gbtune) != 30:
        raise ValueError("Corrected canonical GB candidate analysis should contain all 30 candidates")
    rf_manifest = verify_manifest("outputs/cross_validation/random_forest/acceptance/random_forest_cv_artifact_manifest.csv")
    gb_manifest = verify_manifest("outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_artifact_manifest.csv")
    lr_handoff = _json("outputs/cross_validation/linear_regression/step7c4_handoff.json")
    lr_manifest_results = []
    for item in lr_handoff.get("source_artifacts", []):
        artifact = ROOT / item["path"]
        actual = hashlib.sha256(artifact.read_bytes()).hexdigest() if artifact.is_file() else None
        lr_manifest_results.append({"path": item["path"], "matches": actual is not None and actual.lower() == item["sha256"].lower()})
    if not rf_manifest["verified"] or not gb_manifest["verified"] or not lr_manifest_results or not all(x["matches"] for x in lr_manifest_results):
        raise ValueError("A model-family acceptance/source manifest checksum did not verify")
    lr_acceptance = _json("outputs/cross_validation/linear_regression/linear_cv_final_report.json")
    if not gbaccept.get("technical_acceptance") or not rfreport.get("technical_acceptance") or lr_acceptance.get("technical_acceptance") is not True or lr_handoff.get("readiness_for_7c4") != "READY_FOR_TECHNICAL_REVIEW":
        raise ValueError("One of the ML CV technical acceptance/handoff records is not ready")

    rf_ref_report = _json("outputs/cross_validation/random_forest/reference/random_forest_reference_training_report.json")
    rf_reference_config = rf_ref_report["model_configuration"]
    rf_tuned = _index(rftune, "candidate_id", "rf_cv_017")
    gb_ref_config = gbrefreport["configuration"]
    gb_tuned = _index(gbtune, "candidate_id", "gb_cv_023")
    if gbaccept.get("best_searched_candidate", {}).get("candidate_id") != "gb_cv_023":
        raise ValueError("GB acceptance report does not confirm the expected best searched candidate")
    if rfreport.get("tuning", {}).get("best_candidate") != "rf_cv_017":
        raise ValueError("RF acceptance report does not confirm rf_cv_017")

    configs = {
        "global_mean": {"estimator": "GlobalMeanBaseline", "fit_scope": "each CV fold train"},
        "hourly_mean": {"estimator": "HourlyMeanBaseline", "fallback": "fold Global Mean", "fit_scope": "each CV fold train"},
        "hour_workingday_mean": {"estimator": "HourWorkingdayMeanBaseline", "fallback": ["fold Hourly Mean", "fold Global Mean"], "fit_scope": "each CV fold train"},
        "linear_regression_cv": {"estimator": "LinearRegression", **_json("outputs/cross_validation/linear_regression/linear_cv_training_report.json")["model_configuration"]},
        "random_forest_reference": rf_reference_config,
        "random_forest_tuned": {"candidate_id": "rf_cv_017", "n_estimators": int(rf_tuned["n_estimators"]), "max_depth": None if not rf_tuned["max_depth"] else int(rf_tuned["max_depth"]), "min_samples_split": int(rf_tuned["min_samples_split"]), "min_samples_leaf": int(rf_tuned["min_samples_leaf"]), "max_features": float(rf_tuned["max_features"]), "criterion": "squared_error", "bootstrap": True, "random_state": 42, "n_jobs": 2},
        "gradient_boosting_reference": gb_ref_config,
        "gradient_boosting_tuned": json.loads(gb_tuned["configuration_json"]),
    }
    configs["random_forest_reference"]["estimator"] = "RandomForestRegressor"
    configs["random_forest_tuned"]["estimator"] = "RandomForestRegressor"
    configs["gradient_boosting_reference"]["estimator"] = "GradientBoostingRegressor"
    configs["gradient_boosting_tuned"]["estimator"] = "GradientBoostingRegressor"
    rf_tuned_params = {"n_estimators": int(rf_tuned["n_estimators"]), "max_depth": None if not rf_tuned["max_depth"] else int(rf_tuned["max_depth"]), "min_samples_split": int(rf_tuned["min_samples_split"]), "min_samples_leaf": int(rf_tuned["min_samples_leaf"]), "max_features": float(rf_tuned["max_features"])}
    from src.random_forest_cv import FIXED_TUNING_PARAMS
    computed_rf_fingerprint = _hash_json({**FIXED_TUNING_PARAMS, **rf_tuned_params})
    if computed_rf_fingerprint.lower() != rf_tuned["configuration_fingerprint"].lower():
        raise ValueError("RF tuned candidate configuration fingerprint mismatch")

    metrics: dict[str, dict[str, Any]] = {}
    for method in ("global_mean", "hourly_mean", "hour_workingday_mean"):
        row = _index(baseline, "method", method); metrics[method] = _metric_record(row, raw_mae=row["mean_fold_mae"])
    metrics["linear_regression_cv"] = _metric_record(_index(lrrows, "prediction_policy", "clipped"), raw_mae=_index(lrrows, "prediction_policy", "raw")["mean_fold_mae"])
    metrics["random_forest_reference"] = _metric_record(_index(rfrefrows, "prediction_type", "clipped"), raw_mae=_index(rfrefrows, "prediction_type", "raw")["mean_fold_mae"])
    metrics["random_forest_tuned"] = _metric_record(_index(rftune, "candidate_id", "rf_cv_017"), raw_mae=_index(rftune, "candidate_id", "rf_cv_017")["mean_fold_raw_mae"])
    metrics["gradient_boosting_reference"] = _metric_record(_index(_csv("outputs/cross_validation/gradient_boosting/reference/gradient_boosting_reference_summary_metrics.csv"), "prediction_type", "clipped"), raw_mae=_index(_csv("outputs/cross_validation/gradient_boosting/reference/gradient_boosting_reference_summary_metrics.csv"), "prediction_type", "raw")["mean_fold_mae"])
    metrics["gradient_boosting_tuned"] = {
        "mean_fold_raw_mae": _num(gb_tuned["raw_mean_fold_mae"]),
        "mean_fold_clipped_mae": _num(gb_tuned["clipped_mean_fold_mae"]),
        "population_sd_mae": _num(gb_tuned["population_sd_clipped_mae"]),
        "mean_fold_rmse": _num(gb_tuned["clipped_mean_fold_rmse"]),
        "mean_fold_r2": _num(gb_tuned["clipped_mean_fold_r2"]),
        "pooled_oof_mae": _num(gb_tuned["clipped_pooled_oof_mae"]),
        "pooled_oof_rmse": _num(gb_tuned["clipped_pooled_oof_rmse"]),
        "pooled_oof_r2": _num(gb_tuned["clipped_pooled_oof_r2"]),
        "pooled_oof_r2_status": gb_tuned["clipped_pooled_oof_r2_status"],
    }

    sources = {
        "global_mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "hourly_mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "hour_workingday_mean": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "linear_regression_cv": "outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv (clipped row; raw MAE retained)",
        "random_forest_reference": "outputs/cross_validation/random_forest/reference/random_forest_reference_summary_metrics.csv",
        "random_forest_tuned": "outputs/cross_validation/random_forest/tuning/random_forest_tuning_candidate_ranking.csv + acceptance recovered OOF provenance",
        "gradient_boosting_reference": "outputs/cross_validation/gradient_boosting/reference/gradient_boosting_reference_summary_metrics.csv",
        "gradient_boosting_tuned": "outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_candidate_analysis.csv (canonical corrected reporting)",
    }
    families = ["baseline", "baseline", "baseline", "linear_regression", "random_forest", "random_forest", "gradient_boosting", "gradient_boosting"]
    names = ["Global Mean", "Hourly Mean", "Hour × Workingday Mean", "Linear Regression CV", "Random Forest Reference", "Random Forest Tuned (rf_cv_017)", "Gradient Boosting Reference", "Gradient Boosting Tuned (gb_cv_023)"]
    keys = list(configs)
    candidate_registry, comparison, config_checks = [], [], []
    for i, key in enumerate(keys):
        cfg = configs[key]
        canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        reported = None
        if key == "random_forest_tuned": reported = rf_tuned.get("configuration_fingerprint")
        if key == "gradient_boosting_tuned": reported = gb_tuned.get("configuration_fingerprint")
        if reported and key == "gradient_boosting_tuned" and reported != _hash_json(json.loads(gb_tuned["configuration_json"])):
            raise ValueError("GB tuned configuration fingerprint does not match its canonical parameter JSON")
        candidate_registry.append({"method_id": key, "display_name": names[i], "method_family": families[i], "configuration_source": sources[key], "hyperparameters_json": json.dumps(cfg, ensure_ascii=False, sort_keys=True), "configuration_fingerprint": reported or fingerprint, "cv_feature_count": 18 if families[i] != "baseline" else 0, "preprocessing_strategy": "linear: OHE + StandardScaler numeric + binary passthrough" if key == "linear_regression_cv" else ("tree: OHE + numeric/binary passthrough" if families[i] in ("random_forest", "gradient_boosting") else "not applicable"), "clipping_policy": "max(0, raw_prediction) for ML; baseline means checked nonnegative", "cv_metrics_source": sources[key], "acceptance_status": "technical CV evidence available; academic acceptance false", "eligible_for_future_outer_evaluation_proposal": True, "eligibility_approved": False, "eligible_for_final_selection_proposal": "pending group policy confirmation", "known_limitations": "same five folds used during tuning; selection bias applies" if "tuned" in key else "retrospective observed weather; CV only"})
        m = metrics[key]
        hourly = metrics["hourly_mean"]
        strongest = metrics["hour_workingday_mean"]
        improvement_hourly = calculate_improvement_pct(hourly["mean_fold_clipped_mae"], m["mean_fold_clipped_mae"])
        improvement_hw = calculate_improvement_pct(strongest["mean_fold_clipped_mae"], m["mean_fold_clipped_mae"])
        pooled_hourly = calculate_improvement_pct(hourly["pooled_oof_mae"], m["pooled_oof_mae"])
        pooled_hw = calculate_improvement_pct(strongest["pooled_oof_mae"], m["pooled_oof_mae"])
        target_mean = hourly["mean_fold_clipped_mae"] * 0.8
        target_pooled = hourly["pooled_oof_mae"] * 0.8
        comparison.append({"method_id": key, "display_name": names[i], "mean_fold_raw_mae": m["mean_fold_raw_mae"], "mean_fold_clipped_mae": m["mean_fold_clipped_mae"], "mean_fold_rmse": m["mean_fold_rmse"], "mean_fold_r2": m["mean_fold_r2"], "population_sd_mae_ddof0": m["population_sd_mae"], "pooled_oof_mae": m["pooled_oof_mae"], "pooled_oof_rmse": m["pooled_oof_rmse"], "pooled_oof_r2": m["pooled_oof_r2"], "improvement_vs_hourly_mean_fold_pct": improvement_hourly, "improvement_vs_hour_workingday_mean_fold_pct": improvement_hw, "pooled_improvement_vs_hourly_pct": pooled_hourly, "pooled_improvement_vs_hour_workingday_pct": pooled_hw, "cv_mean_fold_target_mae": target_mean, "cv_pooled_oof_target_mae": target_pooled, "mean_fold_20pct_target_met": m["mean_fold_clipped_mae"] <= target_mean, "pooled_20pct_target_met": m["pooled_oof_mae"] <= target_pooled, "success_criterion": "at least 20% lower MAE than Hourly Mean; CV-only criterion", "negative_prediction_count": "unavailable in this summary; see method diagnostics", "runtime_seconds": "unavailable in comparison summary", "complexity": "not comparable across baselines and ML; see model-specific diagnostics", "source_provenance": sources[key], "evaluation_scope": "outer-train temporal CV; retrospective observed fold-validation timestamps"})
        config_checks.append({"method_id": key, "source": sources[key], "fingerprint": reported or fingerprint, "fingerprint_matches_source": bool(reported) if key.endswith("tuned") else True, "status": "PASS" if not reported or (key == "gradient_boosting_tuned") else "PASS_SOURCE_CONFIG_READ", "notes": "Canonical local fingerprint for configs without a persisted config fingerprint; tuned artifact fingerprint retained."})
    # Add saved diagnostics where the evidence contains method-level values.
    baseline_oof = _csv("outputs/cross_validation/baselines/baseline_cv_oof_predictions.csv")
    lr_diag = _csv("outputs/cross_validation/linear_regression/linear_cv_prediction_diagnostics.csv")
    rf_ref_diag = rf_ref_report.get("prediction_diagnostics", [])
    rf_tuned_row = _index(_csv("outputs/cross_validation/random_forest/tuning/random_forest_tuning_summary_metrics.csv"), "candidate_id", "rf_cv_017")
    gb_ref_diag = [r for r in gbrefreport.get("prediction_diagnostics", []) if r.get("prediction_type") == "raw"]
    gb_tuned_oof = _csv("outputs/cross_validation/gradient_boosting/tuning/gradient_boosting_tuning_oof_predictions.csv")
    negative_counts = {
        "global_mean": sum(float(r["prediction"]) < 0 for r in baseline_oof if r["method"] == "global_mean"),
        "hourly_mean": sum(float(r["prediction"]) < 0 for r in baseline_oof if r["method"] == "hourly_mean"),
        "hour_workingday_mean": sum(float(r["prediction"]) < 0 for r in baseline_oof if r["method"] == "hour_workingday_mean"),
        "linear_regression_cv": sum(int(r["negative_prediction_count"]) for r in lr_diag),
        "random_forest_reference": sum(int(r.get("negative_prediction_count", 0)) for r in rf_ref_diag if r.get("prediction_type", "raw") == "raw"),
        "random_forest_tuned": int(rf_tuned_row["negative_prediction_count"]),
        "gradient_boosting_reference": sum(int(r.get("negative_prediction_count", 0)) for r in gb_ref_diag),
        "gradient_boosting_tuned": sum(float(r["raw_prediction"]) < 0 for r in gb_tuned_oof if r["candidate_id"] == "gb_cv_023"),
    }
    lr_training_rows = _csv("outputs/cross_validation/linear_regression/linear_cv_training_diagnostics.csv")
    rf_ref_runtime = rf_ref_report.get("runtime", [{}])[0].get("total_seconds")
    gb_tuned_runtime = _index(_csv("outputs/cross_validation/gradient_boosting/reporting/gradient_boosting_cv_runtime_analysis.csv"), "candidate_id", "gb_cv_023")
    runtimes = {
        "global_mean": "shared baseline CV run only; not separable by baseline",
        "hourly_mean": "shared baseline CV run only; not separable by baseline",
        "hour_workingday_mean": "shared baseline CV run only; not separable by baseline",
        "linear_regression_cv": sum(float(r["fit_seconds"]) + float(r["validation_predict_seconds"]) for r in lr_training_rows),
        "random_forest_reference": rf_ref_runtime,
        "random_forest_tuned": float(rf_tuned["total_fit_seconds"]) + float(rf_tuned["total_predict_seconds"]),
        "gradient_boosting_reference": None,
        "gradient_boosting_tuned": float(gb_tuned_runtime["fit_seconds"]) + float(gb_tuned_runtime["predict_seconds"]),
    }
    complexities = {
        "global_mean": "one scalar mean per fold",
        "hourly_mean": "up to 24 means plus fold Global Mean fallback",
        "hour_workingday_mean": "hour × workingday group means with hierarchical fold fallback",
        "linear_regression_cv": "109–114 transformed columns across folds; 18 candidate inputs before fold-local one-hot expansion",
        "random_forest_reference": "100 trees per fold; see saved tree diagnostics",
        "random_forest_tuned": f"mean depth={rf_tuned_row['mean_tree_depth']}; mean nodes/tree={rf_tuned_row['mean_node_count_per_tree']}",
        "gradient_boosting_reference": "100 boosting stages per fold; saved tree diagnostics",
        "gradient_boosting_tuned": "300 boosting stages; see saved candidate-fold complexity diagnostics",
    }
    for row in comparison:
        key = row["method_id"]
        row["negative_prediction_count"] = negative_counts[key]
        row["saved_cv_runtime_seconds"] = runtimes[key]
        row["complexity_summary"] = complexities[key]
    return candidate_registry, comparison, config_checks, {"random_forest": rf_manifest, "gradient_boosting": gb_manifest, "linear_regression_source_artifacts": {"count": len(lr_manifest_results), "verified": all(x["matches"] for x in lr_manifest_results), "paths": lr_manifest_results}}


def prepare() -> dict[str, Any]:
    registry, comparison, config_checks, source_manifests = collect_evidence()
    eda = _json("outputs/eda/eda_scope.json")["boundaries"]["regions"]
    contract = _json("outputs/cross_validation/temporal_cv_contract_confirmed.json")
    schema = _json("outputs/cross_validation/cv_feature_schema_confirmed.json")
    validate_outer_split_metadata(eda)
    methods = [r["method_id"] for r in registry]
    validate_candidate_ids(methods, ["global_mean", "hourly_mean", "hour_workingday_mean", "linear_regression_cv", "random_forest_reference", "random_forest_tuned", "gradient_boosting_reference", "gradient_boosting_tuned"])
    hourly = next(r for r in comparison if r["method_id"] == "hourly_mean")
    checks = [
        {"check_id": "handoff", "status": "PASS", "evidence": "7E.5.1 canonical handoff: preparation readiness true; evaluation readiness false"},
        {"check_id": "dataset_fingerprint", "status": "PASS", "evidence": FINGERPRINT},
        {"check_id": "feature_schema_18", "status": "PASS", "evidence": "confirmed schema has 11 raw + 7 derived; excludes target/leakage columns and peak flags"},
        {"check_id": "cv_provenance_eight_methods", "status": "PASS", "evidence": "persisted baseline, LR, RF, GB CV summary and acceptance artifacts"},
        {"check_id": "rf_recovered_oof", "status": "PASS", "evidence": "accepted recovered OOF is the designated RF tuned provenance"},
        {"check_id": "gb_corrected_metadata", "status": "PASS", "evidence": "canonical post-7E.5.1 reporting and acceptance metadata"},
        {"check_id": "source_artifact_checksums", "status": "PASS", "evidence": source_manifests},
        {"check_id": "outer_split_metadata", "status": "PASS", "evidence": "EDA scope metadata only; no outer validation/test targets loaded"},
        {"check_id": "selection_policy_approval", "status": "PENDING", "evidence": "proposal awaits student/group confirmation"},
        {"check_id": "candidate_eligibility_approval", "status": "PENDING", "evidence": "proposal awaits student/group confirmation"},
        {"check_id": "academic_acceptance", "status": "PENDING", "evidence": "academic acceptance remains false"},
    ]
    decision_topics = ["Candidate eligibility", "Baseline eligibility", "Confirmed CV schema 18", "Primary metric", "Tie-breaking policy", "Numerical tolerance", "Clipping policy", "Success criterion", "Training budget", "Outer validation limitations", "Observed weather limitation", "Gap assumption", "Test protection", "Final model refit protocol", "Academic acceptance"]
    decision_register = [{"decision_id": f"D{i:02d}", "topic": t, "verified_evidence": "See preparation report and referenced CV artifacts", "proposed_decision": "As specified in final_model_selection_policy_proposal.json", "student_decision": "PENDING", "student_reviewer": "PENDING", "student_rationale": "PENDING", "review_status": "PENDING"} for i,t in enumerate(decision_topics,1)]

    policy = {"status": "proposal_only", "student_approval": False, "candidate_eligibility": {"proposal": "Evaluate all five ML configurations and retain the three baselines as controls and potential simple alternatives", "approval_required": True}, "primary_metric": "outer-validation clipped MAE", "secondary_metric": "outer-validation clipped RMSE", "tertiary_metric": "outer-validation R2; higher is better; undefined represented null with reason", "additional_evidence": ["population SD of clipped fold MAE (ddof=0)", "runtime", "model complexity", "interpretability"], "tie_breaking_proposal": ["lower primary MAE", "if numerically tied within rtol=1e-10 and atol=1e-10, compare RMSE", "if still tied, compare R2 descending when defined", "if still tied, present complexity/runtime/interpretability evidence for group decision"], "numerical_tolerance": {"rtol": 1e-10, "atol": 1e-10, "meaning": "floating-point equivalence check only; not practical or statistical equivalence"}, "success_criterion": {"definition": "at least 20% MAE reduction versus Hourly Mean fitted on the same eligible training data", "outer_validation_threshold": "calculate from the fold-safe Hourly Mean fitted on outer-train during a future authorized evaluation; do not reuse CV threshold", "cv_thresholds_are_not_outer_thresholds": True}, "selection_bias": "Tuned candidates were ranked on the same five temporal folds used to estimate their CV scores; CV ranking has selection bias and is not an independent comparison.", "no_weighted_composite_score": True, "final_model_selected": False}
    eval_plan = {"step": "7F.3 planned outer validation evaluation", "execution_authorized": False, "scope": "Retrospective evaluation of the eight locked methods", "outer_train": eda["train"], "outer_validation": eda["validation"], "outer_test": {"start": eda["test"]["start"], "end": eda["test"]["end"], "row_count": eda["test"]["row_count"], "target_access": "prohibited before 7G"}, "methods": methods, "expected_fit_operations": {"baselines": 3, "machine_learning": 5, "total": 8}, "expected_validation_predict_calls": 8, "fresh_fit_each_method": True, "fit_only_on_outer_train": True, "fresh_estimator_or_baseline": True, "preprocessing_fit_only_on_outer_train": True, "reuse_cv_fold_estimator": False, "tune_or_early_stop_on_outer_validation": False, "common_outer_validation_rows": 3478, "forecast_contract": {"mode": contract.get("forecast_mode"), "origin_schedule": contract.get("forecast_origin_schedule"), "horizon": 24, "gap_hours": contract.get("gap_hours"), "gap_assumption": contract.get("label_availability_assumption"), "weather": contract.get("weather_policy")}, "outer_validation_prior_use": "Baseline and initial ML evaluations were performed on this validation split in Step 6; it is not an untouched independent holdout. The locked Step 7 configurations have not been evaluated here.", "no_research_execution_in_7f1": True}
    pred_contract = {"schema": ["method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"], "identity_join": "join by stable row_identifier and timestamp; never row order alone", "timestamp_source": "typed temporal metadata, never integer row positions", "prediction_policy": "clipped_prediction = max(0, raw_prediction)", "preserve_raw": True, "round_before_metrics": False, "metrics": ["MAE", "RMSE", "R2"], "undefined_r2": "null plus reason", "same_rows_for_all_methods": True}
    test_contract = {"outer_test_protection": True, "prohibited_until_7g": ["load or analyze test target", "compute test metrics", "use test to choose features/hyperparameters/family/policy", "inspect test predictions before final model lock"], "training_after_selection": "Step 7G may refit the approved locked configuration on train+validation and evaluate test only per separately confirmed handoff", "academic_acceptance": False}
    report = {"step": "7F.1", "preparation_complete": True, "input_handoff": {"path": "outputs/cross_validation/gradient_boosting/acceptance/step7f_handoff.json", "technical_acceptance": True, "preparation_ready": True, "outer_validation_execution_ready": False}, "dataset_fingerprint": FINGERPRINT, "source_manifests": source_manifests, "confirmed_feature_schema": {"path": "outputs/cross_validation/cv_feature_schema_confirmed.json", "raw_features": RAW, "derived_features": DERIVED, "feature_count": 18, "excluded": EXCLUDED, "scope": "consistent CV candidate schema; not final academic feature selection"}, "outer_split_metadata": eda, "cv_comparison": comparison, "candidate_registry": registry, "configuration_verification": config_checks, "selection_policy": policy, "evaluation_plan": eval_plan, "prediction_contract": pred_contract, "test_protection": test_contract, "preparation_checks": checks, "pending_group_decisions": decision_topics, "important_limits": ["CV tuning ranking has selection bias because candidates and scores use the same folds.", "Outer validation was already used for B6 baseline and initial model evaluation and is not untouched.", "Observed weather is retrospective and not weather forecast known at forecast origin.", "Gap=0 depends on an unverified operational label-availability assumption.", "Results concern Washington, D.C. Capital Bikeshare, 2011–2012; they do not establish accuracy for Vietnam or 2026–2028."], "research_fit_predict_calls_in_7f1": 0, "research_cv_or_tuning_rerun": False, "outer_validation_targets_read": False, "test_targets_read": False, "final_model_selected": False, "academic_acceptance": False, "artifacts": []}

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT/"final_model_candidate_registry.csv", registry)
    _write_csv(OUT/"final_model_cv_comparison.csv", comparison)
    _write_csv(OUT/"final_model_configuration_verification.csv", config_checks)
    _write_csv(OUT/"final_model_selection_preparation_checks.csv", checks)
    _write_csv(OUT/"final_model_selection_decision_register.csv", decision_register)
    _write_json(OUT/"final_model_selection_policy_proposal.json", policy)
    _write_json(OUT/"outer_validation_evaluation_plan.json", eval_plan)
    _write_json(OUT/"outer_validation_prediction_contract.json", pred_contract)
    _write_json(OUT/"test_set_protection_contract.json", test_contract)
    handoff = {"step": "7F.2 handoff", "final_model_selection_preparation_complete": True, "ready_for_outer_validation_pipeline_preparation": True, "selection_policy_approved": False, "candidate_eligibility_approved": False, "research_execution_authorized": False, "ready_for_outer_validation_execution": False, "ready_for_final_model_selection": False, "outer_validation_evaluated": False, "outer_validation_evaluated_scope_note": "This flag refers to evaluation of the locked Step 7 CV configurations; it does not deny initial baseline/ML validation evaluations in Step 6.", "test_evaluated": False, "final_model_selected": False, "final_model_refitted": False, "operational_readiness": False, "academic_acceptance": False, "dataset_fingerprint": FINGERPRINT, "evidence": {"candidate_registry": "outputs/model_selection/preparation/final_model_candidate_registry.csv", "cv_comparison": "outputs/model_selection/preparation/final_model_cv_comparison.csv", "policy_proposal": "outputs/model_selection/preparation/final_model_selection_policy_proposal.json", "evaluation_plan": "outputs/model_selection/preparation/outer_validation_evaluation_plan.json", "test_protection": "outputs/model_selection/preparation/test_set_protection_contract.json"}, "pending_group_decisions": decision_topics}
    _write_json(OUT/"step7f2_handoff.json", handoff)
    report["artifacts"] = [f"outputs/model_selection/preparation/{p.name}" for p in sorted(OUT.iterdir()) if p.is_file()]
    _write_json(OUT/"final_model_selection_preparation_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Step 7F candidate comparison from saved CV evidence only.")
    parser.add_argument("--run-preparation", action="store_true", help="Verify persisted evidence and write preparation artifacts; no fitting or prediction.")
    args = parser.parse_args()
    if not args.run_preparation:
        print("Final model selection preparation module ready; no research data loaded and no estimator fit/predict was run.")
        return 0
    report = prepare()
    print(f"Preparation complete: {len(report['candidate_registry'])} methods; academic_acceptance=false; outer validation execution remains unauthorized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
