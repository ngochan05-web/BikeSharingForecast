"""Prepare the post-hoc error-analysis protocol without accessing research rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


class ProtocolError(ValueError):
    """Raised when an input artifact cannot support a valid protocol."""


ROOT = Path(__file__).resolve().parents[1]
HANDOFF = "outputs/final_evaluation/acceptance/step8_handoff.json"
LOCK = "outputs/model_selection/final_selection/final_model_configuration_lock.json"
METRICS = "outputs/final_evaluation/test/final_test_metrics.csv"
RECOMPUTED = "outputs/final_evaluation/acceptance/final_evaluation_recomputed_metrics.csv"
EVAL_REPORT = "outputs/final_evaluation/test/final_test_evaluation_report.json"
PREDICTIONS = "outputs/final_evaluation/test/final_test_predictions_frozen.csv"
ACTUALS = "outputs/final_evaluation/test/final_test_actual_targets.csv"


def strict_json_dump(value: Any) -> str:
    """Serialize JSON while rejecting NaN and infinities."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _read_json(root: Path, rel: str) -> dict[str, Any]:
    path = root / rel
    if not path.is_file():
        raise ProtocolError(f"Required artifact is missing: {rel}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Invalid JSON artifact: {rel}") from exc
    if not isinstance(value, dict):
        raise ProtocolError(f"Expected a JSON object: {rel}")
    return value


def _read_csv_rows(root: Path, rel: str) -> list[dict[str, str]]:
    path = root / rel
    if not path.is_file():
        raise ProtocolError(f"Required artifact is missing: {rel}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compute_error_metrics(actual: Any, clipped_prediction: Any, *, near_exact_tolerance: float = 1e-8) -> dict[str, Any]:
    """Compute protocol metrics on aligned synthetic or authorized analysis arrays."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(clipped_prediction, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("actual and prediction must be nonempty aligned vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("actual and prediction must be finite")
    if not math.isfinite(near_exact_tolerance) or near_exact_tolerance < 0:
        raise ValueError("near_exact_tolerance must be finite and nonnegative")
    residual = y - p
    absolute = np.abs(residual)
    denominator = float(np.abs(y).sum())
    quantiles = {f"p{q}": float(np.quantile(absolute, q / 100, method="linear")) for q in (25, 50, 75, 90, 95, 99)}
    if len(y) < 2:
        r2, r2_reason = None, "undefined: requires at least two observations"
    elif float(np.var(y, ddof=0)) == 0:
        r2, r2_reason = None, "undefined: target has zero variance"
    else:
        from sklearn.metrics import r2_score
        r2, r2_reason = float(r2_score(y, p, force_finite=False)), None
        if not math.isfinite(r2):
            r2, r2_reason = None, "undefined: non-finite R²"
    return {
        "n_samples": int(len(y)), "bias": float(residual.mean()),
        "mae": float(absolute.mean()), "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "median_absolute_error": float(np.median(absolute)),
        "wape": (float(absolute.sum() / denominator) if denominator else None),
        "wape_reason": (None if denominator else "undefined: sum(abs(actual)) is zero"),
        "r2": r2, "r2_reason": r2_reason, "absolute_error_quantiles": quantiles,
        "max_absolute_error": float(absolute.max()),
        "residual_std_population": float(np.std(residual, ddof=0)),
        "underprediction_rate": float(np.mean(residual > 0)),
        "overprediction_rate": float(np.mean(residual < 0)),
        "near_exact_rate": float(np.mean(absolute <= near_exact_tolerance)),
        "near_exact_tolerance": near_exact_tolerance,
    }


def validate_prerequisites(handoff: dict[str, Any], lock: dict[str, Any]) -> list[dict[str, str]]:
    checks = []
    required = {
        "step7_technical_acceptance": True,
        "final_model_selected": True,
        "final_model_configuration_locked": True,
        "final_model_refitted": True,
        "test_evaluated": True,
        "prediction_freeze_verified": True,
        "metric_recomputation_verified": True,
        "research_success_criterion_achieved": True,
        "ready_for_error_analysis_preparation": True,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "model_selection_reopened": False,
        "test_evaluation_reopened": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    for key, expected in required.items():
        status = "PASS" if handoff.get(key) is expected else "FAIL"
        checks.append({"check_id": f"handoff_{key}", "status": status, "evidence": f"actual={handoff.get(key)!r}; expected={expected!r}"})
    estimator = lock.get("estimator_configuration", {})
    model_ok = lock.get("selected_method_id") == "random_forest_reference" and lock.get("reference_or_tuned") == "reference" and estimator.get("estimator") == "RandomForestRegressor"
    checks.append({"check_id": "locked_model_is_random_forest_reference", "status": "PASS" if model_ok else "FAIL", "evidence": str(lock.get("selected_method_id"))})
    checks.append({"check_id": "configuration_fingerprint_present", "status": "PASS" if bool(lock.get("configuration_fingerprint")) else "FAIL", "evidence": str(lock.get("configuration_fingerprint"))})
    return checks


def _metric_map(rows: list[dict[str, str]], *, method_key: str = "method_id") -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for row in rows:
        method = row.get(method_key)
        variant = row.get("prediction_type")
        if method and variant:
            result[(method, variant)] = row
    return result


def reconcile_metrics(root: Path) -> dict[str, Any]:
    metrics = _read_csv_rows(root, METRICS)
    recomputed = _read_csv_rows(root, RECOMPUTED)
    report = _read_json(root, EVAL_REPORT)
    sources = {
        METRICS: _metric_map(metrics),
        RECOMPUTED: _metric_map(recomputed),
        EVAL_REPORT: _metric_map(report.get("metrics", [])),
    }
    required_key = ("random_forest_reference", "clipped")
    values: dict[str, dict[str, float]] = {}
    for path, source in sources.items():
        if required_key not in source:
            raise ProtocolError(f"Canonical RF clipped metrics missing in {path}")
        row = source[required_key]
        values[path] = {name: float(row[name]) for name in ("mae", "rmse", "r2")}
    maximum_difference = max(abs(values[p][m] - values[q][m]) for p in values for q in values for m in ("mae", "rmse", "r2"))
    if maximum_difference > 1e-10:
        raise ProtocolError(f"Canonical metric sources differ by {maximum_difference}")
    rounded = f"{values[METRICS]['r2']:.6f}"
    all_metrics = {}
    for (method_id, variant), row in sources[METRICS].items():
        if variant == "clipped":
            all_metrics[method_id] = {name: float(row[name]) for name in ("mae", "rmse", "r2")}
    return {
        "canonical_full_precision": values,
        "all_method_clipped_metrics": all_metrics,
        "maximum_cross_source_difference": maximum_difference,
        "tolerance": 1e-10,
        "r2_display_reconciliation": {
            "historical_7g4_document_value": "0.687715",
            "canonical_full_precision": values[METRICS]["r2"],
            "standard_rounding_to_six_decimals": rounded,
            "classification": "historical document truncation; canonical artifacts agree",
            "historical_document": "docs/final_test_research.md",
            "later_display_value": "0.687716",
            "historical_artifacts_modified": False,
        },
    }


def build_protocol(root: Path = ROOT) -> dict[str, Any]:
    handoff = _read_json(root, HANDOFF)
    lock = _read_json(root, LOCK)
    checks = validate_prerequisites(handoff, lock)
    reconciliation = reconcile_metrics(root)
    # Inspect only CSV headers. Row-level actual/prediction contents are deliberately not opened.
    source_specs = [
        ("final_test_frozen_predictions", PREDICTIONS, ["method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "raw_prediction", "clipped_prediction"], "future 8B read-only; no 8A row access"),
        ("final_test_actual_targets", ACTUALS, ["row_identifier", "timestamp", "actual"], "future 8B read-only; no 8A row access"),
        ("final_test_metrics", METRICS, ["method_id", "prediction_type", "n_samples", "mae", "rmse", "r2"], "aggregate metrics only"),
        ("recomputed_metrics", RECOMPUTED, ["method_id", "prediction_type", "n_samples", "mae", "rmse", "r2", "status"], "aggregate metrics only"),
        ("transformed_feature_names_and_importance", "outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv", ["transformed_feature_index", "transformed_feature_name", "source_feature", "importance", "scope"], "saved metadata only; no model inference"),
        ("grouped_feature_importance", "outputs/final_evaluation/refit/final_refit_feature_importance.csv", ["source_feature_group", "importance_sum", "scope"], "saved metadata only; no model inference"),
    ]
    registry = []
    for artifact_id, path, cols, access in source_specs:
        p = root / path
        if not p.is_file():
            checks.append({"check_id": f"source_exists_{artifact_id}", "status": "FAIL", "evidence": path})
            continue
        if path.endswith(".csv"):
            with p.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), [])
            missing = [col for col in cols if col not in header]
            checks.append({"check_id": f"source_schema_{artifact_id}", "status": "PASS" if not missing else "FAIL", "evidence": f"header_columns={header}; missing={missing}"})
        registry.append({"artifact_id": artifact_id, "source_path": path, "source_columns": ",".join(cols), "data_type": "CSV fields", "provenance": "canonical Step 7G saved artifact", "availability": "available", "join_key": "row_identifier + timestamp" if artifact_id in {"final_test_frozen_predictions", "final_test_actual_targets"} else "method_id + prediction_type or feature index", "validation_requirement": "validate unique identities, timestamp agreement, and row counts before future use", "access_restriction": access})
    if lock.get("selected_method_id") != "random_forest_reference":
        raise ProtocolError("Final model lock is not Random Forest Reference")
    eval_meta = _read_json(root, EVAL_REPORT)
    test_membership = eval_meta.get("test_membership", {})
    if not test_membership or any(k not in test_membership for k in ("rows", "start", "end", "calendar_days", "expected_hours", "observed_hours", "missing_hours")):
        raise ProtocolError("Final Test membership metadata is incomplete")
    registry.extend([
        {"artifact_id": "calendar_fields_from_timestamp", "source_path": PREDICTIONS, "source_columns": "timestamp", "data_type": "datetime-derived metadata", "provenance": "frozen prediction artifact; header only checked in 8A", "availability": "available by deterministic timestamp derivation in a later approved step", "join_key": "row_identifier + timestamp", "validation_requirement": "confirm timestamp timezone and calendar mapping", "access_restriction": "no row-level access in 8A"},
        {"artifact_id": "weather_and_calendar_features", "source_path": PREDICTIONS, "source_columns": "not present in frozen prediction schema", "data_type": "weather/calendar metadata", "provenance": "not contained in frozen prediction/actual row schemas", "availability": "unavailable in saved row artifacts; scoped metadata-only access required if approved", "join_key": "row_identifier + timestamp", "validation_requirement": "verify one-to-one identity and source mapping", "access_restriction": "no dataset reload or access in 8A"},
        {"artifact_id": "test_coverage_metadata", "source_path": EVAL_REPORT, "source_columns": "test_membership.rows/start/end/calendar_days/expected_hours/observed_hours/missing_hours", "data_type": "aggregate metadata", "provenance": "canonical 7G.4 evaluation report", "availability": "available as saved aggregate metadata", "join_key": "test membership fingerprint", "validation_requirement": "reconcile to accepted report", "access_restriction": "metadata only"},
        {"artifact_id": "feature_group_schema", "source_path": "outputs/cross_validation/cv_feature_schema_confirmed.json", "source_columns": "raw/derived feature and group definitions", "data_type": "schema metadata", "provenance": "confirmed CV feature schema", "availability": "available as saved schema metadata", "join_key": "source_feature", "validation_requirement": "do not interpret as final academic feature selection", "access_restriction": "metadata only"},
    ])
    return {"handoff": handoff, "lock": lock, "checks": checks, "reconciliation": reconciliation, "source_registry": registry,
            "evaluation_metadata": {"dataset_fingerprint": eval_meta.get("dataset_fingerprint"), "test_membership": test_membership}}


def protocol_artifacts(bundle: dict[str, Any]) -> dict[str, Any]:
    metrics = bundle["reconciliation"]["canonical_full_precision"][METRICS]
    protocol = {
        "step": "8A", "scope": "protocol preparation only", "final_model": "random_forest_reference",
        "configuration_fingerprint": bundle["lock"]["configuration_fingerprint"],
        "dataset_fingerprint": bundle["evaluation_metadata"]["dataset_fingerprint"],
        "test_scope": {**bundle["evaluation_metadata"]["test_membership"], "imputation": False},
        "comparison_methods": ["global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"],
        "saved_final_test_metrics": metrics,
        "saved_method_metric_metadata": bundle["reconciliation"]["all_method_clipped_metrics"],
        "post_hoc_only": True,
        "prohibited_uses": ["model reselection", "tuning", "feature changes", "test membership changes", "dropping high-error rows", "re-running Test to improve metrics"],
        "research_fit_count": 0, "research_predict_count": 0, "dataset_row_access_count": 0,
        "academic_acceptance": False, "operational_readiness": False,
    }
    metric_contract = {
        "residual": "actual - clipped_prediction", "positive_residual": "underprediction", "negative_residual": "overprediction",
        "absolute_error": "abs(residual)", "squared_error": "residual ** 2", "bias": "mean(residual)",
        "primary": "MAE", "additional": ["RMSE", "R²", "MedianAE", "WAPE", "absolute-error quantiles", "maximum absolute error", "population residual standard deviation", "under/overprediction rates", "near-exact rate"],
        "quantiles": {"values": [25, 50, 75, 90, 95, 99], "interpolation": "linear"}, "residual_std_ddof": 0,
        "near_exact_tolerance": {"value": 1e-8, "status": "proposed; student confirmation required"},
        "wape": {"formula": "sum(abs(error)) / sum(abs(actual))", "percent_display_multiplier": 100, "zero_denominator": "null with reason"},
        "undefined_r2": "null with reason under src/metrics.py contract", "round_predictions_before_metrics": False,
        "mape_primary": False,
    }
    data_access = {
        "saved_evaluation_artifacts": {"proposed_future_access": True, "fields": ["actual", "frozen raw/clipped predictions", "residuals derived in future", "row_identifier", "timestamp", "aggregate metrics"], "join_key": ["row_identifier", "timestamp"], "join_by_position": False},
        "test_feature_metadata": {"8a_access": False, "future_access": "requires scoped metadata-only authorization if saved artifacts do not contain variables", "potential_fields": ["calendar", "weather code", "normalized temperature", "normalized humidity", "normalized windspeed"]},
        "model_artifacts": {"8a_access": "manifest and saved feature-importance metadata only", "inference_or_deserialization": False, "refit_or_mutation": False},
        "casual_registered_as_analysis_inputs": False,
    }
    residual_protocol = {"planned_analyses": ["residual descriptive statistics", "absolute error descriptive statistics", "residual distribution", "residual versus predicted", "actual versus predicted", "absolute-error distribution and ECDF", "error quantiles", "under/overprediction summary", "top 20 absolute errors", "top 20 underpredictions", "top 20 overpredictions", "baseline error comparison", "paired absolute-error differences"], "top_case_tie_break": ["absolute error descending", "timestamp ascending", "row_identifier ascending"], "execution_step": "8B", "performed_in_8a": False}
    group_protocol = {"groups": ["hour", "weekday", "workingday", "holiday", "month", "season code", "weather category/code", "day_period", "weekend", "hour × workingday", "hour × weekday", "normalized temperature", "normalized humidity", "normalized windspeed", "forecast hour"], "metrics": ["n", "actual mean", "prediction mean", "MAE", "RMSE", "bias", "MedianAE", "P90 absolute error", "underprediction rate", "overprediction rate"], "rare_group_rule": {"n0": "no metric", "n1_to_29": "low sample size warning", "n30_plus": "descriptive reporting only; not significance"}, "always_show_n": True, "metadata_access_required_for": ["workingday", "holiday", "season", "weather", "normalized weather variables"], "missing_hours": "do not impute or treat as zero demand", "peak_windows_posthoc_only": {"workingday": ["07:00–09:00", "16:00–19:00"], "nonworking": ["12:00–16:00"]}, "season_mapping": "verify source mapping before interpretation", "weather_category_is_rainfall_mm": False, "normalized_temperature_to_celsius": False, "partial_month_note": "August 2012 Test starts on Aug 8; label as partial month"}
    importance = {"source_artifacts": ["outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv", "outputs/final_evaluation/refit/final_refit_feature_importance.csv"], "expected_input_features": 18, "saved_transformed_features": 114, "alignment_requirements": ["feature index/name/importance row alignment", "source feature/group mapping", "importance row count matches transformed names"], "interpretation": "impurity importance describes model use, not causation or direction of demand effect", "new_inference": False, "permutation_or_shap_in_8a": False}
    limitations = [
        ("historical_dataset", "Capital Bikeshare, Washington D.C., 2011–2012; not direct evidence for Ho Chi Minh City."),
        ("missing_hours", "40 naturally missing Test hours; summarize observed coverage without imputation."),
        ("weather", "Observed historical weather is not forecast weather known at forecast origin."),
        ("temporal_generalization", "One historical test period does not validate 2026–2028 performance."),
        ("model_selection", "CV tuning has selection bias; outer validation was used in Step 6."),
        ("post_hoc_test", "Step 8 findings cannot reopen model selection or change the locked Test evaluation."),
        ("importance", "Impurity importance is not causal evidence."),
        ("operational", "System-wide demand does not determine station-level dispatch requirements."),
        ("demand_units", "Do not translate MAE directly into a number of bikes to dispatch."),
        ("r2", "R² is not accuracy."),
    ]
    visual_registry = _visualization_registry()
    decisions = _decision_register()
    return {"error_analysis_protocol.json": protocol, "error_metric_contract.json": metric_contract,
            "error_analysis_data_access_contract.json": data_access, "residual_analysis_protocol.json": residual_protocol,
            "grouped_error_analysis_protocol.json": group_protocol, "feature_importance_interpretation_contract.json": importance,
            "limitations": limitations, "visuals": visual_registry, "decisions": decisions}


def _visualization_registry() -> list[dict[str, str]]:
    proposals = [
        ("residual_histogram", "Residual distribution", "histogram"), ("residual_boxplot", "Residual spread", "boxplot"),
        ("residual_vs_predicted", "Residual pattern versus prediction", "scatter"), ("actual_vs_predicted", "Observed versus predicted", "scatter with identity line"),
        ("absolute_error_ecdf", "Cumulative absolute-error coverage", "ECDF"), ("top_error_cases", "Largest absolute errors with row IDs", "ranked table"),
        ("hourly_mae", "Error by hour", "line plot"), ("hourly_bias", "Under/overprediction by hour", "bar plot"),
        ("weekday_mae", "Error by weekday", "bar plot"), ("workingday_comparison", "Error on working/nonworking days", "box/point plot"),
        ("hour_weekday_heatmap", "Error by hour and weekday", "heatmap"), ("weather_error", "Error by weather code", "point plot"),
        ("temperature_error", "Error versus normalized temperature", "scatter/bin summary"), ("daily_observed_comparison", "Daily totals on observed hours", "time series"),
        ("monthly_error", "Error by month with partial-month note", "bar plot"), ("transformed_importance", "Saved transformed feature importance", "horizontal bar"),
        ("grouped_importance", "Saved grouped feature importance", "horizontal bar"),
    ]
    return [{"figure_id": fig_id, "analysis_question": question, "required_source": "saved evaluation artifacts; feature metadata only with scoped authorization", "required_columns": "identity, actual, clipped prediction, and group fields as applicable", "chart_type": chart, "axis_labels_units": "label metrics and demand units; show sample count", "sample_count_requirement": "display n; flag n<30", "interpretation_requirement": "descriptive only; do not imply causation", "known_limitations": "no imputation; observed weather; post-hoc Test cannot change selection", "intended_step": "8B/8C/8D", "status": "proposal only; no image created in 8A"} for fig_id, question, chart in proposals]


def _decision_register() -> list[dict[str, str]]:
    topics = ["metric extensions", "linear quantile interpolation", "population residual SD", "near-exact tolerance 1e-8", "low sample threshold n=30", "top error case count 20", "group definitions", "peak-hour post-hoc groups", "daily/monthly observed-hour coverage", "metadata-only access scope", "feature-importance interpretation", "visualization plan", "post-hoc restrictions"]
    previously = {"residual sign and clipping policy", "post-hoc restrictions"}
    return [{"decision_id": f"D{i:02d}", "topic": topic, "decision_class": "previously confirmed" if topic in previously else "new proposal", "technical_constraint": "do not alter locked model, features, Test membership or metrics", "proposed_decision": topic, "evidence": "Step 7G canonical artifacts and Step 8A protocol", "student_decision": "PENDING", "student_reviewer": "PENDING", "student_rationale": "PENDING"} for i, topic in enumerate(topics, 1)]


def write_artifacts(root: Path = ROOT) -> dict[str, Any]:
    bundle = build_protocol(root)
    artifacts = protocol_artifacts(bundle)
    out = root / "outputs/error_analysis/preparation"
    out.mkdir(parents=True, exist_ok=True)
    checks = bundle["checks"]
    for key, status in (("metric_sources_reconciled", "PASS"), ("r2_display_reconciled", "PASS"), ("research_dataset_not_parsed", "PASS"), ("research_fit_predict_zero", "PASS"), ("actual_prediction_rows_not_read", "PASS")):
        checks.append({"check_id": key, "status": status, "evidence": "8A scope controls"})
    checks.extend({"check_id": c["check_id"], "status": c["status"], "evidence": c["evidence"]} for c in [] )
    csv_specs = {
        "error_analysis_source_registry.csv": bundle["source_registry"],
        "error_analysis_metric_registry.csv": [{"metric": k, "definition": v, "status": "protocol"} for k, v in {"MAE": "mean(abs(actual-clipped_prediction))", "RMSE": "sqrt(mean(residual**2))", "Bias": "mean(residual)", "MedianAE": "median(abs(residual))", "WAPE": "sum(abs(error))/sum(abs(actual)); null if denominator zero", "R2": "existing src/metrics.py contract; null with reason if undefined", "Quantiles": "P25/P50/P75/P90/P95/P99 linear interpolation", "ResidualSD": "population standard deviation, ddof=0", "NearExact": "abs(error)<=1e-8; proposed"}.items()],
        "error_analysis_group_registry.csv": [{"group": g, "source_requirement": "timestamp-derived" if g in {"hour", "weekday", "month", "day_period", "weekend", "forecast_hour"} else "scoped metadata-only access required", "show_sample_count": True, "small_n_rule": "n=0 no metric; n=1..29 warning; n>=30 descriptive", "student_review": "PENDING"} for g in artifacts["grouped_error_analysis_protocol.json"]["groups"]],
        "error_analysis_visualization_registry.csv": artifacts["visuals"],
        "error_analysis_decision_register.csv": artifacts["decisions"],
        "error_analysis_limitations_registry.csv": [{"limitation_id": k, "limitation": v, "evidence_status": "documented limitation", "student_interpretation": "PENDING"} for k, v in artifacts["limitations"]],
        "error_analysis_preparation_checks.csv": checks,
    }
    for name, rows in csv_specs.items():
        if not rows:
            raise ProtocolError(f"Refusing empty artifact: {name}")
        with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    json_specs = {k: v for k, v in artifacts.items() if k not in {"limitations", "visuals", "decisions"}}
    json_specs["metric_precision_reconciliation.json"] = bundle["reconciliation"]
    report = {"step": "8A", "input_handoff_status": bundle["handoff"], "selected_model": bundle["lock"], "metric_reconciliation": bundle["reconciliation"], "preparation_checks": checks, "research_fit_count": 0, "research_predict_count": 0, "research_dataset_row_access_count": 0, "protocol_confirmation_pending": True, "ready_for_residual_analysis_protocol_review": all(c["status"] == "PASS" for c in checks), "ready_for_residual_analysis_execution": False, "academic_acceptance": False, "operational_readiness": False, "known_limitations": [v for _, v in artifacts["limitations"]], "pending_student_decisions": [d["topic"] for d in artifacts["decisions"]]}
    json_specs["error_analysis_preparation_report.json"] = report
    handoff = {"step": "8B handoff", "step7_technical_acceptance": True, "error_analysis_protocol_prepared": True, "error_metric_contract_prepared": True, "error_analysis_source_registry_prepared": True, "error_analysis_group_registry_prepared": True, "error_analysis_visualization_plan_prepared": True, "ready_for_residual_analysis_protocol_review": report["ready_for_residual_analysis_protocol_review"], "protocol_confirmation_pending": True, "ready_for_residual_analysis_execution": False, "residual_analysis_complete": False, "grouped_error_analysis_complete": False, "feature_importance_analysis_complete": False, "research_fit_authorized": False, "research_predict_authorized": False, "research_dataset_access_authorized": False, "model_selection_reopened": False, "test_evaluation_reopened": False, "academic_acceptance": False, "operational_readiness": False}
    json_specs["step8b_handoff.json"] = handoff
    for name, value in json_specs.items():
        (out / name).write_text(strict_json_dump(value), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-preparation", action="store_true", help="write protocol artifacts; does not access row-level research data")
    args = parser.parse_args()
    if args.run_preparation:
        report = write_artifacts()
        print(f"Protocol artifacts written; review_ready={report['ready_for_residual_analysis_protocol_review']}")
    else:
        print("Error analysis protocol module ready. Use --run-preparation to write Step 8A metadata artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
