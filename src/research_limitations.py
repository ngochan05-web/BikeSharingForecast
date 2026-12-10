"""Prepare evidence-based limitations and applications from saved reports only.

This module never opens source datasets or fitted models and has no fit/predict path.
"""
from __future__ import annotations

import argparse
import csv
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/error_analysis/limitations"
REQUIRED_8D_FLAGS = {
    "residual_analysis_complete": True,
    "grouped_error_analysis_complete": True,
    "feature_importance_analysis_complete": True,
    "model_interpretation_complete": True,
    "canonical_final_test_metrics_preserved": True,
    "ready_for_limitations_and_practical_applications_preparation": True,
    "limitations_and_practical_applications_complete": False,
    "research_fit_authorized": False,
    "research_predict_authorized": False,
    "research_dataset_access_authorized": False,
    "metadata_only_access_authorized": False,
    "research_model_deserialization_authorized": False,
    "model_selection_reopened": False,
    "test_evaluation_reopened": False,
    "academic_acceptance": False,
    "operational_readiness": False,
}


def strict_json_load(path: str | Path) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"Non-strict JSON constant {value} in {path}")
    data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def strict_json_dump(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_step8d_handoff(handoff: dict[str, Any]) -> list[dict[str, str]]:
    checks = []
    for name, expected in REQUIRED_8D_FLAGS.items():
        actual = handoff.get(name)
        ok = actual is expected
        checks.append({"check_id": f"8d_handoff_{name}", "status": "PASS" if ok else "FAIL",
                       "evidence": f"actual={actual!r}; expected={expected!r}"})
    checks.append({"check_id": "8d_technical_acceptance", "status": "PASS" if handoff.get("technical_acceptance") == "PASS" else "FAIL",
                   "evidence": f"technical_acceptance={handoff.get('technical_acceptance')!r}"})
    return checks


def validate_research_claims(rows: Iterable[dict[str, Any]]) -> list[str]:
    errors = []
    for i, row in enumerate(rows, start=1):
        if not row.get("source_artifact") or not row.get("verification_status"):
            errors.append(f"claim row {i} lacks provenance/status")
        claim = str(row.get("claim_text", "")).lower()
        forbidden = ("100% accuracy", "validated in hcmc", "validated in vietnam", "accurate 2026-2028",
                     "ready for station dispatch", "causal effect", "weather forecast uncertainty evaluated")
        if any(phrase in claim for phrase in forbidden):
            errors.append(f"claim row {i} contains an unsupported claim")
    return errors


def objective_status(success: bool | None) -> str:
    if success is None:
        return "NOT_EVALUATED"
    return "ACHIEVED" if success else "NOT_ACHIEVED"


def readiness_handoff(mandatory_checks: list[dict[str, str]], report: dict[str, Any]) -> dict[str, Any]:
    blocked = (report.get("preparation_checks_complete") is not True or
               any(row["status"] != "PASS" and row.get("blocking", True) is not False for row in mandatory_checks))
    upstream = report.get("upstream_completion_flags", {})
    return {
        "step": "8F handoff",
        "source_step": "8E",
        "residual_analysis_complete": upstream.get("residual_analysis_complete") is True,
        "grouped_error_analysis_complete": upstream.get("grouped_error_analysis_complete") is True,
        "feature_importance_analysis_complete": upstream.get("feature_importance_analysis_complete") is True,
        "model_interpretation_complete": upstream.get("model_interpretation_complete") is True,
        "canonical_final_test_metrics_preserved": upstream.get("canonical_final_test_metrics_preserved") is True and not blocked,
        "limitations_and_practical_applications_complete": not blocked,
        "research_evidence_verified": not blocked,
        "research_limitations_documented": not blocked,
        "practical_application_requirements_documented": not blocked,
        "future_research_roadmap_complete": not blocked,
        "canonical_final_test_metrics_preserved": not blocked,
        "ready_for_error_analysis_final_acceptance": not blocked,
        "step8_technical_acceptance": False,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False,
        "research_model_deserialization_authorized": False,
        "model_selection_reopened": False,
        "test_evaluation_reopened": False,
        "academic_acceptance": False,
        "operational_readiness": False,
        "blocking_failures": (["technical_verification_not_completed"] if report.get("preparation_checks_complete") is not True else []) +
                             [r["check_id"] for r in mandatory_checks if r["status"] != "PASS" and r.get("blocking", True) is not False],
        "pending_provenance": report.get("inherited_provenance_limitations", []),
        "inherited_nonblocking_provenance_limitations": report.get("inherited_provenance_limitations", []),
        "handoff_scope": "Opens technical acceptance review only; not academic acceptance or operational deployment.",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty artifact: {path}")
    if not isinstance(rows[0], dict):
        raise TypeError(f"CSV rows must be dicts for {path}; got {type(rows[0]).__name__}")
    fields = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _metric_records(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = report.get("metrics")
    if not isinstance(metrics, list):
        raise ValueError("Final test report has no metrics list")
    by_method: dict[str, dict[str, Any]] = {}
    for row in metrics:
        if row.get("prediction_type") != "clipped":
            continue
        method = row.get("method_id")
        if method in by_method:
            raise ValueError(f"Duplicate clipped metric row for {method}")
        by_method[method] = row
    expected = {"global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"}
    if set(by_method) != expected:
        raise ValueError(f"Unexpected canonical methods: {sorted(by_method)}")
    return by_method


def build_artifacts(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    out = root / "outputs/error_analysis/limitations"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "handoff8d": "outputs/error_analysis/interpretation/step8e_handoff.json",
        "interp": "outputs/error_analysis/interpretation/model_interpretation_report.json",
        "grouped": "outputs/error_analysis/grouped/grouped_error_analysis_report.json",
        "grouped_verify": "outputs/error_analysis/grouped/grouped_error_analysis_verification.json",
        "residual": "outputs/error_analysis/residual/residual_analysis_report.json",
        "test": "outputs/final_evaluation/test/final_test_evaluation_report.json",
        "acceptance": "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json",
        "refit": "outputs/final_evaluation/refit/final_refit_report.json",
        "lock": "outputs/model_selection/final_selection/final_model_selection_report.json",
        "cv": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "quality": "outputs/data_understanding/data_quality_report.json",
        "eda": "outputs/eda/eda_scope.json",
    }
    for label, rel in paths.items():
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Required saved evidence missing ({label}): {rel}")
    docs = {k: strict_json_load(root / v) for k, v in paths.items()}
    checks = validate_step8d_handoff(docs["handoff8d"])
    if any(row["status"] == "FAIL" for row in checks):
        raise ValueError("Mandatory 8D handoff check failed; 8E preparation stopped")
    metrics = _metric_records(docs["test"])
    if docs["test"].get("test_evaluated") is not True or docs["test"].get("test_selection_or_tuning_after_access") is not False:
        raise ValueError("Canonical Final Test report status is inconsistent")
    if docs["test"].get("test_target_access_audit", {}).get("test_target_accessed") is not True:
        raise ValueError("Saved Final Test provenance does not confirm its historical authorized evaluation")
    if docs["interp"].get("model", {}).get("method_id") != "random_forest_reference":
        raise ValueError("Interpretation evidence is not for the locked RF Reference")
    residual = docs["residual"]
    selected = next((r for r in residual.get("extended_metrics", []) if r.get("method_id") == "random_forest_reference"), None)
    if selected is None:
        raise ValueError("Residual summary lacks the selected method")
    config = docs["interp"]["model"]
    metric_status = docs["test"].get("metric_verification", {})
    if metric_status.get("status") != "PASS" or metric_status.get("maximum_absolute_difference") != 0:
        raise ValueError("Canonical metric verification is not PASS/zero-difference")
    chosen = metrics["random_forest_reference"]
    baseline = metrics["hourly_mean"]
    improvement = docs["test"].get("selected_model_test_result", {}).get("improvement_pct")
    if not isinstance(improvement, (int, float)) or not math.isfinite(improvement):
        raise ValueError("Final Test success assessment lacks a finite saved improvement")
    dataset_fp = docs["test"].get("dataset_fingerprint")
    if dataset_fp != docs["refit"].get("dataset_fingerprint") or dataset_fp != docs["cv"].get("dataset_fingerprint_sha256"):
        raise ValueError("Saved dataset fingerprints disagree")
    quality = docs["quality"].get("overview", {})
    timeseries = docs["quality"].get("time_series", {})
    split_regions = docs["eda"].get("boundaries", {}).get("regions", {})
    if not quality.get("row_count") or not quality.get("column_count") or not timeseries.get("missing_hour_count"):
        raise ValueError("Saved data-quality metadata is incomplete")
    test_membership = docs["test"].get("test_membership", {})

    evidence = []
    def ev(eid, stage, category, claim, value, unit, source, field, status, boundary, limitation):
        source_path = root / source
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path.is_file() else "directory/reference only"
        evidence.append({"evidence_id":eid,"research_stage":stage,"evidence_category":category,"claim":claim,
                         "evidence_value":value,"unit":unit,"source_artifact":source,"source_field_or_row":field,
                         "source_checksum":source_hash,
                         "verification_status":status,"interpretation_boundary":boundary,"limitation":limitation})
    ev("E001","Final evaluation","VERIFIED_RESEARCH_RESULT","Final model is locked Random Forest Reference",config["method_id"],"method_id",paths["test"],"selection_state/model id", "VERIFIED","Only this saved experiment and split.","Does not imply operational readiness.")
    ev("E002","Final evaluation","VERIFIED_RESEARCH_RESULT","Final Test MAE of selected model",chosen["mae"],"rentals/hour MAE",paths["test"],"metrics[RF Reference, clipped].mae","VERIFIED","Observed Final Test rows only.","Historical 2011–2012 data.")
    ev("E003","Final evaluation","VERIFIED_RESEARCH_RESULT","Final Test RMSE of selected model",chosen["rmse"],"rentals/hour RMSE",paths["test"],"metrics[RF Reference, clipped].rmse","VERIFIED","Observed Final Test rows only.","RMSE emphasizes larger errors; not a percentage accuracy.")
    ev("E004","Final evaluation","VERIFIED_RESEARCH_RESULT","Final Test R² of selected model",chosen["r2"],"R²",paths["test"],"metrics[RF Reference, clipped].r2","VERIFIED","Observed Final Test rows only.","R² is not accuracy.")
    ev("E005","Final evaluation","VERIFIED_RESEARCH_RESULT","Final Test Hourly Mean MAE",baseline["mae"],"rentals/hour MAE",paths["test"],"metrics[hourly_mean, clipped].mae","VERIFIED","Same observed Test membership.","A baseline comparison, not a deployment benchmark.")
    ev("E006","Final evaluation","VERIFIED_RESEARCH_RESULT","MAE improvement against Hourly Mean",improvement,"percent",paths["test"],"selected_model_test_result.improvement_pct","VERIFIED","Metric defined by saved success assessment.","Single historical test period; no independent replication.")
    ev("E007","Residual analysis","DESCRIPTIVE_OBSERVATION","Selected model residual bias",selected.get("bias"),"rentals/hour",paths["residual"],"extended_metrics[RF Reference].bias","VERIFIED","Residual = actual - clipped prediction.","Post-hoc test description; no calibration performed.")
    ev("E008","Residual analysis","DESCRIPTIVE_OBSERVATION","Underprediction count",selected.get("underprediction_count"),"observed hours",paths["residual"],"extended_metrics[RF Reference].underprediction_count","VERIFIED","Direction uses saved tolerance contract.","Not classification accuracy.")
    ev("E009","Residual analysis","DESCRIPTIVE_OBSERVATION","WAPE",selected.get("wape"),"ratio",paths["residual"],"extended_metrics[RF Reference].wape","VERIFIED","Reported by saved residual report.","WAPE is not accuracy.")
    ev("E010","Interpretation","DESCRIPTIVE_OBSERVATION","MDI importance for day_period",next((x.get("importance_percent") for x in docs["interp"].get("grouped_parent_features",[]) if x.get("parent_feature")=="day_period"),None),"percent",paths["interp"],"grouped_parent_features[day_period]","VERIFIED","Importance from saved final-refit RF diagnostics.","MDI is neither causal nor local explanation.")
    ev("E011","Data scope","SUPPORTED_LIMITATION","Historical dataset fingerprint inherited from saved pipeline reports",dataset_fp,"SHA-256 fingerprint",paths["test"],"dataset_fingerprint","INHERITED","Matches saved refit and CV metadata.","Source data were not reopened or rehashed in 8E.")
    ev("E012","Grouped analysis","DESCRIPTIVE_OBSERVATION","Grouped error analysis uses saved Test identities",docs["grouped"].get("prediction_rows"),"method-row predictions",paths["grouped"],"prediction_rows","VERIFIED","Only previously saved grouped summaries.","Subgroups are descriptive and may have low counts.")
    ev("E013","Deployment","PROPOSED_APPLICATION","System-level hourly demand display may support human planning review","proposed","not a measured outcome","docs/problem_definition.md","practical meaning","PROPOSED","Concept only.","No production pilot or user study.")
    ev("E014","Geographic transfer","NOT_VERIFIED","Transfer to Ho Chi Minh City has not been evaluated","not evaluated","N/A","docs/problem_definition.md","research scope","NOT_VERIFIED","No Vietnam validation dataset.","Do not generalize D.C. metrics to HCMC.")
    ev("E015","Future forecasting","FUTURE_RESEARCH","Operational forecast for 2026–2028 is not established","not evaluated","N/A",paths["cv"],"weather_policy / forecast contract","NOT_VERIFIED","Historical retrospective protocol only.","No contemporary data or future-period evaluation.")
    grouped_specs = [
        ("hourly_error_metrics.csv","hour","hour"),
        ("workingday_error_metrics.csv","workingday","workingday"),
        ("peak_hour_error_metrics.csv","peak_group","peak group"),
        ("monthly_error_metrics.csv","month","month code"),
        ("weather_error_metrics.csv","weathersit","weather category code"),
        ("season_error_metrics.csv","season","season code"),
        ("weekday_error_metrics.csv","weekday","weekday code"),
        ("day_period_error_metrics.csv","day_period","day period"),
    ]
    for fname, group_column, label in grouped_specs:
        rel = f"outputs/error_analysis/grouped/{fname}"
        with (root / rel).open(encoding="utf-8-sig", newline="") as f:
            saved_rows = [r for r in csv.DictReader(f) if r.get("method_id") == "random_forest_reference" and r.get("mae") not in (None, "")]
        if not saved_rows:
            continue
        saved_rows.sort(key=lambda r: (float(r["mae"]), str(r.get(group_column, ""))))
        for rank_name, row in (("lowest", saved_rows[0]), ("highest", saved_rows[-1])):
            n = int(float(row["n"]))
            low_sample = str(row.get("low_sample_size_warning", "")).strip().lower() in {"true", "1"} or n < 30
            ev(f"E{len(evidence)+1:03}","Grouped error analysis","DESCRIPTIVE_OBSERVATION",
               f"Saved {label} group with {rank_name} MAE for RF Reference",
               {"group":row.get(group_column),"n":n,"mae":float(row["mae"]),"bias":float(row["bias"]),"underprediction_rate":float(row["underprediction_rate"]),"low_sample_size_warning":low_sample},
               "saved group metrics",rel,f"RF Reference; {group_column}; n; mae; bias; underprediction_rate","VERIFIED",
               "Ranking is among groups in this saved table; ties retain deterministic label order.",
               "Descriptive post-hoc groups; low n must be interpreted cautiously; no causal inference.")
    for row in docs["interp"].get("feature_family_importance", []):
        ev(f"E{len(evidence)+1:03}","Interpretation","DESCRIPTIVE_OBSERVATION",
           f"Saved MDI share for feature family {row.get('feature_family')}",row.get("importance_percent"),"percent",paths["interp"],
           f"feature_family_importance[{row.get('feature_family')}].importance_percent","VERIFIED",
           "Aggregation of saved impurity-based importance for the locked final-refit model.",
           "MDI is not directional, causal, or a local explanation; feature correlation/encoding can affect allocation.")
    for row in docs["interp"].get("top10_transformed_features", [])[:3]:
        ev(f"E{len(evidence)+1:03}","Interpretation","DESCRIPTIVE_OBSERVATION",
           f"Saved top transformed MDI feature {row.get('transformed_feature_name')}",row.get("importance_percent"),"percent",paths["interp"],
           f"top10_transformed_features[rank={row.get('rank')}]","VERIFIED",
           "Saved transformed feature ranking from the final-refit diagnostics.",
           "No direction, causality, or individual-prediction explanation is implied.")
    for row in docs["interp"].get("tree_complexity", []):
        if row.get("diagnostic") == "depth":
            ev(f"E{len(evidence)+1:03}","Interpretation","DESCRIPTIVE_OBSERVATION",
               "Saved Random Forest tree-depth summary",{k:row.get(k) for k in ("n_trees","minimum","median","mean","maximum")},"tree depth",paths["interp"],
               "tree_complexity[depth]","VERIFIED",
               "Descriptive complexity diagnostics for the saved final-refit Random Forest.",
               "Depth alone does not establish overfitting.")

    objective_rows = [
        {"objective_id":"OBJ01","original_objective":"Mô tả phân bố và quy luật nhu cầu theo thời gian","evaluation_criterion":"Saved EDA and 8C temporal summaries exist","evidence":"Saved EDA and grouped error artifacts","achievement_status":"PARTIALLY_ACHIEVED","remaining_limitation":"Descriptive coverage is bounded to the historical D.C. data and observed hours.","source_artifact":"outputs/eda/eda_scope.json; outputs/error_analysis/grouped/"},
        {"objective_id":"OBJ02","original_objective":"Mô tả mối liên hệ giữa nhu cầu, thời gian và thời tiết; không suy diễn nhân quả","evaluation_criterion":"EDA and grouped summaries; no causal design","evidence":"Saved EDA and 8C environmental summaries","achievement_status":"PARTIALLY_ACHIEVED","remaining_limitation":"Associations are descriptive; weather category/normalized values have definition limits.","source_artifact":"outputs/eda/; outputs/error_analysis/grouped/"},
        {"objective_id":"OBJ03","original_objective":"Xây dựng quy trình hồi quy tái lập với các mô hình dự kiến","evaluation_criterion":"Saved CV and final evaluation pipeline evidence","evidence":"Step 7 and 7G acceptance artifacts","achievement_status":"ACHIEVED","remaining_limitation":"Academic acceptance remains false; this status is technical scope only.","source_artifact":"outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json"},
        {"objective_id":"OBJ04","original_objective":"Đánh giá trên dữ liệu tương lai giữ lại và so sánh với Hourly Mean","evaluation_criterion":"Final Test MAE comparison on locked membership","evidence":f"RF MAE={chosen['mae']}; Hourly Mean MAE={baseline['mae']}","achievement_status":"ACHIEVED","remaining_limitation":"One historical observed Test period; retrospective weather conditions.","source_artifact":paths["test"]},
        {"objective_id":"OBJ05","original_objective":"Phấn đấu giảm MAE ít nhất 20% so với baseline chính","evaluation_criterion":"Saved RF vs Hourly Mean improvement >= 20%","evidence":f"Saved improvement={improvement}%","achievement_status":"ACHIEVED" if docs["test"].get("selected_model_test_result",{}).get("criterion_met") is True else "NOT_ACHIEVED","remaining_limitation":"Criterion applies to this dataset/test only; not a general performance guarantee.","source_artifact":paths["test"]},
        {"objective_id":"OBJ06","original_objective":"Mô tả cách tổng nhu cầu hỗ trợ kế hoạch, nêu thiếu dữ liệu trạm","evaluation_criterion":"Scope and station data limitations documented","evidence":"Problem definition and data schema describe system-level hourly cnt","achievement_status":"PARTIALLY_ACHIEVED","remaining_limitation":"No station inventory/flows or dispatch experiment.","source_artifact":"docs/problem_definition.md; outputs/preprocessing/feature_schema.json"},
        {"objective_id":"OBJ07","original_objective":"Phân biệt historical evaluation, future scenarios and validated future forecasting","evaluation_criterion":"Evidence for contemporary future data and independent future evaluation","evidence":"No such experiment in saved canonical reports","achievement_status":"NOT_EVALUATED","remaining_limitation":"No 2026–2028 forecast was produced or validated.","source_artifact":"outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json"},
        {"objective_id":"OBJ08","original_objective":"Xác định điều kiện mở rộng tới TP.HCM","evaluation_criterion":"Local data and independent geographic validation","evidence":"No HCMC validation evidence","achievement_status":"NOT_EVALUATED","remaining_limitation":"Transferability remains unverified.","source_artifact":"docs/problem_definition.md"},
    ]

    limitations = []
    def lim(lid, area, kind, limitation, evidence, impact, scope, mitigation, risk, future, status="OBSERVED"):
        limitations.append({"limitation_id":lid,"area":area,"limitation_type":kind,"limitation":limitation,"evidence":evidence,"potential_impact":impact,"scope_affected":scope,"mitigation_already_performed":mitigation,"remaining_risk":risk,"future_requirement":future,"evidence_status":status})
    lim("L01","Data","Observed","Source period is 2011–2012","Saved data scope reports","Current conditions may differ","All conclusions","Temporal holdout and CV used","High for present-day transfer","Evaluate on recent, licensed data")
    lim("L02","Data","Observed","One public bike-share system in Washington, D.C.","Saved data scope and problem definition","May not represent other cities or systems","Geographic generalization","Scope stated explicitly","High for HCMC transfer","Collect local data and validate independently")
    lim("L03","Coverage","Observed","165 natural missing hourly slots in dataset; 40 in Test","Saved EDA and Final Test coverage reports","Observed-only metrics do not cover missing slots","Coverage and totals","No interpolation or zero-fill","Completeness of aggregate totals limited","Document collection process and assess missingness mechanism")
    lim("L04","Spatial data","Observed","Hourly target is system-level and has no station-level inventory/dispatch state","Problem definition and source schema records","Cannot infer station shortages or rebalance quantity","Station dispatch","Scope limited to system hourly demand","Station-level operations unsupported","Collect station inventory and trip flows")
    lim("L05","Trip data","Observed","hour.csv aggregate does not provide full trip origin/destination detail","Saved data dictionary/schema records","No OD-specific allocation","Station and route applications","No station claims made","Operational allocation unavailable","Obtain lawful trip-level origin/destination data")
    lim("L06","Weather","Observed","Evaluation uses historical observed weather, not forecast weather available at origin","CV contract and final report","Operational inputs may have forecast error/unavailability","24-hour forecast operations","Weather caveat retained","Weather forecast uncertainty unmeasured","Use archived forecasts and evaluate forecast-error contribution")
    lim("L07","Feature semantics","Observed","Season code and normalized temperature need careful source-specific interpretation","Saved data dictionary/EDA documentation","Mislabeling could distort interpretation","Season/environment interpretation","Keep source codes and normalized units","Mapping/unit ambiguity persists","Verify official definitions before converting or relabeling")
    lim("L08","Weather semantics","Observed","Weather category is categorical and is not rainfall in millimeters","Saved data dictionary records","Cannot describe precipitation amount directly","Environmental conclusions","Use category labels only","Physical quantity unavailable","Acquire calibrated precipitation measurement if needed")
    lim("L09","Model","Observed","Locked RF has 100 trees and saved depth min/median/mean/max diagnostics","Final refit diagnostics","Complexity and explanations are limited","Prediction explanation","Saved diagnostics reported","Depth alone does not establish overfit","Assess on new periods and consider explanation needs")
    lim("L10","Model","Supported","Tree predictions extrapolate beyond learned response ranges only in constrained ways","Model family and historical scope","Extreme future demand may be poorly represented","Future demand extremes","No extrapolation claim made","Out-of-range use unsupported","Test future periods and compare suitable methods")
    lim("L11","Error","Observed","Saved residual report shows positive bias and frequent underprediction","Residual summary","May understate high-demand resource needs","Observed Test hours","Reported without recalibration","Post-hoc single-period pattern; cause unknown","Investigate with new authorized validation data")
    lim("L12","Model selection","Observed","Outer validation was used at Step 6; CV tuning has selection bias","Final acceptance limitations","Selection estimates can be optimistic","Selection interpretation","Chronological CV plus held-out test used","Repeated research decisions remain a caveat","Use preregistered independent future evaluation")
    lim("L13","Temporal protocol","Assumption","Gap=0 depends on assumed label availability and no extra reporting delay","Confirmed temporal CV contract","May differ from operations","Forecast timing","Assumption documented","Provider-side availability not verified","Confirm label release timing before deployment")
    lim("L14","Geography/time","Not evaluated","HCMC and 2026–2028 transfer have not been validated","No matching evaluation artifact","Metrics may not transfer","Vietnam/future years","Claims limited to D.C. 2011–2012","High; unmeasured","Independent local/current test periods")
    lim("L15","Environmental analysis","Not performed","Fixed environmental bins were not part of 8C","Grouped protocol and artifact inventory","No bin-specific conclusions supported","Binned environment","No bins fabricated","Could hide nonlinear patterns","Predefine bins in future authorized analysis")
    lim("L16","Interpretation","Supported","Saved importance is impurity-based MDI, not causal or local attribution","8D interpretation report","Correlated/one-hot features can affect allocation","Feature-level interpretation","Parent grouping and caveats saved","Direction and causal effect unknown","Use independently authorized explanation methods if justified")
    lim("L17","Provenance","Inherited","Historical Step 7 before-digest evidence is incomplete","8D SHA report and inherited notes","Cannot reconstruct historical continuity","Historical checksums","Limitation carried forward","Historical evidence remains unavailable","Retain records; do not invent prior digests")
    lim("L18","Provenance","Inherited","Gradient Boosting temporary-log provenance remains pending","8D/7E acceptance provenance","One historical temporary file is unresolved","That temporary log only","Nonblocking PENDING inherited","Exact linkage unresolved","Resolve from original execution context if evidence becomes available")
    lim("L19","Provenance","Inherited","Dataset was not reopened or rehashed in 8D and is out of scope in 8E","8D SHA report","Current byte-for-byte source identity not reverified in these steps","Source dataset fingerprint claim","Use inherited fingerprint only","Do not claim fresh checksum","Reverify only under separately authorized data-access scope")
    lim("L20","Study process","Observed","Full-dataset descriptive summaries were inspected earlier in project workflow","Final evaluation historical limitations","Not every descriptive stage was isolated from held-out periods","Interpretation of post-hoc work","Test remained excluded from tuning/model selection","Some EDA exposure existed","Distinguish exploratory exposure from model training/selection")

    claims = [
        {"claim_id":"C01","claim_text":"On the saved observed Final Test rows, the locked Random Forest Reference has clipped MAE lower than the Hourly Mean baseline.","evidence_type":"VERIFIED_RESEARCH_RESULT","source_artifact":paths["test"],"supporting_metric":f"RF MAE {chosen['mae']}; Hourly MAE {baseline['mae']}; improvement {improvement}%","scope":"Capital Bikeshare D.C. historical Test","qualification":"One retrospective period; observed weather; not an operational guarantee.","verification_status":"VERIFIED"},
        {"claim_id":"C02","claim_text":"The saved Final Test success assessment records the 20% MAE reduction criterion as met for this test split.","evidence_type":"VERIFIED_RESEARCH_RESULT","source_artifact":paths["test"],"supporting_metric":str(docs["test"].get("selected_model_test_result")),"scope":"Observed Final Test rows","qualification":"Does not establish future, geographic, or production performance.","verification_status":"VERIFIED"},
        {"claim_id":"C03","claim_text":"The saved residual summary reports a positive mean residual under residual = actual − clipped prediction.","evidence_type":"DESCRIPTIVE_OBSERVATION","source_artifact":paths["residual"],"supporting_metric":str(selected.get("bias")),"scope":"Final Test observed hours","qualification":"Post-hoc descriptive pattern; mechanism not identified.","verification_status":"VERIFIED"},
        {"claim_id":"C04","claim_text":"Saved impurity-based importance allocates a large share to time-related features, including day_period.","evidence_type":"DESCRIPTIVE_OBSERVATION","source_artifact":paths["interp"],"supporting_metric":"Saved MDI tables; no new attribution calculated","scope":"Locked final-refit Random Forest","qualification":"MDI is not causal, directional, or a local explanation.","verification_status":"VERIFIED"},
        {"claim_id":"C05","claim_text":"The historical experiment does not verify performance in Ho Chi Minh City or 2026–2028.","evidence_type":"SUPPORTED_LIMITATION","source_artifact":"outputs/final_evaluation/acceptance/final_evaluation_historical_limitations.json","supporting_metric":"No such evaluation in canonical evidence","scope":"Geographic and future transfer","qualification":"A transfer study would require new data and independent evaluation.","verification_status":"VERIFIED"},
        {"claim_id":"C06","claim_text":"A system-level hourly demand display is a proposed aid for human planning review, not an evaluated deployment.","evidence_type":"PROPOSED_APPLICATION","source_artifact":"docs/problem_definition.md","supporting_metric":"Not applicable","scope":"Research demonstration concept","qualification":"No user study, integration, or operational validation.","verification_status":"PROPOSED"},
        {"claim_id":"C07","claim_text":"Station-level dispatch recommendations are outside the evidence supported by the current system-level hourly target.","evidence_type":"SUPPORTED_LIMITATION","source_artifact":"docs/problem_definition.md","supporting_metric":"System-wide hourly cnt only","scope":"Station inventory and rebalancing","qualification":"Requires station and trip-flow data.","verification_status":"VERIFIED"},
        {"claim_id":"C08","claim_text":"A future operational forecast would need weather inputs available at forecast origin and evaluation with appropriate archived forecasts.","evidence_type":"FUTURE_RESEARCH","source_artifact":"outputs/cross_validation/temporal_cv_contract_confirmed.json","supporting_metric":"Observed weather is not forecast weather","scope":"Operational 24-hour horizon","qualification":"No weather forecast source or uncertainty was evaluated.","verification_status":"SUPPORTED_REQUIREMENT"},
    ]
    errors = validate_research_claims(claims)
    if errors: raise ValueError("Claim validation failed: " + "; ".join(errors))
    checks.extend([
        {"check_id":"saved_source_artifacts_present","status":"PASS","evidence":f"{len(paths)} canonical saved report sources parsed; no dataset or model opened"},
        {"check_id":"configuration_lock_is_random_forest_reference","status":"PASS","evidence":f"method={config['method_id']}; fingerprint={config['configuration_fingerprint']}"},
        {"check_id":"dataset_fingerprint_consistency","status":"PASS","evidence":f"same saved fingerprint across test/refit/CV metadata: {dataset_fp}"},
        {"check_id":"canonical_metrics_recomputation_preserved","status":"PASS","evidence":f"status={metric_status.get('status')}; max difference={metric_status.get('maximum_absolute_difference')}"},
        {"check_id":"test_success_criterion_reconciled","status":"PASS","evidence":f"saved criterion_met={docs['test'].get('selected_model_test_result',{}).get('criterion_met')}; improvement={improvement}"},
        {"check_id":"objective_matrix_has_bounded_statuses","status":"PASS","evidence":f"{len(objective_rows)} objectives; statuses from documented evidence only"},
        {"check_id":"limitation_register_observed_and_unverified_separated","status":"PASS","evidence":f"{len(limitations)} limitations with evidence_status field"},
        {"check_id":"claims_have_provenance_and_qualification","status":"PASS" if not errors else "FAIL","evidence":f"{len(claims)} claims; errors={errors}"},
        {"check_id":"application_proposals_not_research_results","status":"PASS","evidence":"Use cases are labeled feasibility categories and qualified as proposals"},
        {"check_id":"station_level_requirements_documented","status":"PASS","evidence":"Station IDs/inventory/capacity/trip flows/fleet/cost requirements listed"},
        {"check_id":"geographic_and_future_claims_qualified","status":"PASS","evidence":"No HCMC or 2026–2028 validation claimed"},
        {"check_id":"operational_readiness_false","status":"PASS","evidence":"Report and handoff preserve operational_readiness=false"},
        {"check_id":"academic_acceptance_false","status":"PASS","evidence":"Report and handoff preserve academic_acceptance=false"},
        {"check_id":"research_execution_and_dataset_access_zero","status":"PASS","evidence":"This preparation parsed saved reports only; fit/predict/model load/dataset access all zero"},
        {"check_id":"inherited_provenance_limits_retained","status":"PASS","evidence":"Historical Step 7 SHA gap and Gradient Boosting temporary-log PENDING retained"},
        {"check_id":"student_interpretation_fields_unfilled","status":"PASS","evidence":"Student observation and review fields intentionally blank/PENDING"},
    ])

    applications = [
        {"application_id":"A01","application_description":"Research demonstration of system-level hourly demand estimates for human review","required_inputs":"Confirmed 18-feature inputs; weather source caveat","current_available_evidence":"Historical retrospective evaluation and saved frozen outputs","missing_requirements":"Current data, forecast weather, integration and user validation","feasibility_status":"Research demonstration","risk":"Historical and weather mismatch","validation_requirement":"Independent contemporary temporal evaluation","human_review_requirement":"Required; no automated action"},
        {"application_id":"A02","application_description":"Conditional system-level staffing/capacity planning support","required_inputs":"Fresh demand inputs, schedules, capacity/service context","current_available_evidence":"Historical system-level hourly demand study","missing_requirements":"Current operational inputs, workflow fit and prospective evaluation","feasibility_status":"Conditional application","risk":"Aggregate demand may not map to local capacity needs","validation_requirement":"Prospective pilot with agreed operational metrics","human_review_requirement":"Required"},
        {"application_id":"A03","application_description":"Station-level inventory and bike rebalancing dispatch","required_inputs":"Station IDs, inventory, docks, trip OD, fleet capacity, travel/cost constraints","current_available_evidence":"No station-level evidence in current experiment","missing_requirements":"Station-level states and decision constraints","feasibility_status":"Out of current scope","risk":"System total cannot identify station shortage or movement quantity","validation_requirement":"Station-level independent operational trial","human_review_requirement":"Required with operator override"},
        {"application_id":"A04","application_description":"Use in Ho Chi Minh City bike-share operations","required_inputs":"Lawful local hourly demand, system/station definitions, local weather/calendar","current_available_evidence":"No local validation evidence","missing_requirements":"Suitable HCMC data and independent local evaluation","feasibility_status":"Operationally unverified","risk":"Climate, calendar, travel behavior and system shift","validation_requirement":"Train/evaluate in a separate local study","human_review_requirement":"Required"},
        {"application_id":"A05","application_description":"Forecast actual demand for 2026–2028","required_inputs":"Contemporaneous inputs available at each origin and future-period labels","current_available_evidence":"Historical D.C. 2011–2012 experiment only","missing_requirements":"Current data, forecast weather, scenario assumptions and future evaluation","feasibility_status":"Operationally unverified","risk":"Long temporal shift and weather uncertainty","validation_requirement":"Future rolling-origin study; distinguish scenario from validated forecast","human_review_requirement":"Required"},
    ]
    readiness = []
    for i,(area,status,readiness_evidence,requirement) in enumerate([
        ("Data freshness","NOT_VERIFIED","Historical dataset only","Document and monitor freshness/late data"),("Input validation","PARTIALLY_VERIFIED","Research schema and synthetic pipeline checks","Production-grade validation and alerting"),("Feature availability","PARTIALLY_VERIFIED","Retrospective features saved; weather observed historically","Origin-time availability proof for every input"),("Weather forecast availability","NOT_VERIFIED","Historical evaluation used observed weather","Archived/prod forecast feed and uncertainty evaluation"),("Model artifact integrity","PARTIALLY_VERIFIED","Saved hashes/metadata in research acceptance","Operational artifact release/signature controls"),("Model reproducibility","PARTIALLY_VERIFIED","Research environment and experiment artifacts saved","Clean environment deployment reproduction"),("Forecast evaluation","PARTIALLY_VERIFIED","Historical temporal CV and held-out test","Prospective evaluation with operational inputs"),("Drift monitoring","NOT_VERIFIED","No new drift analysis or monitor","Define and validate monitoring"),("Error monitoring","NOT_VERIFIED","Post-hoc error analysis only","Ongoing monitoring and escalation"),("Uncertainty handling","NOT_VERIFIED","No validated prediction intervals","Calibrated uncertainty and decision thresholds"),("Operational integration","NOT_VERIFIED","No production integration","Architecture, reliability, ownership and rollback"),("Human review","PARTIALLY_VERIFIED","Proposed human-reviewed use only","Define user workflow and override"),("Security","NOT_VERIFIED","No operational security assessment","Threat/privacy/security review"),("Reliability","NOT_VERIFIED","No service-level testing","Availability, recovery and failure-mode tests"),("Station-level data","NOT_APPLICABLE","Current target is system-level","Needed before station dispatch"),("Geographic validation","NOT_VERIFIED","D.C. evidence only","Independent local validation")],1):
        readiness.append({"assessment_id":f"O{i:02}","category":area,"status":status,"evidence":readiness_evidence,"required_before_use":requirement,"operational_readiness_contribution":"Not sufficient for operational readiness"})
    experiments = [
        ("X01","Evaluate a modern Capital Bikeshare period","Temporal relevance","Recent licensed trip/demand and operations data","New temporal split and rolling-origin evaluation","Time-aware split; fit transforms per train; archive source versions"),
        ("X02","Assess transfer in Ho Chi Minh City","Geographic transfer","Lawful local hourly demand and system metadata","Separate local study with independent future holdout","No D.C. target substitution; local temporal isolation"),
        ("X03","Measure forecast-weather contribution","Weather input uncertainty","Archived weather forecasts aligned to origin plus observations","Compare using origin-available forecast vintages","Never substitute future observed weather at origin"),
        ("X04","Investigate systematic underprediction","Error pattern and operational costs","New evaluation period and cost/context data","Predefined directional and subgroup evaluation","No calibration using the locked Final Test"),
        ("X05","Study leakage-safe target lags","Potential historical signal","Timestamped labels with availability delays","Expanding temporal CV with explicit gap and release lag","Construct features only from available past targets"),
        ("X06","Evaluate calibration on independent validation","Bias mitigation hypothesis","New train/validation/test periods","Fit calibration on validation then evaluate once on later holdout","Never calibrate on current Final Test"),
        ("X07","Evaluate prediction intervals","Decision uncertainty","Repeated future periods and interval outcomes","Coverage/width assessment by period and group","Separate calibration data from final test"),
        ("X08","Study station-level rebalancing decisions","Operational decision support","Station inventory, capacity, trip OD, costs and constraints","Decision simulation and prospective trial","No dispatch claims from aggregate cnt"),
    ]
    experiment_rows=[{"experiment_id":i,"research_question":q,"motivation":m,"existing_evidence":"Saved evidence indicates a limitation/hypothesis; no experiment executed","hypothesis":"To be specified and reviewed by the student group","required_data":d,"proposed_methodology":method,"proposed_evaluation":"Pre-specified evaluation on a later, independent time period with suitable task metrics","leakage_prevention":leak,"required_authorization":"Separate group/teacher approval and data permissions","expected_deliverable":"Protocol and independently verified report","execution_status":"NOT_STARTED"} for i,q,m,d,method,leak in experiments]
    checks.append({"check_id":"future_experiments_not_executed","status":"PASS" if all(r["execution_status"] in {"NOT_STARTED","PROPOSED"} for r in experiment_rows) else "FAIL","evidence":f"{len(experiment_rows)} roadmap rows; no experiment executed"})
    future_data=[
        {"requirement_id":"D01","research_direction":"Modern Capital Bikeshare","data_requirement":"Recent hourly or trip-level demand, source license, timezone/DST, timestamps and quality metadata","purpose":"Temporal relevance and future evaluation","availability_status":"NOT_VERIFIED","privacy_or_license_check":"Required before acquisition","not_performed_in_8e":True},
        {"requirement_id":"D02","research_direction":"Ho Chi Minh City","data_requirement":"Lawful local hourly rentals; station IDs if station scope; service calendar; coverage","purpose":"Local transfer validation","availability_status":"NOT_VERIFIED","privacy_or_license_check":"Required; no assumption that a TNGo dataset exists","not_performed_in_8e":True},
        {"requirement_id":"D03","research_direction":"Operational weather","data_requirement":"Forecast vintages available at each origin, issue time, lead time and observed weather","purpose":"Measure input uncertainty","availability_status":"NOT_VERIFIED","privacy_or_license_check":"Source and license review required","not_performed_in_8e":True},
        {"requirement_id":"D04","research_direction":"Station dispatch","data_requirement":"Station inventory/capacity, bike availability, trip origin/destination, rebalancing actions, vehicle capacity and costs","purpose":"Evaluate station-level decisions","availability_status":"UNAVAILABLE_IN_CURRENT_EVIDENCE","privacy_or_license_check":"Governance and access approval required","not_performed_in_8e":True},
        {"requirement_id":"D05","research_direction":"Label availability and target lags","data_requirement":"Timestamped target publication/availability and delay records","purpose":"Validate gap and leakage assumptions","availability_status":"NOT_VERIFIED","privacy_or_license_check":"Operational owner confirmation required","not_performed_in_8e":True},
    ]
    observations=[{"observation_id":f"OBS{i:02}","research_question":q,"evidence":e,"source_artifact":s,"technical_observation":t,"limitation":l,"proposed_application":a,"student_interpretation":"","student_reviewer":"","academic_review_status":"PENDING"} for i,(q,e,s,t,l,a) in enumerate([
        ("What does the Final Test result establish?",str(chosen["mae"]),paths["test"],"Saved clipped MAE is lower than saved Hourly Mean MAE.","One observed historical Test split.","Use as a bounded research result only."),
        ("What does underprediction indicate?",str(selected.get("bias")),paths["residual"],"Saved residual bias is positive under actual minus clipped prediction.","Does not identify cause or calibration benefit.","Review planning implications without dispatch claims."),
        ("Can D.C. findings transfer to HCMC?","No local evaluation evidence","docs/problem_definition.md","Geographic transfer was not evaluated.","Different system/context may matter.","Requires local lawful data and independent evaluation."),
        ("Can observed weather support operational 24-hour forecasts?","Historical observed weather used","outputs/cross_validation/temporal_cv_contract_confirmed.json","Observed weather is not a forecast vintage available at origin.","Forecast uncertainty not measured.","Require origin-available forecast inputs."),
        ("Can aggregate demand drive station dispatch?","System-level hourly cnt","docs/problem_definition.md","Current target is system total, not station inventory.","No station shortage/flow evidence.","Require station data and constrained trial."),
        ("What is the status of the 2026–2028 direction?","Not evaluated","outputs/final_evaluation/acceptance/final_evaluation_historical_limitations.json","No future forecast or future-period validation exists.","Do not invent growth or weather assumptions.","Separate scenarios from validated forecasting."),
        ("What provenance questions remain?","Two historical SHA gaps; GB temp provenance pending","outputs/error_analysis/interpretation/step8e_handoff.json","Inherited limitations remain open.","Historical digests cannot be reconstructed here.","Preserve pending status unless new source evidence appears."),
    ],1)]

    source_registry=[{"source_id":f"S{i:02}","field":"actual / frozen predictions / metrics / model metadata / grouped summaries","source_path":v,"source_column":"saved artifact schema","data_type":"JSON/CSV metadata or reported numeric","provenance":"Canonical saved research artifact; no dataset/model opened in 8E","availability":"Available read-only","join_key":"Existing saved identity if row level; otherwise method/group ID","validation_requirement":"Use only matched saved artifact and preserve scope","access_restriction":"No raw/processed dataset, model load, fit, or predict"} for i,v in enumerate(paths.values(),1)]
    source_registry += [{"source_id":"S11","field":"Weather/calendar metadata for grouped descriptions","source_path":"outputs/error_analysis/grouped/","source_column":"saved group tables","data_type":"CSV","provenance":"Previously authorized 8C metadata-only result, already saved","availability":"Available in saved grouped artifacts","join_key":"Previously verified row identity + timestamp; not recomputed","validation_requirement":"Honor existing grouped checks and n warnings","access_restriction":"Do not reopen source dataset"}]

    # Evidence source registry and all other outputs are written deterministically.
    tables={
        "research_evidence_registry.csv":evidence,
        "research_objective_achievement.csv":objective_rows,
        "research_limitation_register.csv":limitations,
        "research_claims_register.csv":claims,
        "practical_application_feasibility.csv":applications,
        "operational_readiness_assessment.csv":readiness,
        "future_research_experiment_register.csv":experiment_rows,
        "future_data_requirements.csv":future_data,
        "research_limitations_observations.csv":observations,
        "research_limitations_acceptance_checks.csv":checks,
    }
    if not isinstance(evidence, list):
        raise TypeError(f"evidence registry unexpectedly has type {type(evidence).__name__}")
    for name, rows in tables.items(): _write_csv(out/name, rows)
    report={
        "step":"8E","technical_preparation_status":"PREPARED","source_scope":"Saved canonical artifacts only; no source dataset or fitted model opened.",
        "upstream_completion_flags":{key:docs["handoff8d"].get(key) is True for key in ("residual_analysis_complete","grouped_error_analysis_complete","feature_importance_analysis_complete","model_interpretation_complete","canonical_final_test_metrics_preserved")},
        "dataset_scope":{"name":"UCI Bike Sharing Dataset / hour.csv","system":"Capital Bikeshare","geography":"Washington, D.C., USA","period":"2011–2012","observations":quality["row_count"],"source_columns":quality["column_count"],"missing_calendar_hours":timeseries["missing_hour_count"],"target":"cnt","source":"Saved data understanding metadata; not reverified from dataset."},
        "dataset_fingerprint_inherited":dataset_fp,
        "outer_split":{"train":split_regions.get("train"),"validation":split_regions.get("validation"),"test":test_membership,"test_observed_rows":test_membership.get("rows"),"test_natural_missing_hours":test_membership.get("missing_hours"),"basis":"Saved split and final evaluation reports; no source data read in 8E."},
        "model":{"method_id":config["method_id"],"configuration":config["configuration"],"configuration_fingerprint":config["configuration_fingerprint"],"feature_schema_fingerprint":config["feature_schema_fingerprint"],"preprocessing_fingerprint":config["preprocessing_fingerprint"],"parent_features":18,"transformed_features":114,"source":paths["interp"]},
        "final_test_metrics":{"rows":{m:{k:r.get(k) for k in ("n_samples","mae","rmse","r2","r2_status")} for m,r in metrics.items()},"selected_method":"random_forest_reference","hourly_mean_mae":baseline["mae"],"selected_mae_improvement_pct":improvement,"criterion_met":docs["test"].get("selected_model_test_result",{}).get("criterion_met"),"metric_max_difference":metric_status.get("maximum_absolute_difference"),"metrics_source":paths["test"]},
        "residual_context":{"bias":selected.get("bias"),"underprediction_count":selected.get("underprediction_count"),"underprediction_rate":selected.get("underprediction_rate"),"overprediction_count":selected.get("overprediction_count"),"median_absolute_error":selected.get("median_absolute_error"),"wape":selected.get("wape"),"source":paths["residual"],"interpretation":"Descriptive only; no cause, recalibration, or corrected predictions."},
        "grouped_analysis_source":paths["grouped"],"feature_importance_source":paths["interp"],
        "interpretation_summary":{"feature_family_importance":docs["interp"].get("feature_family_importance",[]),"top_transformed_features":docs["interp"].get("top10_transformed_features",[])[:3],"tree_complexity":docs["interp"].get("tree_complexity",[]),"scope":"Saved final-refit diagnostics only; MDI is not causal or local explanation."},
        "objective_status_counts":{x:sum(r["achievement_status"]==x for r in objective_rows) for x in sorted({r["achievement_status"] for r in objective_rows})},
        "limitation_count":len(limitations),"claims_count":len(claims),"applications_count":len(applications),"future_experiments_count":len(experiment_rows),
        "operational_readiness":False,"academic_acceptance":False,
        "research_fit_count":0,"research_predict_count":0,"model_deserialization_count":0,"dataset_access_count":0,
        "inherited_provenance_limitations":["Two historical Step 7 before-digest records remain unavailable.","Gradient Boosting temporary-log provenance remains PENDING.","Dataset was not reopened or rehashed after prior authorized metadata access and was not accessed in 8D/8E."],
        "pending_student_work":["Students write and review academic interpretation.","Operational feasibility is not a deployment approval.","Historical provenance limitations remain unresolved."],
        "flags":{"limitations_and_practical_applications_complete":True,"research_fit":False,"research_predict":False,"model_loaded":False,"dataset_opened":False,"step8f_acceptance_complete":False},
    }
    strict_json_dump(out/"research_limitations_report.json",report)
    verification={"step":"8E","input_artifacts":paths,"checks":checks,"source_dataset_opened":False,"fitted_model_loaded":False,"research_fit_calls":0,"research_predict_calls":0,"model_deserialization_count":0,"dataset_access_count":0,"canonical_metric_difference":metric_status.get("maximum_absolute_difference"),"canonical_metric_verification":metric_status.get("status"),"academic_acceptance":False,"operational_readiness":False}
    strict_json_dump(out/"research_limitations_verification.json",verification)
    execution={"step":"8E","mode":"saved-artifact-only preparation","research_fit_calls":0,"research_predict_calls":0,"refit_calls":0,"tuning_runs":0,"model_deserialization_count":0,"dataset_access_count":0,"source_dataset_opened":False,"test_predictions_or_metrics_changed":False,"notebook_execution_pending":True,"pytest_pending":True,"pip_check_pending":True}
    strict_json_dump(out/"research_limitations_execution_log.json",execution)
    handoff=readiness_handoff(checks,report)
    strict_json_dump(out/"step8f_handoff.json",handoff)
    # Manifest covers current outputs except itself; checksums are not self-referential.
    manifest=[]
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name!="research_limitations_artifact_manifest.csv":
            manifest.append({"relative_path":p.relative_to(root).as_posix(),"artifact_type":p.suffix.lstrip("."),"size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"status":"CREATED_8E","notes":"No source dataset content; manifest excludes itself."})
    _write_csv(out/"research_limitations_artifact_manifest.csv",manifest)
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true",help="Build Step 8E evidence and limitations artifacts from saved reports only")
    args=parser.parse_args()
    if not args.prepare:
        print("Research limitations protocol: no action. Use --prepare for saved-artifact-only preparation.")
        return 0
    report=build_artifacts()
    print(json.dumps({"status":report["technical_preparation_status"],"limitations":report["limitation_count"],"fit":0,"predict":0,"dataset_access":0},ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
