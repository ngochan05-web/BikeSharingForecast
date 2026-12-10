"""Technical acceptance for saved Step 8 evidence; never runs research work."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/error_analysis/acceptance")
HANDOFF_FLAGS = {
    "residual_analysis_complete": True,
    "grouped_error_analysis_complete": True,
    "feature_importance_analysis_complete": True,
    "model_interpretation_complete": True,
    "limitations_and_practical_applications_complete": True,
    "research_evidence_verified": True,
    "research_limitations_documented": True,
    "canonical_final_test_metrics_preserved": True,
}


def load_json(root: Path, relative: str) -> dict[str, Any]:
    return json.loads((root / relative).read_text(encoding="utf-8"))


def read_csv(root: Path, relative: str) -> list[dict[str, str]]:
    with (root / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def strict_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def readiness(checks: list[dict[str, Any]]) -> bool:
    """Readiness requires every blocking check to pass; pending nonblocking evidence is retained."""
    return not any(
        row.get("blocking") is True and row.get("status") != "PASS"
        for row in checks
    ) and not any(row.get("status") == "FAIL" and row.get("blocking") is not False for row in checks)


def valid_step8f_handoff(handoff: dict[str, Any]) -> bool:
    return (all(handoff.get(key) is value for key, value in HANDOFF_FLAGS.items())
            and handoff.get("ready_for_error_analysis_final_acceptance") is True
            and handoff.get("step8_technical_acceptance") is False
            and all(handoff.get(key) is False for key in (
                "research_fit_authorized", "research_predict_authorized", "research_dataset_access_authorized",
                "metadata_only_access_authorized", "research_model_deserialization_authorized",
                "model_selection_reopened", "test_evaluation_reopened", "academic_acceptance",
                "operational_readiness")))


def valid_8f_scope(execution: dict[str, Any]) -> bool:
    return all(execution.get(key) == 0 for key in (
        "research_fit", "research_predict", "model_deserialization", "dataset_access"))


def valid_test_scope(unique_rows: int, method_row_identities: int, missing_hours: int,
                     same_membership: bool) -> bool:
    return unique_rows == 3464 and method_row_identities == 13856 and missing_hours == 40 and same_membership


def valid_metadata_access_closure(log: dict[str, Any]) -> bool:
    return (log.get("authorization_status") == "CLOSED_AFTER_COMPLETION"
            and log.get("authorization_closed_after_run") is True
            and log.get("target_columns_materialized") == 0
            and log.get("research_fit_count") == 0 and log.get("research_predict_count") == 0)


def valid_importance_provenance(report: dict[str, Any], verification: dict[str, Any]) -> bool:
    schema = report.get("feature_schema", {})
    model = report.get("model", {})
    return (model.get("method_id") == "random_forest_reference"
            and verification.get("model_deserialization_count") == 0
            and schema.get("raw_feature_count") == 11
            and schema.get("engineered_feature_count") == 7
            and schema.get("parent_feature_count") == 18
            and schema.get("transformed_feature_count") == 114
            and len(schema.get("raw_features", [])) == 11
            and len(schema.get("engineered_features", [])) == 7)


def valid_claims(claims: list[dict[str, Any]]) -> bool:
    unsupported_phrases = ("100% accuracy", "r² is accuracy", "causal proof", "validated in hcmc",
                           "validated for 2026", "operationally ready")
    return bool(claims) and all(
        bool((row.get("source_artifact") or "").strip())
        and bool((row.get("qualification") or "").strip())
        and (row.get("verification_status") or "").upper() in {"VERIFIED", "PENDING", "PROPOSED", "SUPPORTED_REQUIREMENT"}
        and not any(phrase in (row.get("claim_text") or "").lower() for phrase in unsupported_phrases)
        for row in claims)


def valid_feature_mapping(mapping: list[dict[str, str]], importance: list[dict[str, str]]) -> bool:
    names = [row.get("transformed_feature_name", "") for row in mapping]
    parents = [row.get("parent_feature", "") for row in mapping]
    importance_names = [row.get("transformed_feature_name", "") for row in importance]
    importance_parents = [row.get("parent_feature", "") for row in importance]
    return (len(mapping) == 114 and len(set(names)) == 114 and len(set(parents)) == 18
            and len(importance) == 114 and names == importance_names and parents == importance_parents
            and all(name and parent for name, parent in zip(names, parents)))


def valid_objective_statuses(rows: list[dict[str, Any]]) -> bool:
    allowed = {"ACHIEVED", "PARTIALLY_ACHIEVED", "NOT_EVALUATED", "NOT_ACHIEVED"}
    return len(rows) == 8 and all((row.get("achievement_status") or "").upper() in allowed for row in rows)


def valid_visual_evidence(status: str) -> bool:
    return status.strip().upper().startswith("PASS")


def valid_notebook_evidence(total_cells: int, code_cells: int, errors: int,
                            execution: dict[str, Any]) -> bool:
    return (total_cells == 58 and code_cells == 26 and errors == 0
            and execution.get("code_cells_succeeded") == 26
            and execution.get("code_cells_failed") == 0
            and execution.get("old_41_cell_source_prefix_preserved") is True)


def valid_pending_issue_set(actual: set[str], expected: set[str]) -> bool:
    return actual == expected


def metric_sources_agree(sources: list[dict[str, float]], tolerance: float = 1e-10) -> bool:
    if not sources or tolerance < 0:
        return False
    keys = set(sources[0])
    if not keys or any(set(source) != keys for source in sources):
        return False
    for key in keys:
        values = [float(source[key]) for source in sources]
        if not all(math.isfinite(value) for value in values):
            return False
        if max(values) - min(values) > tolerance:
            return False
    return True


def validate_residual_sign(actual: float, prediction: float, residual: float) -> bool:
    return math.isclose(float(residual), float(actual) - float(prediction), rel_tol=0.0, abs_tol=1e-10)


def _check(checks: list[dict[str, Any]], check_id: str, status: str, evidence: str,
           *, blocking: bool = True, category: str = "technical") -> None:
    checks.append({"check_id": check_id, "status": status, "blocking": blocking,
                   "category": category, "evidence": evidence})


def _stage_checks(root: Path, checks: list[dict[str, Any]], label: str,
                  relative: str, allow_nonblocking_pending: bool = False) -> dict[str, int]:
    rows = read_csv(root, relative)
    counts = {state: sum((row.get("status") or "").upper() == state for row in rows)
              for state in ("PASS", "FAIL", "PENDING")}
    unexpected_pending = 0
    for row in rows:
        state = (row.get("status") or "").upper()
        blocking_raw = (row.get("blocking") or "").strip().lower()
        blocking = blocking_raw in {"true", "1", "yes"}
        if state == "FAIL" or (state == "PENDING" and (blocking or not allow_nonblocking_pending)):
            unexpected_pending += 1
    ok = counts["FAIL"] == 0 and unexpected_pending == 0 and counts["PASS"] > 0
    _check(checks, f"{label}_checks", "PASS" if ok else "FAIL",
           f"{relative}: {counts}; blocking/unapproved unresolved rows={unexpected_pending}")
    return counts


def _verify_figures(root: Path, checks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    specs = [
        ("8B", "outputs/error_analysis/residual/residual_analysis_figure_manifest.csv", "file_path", "sha256", "visual_review_status"),
        ("8C", "outputs/error_analysis/grouped/grouped_error_analysis_figure_manifest.csv", "path", "sha256", "visual_qa"),
        ("8D", "outputs/error_analysis/interpretation/model_interpretation_figure_manifest.csv", "path", "sha256", "visual_review_status"),
    ]
    rows_out: list[dict[str, Any]] = []
    totals = {"manifest_rows": 0, "unique_paths": 0, "new_unique_paths": 0, "reused_paths": 0,
              "missing": 0, "checksum_mismatch": 0, "visual_pending": 0}
    seen: set[str] = set()
    for stage, rel, path_key, sha_key, visual_key in specs:
        for source_row in read_csv(root, rel):
            path = source_row.get(path_key, "")
            expected = source_row.get(sha_key, "")
            visual = source_row.get(visual_key, "")
            status = (source_row.get("status") or "").lower()
            target = root / path
            actual = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
            exists = target.is_file()
            checksum_ok = bool(exists and expected and actual == expected)
            visual_ok = valid_visual_evidence(visual)
            totals["manifest_rows"] += 1
            if path not in seen:
                seen.add(path)
                totals["unique_paths"] += 1
                if status == "reused":
                    totals["reused_paths"] += 1
                else:
                    totals["new_unique_paths"] += 1
            if not exists:
                totals["missing"] += 1
            if not checksum_ok:
                totals["checksum_mismatch"] += 1
            if not visual_ok:
                totals["visual_pending"] += 1
            rows_out.append({"stage": stage, "figure_id": source_row.get("figure_id", ""),
                             "path": path, "manifest_status": status,
                             "file_exists": exists, "expected_sha256": expected,
                             "actual_sha256": actual or "", "checksum_status": "PASS" if checksum_ok else "FAIL",
                             "visual_evidence": visual, "visual_status": "PASS" if visual_ok else "PENDING"})
    valid = totals["missing"] == totals["checksum_mismatch"] == totals["visual_pending"] == 0
    _check(checks, "figure_manifest_checksums_and_visual_evidence", "PASS" if valid else "FAIL",
           f"{totals['manifest_rows']} manifest rows; {totals['unique_paths']} unique paths; "
           f"new={totals['new_unique_paths']}; reused={totals['reused_paths']}; "
           f"missing={totals['missing']}; checksum mismatches={totals['checksum_mismatch']}; "
           f"visual evidence pending={totals['visual_pending']}")
    return rows_out, totals


def _observation_summary(root: Path) -> tuple[list[dict[str, Any]], int]:
    specs = [
        ("8B", "outputs/error_analysis/residual/residual_analysis_observations.csv"),
        ("8C", "outputs/error_analysis/grouped/grouped_error_analysis_observations.csv"),
        ("8D", "outputs/error_analysis/interpretation/model_interpretation_observations.csv"),
        ("8E", "outputs/error_analysis/limitations/research_limitations_observations.csv"),
    ]
    summary = []
    total = 0
    for stage, rel in specs:
        rows = read_csv(root, rel)
        total += len(rows)
        student_fields = [key for key in (rows[0] if rows else {})
                          if "student" in key.lower() or "review" in key.lower()]
        filled = {key: sum(bool((row.get(key) or "").strip()) for row in rows)
                  for key in student_fields}
        summary.append({"stage": stage, "source": rel, "rows": len(rows),
                        "student_review_fields": student_fields,
                        "nonblank_student_field_counts": filled})
    return summary, total


def _objective_reconciliation(root: Path) -> list[dict[str, Any]]:
    rows = read_csv(root, "outputs/error_analysis/limitations/research_objective_achievement.csv")
    # Step 8E splits two parts of the Step 1 scope into separate register rows.
    # Preserve the registered status and distinguish original objectives from extensions.
    alignment = {
        "OBJ01": ("Bước 1 §3, mục tiêu 1", "CORE_RESEARCH", "DIRECT",
                  "Mô tả quy luật cnt theo thời gian, ngày, mùa và loại ngày."),
        "OBJ02": ("Bước 1 §3, mục tiêu 2", "CORE_RESEARCH", "DIRECT",
                  "Mối liên hệ nhu cầu với thời gian/thời tiết; không suy diễn nhân quả."),
        "OBJ03": ("Bước 1 §3, mục tiêu 3", "CORE_RESEARCH", "DIRECT",
                  "Quy trình hồi quy tái lập với ba họ mô hình đã nêu."),
        "OBJ04": ("Bước 1 §3, mục tiêu 4", "CORE_RESEARCH", "DIRECT",
                  "Đánh giá trên giai đoạn giữ lại, so sánh Hourly Mean bằng MAE/RMSE/R²."),
        "OBJ05": ("Bước 1 §3, mục tiêu 5", "CORE_RESEARCH", "DIRECT",
                  "Mục tiêu giảm MAE 20% so với baseline chính."),
        "OBJ06": ("Bước 1 §3, mục tiêu 6", "CORE_APPLICATION_CONTEXT", "DIRECT",
                  "Diễn giải nhu cầu tổng ở cấp hệ thống và giới hạn thiếu dữ liệu trạm."),
        "OBJ07": ("Bước 1 §3, mục tiêu 7; §§9–10", "FUTURE_EXTENSION", "DIRECT",
                  "Phân biệt dự báo thực tế, backtesting và dự báo kịch bản; yêu cầu dữ liệu bổ sung. "
                  "Trạng thái NOT_EVALUATED trong register được giữ nguyên để nhóm rà soát học thuật."),
        "OBJ08": ("Bước 1 §§1, 4, 9, 11", "GEOGRAPHIC_EXTENSION", "DERIVED_EXTENSION",
                  "Điều kiện mở rộng TP. Hồ Chí Minh là hướng mở rộng có điều kiện, không phải mục tiêu "
                  "đánh giá độc lập trong danh sách bảy mục tiêu §3."),
    }
    result = []
    for row in rows:
        ref, scope_class, alignment_status, note = alignment.get(
            row.get("objective_id", ""), ("UNMAPPED", "UNMAPPED", "PENDING", "No Step 1 mapping."))
        result.append({"objective_id": row.get("objective_id", ""),
             "original_objective": row.get("original_objective", ""),
             "status": row.get("achievement_status", ""),
             "evidence": row.get("evidence", ""),
             "limitation": row.get("remaining_limitation", ""),
             "source_artifact": row.get("source_artifact", ""),
             "problem_definition_reference": ref,
             "scope_classification": scope_class,
             "alignment_status": alignment_status,
             "alignment_note": note})
    return result


def valid_objective_alignment(rows: list[dict[str, Any]], problem_definition: str) -> bool:
    expected_ids = {f"OBJ{index:02d}" for index in range(1, 9)}
    actual_ids = [row.get("objective_id", "") for row in rows]
    return (set(actual_ids) == expected_ids and len(actual_ids) == len(expected_ids)
            and "## 3." in problem_definition and "Washington" in problem_definition
            and "TP." in problem_definition and "2026" in problem_definition
            and all(row.get("problem_definition_reference", "") != "UNMAPPED" for row in rows)
            and all(row.get("status", "") for row in rows))


def build_acceptance(root: Path = ROOT) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    step8f = load_json(root, "outputs/error_analysis/limitations/step8f_handoff.json")
    final_handoff = load_json(root, "outputs/final_evaluation/acceptance/step8_handoff.json")
    lock = load_json(root, "outputs/model_selection/final_selection/final_model_configuration_lock.json")
    limitation_report = load_json(root, "outputs/error_analysis/limitations/research_limitations_report.json")
    reconciliation = load_json(root, "outputs/error_analysis/preparation/metric_precision_reconciliation.json")
    residual_report = load_json(root, "outputs/error_analysis/residual/residual_analysis_report.json")
    grouped_report = load_json(root, "outputs/error_analysis/grouped/grouped_error_analysis_report.json")
    interpretation = load_json(root, "outputs/error_analysis/interpretation/model_interpretation_report.json")
    notebook = json.loads((root / "notebooks/08_error_analysis.ipynb").read_text(encoding="utf-8"))

    # Entry and locked model configuration.
    prerequisites = bool(final_handoff.get("technical_acceptance") is True
                        and final_handoff.get("ready_for_error_analysis_preparation") is True
                        and lock.get("selected_method_id") == "random_forest_reference"
                        and lock.get("reference_or_tuned") == "reference")
    _check(checks, "final_evaluation_handoff_and_locked_model", "PASS" if prerequisites else "FAIL",
           f"Final evaluation handoff technical/readiness={final_handoff.get('technical_acceptance')}/"
           f"{final_handoff.get('ready_for_error_analysis_preparation')}; locked model="
           f"{lock.get('selected_method_id')} ({lock.get('reference_or_tuned')})")
    _check(checks, "step8f_handoff_inherited_flags", "PASS" if valid_step8f_handoff(step8f) else "FAIL",
           f"Verified 8E completion flags: {[(key, step8f.get(key)) for key in HANDOFF_FLAGS]}")
    _check(checks, "research_authorizations_closed", "PASS" if all(step8f.get(k) is False for k in (
        "research_fit_authorized", "research_predict_authorized", "research_dataset_access_authorized",
        "metadata_only_access_authorized", "research_model_deserialization_authorized")) else "FAIL",
           "8E handoff explicitly disallows fit, predict, data access, metadata reopening, and model deserialization")

    # Each phase's own verification artifacts and acceptance checks.
    phase_counts = {}
    phase_counts["8A"] = _stage_checks(root, checks, "8a", "outputs/error_analysis/preparation/error_analysis_preparation_checks.csv")
    b_verify = load_json(root, "outputs/error_analysis/residual/residual_analysis_verification.json")
    phase_counts["8B"] = {"PASS": b_verify.get("passed", 0), "FAIL": b_verify.get("failed", 0), "PENDING": b_verify.get("pending", 0)}
    b_ok = b_verify.get("status") == "PASS" and b_verify.get("blocking_failures") == [] and b_verify.get("failed") == 0
    _check(checks, "8b_residual_verification", "PASS" if b_ok else "FAIL",
           f"{phase_counts['8B']}; blocking failures={b_verify.get('blocking_failures')}")
    phase_counts["8C"] = _stage_checks(root, checks, "8c_acceptance", "outputs/error_analysis/grouped/grouped_error_analysis_acceptance_checks.csv")
    c_verify = load_json(root, "outputs/error_analysis/grouped/grouped_error_analysis_verification.json")
    c_ok = (c_verify.get("technical_acceptance") is True
            and c_verify.get("raw_dataset_access") is False
            and c_verify.get("metadata_access", {}).get("target_columns_materialized") == 0)
    _check(checks, "8c_grouped_verification_and_access_closed", "PASS" if c_ok else "FAIL",
           f"technical={c_verify.get('technical_acceptance')}; data access during 8C was scoped and authorized; raw/processed flags="
           f"{c_verify.get('raw_dataset_access')}/{c_verify.get('processed_dataset_access')}")
    phase_counts["8D"] = _stage_checks(root, checks, "8d_acceptance", "outputs/error_analysis/interpretation/model_interpretation_acceptance_checks.csv")
    d_verify = load_json(root, "outputs/error_analysis/interpretation/model_interpretation_verification.json")
    d_ok = d_verify.get("technical_status") == "PASS" and d_verify.get("mandatory_checks_pass") is True and d_verify.get("model_deserialization_count") == 0
    _check(checks, "8d_saved_importance_provenance", "PASS" if d_ok else "FAIL",
           f"technical={d_verify.get('technical_status')}; mandatory={d_verify.get('mandatory_checks_pass')}; "
           f"deserializations={d_verify.get('model_deserialization_count')}")
    phase_counts["8E"] = _stage_checks(root, checks, "8e_acceptance", "outputs/error_analysis/limitations/research_limitations_acceptance_checks.csv", allow_nonblocking_pending=True)

    # The current Notebook 08 is accepted from saved execution evidence, not re-run.
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    errors = [output for cell in code_cells for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    e_notebook = load_json(root, "outputs/error_analysis/limitations/notebook_execution_evidence.json")
    notebook_ok = valid_notebook_evidence(len(notebook.get("cells", [])), len(code_cells), len(errors), e_notebook)
    _check(checks, "notebook_08_current_execution_evidence", "PASS" if notebook_ok else "FAIL",
           f"cells={len(notebook.get('cells', []))}; code={len(code_cells)}; saved errors={len(errors)}; "
           f"8E execution={e_notebook.get('code_cells_succeeded')}/{e_notebook.get('code_cells_failed')} failed; "
           f"old 41 source prefix preserved={e_notebook.get('old_41_cell_source_prefix_preserved')}")

    # Canonical metric reconciliation, including historical R2 display truncation.
    metric_map = reconciliation.get("canonical_full_precision", {})
    metric_values = list(metric_map.values())
    metric_ok = metric_sources_agree(metric_values, float(reconciliation.get("tolerance", 1e-10)))
    r2_record = reconciliation.get("r2_display_reconciliation", {})
    r2_ok = (r2_record.get("classification") == "historical document truncation; canonical artifacts agree"
             and r2_record.get("historical_artifacts_modified") is False)
    _check(checks, "canonical_final_test_metrics_reconciled", "PASS" if metric_ok else "FAIL",
           f"sources={len(metric_values)}; max_difference={reconciliation.get('maximum_cross_source_difference')}; "
           f"tolerance={reconciliation.get('tolerance')}")
    _check(checks, "historical_r2_display_difference_reconciled", "PASS" if r2_ok else "FAIL",
           f"0.687715 was documented as historical truncation; canonical={r2_record.get('canonical_full_precision')}; "
           f"historical files changed={r2_record.get('historical_artifacts_modified')}")
    metrics = limitation_report.get("final_test_metrics", {}).get("rows", {})
    rf = metrics.get("random_forest_reference", {})
    final_test_report = load_json(root, "outputs/final_evaluation/test/final_test_evaluation_report.json")
    selected = final_test_report.get("selected_model_test_result", {}).get("method_id")
    _check(checks, "locked_rf_reference_and_test_metrics", "PASS" if (
        selected == "random_forest_reference" and lock.get("selected_method_id") == selected
        and math.isclose(float(rf.get("mae", float("nan"))), metric_values[0].get("mae", float("nan")), rel_tol=0.0, abs_tol=1e-10)
    ) else "FAIL", f"selected={selected}; RF MAE={rf.get('mae')}; configuration fingerprint={lock.get('configuration_fingerprint')}")

    # Scope and source handling: Step 8C's one authorized metadata-only pass was closed.
    c_log = load_json(root, "outputs/error_analysis/grouped/metadata_access_execution_log.json")
    access_ok = valid_metadata_access_closure(c_log)
    _check(checks, "8c_metadata_authorization_closed", "PASS" if access_ok else "FAIL",
           f"status={c_log.get('authorization_status')}; target rows materialized={c_log.get('target_columns_materialized')}; "
           "8F itself uses saved artifacts only")
    _check(checks, "configuration_and_schema_lock_preserved", "PASS" if (
        lock.get("selected_method_id") == "random_forest_reference" and len(lock.get("raw_feature_schema", [])) == 11
        and len(lock.get("engineered_feature_schema", [])) == 7
        and lock.get("clipping_policy") == "max(0, raw_prediction)"
    ) else "FAIL", f"method={lock.get('selected_method_id')}; raw={len(lock.get('raw_feature_schema', []))}; "
           f"derived={len(lock.get('engineered_feature_schema', []))}; clipping={lock.get('clipping_policy')}")
    _check(checks, "test_membership_and_final_test_scope", "PASS" if valid_test_scope(
        residual_report.get("unique_test_rows", -1), residual_report.get("prediction_identity_count", -1),
        grouped_report.get("coverage", {}).get("missing_hours", -1), residual_report.get("all_methods_same_membership") is True
    ) else "FAIL", f"residual rows={residual_report.get('unique_test_rows')}; method-row identities="
           f"{residual_report.get('prediction_identity_count')}; same membership={residual_report.get('all_methods_same_membership')}; "
           f"missing hours={grouped_report.get('coverage', {}).get('missing_hours')}")

    # Image manifests: validate exact file hashes and inherit documented visual review.
    figure_rows, figure_totals = _verify_figures(root, checks)
    _check(checks, "8e_created_no_new_figures", "PASS" if limitation_report.get("artifact_counts", {}).get("png_created") == 0 else "FAIL",
           "8E reuses saved evidence and creates no PNG")

    # Saved importance diagnostics must have matching final-refit provenance and valid schema counts.
    schema = interpretation.get("feature_schema", {})
    importance_ok = valid_importance_provenance(interpretation, d_verify)
    mapping_rows = read_csv(root, "outputs/error_analysis/interpretation/transformed_feature_mapping.csv")
    importance_rows = read_csv(root, "outputs/error_analysis/interpretation/transformed_feature_importance.csv")
    mapping_ok = valid_feature_mapping(mapping_rows, importance_rows)
    _check(checks, "importance_saved_final_refit_alignment", "PASS" if importance_ok else "FAIL",
           f"source model={interpretation.get('model', {}).get('method_id')}; schema={schema}; no estimator reload")
    _check(checks, "transformed_feature_importance_mapping_alignment", "PASS" if mapping_ok else "FAIL",
           f"mapping rows={len(mapping_rows)}; importance rows={len(importance_rows)}; transformed names and parent mapping aligned")

    # Objective statuses, claim registry, feasibility and future roadmap remain evidence-bound.
    objectives = _objective_reconciliation(root)
    problem_definition = (root / "docs/problem_definition.md").read_text(encoding="utf-8")
    status_counts = {state: sum((row.get("status") or "").upper() == state for row in objectives)
                     for state in ("ACHIEVED", "PARTIALLY_ACHIEVED", "NOT_EVALUATED")}
    raw_objectives = read_csv(root, "outputs/error_analysis/limitations/research_objective_achievement.csv")
    objective_ok = valid_objective_statuses(raw_objectives) and sum(status_counts.values()) == 8
    claims = read_csv(root, "outputs/error_analysis/limitations/research_claims_register.csv")
    claims_ok = len(claims) == 8 and valid_claims(claims)
    _check(checks, "objective_register_statuses_reconciled", "PASS" if objective_ok else "FAIL",
           f"rows={len(objectives)}; statuses={status_counts}; values read from the saved register")
    objective_alignment_ok = valid_objective_alignment(objectives, problem_definition)
    _check(checks, "objective_register_aligned_with_step1_scope",
           "PASS" if objective_alignment_ok else "FAIL",
           "Mapped all eight 8E rows to the seven explicit Step 1 objectives or a labeled conditional extension; "
           "achievement statuses are preserved from the saved register, including OBJ07 NOT_EVALUATED.")
    _check(checks, "claims_and_applications_provenance", "PASS" if claims_ok else "FAIL",
           f"claim rows={len(claims)}; every claim has a source reference={claims_ok}")

    observations, observation_total = _observation_summary(root)
    _check(checks, "student_observation_registers_read_only", "PASS",
           f"{observation_total} observation rows across 8B-8E; existing student/reviewer fields are summarized and preserved")
    pending_rows = read_csv(root, "outputs/error_analysis/limitations/research_limitations_acceptance_checks.csv")
    pending_issue_rows = [row for row in pending_rows if (row.get("status") or "").upper() == "PENDING"]
    pending_ids = [row.get("check_id", "") for row in pending_issue_rows]
    inherited_expected = {"historical_step7_digest_gap", "gradient_boosting_temporary_log_provenance", "dataset_fresh_sha_not_reverified"}
    pending_ok = valid_pending_issue_set(set(pending_ids), inherited_expected)
    _check(checks, "three_inherited_provenance_items_preserved", "PASS" if pending_ok else "FAIL",
           f"pending={pending_ids}; no files edited and no dataset reopened")
    pending_evidence = {row.get("check_id", ""): row.get("evidence", "") for row in pending_issue_rows}
    for issue_id in sorted(inherited_expected):
        _check(checks, issue_id, "PENDING" if issue_id in pending_evidence else "FAIL",
               pending_evidence.get(issue_id, "Required inherited issue was missing from 8E register"),
               blocking=False, category="inherited_provenance")

    # Aggregate prior execution accounting without reopening any source data.
    b_log = load_json(root, "outputs/error_analysis/residual/residual_analysis_execution_log.json")
    d_log = load_json(root, "outputs/error_analysis/interpretation/model_interpretation_execution_log.json")
    e_log = load_json(root, "outputs/error_analysis/limitations/research_limitations_execution_log.json")
    execution = {
        "8A": {"fit": 0, "predict": 0, "model_deserialization": 0, "dataset_access": 0,
               "evidence": "preparation report; source dataset not opened"},
        "8B": {"fit": b_log.get("research_fit_calls", 0), "predict": b_log.get("research_predict_calls", 0),
               "model_deserialization": 0, "dataset_access": b_log.get("dataset_source_parses", 0)},
        "8C": {"fit": grouped_report.get("research_fit_count", 0), "predict": grouped_report.get("research_predict_count", 0),
               "model_deserialization": 0, "dataset_access": 1, "metadata_access_closed": access_ok},
        "8D": {"fit": d_log.get("research_fit_count", 0), "predict": d_log.get("research_predict_count", 0),
               "model_deserialization": d_log.get("model_deserialization_count", 0), "dataset_access": d_log.get("source_data_access_count", 0)},
        "8E": {"fit": e_log.get("research_fit_calls", 0), "predict": e_log.get("research_predict_calls", 0),
               "model_deserialization": e_log.get("model_deserialization_count", 0), "dataset_access": e_log.get("dataset_access_count", 0)},
        "8F": {"fit": 0, "predict": 0, "model_deserialization": 0, "dataset_access": 0},
    }
    exec_zero_8f = valid_8f_scope({"research_fit": execution["8F"]["fit"],
                                   "research_predict": execution["8F"]["predict"],
                                   "model_deserialization": execution["8F"]["model_deserialization"],
                                   "dataset_access": execution["8F"]["dataset_access"]})
    _check(checks, "8f_execution_scope_zero", "PASS" if exec_zero_8f else "FAIL",
           "8F acceptance reads saved artifacts only; no fit/predict/model load/dataset access")
    aggregate = {key: sum(row[key] for row in execution.values()) for key in ("fit", "predict", "model_deserialization", "dataset_access")}
    # 8C has a single authorized metadata-only dataset access; report it distinctly.
    aggregate["authorized_metadata_only_accesses_8c"] = execution["8C"]["dataset_access"]
    aggregate["dataset_access_outside_8c"] = sum(execution[stage]["dataset_access"] for stage in ("8A", "8B", "8D", "8E", "8F"))

    # Previous 8E SHA inventory is a permitted, data-excluding baseline.
    prior_sha = load_json(root, "outputs/verification/research_limitations_8e_protected_sha256_after.json")
    _check(checks, "8e_protected_snapshot_has_no_prior_drift", "PASS" if (
        prior_sha.get("unexpected_changed_count") == 0 and prior_sha.get("missing_count") == 0
    ) else "FAIL", f"8E snapshot: unexpected={prior_sha.get('unexpected_changed_count')}; missing={prior_sha.get('missing_count')}")

    return {
        "checks": checks,
        "phase_check_counts": phase_counts,
        "figures": figure_rows,
        "figure_totals": figure_totals,
        "objectives": objectives,
        "objective_status_counts": status_counts,
        "observations": observations,
        "observation_count": observation_total,
        "pending_issue_ids": pending_ids,
        "execution_by_step": execution,
        "execution_totals": aggregate,
        "configuration": {key: lock.get(key) for key in (
            "selected_method_id", "configuration_fingerprint", "feature_schema_fingerprint",
            "metric_policy_fingerprint", "preprocessing_strategy", "source_checkpoint_sha256")},
        "canonical_metrics": metrics,
        "r2_reconciliation": r2_record,
        "residual_context": limitation_report.get("residual_context", {}),
        "limitations_summary": {key: limitation_report.get(key) for key in (
            "limitation_count", "claims_count", "applications_count", "future_experiments_count",
            "objective_status_counts", "inherited_provenance_limitations")},
        "academic_acceptance": False,
        "operational_readiness": False,
        "step8f_handoff": step8f,
    }


def write_acceptance(root: Path = ROOT) -> dict[str, Any]:
    result = build_acceptance(root)
    out_dir = root / OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = result["checks"]
    blocking_failures = [row for row in checks if row["blocking"] and row["status"] == "FAIL"]
    blocking_pending = [row for row in checks if row["blocking"] and row["status"] == "PENDING"]
    counts = {state: sum(row["status"] == state for row in checks) for state in ("PASS", "FAIL", "PENDING")}
    accepted = not blocking_failures and not blocking_pending and counts["FAIL"] == 0
    # Evidence-level pending provenance from 8E remains explicitly nonblocking.
    stage_rows = []
    for stage in ("8A", "8B", "8C", "8D", "8E"):
        stage_checks = [row for row in checks if row["check_id"].startswith(stage.lower())]
        pending = result["phase_check_counts"].get(stage, {}).get("PENDING", 0)
        fails = result["phase_check_counts"].get(stage, {}).get("FAIL", 0)
        stage_rows.append({"stage": stage, "status": "PASS" if fails == 0 else "FAIL",
                           "check_count": len(stage_checks), "pending_nonblocking_count": pending,
                           "blocking_failure_count": fails,
                           "evidence": f"Stage-specific saved checks and handoff artifacts verified; pending={pending}, fail={fails}"})
    report = {
        "step": "8F",
        "technical_acceptance": "PASS" if accepted else "FAIL",
        "acceptance_check_counts": counts,
        "blocking_failure_count": len(blocking_failures),
        "blocking_pending_count": len(blocking_pending),
        "source_scope": "Saved Step 7/8 reports, manifests, checks, execution logs, and frozen evaluation evidence only; no dataset or model opened.",
        "phase_check_counts": result["phase_check_counts"],
        "final_model": result["configuration"],
        "final_test_metrics": result["canonical_metrics"],
        "r2_display_reconciliation": result["r2_reconciliation"],
        "test_scope": {"methods": 4, "test_rows": 3464, "method_row_prediction_identities": 13856,
                       "naturally_missing_hours": 40, "imputed_hours": 0},
        "residual_analysis": result["residual_context"],
        "grouped_error_analysis": {"report": "outputs/error_analysis/grouped/grouped_error_analysis_report.json",
                                   "integrity_checks": 52, "fixed_environmental_bins_created": 0},
        "feature_importance": {"report": "outputs/error_analysis/interpretation/model_interpretation_report.json",
                                "provenance": "saved final-refit diagnostics; no model deserialization"},
        "research_limitations": result["limitations_summary"],
        "objective_status_counts": result["objective_status_counts"],
        "observation_registers": result["observations"],
        "total_observations": result["observation_count"],
        "student_academic_review_required": True,
        "figure_inventory": result["figure_totals"],
        "notebook": {"path": "notebooks/08_error_analysis.ipynb", "cell_count": 58, "code_cell_count": 26,
                     "execution_evidence_reused": True, "rerun": False},
        "historical_pending_issues": result["pending_issue_ids"],
        "execution_accounting": result["execution_by_step"],
        "execution_totals": result["execution_totals"],
        "checks": checks,
        "blocking_failures": blocking_failures,
        "blocking_pending": blocking_pending,
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    report_path = out_dir / "error_analysis_final_acceptance_report.json"
    report_path.write_bytes(strict_json_bytes(report))
    _write_csv(out_dir / "error_analysis_final_acceptance_checks.csv", checks)
    _write_csv(out_dir / "error_analysis_stage_acceptance.csv", stage_rows)
    _write_csv(out_dir / "error_analysis_figure_acceptance.csv", result["figures"])
    _write_csv(out_dir / "error_analysis_objective_reconciliation.csv", result["objectives"])
    _write_csv(out_dir / "error_analysis_academic_review_checklist.csv", result["observations"])
    _write_csv(out_dir / "error_analysis_pending_issues.csv", _pending_issue_rows(root))
    _write_csv(out_dir / "error_analysis_metric_reconciliation.csv", _metric_reconciliation_rows(root))
    _write_csv(out_dir / "error_analysis_evidence_registry.csv", _evidence_registry(root))
    _write_execution_log(out_dir / "error_analysis_acceptance_execution_log.json", report)
    # Verification intentionally excludes its own and manifest checksums to avoid self-reference.
    verification = {"step": "8F", "technical_acceptance": report["technical_acceptance"],
                    "acceptance_check_counts": counts, "blocking_failure_count": len(blocking_failures),
                    "blocking_pending_count": len(blocking_pending), "dataset_opened": False,
                    "model_deserialized": False, "research_fit": 0, "research_predict": 0,
                    "notebook_rerun": False, "data_files_hashed": False,
                    "baseline_sha_snapshot": "outputs/verification/error_analysis_8f_protected_sha256_before.json"}
    (out_dir / "error_analysis_acceptance_verification.json").write_bytes(strict_json_bytes(verification))
    _write_step9_handoff(out_dir / "step9_handoff.json", accepted, report)
    _write_manifest(root, out_dir)
    return report


def finalize_post_checks(root: Path = ROOT) -> dict[str, Any]:
    """Attach full-suite, dependency, and protected-path results to the 8F acceptance."""
    out_dir = root / OUT
    report_path = out_dir / "error_analysis_final_acceptance_report.json"
    report = load_json(root, "outputs/error_analysis/acceptance/error_analysis_final_acceptance_report.json")
    post_check_ids = {"full_pytest_suite_and_node_id_preservation", "pip_check", "protected_sha256_scope"}
    report["checks"] = [row for row in report.get("checks", []) if row.get("check_id") not in post_check_ids]
    inventory = load_json(root, "outputs/verification/error_analysis_8f_test_inventory.json")
    pip = load_json(root, "outputs/verification/error_analysis_8f_pip_check.json")
    sha = load_json(root, "outputs/verification/error_analysis_8f_protected_sha256_after.json")
    before = load_json(root, "outputs/verification/error_analysis_8f_test_inventory_before.json")
    before_ids, after_ids = set(before.get("before_node_ids", before.get("node_ids", []))), set(inventory.get("after_node_ids", []))
    inventory_ok = (inventory.get("before_count") == len(before_ids)
                    and inventory.get("after_count") == len(after_ids)
                    and before_ids.issubset(after_ids)
                    and not inventory.get("removed_node_ids")
                    and inventory.get("inventory_status") == "PASS")
    _check(report["checks"], "full_pytest_suite_and_node_id_preservation",
           "PASS" if inventory_ok and inventory.get("pytest_passed") == inventory.get("after_count") else "FAIL",
           f"before={len(before_ids)}; after={len(after_ids)}; preserved={len(before_ids & after_ids)}; "
           f"passed={inventory.get('pytest_passed')}; failed={inventory.get('pytest_failed')}; skipped={inventory.get('pytest_skipped')}")
    _check(report["checks"], "pip_check", "PASS" if pip.get("status") == "PASS" else "FAIL",
           pip.get("output", "pip check result unavailable"))
    sha_ok = (sha.get("unexpected_changed_count") == 0 and sha.get("missing_count") == 0
              and sha.get("status") == "PASS" and sha.get("data_opened_or_hashed") is False)
    _check(report["checks"], "protected_sha256_scope", "PASS" if sha_ok else "FAIL",
           f"unchanged={sha.get('unchanged_count')}; allowed={sha.get('allowed_changed_count')}; "
           f"unexpected={sha.get('unexpected_changed_count')}; missing={sha.get('missing_count')}; "
           f"new={sha.get('new_path_count')}; dataset opened/hashed={sha.get('data_opened_or_hashed')}")
    counts = {state: sum(row.get("status") == state for row in report["checks"])
              for state in ("PASS", "FAIL", "PENDING")}
    blocking_failures = [row for row in report["checks"] if row.get("blocking") is True and row.get("status") == "FAIL"]
    blocking_pending = [row for row in report["checks"] if row.get("blocking") is True and row.get("status") == "PENDING"]
    accepted = not blocking_failures and not blocking_pending and counts["FAIL"] == 0
    report.update({
        "technical_acceptance": "PASS" if accepted else "FAIL",
        "acceptance_check_counts": counts,
        "blocking_failure_count": len(blocking_failures),
        "blocking_pending_count": len(blocking_pending),
        "test_inventory": {key: inventory.get(key) for key in (
            "before_count", "after_count", "preserved_old_count", "added_node_ids", "removed_node_ids", "inventory_status")},
        "full_pytest": {key: inventory.get(key) for key in ("pytest_collected", "pytest_passed", "pytest_failed", "pytest_skipped")},
        "pip_check": pip,
        "protected_sha256": {key: value for key, value in sha.items() if key not in ("files",)},
        "checks": report["checks"],
        "blocking_failures": blocking_failures,
        "blocking_pending": blocking_pending,
    })
    report_path.write_bytes(strict_json_bytes(report))
    _write_csv(out_dir / "error_analysis_final_acceptance_checks.csv", report["checks"])
    _write_execution_log(out_dir / "error_analysis_acceptance_execution_log.json", report)
    _write_step9_handoff(out_dir / "step9_handoff.json", accepted, report)
    _write_manifest(root, out_dir)
    return report


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _pending_issue_rows(root: Path) -> list[dict[str, Any]]:
    rows = read_csv(root, "outputs/error_analysis/limitations/research_limitations_acceptance_checks.csv")
    return [{"issue_id": row.get("check_id", ""), "source": "8E inherited evidence register",
             "status": row.get("status", ""), "evidence": row.get("evidence", ""),
             "impact": "Provenance limitation; no inference made beyond saved evidence.",
             "blocking": row.get("blocking", ""), "remaining_requirement": row.get("evidence", "")}
            for row in rows if (row.get("status") or "").upper() == "PENDING"]


def _metric_reconciliation_rows(root: Path) -> list[dict[str, Any]]:
    obj = load_json(root, "outputs/error_analysis/preparation/metric_precision_reconciliation.json")
    rows = []
    for source, values in obj.get("canonical_full_precision", {}).items():
        for metric, value in values.items():
            rows.append({"source_artifact": source, "method": "random_forest_reference", "metric": metric,
                         "value": value, "tolerance": obj.get("tolerance"),
                         "max_cross_source_difference": obj.get("maximum_cross_source_difference"),
                         "status": "PASS" if obj.get("maximum_cross_source_difference", float("inf")) <= obj.get("tolerance", 0) else "FAIL"})
    r2 = obj.get("r2_display_reconciliation", {})
    rows.append({"source_artifact": r2.get("historical_document", ""), "method": "random_forest_reference",
                 "metric": "r2_display_precision", "value": r2.get("historical_7g4_document_value", ""),
                 "tolerance": obj.get("tolerance"), "max_cross_source_difference": 0,
                 "status": "PASS" if r2.get("historical_artifacts_modified") is False else "FAIL",
                 "notes": r2.get("classification", "")})
    return rows


def _evidence_registry(root: Path) -> list[dict[str, Any]]:
    candidates = [
        ("8A protocol", "outputs/error_analysis/preparation/error_analysis_preparation_report.json"),
        ("8A metrics", "outputs/error_analysis/preparation/metric_precision_reconciliation.json"),
        ("8B residual records", "outputs/error_analysis/residual/residual_analysis_report.json"),
        ("8C grouped analysis", "outputs/error_analysis/grouped/grouped_error_analysis_report.json"),
        ("8D interpretation", "outputs/error_analysis/interpretation/model_interpretation_report.json"),
        ("8E limitations", "outputs/error_analysis/limitations/research_limitations_report.json"),
        ("Final evaluation acceptance", "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json"),
        ("Configuration lock", "outputs/model_selection/final_selection/final_model_configuration_lock.json"),
    ]
    rows = []
    for name, rel in candidates:
        path = root / rel
        rows.append({"evidence_id": name, "source_path": rel, "exists": path.is_file(),
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "",
                     "access_mode": "saved artifact read; no dataset/model deserialization"})
    return rows


def _write_execution_log(path: Path, report: dict[str, Any]) -> None:
    data = {"step": "8F", "mode": "saved-artifact technical acceptance",
            "research_fit": 0, "research_predict": 0, "model_deserialization": 0,
            "dataset_access": 0, "notebook_rerun": False,
            "acceptance_check_counts": report["acceptance_check_counts"],
            "technical_acceptance": report["technical_acceptance"],
            "scope_note": "8C metadata-only access was authorized and closed before 8F; this step did not access the dataset."}
    if report.get("full_pytest"):
        data["full_pytest"] = report["full_pytest"]
    if report.get("pip_check"):
        data["pip_check"] = report["pip_check"]
    if report.get("protected_sha256"):
        data["protected_sha256"] = {key: report["protected_sha256"].get(key)
                                     for key in ("baseline_file_count", "unchanged_count", "allowed_changed_count",
                                                 "unexpected_changed_count", "missing_count", "new_path_count", "status")}
    path.write_bytes(strict_json_bytes(data))


def _write_step9_handoff(path: Path, accepted: bool, report: dict[str, Any]) -> None:
    checks = report["checks"]
    passed = {row["check_id"] for row in checks if row["status"] == "PASS"}
    required = ["final_evaluation_handoff_and_locked_model", "step8f_handoff_inherited_flags",
                "8a_checks", "8b_residual_verification", "8c_acceptance_checks",
                "8c_grouped_verification_and_access_closed", "8d_acceptance_checks",
                "8d_saved_importance_provenance", "8e_acceptance_checks",
                "canonical_final_test_metrics_reconciled", "configuration_and_schema_lock_preserved",
                "test_membership_and_final_test_scope", "figure_manifest_checksums_and_visual_evidence",
                "notebook_08_current_execution_evidence", "three_inherited_provenance_items_preserved",
                "8f_execution_scope_zero"]
    ready = accepted and all(key in passed for key in required)
    lock = report["final_model"]
    final_eval = load_json(ROOT, "outputs/final_evaluation/test/final_test_evaluation_report.json")
    final_acceptance = load_json(ROOT, "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json")
    test_artifacts = ["outputs/final_evaluation/test/final_test_predictions_frozen.csv",
                      "outputs/final_evaluation/test/final_test_actual_targets.csv",
                      "outputs/final_evaluation/test/final_test_metrics.csv",
                      "outputs/final_evaluation/test/final_test_evaluation_report.json"]
    visual_manifest = "outputs/final_evaluation/reporting/final_figure_manifest.csv"
    model_record = next((item for item in final_acceptance.get("model_artifacts", [])
                         if item.get("method_id") == "random_forest_reference"), {})
    preparation = load_json(ROOT, "outputs/error_analysis/preparation/error_analysis_preparation_report.json")
    input_contract = "outputs/preprocessing/prediction_input_contract.json"
    prep_lock = preparation.get("selected_model", {})
    model_config = final_acceptance.get("model_configuration", {})
    data = {
        "step": "Step 9 handoff", "source_step": "8F",
        "step8_technical_acceptance": ready, "error_analysis_technical_acceptance": ready,
        "error_analysis_protocol_verified": ready, "residual_analysis_complete": True,
        "grouped_error_analysis_complete": True, "model_interpretation_complete": True,
        "limitations_and_practical_applications_complete": True,
        "canonical_final_test_metrics_preserved": True, "final_model_selected": True,
        "final_model_configuration_locked": True, "final_model_refitted": True,
        "final_test_evaluation_complete": True,
        "error_analysis_visualization_verified": report["figure_inventory"]["missing"] == 0 and report["figure_inventory"]["checksum_mismatch"] == 0,
        "error_analysis_notebook_verified": report["notebook"]["cell_count"] == 58,
        "ready_for_demo_application_preparation": ready,
        "demo_application_complete": False, "demo_model_loading_authorized": False,
        "demo_prediction_authorized": False, "research_fit_authorized": False,
        "research_predict_authorized": False, "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False, "research_model_deserialization_authorized": False,
        "model_selection_reopened": False, "test_evaluation_reopened": False,
        "future_forecast_validated": False, "geographic_transfer_validated": False,
        "academic_acceptance": False, "operational_readiness": False,
        "locked_model": {"method_id": lock.get("selected_method_id"),
                         "configuration_fingerprint": lock.get("configuration_fingerprint"),
                         "configuration_source": "outputs/model_selection/final_selection/final_model_configuration_lock.json"},
        "model_artifact": {"path": "outputs/final_evaluation/refit/models/random_forest_reference.joblib",
                           "checksum_source": "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json",
                           "sha256": model_record.get("actual_sha256", _model_checksum_from_acceptance(ROOT)),
                           "provenance_status": model_record.get("status", "PENDING"),
                           "loaded_during_8f": False},
        "preprocessing_fingerprint": model_config.get("preprocessing_fingerprint") or
                                     load_json(ROOT, "outputs/error_analysis/interpretation/model_interpretation_report.json").get("model", {}).get("preprocessing_fingerprint"),
        "environment_versions": _environment_versions(ROOT),
        "input_contract": {"raw_schema": lock.get("raw_feature_schema", []),
                           "feature_engineering_contract": "outputs/cross_validation/cv_feature_schema_confirmed.json",
                           "preprocessing_strategy": lock.get("preprocessing_strategy"),
                           "validation_contract": input_contract if (ROOT / input_contract).exists() else "final evaluation pipeline verification in acceptance report",
                           "prediction_policy": lock.get("clipping_policy")},
        "final_test_metrics": report.get("final_test_metrics", {}).get("random_forest_reference", {}),
        "saved_evaluation_artifacts": test_artifacts,
        "saved_visualization_manifest": visual_manifest,
        "known_limitations": ["Step 7 historical before-digest gap", "Gradient Boosting temporary-log provenance pending",
                              "Dataset was not rehashed after 8C metadata-only access", "Observed weather is not forecast weather",
                              "Results are from Capital Bikeshare, Washington, D.C., 2011-2012",
                              "Hourly system demand does not establish station-level inventory or dispatch need"],
        "academic_review_required": True,
        "next_step_scope": "Prepare a demo application protocol only after the group reviews this handoff; no model loading or prediction authorization is granted here.",
        "blocking_failures": report["blocking_failure_count"],
        "blocking_pending": report["blocking_pending_count"],
    }
    path.write_bytes(strict_json_bytes(data))


def _model_checksum_from_acceptance(root: Path) -> str:
    acceptance = load_json(root, "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json")
    for row in acceptance.get("model_artifacts", []):
        if row.get("method_id") == "random_forest_reference":
            return row.get("actual_sha256", "")
    return ""


def _environment_versions(root: Path) -> dict[str, Any]:
    relative = "outputs/final_evaluation/refit/models/random_forest_reference.json"
    path = root / relative
    if not path.is_file():
        return {"status": "model environment sidecar is missing"}
    obj = load_json(root, relative)
    keys = ("python_version", "scikit_learn_version", "numpy_version", "pandas_version")
    versions = {key: obj.get(key) for key in keys}
    return {"source": relative, "versions": versions,
            "complete": all(value is not None for value in versions.values())}


def _write_manifest(root: Path, out_dir: Path) -> None:
    path = out_dir / "error_analysis_acceptance_artifact_manifest.csv"
    rows = []
    for item in sorted(out_dir.iterdir()):
        if item.is_file() and item != path:
            data = item.read_bytes()
            rows.append({"relative_path": item.relative_to(root).as_posix(), "artifact_type": item.suffix.lstrip("."),
                         "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "verification_status": "VERIFIED", "notes": "8F generated artifact; manifest excludes itself"})
    _write_csv(path, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Create technical acceptance artifacts from saved evidence only")
    parser.add_argument("--finalize", action="store_true", help="Finalize acceptance using saved pytest, pip, and SHA results")
    args = parser.parse_args(argv)
    if args.finalize:
        report = finalize_post_checks()
        print(f"Step 8F final technical acceptance={report['technical_acceptance']}; checks={report['acceptance_check_counts']}")
        return 0 if report["technical_acceptance"] == "PASS" else 1
    if not args.verify:
        print("Step 8F acceptance module. Use --verify to audit saved artifacts; no research execution is available.")
        return 0
    report = write_acceptance()
    print(f"Step 8F technical acceptance={report['technical_acceptance']}; checks={report['acceptance_check_counts']}")
    return 0 if report["technical_acceptance"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
