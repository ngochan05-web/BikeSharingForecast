"""Write strict, evidence-backed Step 9C UI design artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from bikeflow_app.ui.page_registry import get_page_definitions


UI_OUTPUT = Path("outputs/application/ui_design")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_step9c_artifacts(workspace_root: Path, evidence: dict[str, Any]) -> dict[str, Any]:
    """Generate UI design/report/handoff files from measured verification evidence.

    The function performs no model or dataset work. It is called explicitly by
    the acceptance workflow, not during app or package import.
    """
    root = workspace_root.resolve()
    out = root / UI_OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    pages = get_page_definitions()
    checks = evidence["acceptance_checks"]
    mandatory = [item for item in checks if item["mandatory"]]
    technical_pass = bool(mandatory) and all(item["status"] == "PASS" for item in mandatory)

    confirmation = {
        "record_id": "ui_design_decisions_confirmed_9c",
        "step": "9C",
        "confirmed_on": "2026-12-08",
        "source": "explicit group response in the 9C task conversation",
        "confirmed_decisions": {
            "DEC01": {"decision": "Application name is BikeFlow AI", "confirmed": True},
            "DEC02": {"decision": "Primary UI language is Vietnamese", "confirmed": True},
            "DEC03": {"decision": "Use seven-page navigation", "confirmed": True},
            "DEC16": {"decision": "Use app.py with the existing bikeflow_app package", "confirmed": True},
        },
        "implementation_scope": "Streamlit research-demo shell and navigation only",
        "actual_model_loading_authorized": False,
        "actual_demo_prediction_authorized": False,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "research_refit_authorized": False,
        "dataset_access_authorized": False,
        "external_api_calls_authorized": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    _write_json(out / "ui_decision_confirmation.json", confirmation)

    design_system = {
        "name": "BikeFlow AI Modern Analytics Dashboard",
        "status": "implemented_shell",
        "language": "Vietnamese",
        "framework": {"name": "Streamlit", "version": evidence["environment"]["streamlit"]},
        "palette": {
            "sidebar": "#0F172A", "primary": "#2563EB", "secondary": "#14B8A6",
            "background": "#F1F5F9", "card": "#FFFFFF", "text": "#0F172A",
            "secondary_text": "#64748B", "border": "#E2E8F0", "success": "#059669",
            "warning": "#F59E0B", "error": "#DC2626",
        },
        "typography": {"font": "system sans-serif", "external_font_download": False},
        "spacing": {"card_radius_px": "8-12", "layout": "wide responsive Streamlit columns"},
        "brand": {"logo": "bikeflow_app/assets/logo.svg", "capital_bikeshare_logo_used": False},
        "streamlit_config": ".streamlit/config.toml",
        "offline_first": True,
        "unsafe_dynamic_html": False,
    }
    _write_json(out / "ui_design_system.json", design_system)

    page_sections = {
        "dashboard": ["Mục tiêu", "Chỉ số nghiên cứu", "So sánh mô hình", "Tầm quan trọng đặc trưng", "Giới hạn nghiên cứu"],
        "dataset": ["Nguồn dữ liệu", "Tổng quan và từ điển dữ liệu", "Chất lượng và làm sạch", "Giới hạn truy cập"],
        "data-analytics": ["Phân bố nhu cầu", "Mẫu hình theo giờ", "Ngày và tháng", "Lịch và thời tiết", "Tương quan và quan sát EDA"],
        "model-evaluation": ["Baseline và Machine Learning", "Temporal cross-validation", "Hyperparameter tuning", "Model selection", "Final Test", "Error analysis và feature importance"],
        "demand-prediction": ["Một giờ", "Kịch bản fixed-origin 24 giờ", "Weather inputs", "Prediction result placeholder", "CSV placeholder"],
        "future-scenarios": ["Giả định và chân trời", "Thời tiết giả định", "So sánh kịch bản", "Giới hạn"],
        "bike-operations": ["Tổng quan nhu cầu", "Giai đoạn cao/thấp", "Lập kế hoạch theo nhu cầu", "Dữ liệu cần cho quyết định theo trạm"],
    }
    registry = {
        "step": "9C",
        "default_page_id": pages[0].page_id,
        "navigation_implementation": "Streamlit st.navigation with native button routing",
        "pages": [
            {
                "page_id": page.page_id,
                "title": page.title,
                "navigation_label": page.navigation_label,
                "icon": page.icon,
                "route": "/" if page.page_id == "dashboard" else f"/{page.page_id}",
                "module": f"bikeflow_app.pages.{page.page_id.replace('-', '_')}",
                "description": page.description,
                "sections": page_sections[page.page_id],
                "status": "shell_only",
                "data_access": False,
                "model_loading": False,
                "prediction": False,
            }
            for page in pages
        ],
    }
    _write_json(out / "ui_page_registry.json", registry)

    component_rows = [
        {"component_id": "page_header", "module": "bikeflow_app.ui.layout", "purpose": "Page title, section eyebrow, description", "dynamic_html": "Escaped text only"},
        {"component_id": "research_scope_notice", "module": "bikeflow_app.ui.layout", "purpose": "Research scope and transfer limitations", "dynamic_html": "None"},
        {"component_id": "section_header", "module": "bikeflow_app.ui.components", "purpose": "Section heading and optional description", "dynamic_html": "None"},
        {"component_id": "metric_card", "module": "bikeflow_app.ui.components", "purpose": "Native Streamlit metric container for later integration", "dynamic_html": "None"},
        {"component_id": "information_card", "module": "bikeflow_app.ui.components", "purpose": "Bordered information panel", "dynamic_html": "Streamlit native text"},
        {"component_id": "status_badge", "module": "bikeflow_app.ui.components", "purpose": "Available, pending, warning, or blocked status", "dynamic_html": "None"},
        {"component_id": "empty_state", "module": "bikeflow_app.ui.components", "purpose": "Explain sections not yet integrated", "dynamic_html": "Streamlit native text"},
        {"component_id": "error_state", "module": "bikeflow_app.ui.components", "purpose": "Show a safe, concise error state", "dynamic_html": "Streamlit native text"},
        {"component_id": "loading_state", "module": "bikeflow_app.ui.components", "purpose": "Informational placeholder only; starts no work", "dynamic_html": "Streamlit native text"},
        {"component_id": "limitation_notice", "module": "bikeflow_app.ui.components", "purpose": "Show model/application boundaries", "dynamic_html": "Streamlit native text"},
        {"component_id": "responsive_grid", "module": "bikeflow_app.ui.components", "purpose": "Validated 1-4 column layout helper", "dynamic_html": "Streamlit native columns"},
    ]
    _write_csv(out / "ui_component_inventory.csv", list(component_rows[0]), component_rows)

    nav_rows = [
        {"page_id": page.page_id, "label": page.navigation_label, "route": "/" if page.page_id == "dashboard" else f"/{page.page_id}", "default": page.page_id == "dashboard", "route_test": "PASS" if page.page_id in evidence["browser_route_checks"] else "PENDING", "notes": evidence["browser_route_checks"].get(page.page_id, "")}
        for page in pages
    ]
    _write_csv(out / "ui_navigation_verification.csv", list(nav_rows[0]), nav_rows)

    render_rows = [
        {"page_id": page.page_id, "title": page.title, "app_test_status": "PASS" if page.page_id in evidence["app_test_pages"] else "FAIL", "browser_ax_status": "PASS" if page.page_id in evidence["browser_route_checks"] else "PENDING", "prediction_controls_disabled": page.page_id != "demand-prediction" or evidence.get("prediction_controls_disabled", False), "notes": "Shell only; no model, dataset, or external API access."}
        for page in pages
    ]
    _write_csv(out / "ui_page_render_checks.csv", list(render_rows[0]), render_rows)

    responsive_rows = [
        {"viewport": name, "width_px": width, "height_px": height, "status": "OBSERVED_LIMITED" if name == "browser_window_observed" else "PENDING", "evidence": "Browser screenshot inspection; exact target viewport matrix not available in current browser control." if name == "browser_window_observed" else "Not separately resized and verified."}
        for name, width, height in [
            ("desktop_1440x900", 1440, 900),
            ("laptop_1366x768", 1366, 768),
            ("tablet_768x1024", 768, 1024),
            ("mobile_390x844", 390, 844),
            ("browser_window_observed", 615, 810),
        ]
    ]
    _write_csv(out / "ui_responsive_verification.csv", list(responsive_rows[0]), responsive_rows)

    visual_rows = [
        {"page_id": page.page_id, "status": "PASS" if page.page_id in evidence["visual_screenshot_pages"] else "PENDING", "screenshot_saved": False, "evidence": "Inspected live browser screenshot; screenshot output was not persisted by the available browser control." if page.page_id in evidence["visual_screenshot_pages"] else "Verified through AppTest and browser accessibility tree; no separate screenshot inspection."}
        for page in pages
    ]
    _write_csv(out / "ui_visual_qa.csv", list(visual_rows[0]), visual_rows)

    _write_json(out / "ui_execution_log.json", {
        "step": "9C",
        "startup_attempts": evidence["startup_attempts"],
        "successful_startups": evidence["successful_startups"],
        "localhost_url": evidence["localhost_url"],
        "streamlit_app_test_executions": evidence["app_test_executions"],
        "browser_route_checks": len(evidence["browser_route_checks"]),
        "browser_screenshot_inspections": len(evidence["visual_screenshot_pages"]),
        "screenshots_persisted": 0,
        "actual_model_deserialization": 0,
        "actual_demo_prediction": 0,
        "research_fit_predict_refit": 0,
        "dataset_access": 0,
        "external_api_calls": 0,
        "notes": "Server bound to loopback only; no actual model or application service was invoked.",
    })

    checks = evidence["acceptance_checks"]
    _write_csv(out / "ui_design_acceptance_checks.csv", ["check_id", "category", "status", "mandatory", "blocking", "evidence"], checks)
    summary = {status: sum(check["status"] == status for check in checks) for status in ("PASS", "FAIL", "PENDING")}
    report = {
        "step": "9C",
        "application_name": "BikeFlow AI",
        "decision_confirmation": "outputs/application/ui_design/ui_decision_confirmation.json",
        "technical_acceptance": technical_pass,
        "acceptance_summary": summary,
        "input_handoff": evidence["input_handoff"],
        "environment": evidence["environment"],
        "page_count": len(pages),
        "page_render_checks": len(evidence["app_test_pages"]),
        "navigation_route_checks": len(evidence["browser_route_checks"]),
        "visual_qa": {"screenshot_inspections": len(evidence["visual_screenshot_pages"]), "screenshots_persisted": 0, "responsive_matrix": "PENDING beyond observed browser window"},
        "pytest": evidence["pytest"],
        "old_node_ids_preserved": evidence["old_node_ids_preserved"],
        "pip_check": evidence["pip_check"],
        "sha256_protection": evidence["sha256_protection"],
        "execution_counters": {
            "actual_model_deserialization": 0,
            "actual_demo_prediction": 0,
            "research_fit": 0,
            "research_predict": 0,
            "research_refit": 0,
            "dataset_access": 0,
            "external_api_calls": 0,
        },
        "known_limitations": [
            "The application pages are shells; data, charts, model evaluation, and interactive prediction remain for later steps.",
            "Exact desktop/laptop/tablet/mobile viewport matrix was not separately exercised.",
            "Browser screenshots were inspected but could not be persisted as project image files with the available browser-control interface.",
            "Four non-blocking provenance limitations from 9B.3 remain unchanged.",
        ],
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    _write_json(out / "ui_design_report.json", report)

    handoff = {
        "step": "9D",
        "application_shell_implemented": technical_pass,
        "streamlit_entry_point_verified": evidence["startup_verified"],
        "ui_design_system_implemented": evidence["theme_verified"],
        "sidebar_navigation_implemented": evidence["navigation_verified"],
        "seven_page_shells_implemented": evidence["seven_pages_verified"],
        "navigation_verified": evidence["navigation_verified"],
        "reusable_ui_components_implemented": evidence["components_verified"],
        "session_state_implemented": evidence["session_state_verified"],
        "application_startup_verified": evidence["startup_verified"],
        "ui_shell_technical_acceptance": technical_pass,
        "ready_for_dashboard_and_data_analytics_preparation": technical_pass,
        "dashboard_full_integration_complete": False,
        "dataset_full_integration_complete": False,
        "data_analytics_full_integration_complete": False,
        "model_evaluation_full_integration_complete": False,
        "interactive_prediction_implemented": False,
        "future_scenarios_implemented": False,
        "bike_operations_implemented": False,
        "actual_model_loading_authorized": False,
        "actual_demo_prediction_authorized": False,
        "research_dataset_access_authorized": False,
        "academic_acceptance": False,
        "operational_readiness": False,
        "visual_qa": report["visual_qa"],
        "inherited_nonblocking_provenance_pending": evidence["inherited_pending"],
    }
    _write_json(out / "step9d_handoff.json", handoff)

    manifest_path = out / "ui_artifact_manifest.csv"
    manifest_rows = []
    for path in sorted(out.iterdir()):
        if path.is_file() and path != manifest_path:
            manifest_rows.append({"relative_path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256(path), "artifact_type": path.suffix.lstrip(".")})
    _write_csv(manifest_path, ["relative_path", "size_bytes", "sha256", "artifact_type"], manifest_rows)
    return {"technical_acceptance": technical_pass, "summary": summary, "manifest_entries": len(manifest_rows), "report": report, "handoff": handoff}
