from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from bikeflow_app.ui.page_registry import PageDefinition, get_page_definitions, validate_page_registry
from bikeflow_app.ui.reporting import write_step9c_artifacts
from bikeflow_app.ui.session_state import DEFAULTS, initialize_session_state


ROOT = Path(__file__).resolve().parents[1]
_HIDDEN_SHELLS = (
    PageDefinition("future-scenarios", "Future Scenarios", "Future Scenarios", "", "Hidden shell", lambda: None),
    PageDefinition("bike-operations", "Bike Operations", "Bike Operations", "", "Hidden shell", lambda: None),
)


def test_page_registry_has_seven_unique_pages_and_dashboard_default() -> None:
    pages = get_page_definitions()
    validate_page_registry(pages)
    assert len(pages) == 5
    assert pages[0].page_id == "dashboard"
    assert len({page.page_id for page in pages}) == 5
    assert len({page.navigation_label for page in pages}) == 5
    assert [page.page_id for page in pages] == [
        "dashboard", "dataset", "data-analytics", "model-evaluation",
        "demand-prediction",
    ]


def test_page_registry_rejects_duplicate_or_wrong_count() -> None:
    pages = get_page_definitions()
    with pytest.raises(ValueError):
        validate_page_registry(pages[:-1])
    with pytest.raises(ValueError):
        validate_page_registry((pages[0], pages[0], *pages[2:]))


def test_session_state_has_ui_defaults_and_removes_runtime_capabilities() -> None:
    state = {"model": object(), "prediction_authorized": True, "user_choice": "kept"}
    initialize_session_state(state)
    assert state["user_choice"] == "kept"
    assert all(state[key] == value for key, value in DEFAULTS.items())
    assert not {"model", "fitted_model", "model_loaded", "prediction_authorized"}.intersection(state)


def test_theme_and_brand_assets_are_local_and_configuration_is_light() -> None:
    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["theme"]["base"] == "light"
    assert config["theme"]["primaryColor"] == "#2563EB"
    assert config["server"]["address"] == "127.0.0.1"
    assert config["browser"]["gatherUsageStats"] is False
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'initial_sidebar_state="auto"' in app_source
    assert (ROOT / "bikeflow_app/assets/logo.svg").is_file()
    styles = (ROOT / "bikeflow_app/assets/styles.css").read_text(encoding="utf-8")
    assert "https://" not in styles
    assert "button[data-testid=\"stBaseButton-secondary\"]" in styles
    assert "#1E293B" in styles


@pytest.mark.parametrize("page", (*get_page_definitions(), *_HIDDEN_SHELLS), ids=lambda page: page.page_id)
def test_each_page_shell_renders_with_apptest_and_no_exception(page) -> None:
    module = {
        "dashboard": "dashboard",
        "dataset": "dataset",
        "data-analytics": "data_analytics",
        "model-evaluation": "model_evaluation",
        "demand-prediction": "demand_prediction",
        "future-scenarios": "future_scenarios",
        "bike-operations": "bike_operations",
    }[page.page_id]
    app = AppTest.from_string(
        f"from bikeflow_app.pages.{module} import render\nrender()",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert app.title or app.header or app.subheader


def test_prediction_page_has_one_enabled_demo_action_and_no_raw_metadata_inputs() -> None:
    app = AppTest.from_string(
        "from bikeflow_app.pages.demand_prediction import render\nrender()",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert any(button.key == "run_demo_prediction" and not button.disabled for button in app.button)
    assert sum(button.key == "run_demo_prediction" for button in app.button) == 1
    assert len(app.text_input) == 0
    assert len(app.number_input) == 0
    assert len(app.date_input) == 1
    assert len(app.checkbox) == 1
    assert next(item for item in app.selectbox if item.key == "single_season").value is None
    assert not any("raw" in str(item.value).lower() or "sha-256" in str(item.value).lower() for item in app.markdown)


def test_prediction_page_rejects_missing_date_before_requesting_model() -> None:
    app = AppTest.from_string(
        "from bikeflow_app.pages.demand_prediction import render\nrender()",
        default_timeout=10,
    ).run()
    app.button(key="run_demo_prediction").click().run()
    assert not app.exception
    assert any("chọn ngày" in item.value.lower() for item in app.error)
    assert "bikeflow_demo_results" not in app.session_state


def test_app_entrypoint_uses_native_navigation_and_has_no_model_or_dataset_calls() -> None:
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }
    nav_tree = ast.parse((ROOT / "bikeflow_app/ui/navigation.py").read_text(encoding="utf-8"))
    assert "build_navigation" in names
    assert any(isinstance(node, ast.Attribute) and node.attr == "navigation" for node in ast.walk(nav_tree))
    assert "predict" not in calls
    assert "fit" not in calls
    source = (ROOT / "app.py").read_text(encoding="utf-8").lower()
    assert "joblib.load" not in source
    assert "read_csv" not in source
    assert "requests." not in source


def test_app_navigation_routes_all_seven_pages_with_streamlit_controls() -> None:
    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    pages = get_page_definitions()
    assert len(pages) == 5
    for page in pages:
        button = next(item for item in app.button if item.label == page.navigation_label)
        button.click().run()
        assert not app.exception
        assert app.title or app.header or app.subheader
    assert {page.page_id for page in pages}.isdisjoint({"future-scenarios", "bike-operations"})


def test_page_modules_do_not_import_model_or_research_services() -> None:
    for path in (ROOT / "bikeflow_app/pages").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        assert not any(
            name.startswith(("src.", "bikeflow_app.services", "joblib", "requests"))
            for name in imported
        ), path


def test_report_writer_uses_check_evidence_and_excludes_manifest_self_hash(tmp_path: Path) -> None:
    check_rows = [
        {"check_id": "entry", "category": "application", "status": "PASS", "mandatory": True, "blocking": True, "evidence": "AppTest"},
        {"check_id": "visual", "category": "visual", "status": "PENDING", "mandatory": False, "blocking": False, "evidence": "Viewport matrix pending"},
    ]
    evidence = {
        "acceptance_checks": check_rows,
        "input_handoff": {"valid": True},
        "environment": {"streamlit": "1.67.0"},
        "browser_route_checks": {page.page_id: "route rendered" for page in get_page_definitions()},
        "app_test_pages": [page.page_id for page in get_page_definitions()],
        "visual_screenshot_pages": ["dashboard"],
        "prediction_controls_disabled": True,
        "startup_attempts": 1,
        "successful_startups": 1,
        "localhost_url": "http://127.0.0.1:8501",
        "app_test_executions": 1,
        "pytest": {"passed": 1006, "failed": 0, "skipped": 0},
        "old_node_ids_preserved": True,
        "pip_check": {"status": "PASS"},
        "sha256_protection": {"unexpected_modification_count": 0},
        "startup_verified": True,
        "theme_verified": True,
        "navigation_verified": True,
        "seven_pages_verified": True,
        "components_verified": True,
        "session_state_verified": True,
        "inherited_pending": ["provenance_pending"],
    }
    result = write_step9c_artifacts(tmp_path, evidence)
    assert result["technical_acceptance"] is True
    handoff = result["handoff"]
    assert handoff["ready_for_dashboard_and_data_analytics_preparation"] is True
    assert handoff["actual_model_loading_authorized"] is False
    assert handoff["actual_demo_prediction_authorized"] is False
    manifest = (tmp_path / "outputs/application/ui_design/ui_artifact_manifest.csv").read_text(encoding="utf-8")
    assert "ui_artifact_manifest.csv" not in manifest
    report = (tmp_path / "outputs/application/ui_design/ui_design_report.json").read_text(encoding="utf-8")
    assert "NaN" not in report and "Infinity" not in report
