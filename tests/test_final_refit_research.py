"""Synthetic regression checks for the authorized 7G.3 refit runner."""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest
from sklearn.base import clone

from src import final_refit_research as refit


def tiny_preflight():
    return {
        "lock": {"configuration_fingerprint": "a" * 64, "feature_schema_fingerprint": "b" * 64},
        "preprocessing": {"fingerprint": "c" * 64},
        "dataset_sha256": "d" * 64,
    }


def test_selection_flag_false_is_classified_as_synthetic_scope_only():
    result = refit.classify_selection_state(
        {"final_model_selected": True, "locked_method_id": "random_forest_reference"},
        {"scope": "synthetic_only", "final_model_selected": False},
        {"final_model_selected": False},
        {"selected_method_id": "random_forest_reference"},
    )
    assert result["classification"] == "B_SYNTHETIC_SCOPE_LOCAL_STATE"
    assert result["research_state"] == "selected_and_locked"


def test_selection_state_conflict_is_not_reconciled_by_overwriting_flags():
    with pytest.raises(ValueError):
        refit.classify_selection_state(
            {"final_model_selected": False, "locked_method_id": "random_forest_reference"},
            {"scope": "synthetic_only", "final_model_selected": False},
            {"final_model_selected": False},
            {"selected_method_id": "random_forest_reference"},
        )


def test_authorization_is_bounded_to_four_fits_and_zero_predictions():
    preflight = tiny_preflight()
    protocol = refit.build_confirmed_protocol(preflight)
    authorization = refit.build_authorization(protocol, preflight)
    refit.validate_authorization(authorization, protocol, preflight)
    assert authorization["max_research_fit_calls"] == 4
    assert authorization["max_research_predict_calls"] == 0
    assert authorization["test_evaluation_authorized"] is False
    assert authorization["academic_acceptance"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_research_fit_calls", 5),
        ("max_research_predict_calls", 1),
        ("test_evaluation_authorized", True),
        ("retry_authorized", True),
    ],
)
def test_authorization_rejects_expanded_scope_even_when_resigned(field, value):
    preflight = tiny_preflight()
    protocol = refit.build_confirmed_protocol(preflight)
    authorization = refit.build_authorization(protocol, preflight)
    authorization[field] = value
    payload = {k: v for k, v in authorization.items() if k != "authorization_fingerprint"}
    authorization["authorization_fingerprint"] = refit.canonical_fingerprint(payload)
    with pytest.raises(PermissionError):
        refit.validate_authorization(authorization, protocol, preflight)


def test_scoped_parser_uses_only_prefix_rows_and_allowed_columns(tmp_path, monkeypatch):
    path = tmp_path / "development.csv"
    rows = pd.DataFrame(
        [
            {"instant": 1, "timestamp": "2011-01-01 00:00:00", "season": 1, "mnth": 1, "hr": 0, "holiday": 0, "weekday": 0, "workingday": 0, "weathersit": 1, "temp": .1, "atemp": .1, "hum": .5, "windspeed": .1, "cnt": 2, "casual": "blocked", "registered": "blocked"},
            {"instant": 2, "timestamp": "2011-01-01 01:00:00", "season": 1, "mnth": 1, "hr": 1, "holiday": 0, "weekday": 0, "workingday": 0, "weathersit": 1, "temp": .1, "atemp": .1, "hum": .5, "windspeed": .1, "cnt": 3, "casual": "blocked", "registered": "blocked"},
            {"instant": 999, "timestamp": "not-a-timestamp", "season": "not-dev", "mnth": "not-dev", "hr": "not-dev", "holiday": "not-dev", "weekday": "not-dev", "workingday": "not-dev", "weathersit": "not-dev", "temp": "not-dev", "atemp": "not-dev", "hum": "not-dev", "windspeed": "not-dev", "cnt": "not-dev", "casual": "blocked", "registered": "blocked"},
        ]
    )
    rows.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    original = pd.read_csv
    calls = []

    def observed_read_csv(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", observed_read_csv)
    frame, timestamps = refit.read_scoped_development_frame(
        path,
        expected_sha256=digest,
        expected_rows=2,
        start=pd.Timestamp("2011-01-01 00:00"),
        end=pd.Timestamp("2011-01-01 01:00"),
    )
    assert len(frame) == 2
    assert timestamps.iloc[-1] == pd.Timestamp("2011-01-01 01:00")
    parse_call = next(call for call in calls if call.get("nrows") == 2)
    assert set(parse_call["usecols"]) == set(refit.ALLOWED_COLUMNS)
    assert "casual" not in parse_call["usecols"] and "registered" not in parse_call["usecols"]


def test_scoped_parser_rejects_fingerprint_before_csv_parse(tmp_path, monkeypatch):
    path = tmp_path / "bad.csv"
    path.write_text("header\nvalue\n", encoding="utf-8")
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("CSV parsed before fingerprint check"))
    with pytest.raises(ValueError, match="fingerprint"):
        refit.read_scoped_development_frame(
            path, expected_sha256="0" * 64, expected_rows=1,
            start=pd.Timestamp("2011-01-01"), end=pd.Timestamp("2011-01-01"),
        )


def test_final_random_forest_factory_is_unfitted_cloneable_and_locked():
    context = {
        "configuration": {"bootstrap": True, "criterion": "squared_error", "max_depth": None, "max_features": 1.0, "min_samples_leaf": 1, "min_samples_split": 2, "n_estimators": 100, "n_jobs": 2, "random_state": 42},
        "configuration_fingerprint": "f" * 64,
    }
    model = refit.build_final_random_forest_pipeline(context)
    cloned = clone(model)
    assert cloned is not model
    assert cloned.named_steps["regressor"].get_params(deep=False)["n_estimators"] == 100
    assert not hasattr(cloned.named_steps["regressor"], "estimators_")


def test_random_forest_development_diagnostics_work_on_synthetic_fixture_without_prediction():
    from src.final_evaluation_synthetic import make_synthetic_provider

    X, y, _ = make_synthetic_provider().development()
    model = refit.build_final_random_forest_pipeline({
        "configuration": {"bootstrap": True, "criterion": "squared_error", "max_depth": None, "max_features": 1.0, "min_samples_leaf": 1, "min_samples_split": 2, "n_estimators": 100, "n_jobs": 2, "random_state": 42},
        "configuration_fingerprint": "f" * 64,
    })
    model.fit(X, y)
    diagnostics, feature_rows, tree_rows = refit._rf_diagnostics(model, X)
    assert diagnostics["n_estimators_fitted"] == 100
    assert diagnostics["matrix_finite"] is True
    assert len(feature_rows) == diagnostics["transformed_feature_count"]
    assert len(tree_rows) == 100
    assert abs(diagnostics["feature_importance_sum"] - 1.0) < 1e-12


def test_import_and_default_entrypoint_have_no_research_execution():
    source = refit.__file__
    text = open(source, encoding="utf-8").read()
    assert "if __name__ == \"__main__\":" in text
    assert "fitted_estimator.predict" not in text
    assert "test_target_accessed\": False" in text


def test_metadata_manifest_refresh_hashes_final_report_without_model_execution(tmp_path, monkeypatch):
    import csv

    monkeypatch.setattr(refit, "OUT", tmp_path)
    monkeypatch.setattr(refit, "verify_completed_checkpoints", lambda: {"status": "PASS"})
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "one.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_refit_report.json").write_text(json.dumps({
        "step": "7G.3",
        "research_execution_accounting": {"physical_research_fit_calls": 4},
    }), encoding="utf-8")

    rows = refit.refresh_reporting_manifest(verification_results={"pytest": "synthetic"})

    manifest_path = tmp_path / "final_refit_artifact_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    report_row = next(row for row in manifest if row["relative_path"].endswith("final_refit_report.json"))
    assert rows == len(manifest) == 2
    assert report_row["sha256"] == refit.sha256_file(tmp_path / "final_refit_report.json")
    assert json.loads((tmp_path / "final_refit_report.json").read_text(encoding="utf-8"))["artifact_inventory"]["manifest_rows_excluding_manifest_self"] == 2
