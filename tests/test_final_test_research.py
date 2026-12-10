"""Synthetic-only safety and regression tests for the 7G.4 Test runner."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import final_test_research as research


def _context(tmp_path=None):
    methods = []
    for i, method in enumerate(research.METHODS):
        model_path = f"models/{method}.joblib"
        methods.append({"method_id": method, "model_path": model_path, "model_sha256": f"{i+1:064x}", "configuration_fingerprint": f"{i+11:064x}"})
    return {
        "dataset_fingerprint": "a" * 64,
        "configuration_fingerprint": "b" * 64,
        "feature_schema_fingerprint": "c" * 64,
        "preprocessing_fingerprint": "d" * 64,
        "refit_authorization_fingerprint": "e" * 64,
        "models": methods,
    }


def _metadata(n=2):
    times = pd.date_range(research.TEST_START, periods=n, freq="h")
    return pd.DataFrame({
        "row_identifier": np.arange(100, 100+n), "timestamp": times,
        "forecast_origin": times.normalize(), "forecast_hour_index": times.hour.to_numpy(dtype=np.int64),
    })


class _Predictor:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return np.full(len(X), self.value, dtype=float)


def _raw_frame(n=2):
    return pd.DataFrame({
        "season": [1] * n, "mnth": [8] * n, "hr": list(range(n)),
        "holiday": [0] * n, "weekday": [2] * n, "workingday": [1] * n,
        "weathersit": [1] * n, "temp": [.4] * n, "atemp": [.4] * n,
        "hum": [.5] * n, "windspeed": [.1] * n,
    }, columns=research.RAW_COLUMNS)


def test_authorization_is_fingerprinted_and_bounded_to_four_predicts_zero_fits():
    context = _context()
    auth = research.create_test_authorization(context)
    research.validate_test_authorization(auth, context)
    assert auth["max_research_predict_calls"] == 4
    assert auth["max_research_fit_calls"] == 0
    assert auth["retry_authorized"] is False
    assert auth["academic_acceptance"] is False


@pytest.mark.parametrize("field,value", [
    ("max_research_predict_calls", 5),
    ("max_research_fit_calls", 1),
    ("retry_authorized", True),
    ("test_evaluation_authorized", False),
])
def test_authorization_rejects_scope_changes_even_when_resigned(field, value):
    context = _context()
    auth = research.create_test_authorization(context)
    auth[field] = value
    payload = {k: v for k, v in auth.items() if k != "authorization_fingerprint"}
    auth["authorization_fingerprint"] = research.canonical_fingerprint(payload)
    with pytest.raises(PermissionError):
        research.validate_test_authorization(auth, context)


def test_test_loader_only_materializes_features_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "TEST_ROWS", 2)
    monkeypatch.setattr(research, "TEST_START", pd.Timestamp("2012-08-08 00:00"))
    monkeypatch.setattr(research, "TEST_END", pd.Timestamp("2012-08-08 01:00"))
    monkeypatch.setattr(research, "TEST_SKIPROWS", range(1, 3))
    path = tmp_path / "small.csv"
    frame = pd.concat([_raw_frame(), _raw_frame()], ignore_index=True)
    frame.insert(0, "timestamp", ["2012-08-07 22:00", "2012-08-07 23:00", "2012-08-08 00:00", "2012-08-08 01:00"])
    frame.insert(0, "instant", [98, 99, 100, 101])
    frame["cnt"] = ["not-read", "not-read", "TARGET MUST NOT PARSE", "TARGET MUST NOT PARSE"]
    frame["casual"] = ["blocked"] * 4
    frame.to_csv(path, index=False)
    context = _context(); context["dataset_fingerprint"] = research.sha256_file(path)
    auth = research.create_test_authorization(context)
    calls = []
    original = pd.read_csv

    def spy(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    X, metadata, audit = research.load_test_features(path, context=context, auth=auth)
    assert tuple(X.columns) == tuple(research.RAW_COLUMNS)
    assert len(X) == len(metadata) == 2
    assert audit["test_target_accessed"] is False
    assert "cnt" not in audit["usecols"] and "casual" not in audit["usecols"]
    parse_call = next(c for c in calls if c.get("nrows") == 2)
    assert set(parse_call["usecols"]) == set(research.FEATURE_USECOLS)


def test_test_loader_rejects_missing_authorization_before_parse(tmp_path, monkeypatch):
    context = _context()
    auth = research.create_test_authorization(context)
    auth["authorization_fingerprint"] = "0" * 64
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("dataset parsed before auth validation"))
    with pytest.raises(PermissionError):
        research.load_test_features(tmp_path / "missing.csv", context=context, auth=auth)


def test_freeze_rejects_actual_columns_and_inconsistent_clipping(monkeypatch):
    monkeypatch.setattr(research, "TEST_ROWS", 2)
    context = _context(); auth = research.create_test_authorization(context); meta = _metadata()
    rows = []
    for method in research.METHODS:
        raw = np.array([1.25, -2.0]); clipped = np.maximum(raw, 0)
        rows.append(pd.DataFrame({"method_id": method, "row_identifier": meta.row_identifier,
            "timestamp": meta.timestamp, "forecast_origin": meta.forecast_origin,
            "forecast_hour_index": meta.forecast_hour_index, "raw_prediction": raw,
            "clipped_prediction": clipped, "clipping_applied": raw != clipped}))
    bundle = pd.concat(rows, ignore_index=True)
    research.validate_prediction_freeze(bundle, meta, auth)
    bad_target = bundle.assign(actual=0)
    with pytest.raises(ValueError, match="actual/target"):
        research.validate_prediction_freeze(bad_target, meta, auth)
    bad_clip = bundle.copy(); bad_clip.loc[0, "clipped_prediction"] = 12
    with pytest.raises(ValueError, match="Clipping"):
        research.validate_prediction_freeze(bad_clip, meta, auth)


def test_frozen_prediction_bundle_requires_full_method_identity_coverage():
    context = _context(); auth = research.create_test_authorization(context); meta = _metadata()
    raw = np.array([1.0, 2.0]); pieces=[]
    for method in research.METHODS:
        pieces.append(pd.DataFrame({"method_id":method,"row_identifier":meta.row_identifier,
            "timestamp":meta.timestamp,"forecast_origin":meta.forecast_origin,
            "forecast_hour_index":meta.forecast_hour_index,"raw_prediction":raw,
            "clipped_prediction":raw,"clipping_applied":[False,False]}))
    bundle=pd.concat(pieces,ignore_index=True)
    with pytest.raises(ValueError):
        research.validate_prediction_freeze(bundle.iloc[1:],meta,auth)


def test_prediction_run_calls_each_synthetic_predictor_once_and_freezes_without_target(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "ROOT", tmp_path)
    monkeypatch.setattr(research, "OUT", tmp_path / "outputs/test")
    monkeypatch.setattr(research, "TEST_ROWS", 2)
    context = _context()
    for item in context["models"]:
        path=tmp_path/item["model_path"]; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(item["method_id"].encode())
        item["model_sha256"]=research.sha256_file(path)
    auth=research.create_test_authorization(context)
    X=_raw_frame(); meta=_metadata()
    models={m:_Predictor(i+1) for i,m in enumerate(research.METHODS)}
    # Fallback diagnostics read fitted profile state for the two grouped baselines.
    models["hourly_mean"].hour_mean_={0:1.0,1:1.0}
    models["hour_workingday_mean"].group_mean_={(0,1):1.0,(1,1):1.0}
    models["hour_workingday_mean"].hour_mean_={0:1.0,1:1.0}
    monkeypatch.setattr(research,"_model_state_digest",lambda model,method:"state-unchanged")
    monkeypatch.setattr(research,"_test_preprocessing_diagnostics",lambda model,X:{"method_id":"random_forest_reference","scope":"synthetic_transform_only","input_rows":len(X)})
    audit={"test_membership_fingerprint":research._membership_fingerprint(meta),"test_target_accessed":False}
    research.OUT.mkdir(parents=True)
    research._log_write({"step":"7G.4","authorization_fingerprint":auth["authorization_fingerprint"],"physical_research_fit_calls":0,"physical_research_predict_calls":0,"logical_prediction_operations":0,"failed_attempts":0,"completed_prediction_checkpoints":0,"attempts":[],"test_target_accessed":False,"test_metadata_audit":audit})
    bundle, checkpoints, state=research.run_predictions(X,meta,context=context,auth=auth,models=models,model_states_before={m:"state-unchanged" for m in research.METHODS})
    assert len(bundle)==2*4 and len(checkpoints)==4
    assert all(model.calls==1 for model in models.values())
    assert not ({"actual","cnt"}&set(bundle.columns))
    assert state["freeze"]["status"]=="FROZEN"
    assert state["log"]["test_target_accessed"] is False


def test_attempted_predict_cannot_be_retried_without_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "ROOT", tmp_path)
    monkeypatch.setattr(research, "OUT", tmp_path / "outputs/test")
    monkeypatch.setattr(research, "TEST_ROWS", 2)
    context=_context()
    for item in context["models"]:
        p=tmp_path/item["model_path"];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(item["method_id"].encode());item["model_sha256"]=research.sha256_file(p)
    auth=research.create_test_authorization(context); meta=_metadata(); X=_raw_frame()
    models={m:_Predictor(1) for m in research.METHODS}
    models["hourly_mean"].hour_mean_={0:1,1:1};models["hour_workingday_mean"].group_mean_={(0,1):1,(1,1):1};models["hour_workingday_mean"].hour_mean_={0:1,1:1}
    research.OUT.mkdir(parents=True)
    research._log_write({"step":"7G.4","authorization_fingerprint":auth["authorization_fingerprint"],"physical_research_fit_calls":0,"physical_research_predict_calls":1,"logical_prediction_operations":1,"failed_attempts":1,"completed_prediction_checkpoints":0,"attempts":[{"method_id":"global_mean","operation":"predict","status":"FAILED"}],"test_target_accessed":False,"test_metadata_audit":{"test_membership_fingerprint":research._membership_fingerprint(meta)}})
    monkeypatch.setattr(research,"_model_state_digest",lambda model,method:"state")
    monkeypatch.setattr(research,"_test_preprocessing_diagnostics",lambda model,X:{"method_id":"random_forest_reference"})
    with pytest.raises(RuntimeError,match="No retry authorized"):
        research.run_predictions(X,meta,context=context,auth=auth,models=models,model_states_before={m:"state" for m in research.METHODS})
    assert all(model.calls==0 for model in models.values())


def test_target_loader_rejects_access_before_prediction_freeze(tmp_path, monkeypatch):
    context=_context();auth=research.create_test_authorization(context);meta=_metadata()
    monkeypatch.setattr(pd,"read_csv",lambda *a,**kw:pytest.fail("target loader parsed before freeze gate"))
    with pytest.raises(PermissionError,match="freeze"):
        research.load_test_targets(tmp_path/"dataset.csv",context=context,auth=auth,freeze={"status":"INCOMPLETE"},expected_metadata=meta)


def test_metrics_align_by_row_identity_and_return_eight_raw_clipped_rows(monkeypatch):
    monkeypatch.setattr(research, "TEST_ROWS", 2)
    context=_context();auth=research.create_test_authorization(context);meta=_metadata()
    pieces=[]
    for i,method in enumerate(research.METHODS):
        raw=np.array([-1.0,10.0+i]);clip=np.maximum(raw,0)
        pieces.append(pd.DataFrame({"method_id":method,"row_identifier":meta.row_identifier,
            "timestamp":meta.timestamp,"forecast_origin":meta.forecast_origin,
            "forecast_hour_index":meta.forecast_hour_index,"raw_prediction":raw,
            "clipped_prediction":clip,"clipping_applied":raw!=clip}))
    bundle=pd.concat(pieces,ignore_index=True)
    actual=pd.DataFrame({"row_identifier":meta.row_identifier,"timestamp":meta.timestamp,"actual":[0.0,10.0]})
    metrics,records,comparison,success=research.evaluate_predictions(bundle,actual,meta)
    assert len(metrics)==8 and len(records)==8
    assert len(comparison)==len(success)==4
    assert metrics.query("method_id == 'global_mean' and prediction_type == 'clipped'").iloc[0].mae==0
    altered=actual.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError,match="identity"):
        research.evaluate_predictions(bundle,altered,meta)


def test_twenty_percent_rule_and_zero_reference_behavior():
    result=research.assess_success_criterion(100.0,80.0)
    assert result["target_mae"]==80.0 and result["criterion_met"] is True
    assert research.assess_success_criterion(100.0,80.01)["criterion_met"] is False
    assert research.assess_success_criterion(0.0,0.0)["criterion_met"] is None


def test_cli_default_is_preflight_only_and_has_no_fit_route():
    source=(research.ROOT/"src/final_test_research.py").read_text(encoding="utf-8")
    assert 'if __name__=="__main__":' in source
    assert "estimator.fit(" not in source
    assert "model.fit(" not in source
    assert "--run-test" in source and "--resume" in source


def test_strict_json_rejects_nan_and_infinity():
    with pytest.raises(ValueError):
        research._strict_json_bytes({"metric": float("nan")})
    with pytest.raises(ValueError):
        research._strict_json_bytes({"metric": float("inf")})

