from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from bikeflow_app.contracts.contract_loader import (
    AUTHORIZATION_CONTRACT_PATH, CANONICAL_CONTRACT_PATH, RECONCILED_HANDOFF_PATH,
    load_canonical_contract,
)
from bikeflow_app.exceptions import ArtifactError, AuthorizationDenied
from bikeflow_app.services.authorization import AuthorizationGuard
from bikeflow_app.services.model_service import ModelService, ModelVerificationReceipt
from bikeflow_app.services.prediction_service import build_output_service
from bikeflow_app.services.runtime_inspection import inspect_fitted_pipeline
from src.cv_feature_engineering import CV_CATEGORICAL_FEATURES, CV_NUMERICAL_FEATURES, CV_BINARY_FEATURES
from src.cv_preprocessing_pipeline import create_cv_tree_preprocessing_pipeline

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def test_step_scoped_authorization_is_one_time_and_prediction_stays_denied(tmp_path):
    for rel in (CANONICAL_CONTRACT_PATH, AUTHORIZATION_CONTRACT_PATH, RECONCILED_HANDOFF_PATH):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    canonical = json.loads((tmp_path / CANONICAL_CONTRACT_PATH).read_text(encoding="utf-8"))
    model = canonical["model"]
    confirmation = {
        "record_type": "model_service_authorization",
        "confirmation_source": "explicit_user_or_group_confirmation",
        "confirmation_reference": "synthetic test confirmation",
        "model_id": model["method_id"], "artifact_sha256": model["artifact_sha256"],
        "configuration_fingerprint": model["configuration_fingerprint"],
        "step_scope": "9B.2", "scope": "step9b2_single_runtime_inspection",
        "max_deserialization_attempts": 1,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "refit_authorized": False, "dataset_access_authorized": False,
        "other_model_loading_authorized": False,
        "grants": {"model_loading": True, "demo_prediction": False},
    }
    _write(tmp_path / "outputs/application/model_service/loading/model_loading_authorization_confirmation.json", confirmation)
    guard = AuthorizationGuard(tmp_path)
    assert guard.is_authorized("model_loading") is True
    assert guard.is_authorized("demo_prediction") is False
    guard.consume_model_loading_attempt(model_sha256=model["artifact_sha256"],
                                       configuration_fingerprint=model["configuration_fingerprint"])
    assert guard.is_authorized("model_loading") is False
    with pytest.raises(AuthorizationDenied):
        guard.consume_model_loading_attempt(model_sha256=model["artifact_sha256"],
                                            configuration_fingerprint=model["configuration_fingerprint"])


class _OneShotAuthorization:
    def __init__(self, root): self.consumed = False; self.root = root
    def require(self, capability):
        if capability != "model_loading" or self.consumed:
            raise AuthorizationDenied("denied/consumed")
    def consume_model_loading_attempt(self, **_kwargs):
        self.require("model_loading")
        self.consumed = True
        p=self.root/"outputs/application/model_service/loading/model_loading_attempt_ledger.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps({"status":"started"}),encoding="utf-8")


class _SyntheticVerifier:
    def __init__(self, tmp_path, payload=b"safe synthetic bytes"):
        self.payload = payload
        self.receipt = ModelVerificationReceipt("random_forest_reference", "model.bin", tmp_path / "model.bin",
            len(payload), "a"*64, "b"*64, "c"*64, "d"*64, {}, False)
    def verify(self): return self.receipt
    def read_verified_bytes(self, _receipt): return self.payload


class _BytesLoader:
    def __init__(self, fail=False): self.calls=0; self.payload=None; self.fail=fail
    def load(self, source):
        self.calls += 1
        self.payload = source.read()
        if self.fail: raise RuntimeError("synthetic loader failure")
        return {"synthetic": True}


def test_model_service_loads_the_exact_verified_bytes_once(tmp_path):
    auth = _OneShotAuthorization(tmp_path); verifier = _SyntheticVerifier(tmp_path); loader = _BytesLoader()
    service = ModelService(tmp_path, authorization=auth, verifier=verifier, loader=loader)
    receipt = service.load_verified_model()
    assert receipt.deserialized is False  # receipt remains a byte-verification receipt
    assert loader.payload == verifier.payload
    assert service.actual_deserialization_attempts == 1
    assert service.actual_deserialization_successes == 1
    assert service.actual_deserialization_failures == 0
    assert service.load_verified_model() == receipt
    assert loader.calls == 1


def test_model_service_consumes_permission_before_failed_loader_and_never_retries(tmp_path):
    auth = _OneShotAuthorization(tmp_path); verifier = _SyntheticVerifier(tmp_path); loader = _BytesLoader(fail=True)
    service = ModelService(tmp_path, authorization=auth, verifier=verifier, loader=loader)
    with pytest.raises(RuntimeError, match="synthetic"):
        service.load_verified_model()
    with pytest.raises(AuthorizationDenied):
        service.load_verified_model()
    assert loader.calls == 1
    assert service.actual_deserialization_attempts == 1
    assert service.actual_deserialization_failures == 1


def _synthetic_inspection_fixture():
    contract = load_canonical_contract(ROOT)
    raw = []
    for month in range(1, 13):
        season = ((month - 1) // 3) + 1
        for workingday in (0, 1):
            for hour in range(24):
                row = {"season": season, "mnth": month, "hr": hour, "holiday": int(hour == 0),
                       "weekday": (month + hour) % 7, "workingday": workingday,
                       "weathersit": ((month + hour) % 4) + 1,
                       "temp": (month % 10) / 10, "atemp": ((month + 1) % 10) / 10,
                       "hum": ((hour + 1) % 10) / 10, "windspeed": ((hour + 2) % 10) / 10}
                raw.append(row)
    X = pd.DataFrame(raw, columns=contract["input_schema"]["required_order"])
    y = pd.Series(np.arange(len(X), dtype=float) % 101, index=X.index)
    from sklearn.pipeline import Pipeline
    model = Pipeline([("preprocessing", create_cv_tree_preprocessing_pipeline()),
                      ("regressor", RandomForestRegressor(n_estimators=4, random_state=42))])
    model.fit(X, y)  # synthetic fixture only; not a research estimator or dataset
    pre = model.named_steps["preprocessing"]
    ct = pre.named_steps["preprocessor"]
    names = [str(x) for x in ct.get_feature_names_out()]
    enc = ct.named_transformers_["categorical"]
    cat_names = list(enc.get_feature_names_out(CV_CATEGORICAL_FEATURES))
    catsrc=[]
    for name in cat_names:
        matches=[f for f in CV_CATEGORICAL_FEATURES if name == f or name.startswith(f+"_")]
        catsrc.append(max(matches,key=len))
    sources=catsrc+list(CV_NUMERICAL_FEATURES)+list(CV_BINARY_FEATURES)
    importance=model.named_steps["regressor"].feature_importances_
    parent={feature:0.0 for feature in contract["feature_engineering_schema"]["ordered_features"]}
    for feature,value in zip(sources,importance): parent[feature]+=float(value)
    categories={str(k):[str(x) for x in v] for k,v in zip(enc.feature_names_in_,enc.categories_)}
    lock={"estimator_configuration":{"estimator":"RandomForestRegressor","n_estimators":4,
        "criterion":"squared_error","max_depth":None,"min_samples_split":2,"min_samples_leaf":1,
        "max_features":1.0,"bootstrap":True,"random_state":42,"n_jobs":None}}
    sidecar={"fitted_state":{"encoder_categories":categories}}
    result=inspect_fitted_pipeline(model,canonical_contract=contract,configuration_lock=lock,
        model_sidecar=sidecar,transformed_feature_names=names,transformed_source_features=sources,
        transformed_importance=importance.tolist(),parent_importance=parent)
    return result


def test_runtime_inspection_reads_synthetic_fitted_attributes_and_schema_only():
    result=_synthetic_inspection_fixture()
    assert result["raw_feature_count"] == 11
    assert result["parent_feature_count"] == 18
    assert result["transformed_feature_count"] == 114
    assert result["tree_diagnostics"]["tree_count"] == 4
    assert result["feature_importance"]["max_absolute_difference_from_saved"] == 0
    assert result["predict_called"] is False and result["transform_called"] is False


def test_runtime_inspection_uses_dynamic_tree_count_for_synthetic_fixture():
    result=_synthetic_inspection_fixture()
    assert result["configuration"]["n_estimators"] == 4
