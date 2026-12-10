"""Fail-closed application authorization backed by scoped confirmations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from bikeflow_app.contracts.contract_loader import (
    AUTHORIZATION_CONTRACT_PATH,
    CANONICAL_CONTRACT_PATH,
    RECONCILED_HANDOFF_PATH,
    strict_json_load,
)
from bikeflow_app.exceptions import AuthorizationDenied


AUTHORIZATION_RECORD_PATH = Path(
    "outputs/application/model_service/loading/model_loading_authorization_confirmation.json"
)
MODEL_LOADING_ATTEMPT_PATH = Path(
    "outputs/application/model_service/loading/model_loading_attempt_ledger.json"
)
MODEL_RELOAD_AUTHORIZATION_9B3 = Path(
    "outputs/application/model_service/demo/model_reload_authorization_confirmation.json"
)
PREDICTION_AUTHORIZATION_9B3 = Path(
    "outputs/application/model_service/demo/demo_prediction_authorization_confirmation.json"
)
MODEL_RELOAD_LEDGER_9B3 = Path(
    "outputs/application/model_service/demo/model_reload_attempt_ledger.json"
)
PREDICTION_ATTEMPTS_DIR_9B3 = Path(
    "outputs/application/model_service/demo/prediction_attempts"
)
ALLOWED_CAPABILITIES = {"model_loading", "demo_prediction"}
NEVER_GRANTED_CAPABILITIES = {"research_fit", "research_predict", "dataset_access"}


class AuthorizationGuard:
    """Read fixed trusted records; caller booleans cannot grant capabilities.

    Default behavior preserves the one-time 9B.2 scope. Step 9B.3 must opt in
    explicitly and uses separate confirmations and consumption ledgers.
    """

    def __init__(self, workspace_root: Path, *, step_scope: str = "9B.2"):
        if step_scope not in {"9B.2", "9B.3"}:
            raise ValueError("Unsupported Model Service authorization scope.")
        self.root = workspace_root.resolve()
        self.step_scope = step_scope

    def _record_for(self, capability: str) -> dict[str, Any]:
        if self.step_scope == "9B.3":
            record_path = (MODEL_RELOAD_AUTHORIZATION_9B3 if capability == "model_loading"
                           else PREDICTION_AUTHORIZATION_9B3)
        else:
            record_path = AUTHORIZATION_RECORD_PATH
        path = self.root / record_path
        if not path.is_file():
            raise AuthorizationDenied("Chưa có confirmation record đúng phạm vi cho Model Service.")
        record = strict_json_load(path)
        if not isinstance(record, dict):
            raise AuthorizationDenied("Authorization record phải là JSON object.")
        return record

    def _common_record_matches(self, record: dict[str, Any], capability: str) -> bool:
        try:
            canonical = strict_json_load(self.root / CANONICAL_CONTRACT_PATH)
            base_authorization = strict_json_load(self.root / AUTHORIZATION_CONTRACT_PATH)
            handoff = strict_json_load(self.root / RECONCILED_HANDOFF_PATH)
            model = canonical["model"]
            grants = record.get("grants", {})
            return bool(
                record.get("record_type") == "model_service_authorization"
                and record.get("confirmation_source") == "explicit_user_or_group_confirmation"
                and isinstance(record.get("confirmation_reference"), str)
                and bool(record["confirmation_reference"].strip())
                and record.get("model_id") == model.get("method_id")
                and record.get("configuration_fingerprint") == model.get("configuration_fingerprint")
                and record.get("artifact_sha256") == model.get("artifact_sha256")
                and record.get("research_fit_authorized") is False
                and record.get("research_predict_authorized") is False
                and record.get("refit_authorized") is False
                and record.get("dataset_access_authorized") is False
                and record.get("other_model_loading_authorized") is False
                and grants.get(capability) is True
                and base_authorization.get("research_fit_authorized") is False
                and base_authorization.get("research_predict_authorized") is False
                and base_authorization.get("research_dataset_access_authorized") is False
                and handoff.get("academic_acceptance") is False
                and handoff.get("operational_readiness") is False
            )
        except Exception:
            return False

    def is_authorized(self, capability: str) -> bool:
        if capability in NEVER_GRANTED_CAPABILITIES or capability not in ALLOWED_CAPABILITIES:
            return False
        try:
            record = self._record_for(capability)
        except Exception:
            return False
        if not self._common_record_matches(record, capability):
            return False

        if self.step_scope == "9B.2":
            return bool(
                record.get("step_scope") == "9B.2"
                and record.get("scope") == "step9b2_single_runtime_inspection"
                and record.get("max_deserialization_attempts") == 1
                and record.get("research_fit_authorized") is False
                and record.get("research_predict_authorized") is False
                and record.get("refit_authorized") is False
                and record.get("dataset_access_authorized") is False
                and record.get("other_model_loading_authorized") is False
                and record.get("grants", {}).get("demo_prediction") is False
                and not (self.root / MODEL_LOADING_ATTEMPT_PATH).exists()
            )

        if (record.get("step_scope") != "9B.3"
                or record.get("scope") != "one_reload_and_two_demo_predictions"
                or record.get("max_deserialization_attempts") != 1
                or record.get("max_demo_predict_calls") != 2
                or record.get("max_demo_prediction_rows") != 25):
            return False
        if capability == "model_loading":
            return not (self.root / MODEL_RELOAD_LEDGER_9B3).exists()
        attempts = self.root / PREDICTION_ATTEMPTS_DIR_9B3
        return len(list(attempts.glob("attempt_*.json"))) < 2 if attempts.exists() else True

    def _consume(self, path: Path, record: dict[str, Any]) -> Path:
        absolute = self.root / path
        absolute.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
        try:
            descriptor = os.open(absolute, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise AuthorizationDenied("Authorization one-time/limited-use đã được tiêu thụ.") from exc
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        return absolute

    def consume_model_loading_attempt(self, *, model_sha256: str, configuration_fingerprint: str) -> Path:
        """Atomically consume one authorized load before deserialization."""
        self.require("model_loading")
        if self.step_scope == "9B.2":
            path = MODEL_LOADING_ATTEMPT_PATH
            record = {
                "step": "9B.2", "status": "started", "model_id": "random_forest_reference",
                "model_sha256": model_sha256, "configuration_fingerprint": configuration_fingerprint,
                "max_deserialization_attempts": 1, "attempt_number": 1, "automatic_retry": False,
            }
        else:
            path = MODEL_RELOAD_LEDGER_9B3
            record = {
                "step": "9B.3", "status": "started", "model_id": "random_forest_reference",
                "model_sha256": model_sha256, "configuration_fingerprint": configuration_fingerprint,
                "max_deserialization_attempts": 1, "attempt_number": 1, "automatic_retry": False,
            }
        return self._consume(path, record)

    def consume_demo_prediction_attempt(self, *, row_count: int, scenario_id: str) -> Path:
        """Consume one of exactly two authorized actual demo pipeline predictions."""
        if self.step_scope != "9B.3":
            raise AuthorizationDenied("Actual demo prediction is not authorized in this execution scope.")
        self.require("demo_prediction")
        existing = sorted((self.root / PREDICTION_ATTEMPTS_DIR_9B3).glob("attempt_*.json"))
        attempt = len(existing) + 1
        if attempt > 2:
            raise AuthorizationDenied("The two 9B.3 demo prediction attempts are already consumed.")
        path = PREDICTION_ATTEMPTS_DIR_9B3 / f"attempt_{attempt:02d}.json"
        record = {
            "step": "9B.3", "status": "started", "attempt_number": attempt,
            "row_count": int(row_count), "scenario_id": str(scenario_id),
            "automatic_retry": False, "prediction_call_authorized": True,
        }
        return self._consume(path, record)

    def require(self, capability: str) -> None:
        if not self.is_authorized(capability):
            label = {"model_loading": "nạp model", "demo_prediction": "demo prediction"}.get(capability, capability)
            raise AuthorizationDenied(f"Chưa có quyền được xác nhận cho {label} trong phạm vi hiện tại.")
