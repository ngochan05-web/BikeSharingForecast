"""Narrow, workspace-local authorization for the explicitly enabled demo app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bikeflow_app.contracts.contract_loader import CANONICAL_CONTRACT_PATH, strict_json_load
from bikeflow_app.exceptions import AuthorizationDenied


LOCAL_DEMO_POLICY_PATH = Path("outputs/application/demand_prediction/local_demo_policy.json")


class LocalDemoAuthorization:
    """Allow only the locked model's local demo load and user-requested predictions.

    This policy is deliberately separate from consumed 9B authorization records.
    The model load is limited to one attempt per service instance; prediction is
    available only through the app's validated demo request flow.
    """

    step_scope = "local_demo"

    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()
        self._load_attempt_consumed = False

    def _policy(self) -> dict[str, Any]:
        return strict_json_load(self.root / LOCAL_DEMO_POLICY_PATH)

    def is_authorized(self, capability: str) -> bool:
        if capability not in {"model_loading", "demo_prediction"}:
            return False
        try:
            contract = strict_json_load(self.root / CANONICAL_CONTRACT_PATH)
            policy = self._policy()
            model = contract["model"]
            return bool(
                policy.get("enabled") is True
                and policy.get("policy_id") == "bikeflow_local_demo_v1"
                and policy.get("scope") == "local_demo_only"
                and policy.get("model_id") == model.get("method_id") == "random_forest_reference"
                and policy.get("artifact_sha256") == model.get("artifact_sha256")
                and policy.get("configuration_fingerprint") == model.get("configuration_fingerprint")
                and policy.get("preprocessing_fingerprint") == model.get("preprocessing_fingerprint")
                and policy.get("research_fit_authorized") is False
                and policy.get("research_predict_authorized") is False
                and policy.get("refit_authorized") is False
                and policy.get("dataset_access_authorized") is False
                and policy.get("external_api_authorized") is False
                and policy.get("arbitrary_model_uploads_allowed") is False
            )
        except Exception:
            return False

    def require(self, capability: str) -> None:
        if not self.is_authorized(capability):
            raise AuthorizationDenied("Chế độ demo cục bộ chưa được bật hoặc không khớp model đã khóa.")

    def consume_model_loading_attempt(self, **_provenance: Any) -> None:
        self.require("model_loading")
        if self._load_attempt_consumed:
            raise AuthorizationDenied("Lần nạp model của service này đã được sử dụng.")
        self._load_attempt_consumed = True

