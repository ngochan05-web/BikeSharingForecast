"""Strict readers for the reconciled application contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bikeflow_app.exceptions import ContractError


CANONICAL_CONTRACT_PATH = Path(
    "outputs/application/preparation/reconciliation/canonical_application_input_contract.json"
)
RECONCILED_HANDOFF_PATH = Path(
    "outputs/application/preparation/reconciliation/step9b_reconciled_handoff.json"
)
AUTHORIZATION_CONTRACT_PATH = Path(
    "outputs/application/preparation/application_authorization_contract.json"
)
MODEL_SERVICE_CONTRACT_PATH = Path(
    "outputs/application/preparation/application_model_service_contract.json"
)
OUTPUT_CONTRACT_PATH = Path(
    "outputs/application/preparation/application_output_contract.json"
)


def strict_json_load(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8-sig"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ContractError(f"Không thể đọc JSON contract hợp lệ: {path}") from exc


def validate_canonical_contract(contract: dict[str, Any]) -> None:
    required = {
        "contract_id", "contract_version", "contract_status", "model", "input_schema",
        "feature_engineering_schema", "fitted_preprocessing_schema",
        "prediction_postprocessing", "timestamp_metadata_policy", "authorization_state",
    }
    if not isinstance(contract, dict) or not required.issubset(contract):
        raise ContractError("Canonical application input contract thiếu trường bắt buộc.")
    if contract["contract_version"] != "1.0.0":
        raise ContractError("Phiên bản canonical application input contract không được hỗ trợ.")
    model = contract["model"]
    if model.get("method_id") != "random_forest_reference":
        raise ContractError("Contract không tham chiếu Random Forest Reference đã khóa.")
    for key in ("artifact_sha256", "configuration_fingerprint", "preprocessing_fingerprint",
                "feature_schema_fingerprint"):
        value = model.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"Contract thiếu fingerprint hợp lệ: {key}.")
    raw_schema = contract["input_schema"]
    features = raw_schema.get("ordered_raw_features")
    if not isinstance(features, list) or len(features) != 11:
        raise ContractError("Raw input schema phải chứa đúng 11 features theo thứ tự.")
    names = [item.get("name") for item in features if isinstance(item, dict)]
    if len(names) != 11 or len(set(names)) != 11 or names != raw_schema.get("required_order"):
        raise ContractError("Raw feature names/order không nhất quán trong canonical contract.")
    parent = contract["feature_engineering_schema"]
    if parent.get("parent_feature_count") != 18 or len(parent.get("ordered_features", [])) != 18:
        raise ContractError("Feature engineering schema phải khớp 18 parent features.")
    if parent.get("excluded_features") != ["is_rush_hour", "is_nonworking_peak"]:
        raise ContractError("Contract phải loại trừ đúng hai peak flags đã xác nhận.")
    post = contract["prediction_postprocessing"]
    if post.get("clipped_prediction") != "max(0, raw_prediction)":
        raise ContractError("Prediction postprocessing policy không khớp model lock.")


def load_canonical_contract(root: Path) -> dict[str, Any]:
    path = root / CANONICAL_CONTRACT_PATH
    contract = strict_json_load(path)
    validate_canonical_contract(contract)
    return contract


def load_contract(root: Path, relative_path: Path) -> dict[str, Any]:
    """Load a fixed, caller-selected contract path beneath the workspace root."""
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ContractError("Contract path phải là đường dẫn tương đối trusted.")
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if resolved_root not in path.parents:
        raise ContractError("Contract path nằm ngoài workspace trusted.")
    value = strict_json_load(path)
    if not isinstance(value, dict):
        raise ContractError("Contract JSON phải là object.")
    return value

