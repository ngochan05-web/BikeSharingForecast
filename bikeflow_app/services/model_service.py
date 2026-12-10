"""Verified, lazy access to the pinned model with authorization before loading."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from bikeflow_app.contracts.contract_loader import (
    MODEL_SERVICE_CONTRACT_PATH,
    CANONICAL_CONTRACT_PATH,
    strict_json_load,
)
from bikeflow_app.exceptions import ArtifactError, ModelUnavailable
from bikeflow_app.services.authorization import (
    AuthorizationGuard, MODEL_RELOAD_LEDGER_9B3, PREDICTION_ATTEMPTS_DIR_9B3,
)


SIDECAR_PATH = Path("outputs/final_evaluation/refit/models/random_forest_reference.json")
REFIT_MANIFEST_PATH = Path("outputs/final_evaluation/refit/final_refit_artifact_manifest.csv")


class ModelLoader(Protocol):
    def load(self, source: BinaryIO) -> Any: ...


@dataclass(frozen=True)
class ModelVerificationReceipt:
    model_id: str
    relative_path: str
    absolute_path: Path
    size_bytes: int
    sha256: str
    configuration_fingerprint: str
    preprocessing_fingerprint: str
    feature_schema_fingerprint: str
    environment_versions: dict[str, str]
    deserialized: bool = False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as exc:
        raise ArtifactError(f"Thiếu dependency được khóa: {package}.") from exc


class ModelArtifactVerifier:
    """Verify exact local artifact bytes and saved provenance without loading it."""

    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()

    def verify(self) -> ModelVerificationReceipt:
        canonical = strict_json_load(self.root / CANONICAL_CONTRACT_PATH)
        service = strict_json_load(self.root / MODEL_SERVICE_CONTRACT_PATH)
        sidecar = strict_json_load(self.root / SIDECAR_PATH)
        model = canonical["model"]
        relative = model["artifact_path"]
        if relative != service.get("artifact_path"):
            raise ArtifactError("Model artifact path khác pinned Model Service contract.")
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ArtifactError("Model artifact path không phải đường dẫn tương đối pinned.")
        path = (self.root / candidate).resolve()
        if self.root not in path.parents or not path.is_file():
            raise ArtifactError("Pinned model artifact không tồn tại trong trusted workspace.")
        expected_sha = model["artifact_sha256"]
        size = path.stat().st_size
        expected_size = int(service["artifact_size_bytes"])
        if size != expected_size:
            raise ArtifactError("Pinned model artifact size không khớp metadata.")
        if service.get("artifact_sha256") != expected_sha or sidecar.get("model_sha256") != expected_sha:
            raise ArtifactError("Model SHA-256 metadata không nhất quán.")
        fingerprints = {
            "configuration_fingerprint": model["configuration_fingerprint"],
            "preprocessing_fingerprint": model["preprocessing_fingerprint"],
            "feature_schema_fingerprint": model["feature_schema_fingerprint"],
        }
        for field, expected in fingerprints.items():
            if service.get(field) != expected or sidecar.get(field) != expected:
                raise ArtifactError(f"Fingerprint không khớp cho {field}.")
        if sidecar.get("method_id") != model["method_id"] or sidecar.get("complete") is not True:
            raise ArtifactError("Model sidecar không xác nhận model hoàn chỉnh đúng định danh.")

        try:
            import csv
            with (self.root / REFIT_MANIFEST_PATH).open(encoding="utf-8-sig", newline="") as stream:
                manifest_rows = list(csv.DictReader(stream))
        except (OSError, csv.Error) as exc:
            raise ArtifactError("Không thể đọc refit artifact manifest.") from exc
        match = [row for row in manifest_rows if row.get("relative_path") == relative]
        if len(match) != 1 or match[0].get("sha256") != expected_sha or match[0].get("verification_status") != "PASS":
            raise ArtifactError("Model artifact không có duy nhất một manifest entry hợp lệ.")
        actual_sha = _hash_file(path)
        if actual_sha != expected_sha:
            raise ArtifactError("Pinned model bytes không khớp SHA-256.")

        current = {
            "python": platform.python_version(),
            "scikit-learn": _version("scikit-learn"),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "joblib": _version("joblib"),
        }
        saved = {
            "python": sidecar.get("python_version"),
            "scikit-learn": sidecar.get("scikit_learn_version"),
            "numpy": sidecar.get("numpy_version"),
            "pandas": sidecar.get("pandas_version"),
            "joblib": sidecar.get("joblib_version"),
        }
        if current != saved:
            raise ArtifactError("Runtime versions không khớp model sidecar.")
        return ModelVerificationReceipt(
            model_id=model["method_id"], relative_path=relative, absolute_path=path,
            size_bytes=size, sha256=actual_sha,
            configuration_fingerprint=fingerprints["configuration_fingerprint"],
            preprocessing_fingerprint=fingerprints["preprocessing_fingerprint"],
            feature_schema_fingerprint=fingerprints["feature_schema_fingerprint"],
            environment_versions=current,
        )

    def read_verified_bytes(self, receipt: ModelVerificationReceipt) -> bytes:
        """Read once and return the exact immutable bytes whose digest is checked."""
        path = receipt.absolute_path.resolve()
        if self.root not in path.parents or not path.is_file():
            raise ArtifactError("Verified model path is no longer inside the trusted workspace.")
        payload = path.read_bytes()
        if len(payload) != receipt.size_bytes:
            raise ArtifactError("Model file size changed after verification.")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != receipt.sha256:
            raise ArtifactError("Model bytes changed immediately before deserialization.")
        return payload


class JoblibModelLoader:
    """The sole production deserializer; called only after guard and verification."""

    def load(self, source: BinaryIO) -> Any:
        import joblib
        return joblib.load(source)


class ModelService:
    def __init__(
        self,
        workspace_root: Path,
        authorization: AuthorizationGuard | None = None,
        verifier: ModelArtifactVerifier | None = None,
        loader: ModelLoader | None = None,
    ):
        self.root = workspace_root.resolve()
        self.authorization = authorization or AuthorizationGuard(self.root)
        self.verifier = verifier or ModelArtifactVerifier(self.root)
        self.loader = loader or JoblibModelLoader()
        self._model: Any | None = None
        self._cache_key: tuple[str, str, str] | None = None
        self._receipt: ModelVerificationReceipt | None = None
        self.actual_deserialization_attempts = 0
        self.actual_deserialization_successes = 0
        self.actual_deserialization_failures = 0
        self.load_warning_records: list[dict[str, str]] = []
        self.runtime_inspection_completed = False
        self.model_loaded_once = False
        self.actual_demo_predict_attempts = 0
        self.actual_demo_predict_successes = 0
        self.actual_demo_predict_failures = 0

    def status(self) -> dict[str, Any]:
        path = self.root / "outputs/final_evaluation/refit/models/random_forest_reference.joblib"
        return {
            "model_id": "random_forest_reference",
            "artifact_exists": path.is_file(),
            "loaded_in_this_process": self._model is not None,
            "model_loading_authorized": self.authorization.is_authorized("model_loading"),
            "demo_prediction_authorized": self.authorization.is_authorized("demo_prediction"),
            "deserialization_performed": self._model is not None,
            "model_loaded_once_in_this_process": self.model_loaded_once,
            "runtime_inspection_completed": self.runtime_inspection_completed,
            "deserialization_attempts": self.actual_deserialization_attempts,
            "deserialization_successes": self.actual_deserialization_successes,
            "deserialization_failures": self.actual_deserialization_failures,
        }

    def load_verified_model(self) -> ModelVerificationReceipt:
        if self._model is not None and self._receipt is not None:
            return self._receipt
        self.authorization.require("model_loading")
        receipt = self.verifier.verify()
        payload = self.verifier.read_verified_bytes(receipt)
        self.authorization.consume_model_loading_attempt(
            model_sha256=receipt.sha256,
            configuration_fingerprint=receipt.configuration_fingerprint,
        )
        self.actual_deserialization_attempts += 1
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = self.loader.load(io.BytesIO(payload))
            self.load_warning_records = [
                {"category": type(item.message).__name__, "message": str(item.message)} for item in caught
            ]
        except Exception:
            self.actual_deserialization_failures += 1
            self._write_attempt_outcome("failed", receipt)
            raise
        self.actual_deserialization_successes += 1
        if any(item.category is InconsistentVersionWarning for item in caught):
            self._write_attempt_outcome("succeeded_with_inconsistent_version_warning", receipt)
            raise ModelUnavailable("Model load emitted InconsistentVersionWarning; inspection stopped and no retry is allowed.")
        self._model = loaded
        self._cache_key = (receipt.sha256, receipt.configuration_fingerprint, receipt.preprocessing_fingerprint)
        self._receipt = receipt
        self.model_loaded_once = True
        self._write_attempt_outcome("succeeded", receipt)
        assert self._receipt is not None
        return self._receipt

    def inspect_runtime(self, **saved_evidence: Any) -> dict[str, Any]:
        """Inspect attributes of the already-loaded object; no prediction/transform path."""
        if self._model is None:
            raise ModelUnavailable("No verified model is available for runtime inspection.")
        from bikeflow_app.services.runtime_inspection import inspect_fitted_pipeline
        result = inspect_fitted_pipeline(self._model, **saved_evidence)
        self.runtime_inspection_completed = True
        return result

    def release_loaded_model(self) -> None:
        """Drop this process' in-memory reference after the scoped inspection."""
        self._model = None

    def _write_attempt_outcome(self, status: str, receipt: ModelVerificationReceipt) -> None:
        # Local demo execution has its own in-memory counters. Never append to
        # the one-time historical 9B authorization ledgers from this app scope.
        if getattr(self.authorization, "step_scope", "9B.2") == "local_demo":
            return
        from bikeflow_app.services.authorization import MODEL_LOADING_ATTEMPT_PATH
        relative = (MODEL_RELOAD_LEDGER_9B3 if getattr(self.authorization, "step_scope", "9B.2") == "9B.3"
                    else MODEL_LOADING_ATTEMPT_PATH)
        path = self.root / relative
        record = json.loads(path.read_text(encoding="utf-8"))
        record.update({"status": status, "model_sha256": receipt.sha256,
                       "configuration_fingerprint": receipt.configuration_fingerprint})
        temporary = path.with_name(path.name + ".outcome.tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def predict_raw(self, ordered_raw_inputs: pd.DataFrame) -> Any:
        self.authorization.require("demo_prediction")
        if self._model is None:
            raise ModelUnavailable("Model chưa được nạp sau verification và authorization.")
        if self._receipt is None or self._receipt.model_id != "random_forest_reference":
            raise ModelUnavailable("Không có model receipt hợp lệ trong service hiện tại.")
        if tuple(ordered_raw_inputs.columns) != tuple(
            __import__("bikeflow_app.contracts.contract_loader", fromlist=["strict_json_load"])
            .strict_json_load(self.root / CANONICAL_CONTRACT_PATH)["input_schema"]["required_order"]
        ):
            raise ModelUnavailable("Prediction input không theo raw schema đã khóa.")
        attempt_path = None
        if getattr(self.authorization, "step_scope", "9B.2") == "9B.3":
            attempt_path = self.authorization.consume_demo_prediction_attempt(
                row_count=len(ordered_raw_inputs),
                scenario_id="single_hour" if len(ordered_raw_inputs) == 1 else "fixed_origin_24_hour",
            )
        self.actual_demo_predict_attempts += 1
        try:
            result = self._model.predict(ordered_raw_inputs)
        except Exception as exc:
            self.actual_demo_predict_failures += 1
            if attempt_path is not None:
                self._write_prediction_attempt_outcome(attempt_path, "failed", f"{type(exc).__name__}: {exc}")
            raise
        self.actual_demo_predict_successes += 1
        if attempt_path is not None:
            self._write_prediction_attempt_outcome(attempt_path, "succeeded", None)
        return result

    @staticmethod
    def _write_prediction_attempt_outcome(path: Path, status: str, error: str | None) -> None:
        record = json.loads(path.read_text(encoding="utf-8"))
        record.update({"status": status, "error": error})
        temporary = path.with_name(path.name + ".outcome.tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)

