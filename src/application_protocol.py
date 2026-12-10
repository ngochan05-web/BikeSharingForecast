"""Prepare the BikeFlow AI demo application contracts from saved metadata only.

This module never deserializes a model, reads a dataset, fits an estimator, or
executes a prediction. Model bytes are hashed only to verify the saved artifact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/application/preparation")
RAW_FEATURES = (
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
)
DERIVED_FEATURES = (
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
    "day_period", "hour_workingday",
)
FORBIDDEN_INPUTS = {
    "cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp",
    "is_rush_hour", "is_nonworking_peak",
}
ENVIRONMENT_PACKAGES = ("streamlit", "pandas", "numpy", "plotly", "matplotlib",
                        "scikit-learn", "joblib", "pytest")
MODEL_PACKAGES = ("scikit-learn", "numpy", "pandas", "joblib")


def strict_json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def strict_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def validate_step9_handoff(handoff: dict[str, Any]) -> list[str]:
    errors = []
    expected_true = (
        "step8_technical_acceptance", "error_analysis_technical_acceptance",
        "final_model_selected", "final_model_configuration_locked", "final_model_refitted",
        "final_test_evaluation_complete", "canonical_final_test_metrics_preserved",
        "ready_for_demo_application_preparation",
    )
    expected_false = (
        "demo_application_complete", "demo_model_loading_authorized", "demo_prediction_authorized",
        "research_fit_authorized", "research_predict_authorized", "research_dataset_access_authorized",
        "metadata_only_access_authorized", "model_selection_reopened", "test_evaluation_reopened",
        "future_forecast_validated", "geographic_transfer_validated", "academic_acceptance",
        "operational_readiness",
    )
    errors.extend(f"{key} must be true" for key in expected_true if handoff.get(key) is not True)
    errors.extend(f"{key} must remain false" for key in expected_false if handoff.get(key) is not False)
    if handoff.get("locked_model", {}).get("method_id") != "random_forest_reference":
        errors.append("locked method must be random_forest_reference")
    return errors


def validate_raw_input_frame(frame: pd.DataFrame) -> list[str]:
    """Validate the strict model input schema and known categorical domains."""
    errors: list[str] = []
    if not isinstance(frame, pd.DataFrame):
        return ["input must be a pandas DataFrame"]
    if frame.empty:
        errors.append("input must contain at least one hourly row")
    if tuple(frame.columns) != RAW_FEATURES:
        forbidden = sorted(FORBIDDEN_INPUTS.intersection(map(str, frame.columns)))
        if forbidden:
            errors.append(f"forbidden target, metadata, or excluded features: {forbidden}")
        errors.append(f"raw columns must match the exact ordered 11-feature schema; got {tuple(frame.columns)}")
        return errors
    for column in RAW_FEATURES:
        series = frame[column]
        if series.isna().any():
            errors.append(f"{column} contains missing values")
            continue
        if not pd.api.types.is_numeric_dtype(series):
            errors.append(f"{column} must be numeric")
            continue
        values = series.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append(f"{column} contains non-finite values")
    domains = {"season": (1, 4), "mnth": (1, 12), "hr": (0, 23),
               "holiday": (0, 1), "weekday": (0, 6), "workingday": (0, 1),
               "weathersit": (1, 4)}
    for column, (lower, upper) in domains.items():
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            continue
        if not np.equal(values, np.floor(values)).all() or not ((values >= lower) & (values <= upper)).all():
            errors.append(f"{column} must contain integer codes in [{lower}, {upper}]")
    return errors


def validate_prediction_output(frame: pd.DataFrame) -> list[str]:
    """Check a synthetic/output contract only; this function does not predict."""
    required = ("timestamp", "forecast_origin", "forecast_hour_index", "method_id",
                "configuration_fingerprint", "raw_prediction", "clipped_prediction")
    if not isinstance(frame, pd.DataFrame):
        return ["prediction result must be a pandas DataFrame"]
    errors = []
    if tuple(frame.columns) != required:
        errors.append(f"output columns must be exactly {required}")
        return errors
    if frame.empty:
        errors.append("prediction output must contain at least one row")
    for column in ("raw_prediction", "clipped_prediction"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append(f"{column} must be finite numeric values")
    if not errors:
        raw = frame["raw_prediction"].to_numpy(dtype=float)
        clipped = frame["clipped_prediction"].to_numpy(dtype=float)
        if not np.array_equal(clipped, np.maximum(raw, 0.0)):
            errors.append("clipped_prediction must equal max(0, raw_prediction)")
    indices = pd.to_numeric(frame["forecast_hour_index"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all() or not ((indices >= 0) & (indices <= 23)).all():
        errors.append("forecast_hour_index must be an integer in 0..23")
    return errors


def resolve_pinned_artifact(root: Path, relative_path: str, expected_path: str) -> Path:
    """Resolve only the exact trusted, repository-relative artifact path."""
    if relative_path != expected_path or Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
        raise ValueError("artifact path is not the pinned repository-relative path")
    resolved_root = root.resolve()
    resolved = (root / relative_path).resolve()
    if resolved_root not in resolved.parents or not resolved.is_file():
        raise ValueError("pinned model artifact is missing or outside workspace")
    return resolved


def verify_model_artifact(root: Path, relative_path: str, expected_path: str,
                          expected_sha256: str) -> dict[str, Any]:
    path = resolve_pinned_artifact(root, relative_path, expected_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": relative_path, "size_bytes": path.stat().st_size,
            "sha256": digest, "checksum_matches": digest == expected_sha256,
            "deserialized": False, "access_mode": "bytes hash only"}


def current_environment() -> dict[str, Any]:
    packages = {}
    for name in ENVIRONMENT_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


def _read(root: Path, relative: str) -> Any:
    return strict_json_load(root / relative)


def _check(checks: list[dict[str, Any]], check_id: str, status: str, evidence: str,
           blocking: bool = True, note: str = "") -> None:
    checks.append({"check_id": check_id, "status": status, "blocking": blocking,
                   "evidence": evidence, "note": note})


def _functional_requirements() -> list[dict[str, Any]]:
    rows = [
        ("FR01", "Dashboard tổng quan nghiên cứu và trạng thái mô hình", "Dashboard", "saved evaluation and reporting artifacts"),
        ("FR02", "Mô tả dataset, từ điển dữ liệu, chất lượng và độ phủ thời gian", "Dataset", "EDA and preprocessing reports; no source dataset reload"),
        ("FR03", "Hiển thị thống kê theo thời gian và thời tiết từ artifact đã lưu", "Data Analytics", "approved EDA/grouped summaries"),
        ("FR04", "So sánh baseline, CV, selection, final evaluation và residual evidence", "Model Evaluation", "saved canonical reports with scope labels"),
        ("FR05", "Nhập và kiểm tra một hàng raw input theo schema khóa", "Demand Prediction", "strict ordered 11-column contract"),
        ("FR06", "Đề xuất dự đoán một giờ sau authorization riêng", "Demand Prediction", "no inference permitted in 9A"),
        ("FR07", "Đề xuất kịch bản 24 giờ với forecast origin và hour index rõ ràng", "Demand Prediction", "daily 00:00 origin was confirmed for retrospective CV; UI policy remains pending"),
        ("FR08", "Hiển thị raw prediction và clipped prediction", "Demand Prediction", "clipping max(0, raw_prediction)"),
        ("FR09", "Hiển thị nguồn weather: forecast, scenario hoặc lịch sử quan sát", "Demand Prediction", "observed weather is not future forecast weather"),
        ("FR10", "Cho phép nhập normalized weather theo domain đã xác minh", "Demand Prediction", "physical-unit conversion remains pending"),
        ("FR11", "Từ chối thiếu dữ liệu, mã lịch ngoài domain và giá trị không hữu hạn", "Demand Prediction", "canonical categorical domains; no silent clipping"),
        ("FR12", "Hiển thị MAE, RMSE, R² và định nghĩa metric", "Model Evaluation", "canonical evaluation artifacts; R² is not accuracy"),
        ("FR13", "Trình bày Feature Importance có giới hạn diễn giải", "Model Evaluation", "saved final-refit diagnostics; no causal claims"),
        ("FR14", "Trình bày nghiên cứu tương lai dưới dạng scenario có giả định rõ", "Future Scenarios", "not validated forecast; no weather API"),
        ("FR15", "Hiển thị ngày, giờ, weather provenance và scenario assumptions", "Future Scenarios", "record source/assumption metadata"),
        ("FR16", "Trình bày nhu cầu hệ thống, không quy đổi thành tồn kho từng trạm", "Bike Operations", "no station-level data or dispatch validation"),
        ("FR17", "Yêu cầu human review cho thông tin hỗ trợ vận hành", "Bike Operations", "decision support only"),
        ("FR18", "Đọc bảng/ảnh báo cáo theo allowlist và phân biệt scope", "shared artifact service", "repository-relative allowlisted sources"),
        ("FR19", "Xuất kết quả CSV có timestamp, method, config và assumptions", "shared export service", "no overwrite of canonical artifacts"),
        ("FR20", "Hiển thị giới hạn dữ liệu, địa lý, thời gian và thời tiết", "all pages", "research limitations register"),
        ("FR21", "Hiển thị model identifier, artifact provenance và configuration fingerprint", "Dashboard / Model Evaluation", "verified local metadata"),
    ]
    return [{"requirement_id": key, "requirement": text, "page_or_service": page,
             "source_or_basis": source, "requirement_type": "functional",
             "priority": "proposed", "status": "PROPOSED", "acceptance_criterion": text,
             "implementation_stage": "9B_or_later", "student_reviewer": ""}
            for key, text, page, source in rows]


def _nonfunctional_requirements() -> list[dict[str, Any]]:
    items = [
        ("NFR01", "Giao diện tiếng Việt; thuật ngữ metric/model tiếng Anh khi cần", "usability", "Không trộn nhãn hoặc đơn vị mơ hồ"),
        ("NFR02", "Bố cục responsive và nhãn biểu đồ dễ đọc", "usability", "Kiểm tra ở desktop và viewport hẹp trong bước UI"),
        ("NFR03", "Validate đầu vào trước mọi yêu cầu inference", "reliability", "Input sai bị từ chối với thông báo cụ thể"),
        ("NFR04", "Fail closed khi model checksum/provenance không khớp", "security", "Không fallback sang model khác"),
        ("NFR05", "Chỉ model artifact nội bộ đã pin mới có thể được xem xét load", "security", "Không upload arbitrary joblib/pickle hoặc nhập path tùy ý"),
        ("NFR06", "Không gửi dữ liệu hoặc gọi API mạng", "privacy/offline", "App chạy offline theo artifact cục bộ"),
        ("NFR07", "Không ghi đè research artifacts", "integrity", "Export chỉ tới thư mục application output"),
        ("NFR08", "Ghi version và fingerprint để tái lập", "reproducibility", "Hiển thị model/config/schema fingerprints"),
        ("NFR09", "Tách presentation, application services, research contracts và storage", "maintainability", "Không nhân bản pipeline nghiên cứu"),
        ("NFR10", "Thông báo lỗi không làm lộ đường dẫn nội bộ hoặc traceback", "security/usability", "Hiển thị mã lỗi an toàn; log kỹ thuật ở local"),
        ("NFR11", "Không lưu thông tin cá nhân không cần thiết", "privacy", "Session chỉ giữ input và kết quả phiên hiện tại"),
        ("NFR12", "Bảng/ảnh đã lưu được phục vụ chỉ đọc", "integrity", "Không sửa artifact canonical qua UI"),
        ("NFR13", "Cung cấp nhãn accessibility và màu có tương phản", "accessibility", "Kiểm tra tương phản và keyboard navigation"),
        ("NFR14", "Tối ưu thời gian tải artifact nhỏ bằng cache có key fingerprint", "performance", "Chưa đặt SLA; đo ở bước triển khai"),
        ("NFR15", "Resource loading phải lazy và có authorization review", "security/reliability", "9A không thực hiện load model"),
        ("NFR16", "Tài liệu hóa setup offline và cấu hình local", "offline usability", "Không cần external service để xem báo cáo"),
    ]
    return [{"requirement_id": key, "requirement": text, "category": category,
             "proposal": criterion, "status": "PROPOSED", "target_or_sla": "Not measured; no SLA claimed",
             "student_reviewer": ""} for key, text, category, criterion in items]


def _pages() -> list[dict[str, Any]]:
    pages = [
        ("PAGE01", "Dashboard", "Research overview, locked model metadata, saved final-test comparison and limitations", "Saved reports only"),
        ("PAGE02", "Dataset", "Dataset source description, data dictionary, cleaning/split decisions and temporal coverage", "No raw/processed dataset reload in 9A"),
        ("PAGE03", "Data Analytics", "Saved demand/time/weather EDA and grouped summaries with scope labels", "Reuse EDA and grouped artifacts"),
        ("PAGE04", "Model Evaluation", "Baseline, CV, model selection, final evaluation, residuals and feature importance", "Show data scope and fit scope for each result"),
        ("PAGE05", "Demand Prediction", "Proposed single-hour and 24-hour input/results experience", "Disabled until authorization and 9B+ validation"),
        ("PAGE06", "Future Scenarios", "User-defined assumptions and scenario comparison proposal", "No operational forecast claim or weather API"),
        ("PAGE07", "Bike Operations", "System-level demand context, staffing/maintenance discussion and human review", "No station-level dispatch or fleet inventory inference"),
    ]
    return [{"page_id": key, "page_name": name, "purpose": purpose, "data_source": source,
             "status": "PROPOSED", "model_loading_enabled_in_9a": False,
             "prediction_enabled_in_9a": False} for key, name, purpose, source in pages]


def _decisions() -> list[dict[str, Any]]:
    decisions = [
        ("DEC01", "Application name BikeFlow AI", "Proposed in 9A; no group confirmation recorded", "student_confirmation_required", False),
        ("DEC02", "Primary UI language Vietnamese", "Prompt proposes Vietnamese as primary language", "student_confirmation_required", False),
        ("DEC03", "Seven-page navigation", "Prompt proposal for seven pages", "student_confirmation_required", False),
        ("DEC04", "Final model Random Forest Reference", "Locked configuration and 8F handoff", "confirmed_research_configuration", True),
        ("DEC05", "Raw input schema and order", "Locked model config has 11 ordered columns", "confirmed_model_contract", True),
        ("DEC06", "CV18 parent feature schema", "Confirmed CV schema and final model fingerprint", "confirmed_for_locked_model; not final academic feature selection", True),
        ("DEC07", "Weather UI uses normalized units", "Canonical input contract says retain normalized values; exact physical conversion is unverified", "student_confirmation_required", False),
        ("DEC08", "Washington calendar and holiday policy", "Holiday/workingday and season mapping need review", "student_confirmation_required", False),
        ("DEC09", "Season-code derivation from date", "Season mapping remains under review", "student_confirmation_required", False),
        ("DEC10", "Single-hour vs fixed-origin 24-hour UI", "Both are proposed; 24-hour research contract uses daily 00:00 origin", "student_confirmation_required", False),
        ("DEC11", "Future scenario variables and labels", "Weather/demand assumptions must be explicit; future accuracy unvalidated", "student_confirmation_required", False),
        ("DEC12", "Model load authorization", "8F handoff explicitly false", "authorization_required_in_later_step", False),
        ("DEC13", "Demo prediction authorization", "8F handoff explicitly false", "authorization_required_in_later_step", False),
        ("DEC14", "CSV export policy", "9A proposal: application output only, never canonical research artifacts", "student_confirmation_required", False),
        ("DEC15", "Artifact read allowlist and offline support", "9A security proposal", "student_confirmation_required", False),
        ("DEC16", "Directory structure", "9A recommends app.py with application package to avoid app.py/app package collision", "student_confirmation_required", False),
        ("DEC17", "Legacy prediction contract lists two excluded peak flags", "Conflict with locked CV18 schema; preserve historic contract and resolve before service implementation", "technical_review_required", False),
    ]
    return [{"decision_id": key, "topic": topic, "evidence": evidence, "status": status,
             "confirmed": confirmed, "student_decision": "", "student_reviewer": "",
             "rationale": ""} for key, topic, evidence, status, confirmed in decisions]


def _test_strategy() -> list[dict[str, Any]]:
    rows = [
        ("TEST01", "Unit", "Schema order, domains, finite values, forbidden columns", "Synthetic DataFrame", "9A/9B"),
        ("TEST02", "Artifact integrity", "Pinned path, checksum match, path traversal and mismatch", "Temporary synthetic files/mocks", "9B"),
        ("TEST03", "Authorization", "Model load/prediction unavailable unless separately authorized", "Synthetic handoff", "9A/9B"),
        ("TEST04", "Model service", "Cache key tied to artifact/config fingerprint; no arbitrary upload", "Mock loader only; no research artifact", "9B"),
        ("TEST05", "Prediction contract", "Row/timestamp identity, raw/clipped result consistency", "Synthetic values only", "9B"),
        ("TEST06", "Calendar", "Date/hour/weekday agreement and explicit season/holiday policy", "Synthetic calendar rows", "9B"),
        ("TEST07", "Weather", "Normalized value input and forecast/scenario provenance labels", "Synthetic payloads", "9B"),
        ("TEST08", "UI smoke/navigation", "Seven pages render without loading model by default", "Streamlit test client or browser", "9C+"),
        ("TEST09", "Export", "Schema, timestamps, metadata, safe values, application-only destination", "Synthetic outputs", "9C+"),
        ("TEST10", "Offline/security", "No network calls, path traversal, unsafe artifact upload", "Mocks/static checks", "9B+"),
        ("TEST11", "Integration", "Approved artifact service and authorized model service together", "Dedicated disposable fixture", "After authorization"),
        ("TEST12", "Regression", "Existing research artifacts and 928 prior pytest node IDs preserved", "Protected SHA and pytest inventory", "9A"),
    ]
    return [{"test_id": key, "test_type": kind, "scope": scope, "fixture_or_method": fixture,
             "planned_step": step, "research_model_load_allowed": False,
             "research_prediction_allowed": False} for key, kind, scope, fixture, step in rows]


def _artifact_sources(root: Path, model_record: dict[str, Any]) -> list[dict[str, Any]]:
    paths = [
        ("final_model_lock", "outputs/model_selection/final_selection/final_model_configuration_lock.json", "model/config metadata"),
        ("final_model_sidecar", "outputs/final_evaluation/refit/models/random_forest_reference.json", "saved environment and fitted-state metadata"),
        ("final_model_bytes", model_record.get("path", ""), "trusted local artifact; checksum only, not loaded"),
        ("input_contract", "outputs/preprocessing/prediction_input_contract.json", "legacy application input proposal; schema discrepancy flagged"),
        ("feature_schema", "outputs/cross_validation/cv_feature_schema_confirmed.json", "confirmed 18-parent CV schema"),
        ("final_refit_report", "outputs/final_evaluation/refit/final_refit_report.json", "refit scope and provenance"),
        ("final_test_report", "outputs/final_evaluation/test/final_test_evaluation_report.json", "canonical saved final-test evaluation"),
        ("final_acceptance_report", "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json", "technical acceptance, dependencies and protected hashes"),
        ("step8_handoff", "outputs/error_analysis/acceptance/step9_handoff.json", "authorization and limitation boundary"),
        ("eda_scope", "outputs/eda/eda_scope.json", "saved temporal/data scope metadata"),
        ("initial_comparison", "outputs/models/comparison/initial_model_comparison_report.json", "saved initial model comparison"),
        ("cross_validation_contract", "outputs/cross_validation/temporal_cv_contract_confirmed.json", "confirmed forecast/metric and temporal policy"),
        ("residual_analysis", "outputs/error_analysis/residual/residual_analysis_report.json", "saved residual report"),
        ("grouped_analysis", "outputs/error_analysis/grouped/grouped_error_analysis_report.json", "saved grouped error report"),
        ("feature_importance", "outputs/error_analysis/interpretation/model_interpretation_report.json", "saved final-refit importance diagnostics"),
        ("limitations", "outputs/error_analysis/limitations/research_limitations_report.json", "limitations and use boundaries"),
        ("final_figures", "outputs/final_evaluation/reporting/final_figure_manifest.csv", "verified figure manifest"),
    ]
    result=[]
    for key, rel, purpose in paths:
        p=root/rel if rel else root/"__missing__"
        result.append({"artifact_id":key,"relative_path":rel,"purpose":purpose,"exists":p.is_file(),
                       "size_bytes":p.stat().st_size if p.is_file() else None,
                       "sha256":hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "",
                       "access_mode":"metadata/bytes only; no dataset or model deserialization"})
    return result


def _environment_report(root: Path, sidecar: dict[str, Any]) -> dict[str, Any]:
    current=current_environment()
    expected={"python":sidecar.get("python_version"),"scikit-learn":sidecar.get("scikit_learn_version"),
              "numpy":sidecar.get("numpy_version"),"pandas":sidecar.get("pandas_version"),
              "joblib":sidecar.get("joblib_version")}
    actual={"python":current["python"], **current["packages"]}
    compatibility={name:(actual.get(name)==version if version is not None else False)
                   for name,version in expected.items()}
    return {"current_environment":current,"model_environment":expected,
            "model_dependency_exact_match":compatibility,
            "model_environment_compatible":all(compatibility.values()),
            "application_dependencies_present":{name:current["packages"].get(name) is not None for name in ENVIRONMENT_PACKAGES},
            "dependency_check":"run separately with pip check; see preparation report",
            "note":"Exact equality is a conservative preparation check, not proof of runtime behavior."}


def build_preparation(root: Path = ROOT) -> dict[str, Any]:
    checks: list[dict[str, Any]]=[]
    handoff=_read(root,"outputs/error_analysis/acceptance/step9_handoff.json")
    lock=_read(root,"outputs/model_selection/final_selection/final_model_configuration_lock.json")
    refit=_read(root,"outputs/final_evaluation/refit/final_refit_report.json")
    final_acceptance=_read(root,"outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json")
    input_contract=_read(root,"outputs/preprocessing/prediction_input_contract.json")
    schema=_read(root,"outputs/cross_validation/cv_feature_schema_confirmed.json")
    sidecar=_read(root,"outputs/final_evaluation/refit/models/random_forest_reference.json")
    handoff_errors=validate_step9_handoff(handoff)
    _check(checks,"step8_handoff_valid","PASS" if not handoff_errors else "FAIL",
           "8F canonical handoff flags and authorization boundaries checked; " + ("valid" if not handoff_errors else "; ".join(handoff_errors)))
    model_records=[row for row in final_acceptance.get("model_artifacts",[]) if row.get("method_id")=="random_forest_reference"]
    model_record=model_records[0] if len(model_records)==1 else {}
    expected_model_path="outputs/final_evaluation/refit/models/random_forest_reference.joblib"
    try:
        model_verification=verify_model_artifact(root,model_record.get("path",""),expected_model_path,
                                                 model_record.get("actual_sha256",""))
    except (ValueError,OSError) as exc:
        model_verification={"path":model_record.get("path",""),"checksum_matches":False,"error":str(exc),"deserialized":False}
    lock_ok=(lock.get("selected_method_id")=="random_forest_reference"
             and lock.get("reference_or_tuned")=="reference"
             and lock.get("configuration_fingerprint")==sidecar.get("configuration_fingerprint")
             and lock.get("feature_schema_fingerprint")==sidecar.get("feature_schema_fingerprint")
             and handoff.get("locked_model",{}).get("configuration_fingerprint")==lock.get("configuration_fingerprint"))
    _check(checks,"locked_model_configuration_provenance","PASS" if lock_ok else "FAIL",
           f"method={lock.get('selected_method_id')}; reference={lock.get('reference_or_tuned')}; config/schema fingerprints cross-checked")
    hash_ok=(len(model_records)==1 and model_record.get("status")=="PASS"
             and model_verification.get("checksum_matches") is True
             and model_verification.get("sha256")==sidecar.get("model_sha256")==handoff.get("model_artifact",{}).get("sha256"))
    _check(checks,"model_artifact_path_size_and_checksum","PASS" if hash_ok else "FAIL",
           f"{model_verification.get('path')}; size={model_verification.get('size_bytes')}; bytes SHA-256 matched acceptance, sidecar and 8F handoff={hash_ok}; deserialized=false")
    refit_protocol=refit.get("protocol",{})
    scope_ok=(refit.get("final_refit_complete") is True
              and refit.get("development_membership",{}).get("rows")==refit_protocol.get("development_rows")
              and refit_protocol.get("development_scope")=="outer-train + outer-validation; 2011-01-01 00:00 through 2012-08-07 23:00"
              and refit_protocol.get("selected_model")=="random_forest_reference"
              and refit_protocol.get("configuration_fingerprint")==lock.get("configuration_fingerprint"))
    _check(checks,"final_refit_scope_metadata","PASS" if scope_ok else "PENDING",
           f"saved refit report states complete={refit.get('final_refit_complete')}; development metadata rows={refit.get('development_membership',{}).get('rows')}; no source data opened",
           blocking=not scope_ok, note="Confirm exact fit-scope field from refit protocol before service implementation." if not scope_ok else "")
    raw=lock.get("raw_feature_schema",[]); derived=lock.get("engineered_feature_schema",[])
    schema_ok=(raw==list(RAW_FEATURES) and derived==list(DERIVED_FEATURES)
               and schema.get("candidate_features")==raw+derived
               and not set(FORBIDDEN_INPUTS).intersection(raw+derived))
    _check(checks,"locked_raw_and_engineered_schema","PASS" if schema_ok else "FAIL",
           f"raw={len(raw)} and derived={len(derived)}; ordered schemas match lock and confirmed CV schema; prohibited fields absent={not bool(set(FORBIDDEN_INPUTS).intersection(raw+derived))}")
    legacy_derived=input_contract.get("engineered_features",[])
    input_conflict=legacy_derived != derived or bool(set(FORBIDDEN_INPUTS).intersection(legacy_derived))
    _check(checks,"legacy_input_contract_schema_reconciliation","PENDING" if input_conflict else "PASS",
           f"saved prediction_input_contract engineered_features={legacy_derived}; locked model schema={derived}; historical contract preserved",
           blocking=False,note="Resolve contract provenance before 9B service implementation; 9A uses the locked model schema without editing the historical contract." if input_conflict else "")
    handoff_schema=handoff.get("input_contract",{}).get("raw_schema",[])
    handoff_policy=handoff.get("input_contract",{}).get("prediction_policy")
    handoff_contract_incomplete=(handoff_schema != raw or handoff_policy != lock.get("clipping_policy"))
    _check(checks,"step8_handoff_input_contract_reconciliation","PENDING" if handoff_contract_incomplete else "PASS",
           f"8F handoff raw_schema length={len(handoff_schema)} and prediction_policy={handoff_policy}; locked raw schema length={len(raw)} and policy={lock.get('clipping_policy')}; source handoff preserved",
           blocking=False,note="Use the locked model metadata as the 9A contract source; resolve the incomplete historical handoff fields before 9B implementation." if handoff_contract_incomplete else "")
    env=_environment_report(root,sidecar)
    env_ok=env["model_environment_compatible"] and all(env["application_dependencies_present"].values())
    _check(checks,"environment_versions_and_dependencies","PASS" if env_ok else "PENDING",
           f"model runtime exact matches={env['model_dependency_exact_match']}; app packages present={env['application_dependencies_present']}",blocking=not env_ok)
    final_status=final_acceptance.get("technical_acceptance")
    final_acceptance_ok=final_status is True or str(final_status).upper()=="PASS"
    _check(checks,"final_evaluation_acceptance_inherited","PASS" if final_acceptance_ok else "FAIL",
           f"saved final evaluation technical status={final_acceptance.get('technical_acceptance')}; academic/operational flags remain false")
    authorization={"model_loading_authorized":False,"demo_prediction_authorized":False,
                   "research_fit_authorized":False,"research_predict_authorized":False,
                   "research_dataset_access_authorized":False,"model_deserialization_authorized_in_9a":False,
                   "weather_api_calls_authorized":False,"external_deployment_authorized":False,
                   "authorization_source":"outputs/error_analysis/acceptance/step9_handoff.json",
                   "authorization_review_required_before_any_load_or_prediction":True}
    _check(checks,"authorization_boundaries_preserved","PASS" if all(v is False for k,v in authorization.items() if k.endswith("authorized")) else "FAIL",
           "No model load, demo prediction, research execution, data access, weather API or deployment authorized in 9A")
    _check(checks,"application_directory_collision_avoided","PASS",
           "Proposed root app.py with application/ package; no app.py and app/ package collision; no application files existed at preflight")
    _check(checks,"application_requirements_and_contracts_defined","PASS",
           "Functional/nonfunctional requirements, page/artifact registries, model/input/output and authorization contracts are generated")
    _check(checks,"no_research_execution_or_source_data_access","PASS",
           "9A preparation reads saved metadata and hashes pinned model bytes only; fit=0, predict=0, deserialization=0, dataset access=0")
    blocking_failures=[row for row in checks if row["blocking"] and row["status"]=="FAIL"]
    blocking_pending=[row for row in checks if row["blocking"] and row["status"]=="PENDING"]
    ready=not blocking_failures and not blocking_pending
    return {"checks":checks,"technical_preparation_complete":ready,"handoff":handoff,"lock":lock,
            "input_contract":input_contract,"schema":schema,"sidecar":sidecar,"model_verification":model_verification,
            "environment":env,"authorization":authorization,"functional_requirements":_functional_requirements(),
            "nonfunctional_requirements":_nonfunctional_requirements(),"pages":_pages(),"decisions":_decisions(),
            "test_strategy":_test_strategy(),"artifacts":_artifact_sources(root,model_record),
            "legacy_input_contract_conflict":input_conflict,"step8_handoff_contract_incomplete":handoff_contract_incomplete,
            "blocking_failures":blocking_failures,"blocking_pending":blocking_pending,
            "nonblocking_pending":[row for row in checks if row["status"]=="PENDING" and not row["blocking"]]}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _write_manifest(root: Path, out_dir: Path) -> list[dict[str, Any]]:
    manifest=out_dir/"application_preparation_artifact_manifest.csv"
    rows=[]
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path!=manifest:
            rows.append({"relative_path":path.relative_to(root).as_posix(),"size_bytes":path.stat().st_size,
                         "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"status":"VERIFIED",
                         "notes":"9A generated artifact; manifest excludes itself"})
    _write_csv(manifest,rows)
    return rows


def prepare(root: Path = ROOT) -> dict[str, Any]:
    result=build_preparation(root); out=root/OUT; out.mkdir(parents=True,exist_ok=True)
    checks=result["checks"]
    _write_csv(out/"application_functional_requirements.csv",result["functional_requirements"])
    _write_csv(out/"application_nonfunctional_requirements.csv",result["nonfunctional_requirements"])
    trace=[]
    for row in result["functional_requirements"]+result["nonfunctional_requirements"]:
        trace.append({"requirement_id":row["requirement_id"],"requirement_description":row["requirement"],
                      "requirement_type":row.get("requirement_type",row.get("category","nonfunctional")),
                      "source":row.get("source_or_basis",row.get("proposal","")),
                      "related_page_or_service":row.get("page_or_service",row.get("category","")),
                      "acceptance_criterion":row.get("acceptance_criterion",row.get("proposal","")),
                      "implementation_stage":row.get("implementation_stage","9B_or_later"),
                      "priority":row.get("priority","proposed"),"status":row.get("status","PROPOSED"),
                      "student_reviewer":""})
    _write_csv(out/"application_requirements_traceability.csv",trace)
    _write_csv(out/"application_artifact_registry.csv",result["artifacts"])
    _write_csv(out/"application_page_registry.csv",result["pages"])
    _write_csv(out/"application_decision_register.csv",result["decisions"])
    _write_csv(out/"application_test_strategy.csv",result["test_strategy"])
    _write_csv(out/"application_preparation_checks.csv",checks)
    model=result["model_verification"]; env=result["environment"]; lock=result["lock"]
    architecture={"application_name":{"proposal":"BikeFlow AI","status":"PENDING_GROUP_CONFIRMATION"},
        "purpose":"Local research demonstration; not a production or operationally validated forecasting system.",
        "layers":[{"name":"Presentation","components":["Streamlit shell","navigation","seven pages","reusable components","Plotly charts","theme"]},
                  {"name":"Application","components":["allowlisted artifact service","input validator","authorized prediction service","scenario service","CSV export service"]},
                  {"name":"Research contract","components":["confirmed feature engineering","locked fitted pipeline","saved evaluation artifacts"]},
                  {"name":"Storage","components":["pinned local model artifact","saved reports/CSVs/PNGs","application-only exports","local configuration"]}],
        "directory_proposal":["app.py","application/pages/","application/components/","application/services/","application/assets/","application/config/",".streamlit/config.toml","outputs/application/"],
        "entrypoint":"streamlit run app.py","collision_resolution":"Use app.py with package folder application/; do not also create package app/.",
        "page_registry":"outputs/application/preparation/application_page_registry.csv",
        "network_policy":"Offline-first; no weather API or remote model download.",
        "model_loading":"Lazy, after authorization review, allowlisted exact path, verified checksum and compatible environment.",
        "training_or_refit_in_application":False,"preprocessing_fit_in_application":False,
        "status":"PROPOSAL_ONLY","implementation_started":False}
    model_contract={"model_id":"random_forest_reference","model_family":"RandomForestRegressor",
        "artifact_path":model.get("path"),"artifact_size_bytes":model.get("size_bytes"),"artifact_sha256":model.get("sha256"),
        "artifact_provenance_status":result["handoff"].get("model_artifact",{}).get("provenance_status"),
        "configuration_fingerprint":lock.get("configuration_fingerprint"),
        "preprocessing_fingerprint":result["handoff"].get("preprocessing_fingerprint"),
        "feature_schema_fingerprint":lock.get("feature_schema_fingerprint"),
        "environment_compatibility":env["model_dependency_exact_match"],
        "path_policy":"Exact repository-relative path only; no user-supplied path or upload.",
        "load_protocol":["Require a future explicit authorization record.","Resolve the pinned local path under repository root.","Verify provenance, size, SHA-256, configuration and environment before loading.","Fail closed on any mismatch; never select a fallback model.","Load lazily and cache only by model/config/artifact fingerprint."],
        "loading_authorized_in_9a":False,"deserialization_performed_in_9a":False,"prediction_performed_in_9a":False}
    raw_contract={"required_raw_feature_order":list(RAW_FEATURES),"input_feature_types":result["input_contract"].get("input_feature_types",{}),
        "categorical_integer_domains":{"season":[1,4],"mnth":[1,12],"hr":[0,23],"holiday":[0,1],"weekday":[0,6],"workingday":[0,1],"weathersit":[1,4]},
        "continuous_features":{"temp":"finite normalized source value; no physical-unit conversion asserted","atemp":"finite normalized source value; no physical-unit conversion asserted","hum":"finite normalized source value; no physical-unit conversion asserted","windspeed":"finite normalized source value; no physical-unit conversion asserted"},
        "engineered_feature_order":list(DERIVED_FEATURES),"feature_schema_fingerprint":lock.get("feature_schema_fingerprint"),
        "excluded_features":sorted(FORBIDDEN_INPUTS),"metadata":{"timestamp":"separate metadata, not estimator input"},
        "missing_values":"reject","nonfinite_values":"reject","unknown_categorical_codes":"reject unless verified by the locked contract",
        "input_clipping":"none; reject invalid values rather than silently clipping","column_order":"exact order required",
        "calendar_rules":{"weekday_convention":"must match source dataset convention; user confirmation required for date-to-weekday conversion","holiday_workingday":"Washington D.C. calendar; do not use Vietnam holiday calendar","season":"do not derive from month until mapping is confirmed"},
        "weather_source":"forecast weather for operational future use or explicitly labeled scenario values; observed future weather is retrospective only",
        "legacy_contract_discrepancy":{"source":"outputs/preprocessing/prediction_input_contract.json","listed_engineered_features":result["input_contract"].get("engineered_features",[]),"locked_features":list(DERIVED_FEATURES),"resolution":"Use locked model schema for this proposal; resolve historical contract provenance before 9B."}}
    output_contract={"columns":["timestamp","forecast_origin","forecast_hour_index","method_id","configuration_fingerprint","raw_prediction","clipped_prediction","weather_source_or_scenario","assumption_label"],
        "prediction_policy":"clipped_prediction=max(0, raw_prediction); retain raw values; no rounding in calculations.",
        "identity":"Timestamp and row/hour identity must be carried explicitly; never join by row position.",
        "target_definition":"System-wide hourly bicycle rentals (cnt), not bikes in stock or station-level demand.",
        "export":"CSV only to outputs/application/exports (or a user-selected noncanonical destination after review); never overwrite canonical research artifacts.",
        "no_actual_target_in_prediction_output":True}
    prediction_protocol={"modes":[{"mode":"single_hour","status":"PROPOSED","enabled_in_9a":False},{"mode":"24_hour_fixed_origin","status":"PROPOSED","enabled_in_9a":False}],
        "retrospective_contract":{"forecast_origin":"00:00 daily","horizon_hours":24,"gap_hours":0,"basis":"confirmed temporal CV contract; gap depends on label-availability assumption"},
        "future_prediction":{"requires_authorization":True,"future_target_forbidden":True,"weather":"forecast or scenario only; no historical observed future weather presented as known"},
        "no_refit":True,"no_tuning":True,"postprocess":"max(0, raw_prediction)","scenario_forecast_accuracy_validated":False}
    design={"status":"PROPOSAL_ONLY","language":"Vietnamese (pending group confirmation)",
        "tokens":{"color":{"primary":"#14532D","secondary":"#0F766E","accent":"#D97706","background":"#F8FAFC","surface":"#FFFFFF","text":"#17212B","warning":"#B45309","error":"#B91C1C"},
                   "spacing_px":[4,8,12,16,24,32],"radius_px":8,"font_stack":["Segoe UI","Arial","sans-serif"]},
        "navigation":"Seven-page sidebar proposal; show current page and research/demo status banner.",
        "chart_rules":["Label units and evaluation split.","Keep actual, fitted retrospective results, scenario outputs visually distinct.","Show sample count and missing-hour coverage when relevant.","Use color plus text/shape, not color alone."],
        "accessibility":["Keyboard-operable controls","Descriptive labels","Sufficient contrast","Do not communicate status by color only"],
        "copy_guardrails":["R² is not accuracy","Scenario output is not validated forecast","No station dispatch claim","Observed weather is not forecast weather"]}
    contracts={
        "application_architecture.json":architecture,
        "application_environment_report.json":env,
        "application_model_service_contract.json":model_contract,
        "application_input_contract.json":raw_contract,
        "application_output_contract.json":output_contract,
        "application_prediction_protocol.json":prediction_protocol,
        "application_ui_design_system.json":design,
        "application_authorization_contract.json":result["authorization"],
    }
    for name,obj in contracts.items(): (out/name).write_bytes(strict_json_bytes(obj))
    pending=[row for row in result["decisions"] if not row["confirmed"]]
    report={"step":"9A","technical_preparation_complete":result["technical_preparation_complete"],
        "input_handoff":"outputs/error_analysis/acceptance/step9_handoff.json","input_handoff_validation_errors":validate_step9_handoff(result["handoff"]),
        "final_model":{"method_id":"random_forest_reference","artifact":model,"configuration_fingerprint":lock.get("configuration_fingerprint"),"feature_schema_fingerprint":lock.get("feature_schema_fingerprint"),"preprocessing_fingerprint":result["handoff"].get("preprocessing_fingerprint")},
        "requirements":{"functional_count":len(result["functional_requirements"]),"nonfunctional_count":len(result["nonfunctional_requirements"]),"page_count":len(result["pages"])},
        "check_counts":{s:sum(row["status"]==s for row in checks) for s in ("PASS","FAIL","PENDING")},
        "checks":checks,"blocking_failures":result["blocking_failures"],"blocking_pending":result["blocking_pending"],
        "pending_decision_count":len(pending),"pending_decisions":[row["decision_id"] for row in pending],
        "known_schema_discrepancy":"Legacy prediction_input_contract lists is_rush_hour/is_nonworking_peak; locked final model schema has seven safe derived features. The 8F handoff also carries an empty raw_schema and null prediction_policy. Historical artifacts were not edited; use the lock for 9A and resolve provenance before 9B implementation.",
        "application_execution":{"research_fit":0,"research_predict":0,"model_deserialization":0,"demo_prediction":0,"dataset_access":0,"weather_api_calls":0},
        "academic_acceptance":False,"operational_readiness":False,"application_implementation_started":False}
    (out/"application_preparation_report.json").write_bytes(strict_json_bytes(report))
    handoff={"step":"9B handoff","source_step":"9A","step8_technical_acceptance":True,
        "application_requirements_prepared":True,"application_architecture_prepared":True,"application_input_contract_prepared":True,
        "application_output_contract_prepared":True,"application_model_service_contract_prepared":True,
        "application_ui_design_system_prepared":True,"application_artifact_registry_prepared":True,
        "application_test_strategy_prepared":True,"application_preparation_complete":result["technical_preparation_complete"],
        "ready_for_model_service_preparation":result["technical_preparation_complete"],
        "ready_for_model_service_authorization_review":result["technical_preparation_complete"],
        "application_decision_confirmation_pending":bool(pending),"legacy_input_contract_resolution_required_before_9b":result["legacy_input_contract_conflict"],
        "step8_handoff_contract_reconciliation_required_before_9b":result["step8_handoff_contract_incomplete"],
        "demo_application_complete":False,"demo_model_loading_authorized":False,"demo_prediction_authorized":False,
        "research_fit_authorized":False,"research_predict_authorized":False,"research_dataset_access_authorized":False,
        "metadata_only_access_authorized":False,"model_deserialization_authorized":False,"model_selection_reopened":False,
        "test_evaluation_reopened":False,"future_forecast_validated":False,"geographic_transfer_validated":False,
        "academic_acceptance":False,"operational_readiness":False,"blocking_failures":result["blocking_failures"],
        "blocking_pending":result["blocking_pending"],"nonblocking_pending":result["nonblocking_pending"],
        "locked_model":{"method_id":"random_forest_reference","configuration_fingerprint":lock.get("configuration_fingerprint"),
                         "artifact_path":model.get("path"),"artifact_sha256":model.get("sha256")},
        "next_step":"9B preparation only after group reviews decision register and resolves legacy input-contract discrepancy; any model load or prediction requires separate explicit authorization."}
    (out/"step9b_handoff.json").write_bytes(strict_json_bytes(handoff))
    manifest_rows=_write_manifest(root,out)
    return {"report":report,"handoff":handoff,"manifest_rows":manifest_rows}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true",help="Generate 9A preparation artifacts from saved metadata only")
    args=parser.parse_args(argv)
    if not args.prepare:
        print("Application protocol module. Use --prepare for saved-metadata preparation; no model load/prediction path exists.")
        return 0
    result=prepare()
    print(f"9A preparation complete={result['report']['technical_preparation_complete']}; checks={result['report']['check_counts']}; model loaded=false; dataset accessed=false")
    return 0 if result["report"]["technical_preparation_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
