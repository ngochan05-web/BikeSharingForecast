"""Read-only loading and validation of accepted summary artifacts for Dashboard."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from bikeflow_app.exceptions import ArtifactError


CONTRACT_PATH = Path("outputs/application/submission_integrity/dashboard_data_contract.json")
ALLOWED_IDS = frozenset({
    "data_quality", "cleaning", "split", "test_metrics", "test_baselines",
    "test_success", "model_lock", "refit_report", "refit_diagnostics",
    "feature_families", "feature_groups", "limitations", "demo_single",
    "demo_daily", "demo_report",
})
SNAPSHOT_PATH = "outputs/application/submission_integrity/dashboard_snapshot.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


class DashboardArtifactService:
    """Exact-path, SHA-pinned read access for a small set of approved summaries."""

    def __init__(self, workspace_root: Path, contract_path: Path | None = None):
        self.root = workspace_root.resolve()
        self.contract_path = contract_path or (self.root / CONTRACT_PATH)
        self.read_count = 0
        try:
            contract = _strict_json(self.contract_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Dashboard data contract không đọc được hoặc JSON không hợp lệ.") from exc
        if contract.get("contract_id") != "bikeflow_dashboard_summary_sources":
            raise ArtifactError("Dashboard data contract không đúng định danh.")
        if contract.get("snapshot_path") != SNAPSHOT_PATH:
            raise ArtifactError("Dashboard chỉ chấp nhận snapshot nguồn đã khóa.")
        self.contract = contract
        self.entries = contract.get("sources", {})
        if not isinstance(self.entries, dict) or set(self.entries) != ALLOWED_IDS:
            raise ArtifactError("Dashboard registry thiếu hoặc có nguồn ngoài allowlist.")
        snapshot_path = self._safe_path(SNAPSHOT_PATH)
        expected_snapshot = contract.get("snapshot_sha256", "")
        if not snapshot_path.is_file() or not expected_snapshot or _sha256(snapshot_path) != expected_snapshot:
            raise ArtifactError("Snapshot 9C không khớp digest đã ghim trong Dashboard contract.")
        try:
            snapshot = _strict_json(snapshot_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Snapshot bảo vệ nguồn không hợp lệ.") from exc
        protected = snapshot.get("files", []) + snapshot.get("new_path_checksums", [])
        self.protected = {entry.get("path"): entry.get("sha256") for entry in protected}

    def _safe_path(self, relative_path: str) -> Path:
        candidate = PurePosixPath(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative_path:
            raise ArtifactError("Dashboard artifact path không an toàn.")
        if not candidate.parts or candidate.parts[0].lower() == "data":
            raise ArtifactError("Dashboard không được phép truy cập dataset.")
        resolved = (self.root / Path(*candidate.parts)).resolve()
        if self.root not in resolved.parents:
            raise ArtifactError("Dashboard artifact nằm ngoài workspace tin cậy.")
        return resolved

    def _verified_path(self, artifact_id: str, expected_format: str) -> tuple[dict[str, Any], Path]:
        if artifact_id not in ALLOWED_IDS:
            raise ArtifactError("Artifact ID không thuộc allowlist Dashboard.")
        entry = self.entries[artifact_id]
        rel = entry.get("relative_path", "")
        path = self._safe_path(rel)
        if path.suffix.lower() != f".{expected_format}" or entry.get("format") != expected_format:
            raise ArtifactError("Định dạng artifact không khớp contract.")
        expected_digest = entry.get("sha256", "")
        if self.protected.get(rel) != expected_digest:
            raise ArtifactError("Artifact digest không khớp snapshot 9C.")
        if not path.is_file() or path.stat().st_size != entry.get("size_bytes"):
            raise ArtifactError("Artifact summary bị thiếu hoặc sai kích thước.")
        if _sha256(path) != expected_digest:
            raise ArtifactError("Artifact summary không khớp SHA-256 canonical.")
        self.read_count += 1
        return entry, path

    def read_json(self, artifact_id: str) -> dict[str, Any]:
        _, path = self._verified_path(artifact_id, "json")
        try:
            value = _strict_json(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError(f"JSON summary không hợp lệ: {path.name}.") from exc
        if not isinstance(value, dict):
            raise ArtifactError("JSON summary phải là object.")
        return value

    def read_csv(self, artifact_id: str) -> pd.DataFrame:
        entry, path = self._verified_path(artifact_id, "csv")
        try:
            frame = pd.read_csv(path)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            raise ArtifactError(f"CSV summary không hợp lệ: {path.name}.") from exc
        expected_columns = entry.get("columns", [])
        if frame.columns.duplicated().any() or list(frame.columns) != expected_columns:
            raise ArtifactError(f"CSV schema không khớp contract: {path.name}.")
        return frame


def _number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"Giá trị số không hợp lệ: {label}.") from exc
    if not math.isfinite(result):
        raise ArtifactError(f"Giá trị không hữu hạn: {label}.")
    return result


def load_dashboard_data(workspace_root: Path, contract_path: Path | None = None) -> dict[str, Any]:
    """Load only accepted summary artifacts; never loads datasets or model objects."""
    service = DashboardArtifactService(workspace_root, contract_path)
    quality = service.read_json("data_quality")
    cleaning = service.read_json("cleaning")
    splits = service.read_csv("split")
    metrics = service.read_csv("test_metrics")
    baselines = service.read_csv("test_baselines")
    success = service.read_csv("test_success")
    lock = service.read_json("model_lock")
    refit = service.read_json("refit_report")
    diagnostics = service.read_csv("refit_diagnostics")
    families = service.read_csv("feature_families")
    groups = service.read_csv("feature_groups")
    limitations = service.read_csv("limitations")
    demo_single = service.read_csv("demo_single")
    demo_daily = service.read_json("demo_daily")
    demo_report = service.read_json("demo_report")

    overview = quality.get("overview", {})
    duplicates = quality.get("duplicates", {})
    time_series = quality.get("time_series", {})
    if not overview or not time_series or not len(splits):
        raise ArtifactError("Thiếu nội dung dataset hoặc temporal split summary.")
    split_required = {"split_name", "row_count", "row_percentage", "start_timestamp", "end_timestamp"}
    if not split_required.issubset(splits.columns):
        raise ArtifactError("Temporal split summary thiếu trường bắt buộc.")
    split_rows = {str(row.split_name): row for row in splits.itertuples(index=False)}
    if not {"train", "validation", "test"}.issubset(split_rows):
        raise ArtifactError("Temporal split summary không có đủ train/validation/test.")
    counts = {name: int(_number(row.row_count, f"{name}.row_count")) for name, row in split_rows.items()}
    total = int(_number(overview.get("row_count"), "overview.row_count"))
    if sum(counts.values()) != total:
        raise ArtifactError("Tổng số split rows không khớp observed dataset rows.")

    clipped = metrics.loc[(metrics["prediction_type"] == "clipped") & (metrics["evaluation_scope"] == "observed_test_rows")]
    needed = {"method_id", "mae", "rmse", "r2", "n_samples", "prediction_type", "evaluation_scope"}
    if not needed.issubset(metrics.columns) or len(clipped) != 4:
        raise ArtifactError("Final Test metrics schema/scope không hợp lệ.")
    metric_map = {row.method_id: row for row in clipped.itertuples(index=False)}
    methods = ["global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"]
    if set(metric_map) != set(methods):
        raise ArtifactError("Final Test comparison thiếu hoặc thừa phương pháp.")
    comparison = []
    labels = {"global_mean": "Global Mean", "hourly_mean": "Hourly Mean", "hour_workingday_mean": "Hour × Workingday", "random_forest_reference": "Random Forest Reference"}
    for method in methods:
        row = metric_map[method]
        comparison.append({"method_id": method, "method": labels[method], "mae": _number(row.mae, f"{method}.mae"), "rmse": _number(row.rmse, f"{method}.rmse"), "r2": _number(row.r2, f"{method}.r2"), "n_samples": int(row.n_samples), "scope": row.evaluation_scope})
    baseline_required = {"candidate_method", "candidate_clipped_mae", "candidate_rmse", "candidate_r2"}
    if not baseline_required.issubset(baselines.columns):
        raise ArtifactError("Baseline comparison thiếu trường bắt buộc.")
    baseline_map = {str(row.candidate_method): row for row in baselines.itertuples(index=False)}
    for item in comparison:
        baseline_row = baseline_map.get(item["method_id"])
        if baseline_row is None or not all(math.isclose(item[key], _number(getattr(baseline_row, source), f"baseline.{source}"), rel_tol=1e-12, abs_tol=1e-12) for key, source in (("mae", "candidate_clipped_mae"), ("rmse", "candidate_rmse"), ("r2", "candidate_r2"))):
            raise ArtifactError("Baseline summary không nhất quán với canonical Final Test metrics.")
    selected = success.loc[(success["method_id"] == "random_forest_reference") & (success["is_selected_model"].astype(str).str.lower() == "true")]
    if len(selected) != 1:
        raise ArtifactError("Success assessment không xác định duy nhất model đã khóa.")
    success_row = selected.iloc[0]
    model_rows = diagnostics.loc[diagnostics["method_id"] == lock.get("selected_method_id")]
    if len(model_rows) != 1 or lock.get("selected_method_id") != "random_forest_reference":
        raise ArtifactError("Model lock và refit diagnostics không khớp.")
    diag = model_rows.iloc[0]
    if not bool(refit.get("final_refit_complete")):
        raise ArtifactError("Final refit report không xác nhận hoàn tất.")
    if len(demo_single) != 1 or int(demo_daily.get("prediction_rows", 0)) != 24:
        raise ArtifactError("Demo summaries thiếu số dòng dự kiến.")
    if demo_report.get("model_id") != lock.get("selected_method_id") or demo_daily.get("model_id") != lock.get("selected_method_id"):
        raise ArtifactError("Demo provenance không khớp model lock.")
    single = demo_single.iloc[0]
    if str(single.get("assumption_label", "")).strip() == "" or demo_daily.get("ground_truth_available") is not False:
        raise ArtifactError("Demo summary thiếu nhãn giả định/no-ground-truth.")

    return {
        "provenance": {key: {"artifact_id": key, "relative_path": value["relative_path"], "sha256": value["sha256"], "research_scope": value.get("research_scope", "saved accepted summary")} for key, value in service.entries.items()},
        "dataset": {"name": "UCI Bike Sharing hourly data", "source": "UCI Bike Sharing", "geography": "Washington D.C., Hoa Kỳ", "period": f"{time_series.get('timestamp_min', '')[:4]}–{time_series.get('timestamp_max', '')[:4]}", "rows": total, "raw_columns": int(overview.get("column_count", 0)), "cleaned_columns": int(cleaning.get("shape_after", [0, 0])[1]), "missing_values": int(overview.get("total_missing_values", 0)), "duplicates": int(duplicates.get("fully_duplicated_rows", 0)), "missing_hours": int(time_series.get("missing_hour_count", 0)), "source_scope": "Accepted data understanding/cleaning summaries; no dataset read."},
        "splits": [{"name": name, "rows": counts[name], "percentage": _number(split_rows[name].row_percentage, f"{name}.percentage"), "start": str(split_rows[name].start_timestamp), "end": str(split_rows[name].end_timestamp)} for name in ("train", "validation", "test")],
        "metrics": comparison,
        "goal": {"threshold_mae": _number(success_row.target_mae, "success.target_mae"), "improvement_pct": _number(success_row.improvement_pct, "success.improvement_pct"), "criterion_met": str(success_row.criterion_met).lower() == "true", "target_pct": 20.0},
        "model": {"method_id": lock["selected_method_id"], "family": lock["model_family"], "configuration_fingerprint": lock["configuration_fingerprint"], "configuration": lock["estimator_configuration"], "raw_feature_count": len(lock["raw_feature_schema"]), "parent_feature_count": len(lock["raw_feature_schema"]) + len(lock["engineered_feature_schema"]), "transformed_feature_count": int(diag["transformed_feature_count"]), "trees": int(diag["n_estimators_fitted"]), "random_state": int(diag["random_state"]), "final_refit_complete": bool(refit["final_refit_complete"]), "model_artifact_available": True, "historically_verified": True, "current_runtime_loaded": False, "prediction_authorized": False, "selection_criterion": "Outer validation clipped MAE theo selection protocol đã khóa; Final Test chỉ dùng đánh giá cuối."},
        "feature_families": families.to_dict(orient="records"),
        "feature_groups": groups.head(3).to_dict(orient="records"),
        "demo": {"single_timestamp": str(single["timestamp"]), "single_prediction": _number(single["clipped_prediction"], "demo.single_prediction"), "daily": demo_daily, "assumption_label": str(single["assumption_label"]), "ground_truth_available": False, "accuracy_metrics_computed": False},
        "limitations": limitations.loc[limitations["evidence_status"].astype(str).str.upper() == "OBSERVED", ["limitation_id", "limitation", "potential_impact"]].head(8).to_dict(orient="records"),
        "artifact_reads": service.read_count,
    }
