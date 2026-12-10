"""Read-only, SHA-pinned access to accepted Step 4 EDA aggregates and figures."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from PIL import Image

from bikeflow_app.exceptions import ArtifactError


CONTRACT_PATH = Path("outputs/application/analytics/analytics_data_contract.json")
SNAPSHOT_PATH = "outputs/verification/application_9d3_protected_sha256_before.json"
PINNED_SNAPSHOT_SHA256 = "ff299f5d95294cbc768c7d3462151df9f54838482fdb5681ca29a1f69f178b4b"
ALLOWED_SOURCE_PATHS = {
    "eda_scope": "outputs/eda/eda_scope.json",
    "eda_report": "outputs/eda/eda_report.json",
    "canonical_application_input_contract": "outputs/application/preparation/reconciliation/canonical_application_input_contract.json",
    "historical_engineered_schema": "outputs/preprocessing/engineered_feature_schema.json",
    "target_statistics": "outputs/eda/tables/target_statistics.csv",
    "monthly_demand": "outputs/eda/tables/monthly_demand.csv",
    "hourly_demand": "outputs/eda/tables/hourly_demand.csv",
    "hour_weekday_mean": "outputs/eda/tables/hour_weekday_mean.csv",
    "hour_weekday_count": "outputs/eda/tables/hour_weekday_count.csv",
    "seasonal_demand": "outputs/eda/tables/seasonal_demand.csv",
    "weather_demand": "outputs/eda/tables/weather_demand.csv",
    "temperature_demand": "outputs/eda/tables/temperature_demand.csv",
    "humidity_demand": "outputs/eda/tables/humidity_demand.csv",
    "windspeed_demand": "outputs/eda/tables/windspeed_demand.csv",
    "weather_correlations": "outputs/eda/tables/weather_correlations.csv",
    "workingday_demand": "outputs/eda/tables/workingday_demand.csv",
    "workingday_hourly_demand": "outputs/eda/tables/workingday_hourly_demand.csv",
    "holiday_demand": "outputs/eda/tables/holiday_demand.csv",
    "holiday_hourly_demand": "outputs/eda/tables/holiday_hourly_demand.csv",
    "correlation_pearson": "outputs/eda/tables/correlation_pearson.csv",
    "correlation_spearman": "outputs/eda/tables/correlation_spearman.csv",
    "correlation_pair_counts": "outputs/eda/tables/correlation_pair_counts.csv",
    "eda_observations": "outputs/eda/eda_observations.csv",
    "feature_evidence": "outputs/eda/feature_evidence.csv",
    **{f"figure_{index:02d}": f"outputs/eda/figures/{index:02d}_{name}.png" for index, name in enumerate((
        "target_distribution", "demand_over_time", "hourly_demand", "hour_weekday_heatmap",
        "seasonal_demand", "weather_demand", "temperature_vs_demand", "humidity_vs_demand",
        "windspeed_vs_demand", "workingday_hourly_demand", "holiday_demand", "correlation_heatmap",
    ), start=1)},
}
EXCLUDED_DAILY_TABLE = "outputs/eda/tables/daily_demand.csv"
CORRELATION_FEATURES = ("temp", "atemp", "hum", "windspeed", "cnt")
ANALYTICS_ACCESS_SCOPE = "application:data_analytics"
BOOTSTRAP_SCOPE = "application:trusted_policy_bootstrap"


def _source_classification(source_id: str) -> str | None:
    """Code-owned classification; it never probes file content to grant access."""
    if source_id.startswith("figure_") and source_id in ALLOWED_SOURCE_PATHS:
        return "approved_eda_figure"
    if source_id in {"eda_observations", "feature_evidence"}:
        return "approved_eda_register"
    if source_id in {"eda_scope", "eda_report", "canonical_application_input_contract", "historical_engineered_schema"}:
        return "approved_research_metadata"
    if source_id in ALLOWED_SOURCE_PATHS:
        return "approved_aggregate_summary"
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_bytes(content: bytes) -> Any:
    return json.loads(
        content.decode("utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


def _finite_numeric(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    for column in columns:
        if column not in frame.columns:
            raise ArtifactError(f"Thiếu cột số {label}.{column}.")
        try:
            values = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ArtifactError(f"Cột số không hợp lệ: {label}.{column}.") from exc
        if values.isna().any() or not values.map(math.isfinite).all():
            raise ArtifactError(f"Cột có giá trị thiếu hoặc không hữu hạn: {label}.{column}.")
        frame[column] = values


class AnalyticsArtifactService:
    """Fail-closed access to explicitly approved EDA summaries and figures."""

    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()
        self.contract_path = (self.root / CONTRACT_PATH).resolve()
        self.read_count = 0
        self.verification_count = 0
        self.figure_read_count = 0
        self.access_audit: list[dict[str, Any]] = []
        contract_bytes = self._bootstrap_read(self.contract_path, "trusted_contract")
        try:
            self.contract = _strict_json_bytes(contract_bytes)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Analytics contract không đọc được hoặc JSON không hợp lệ.") from exc
        if self.contract.get("contract_id") != "bikeflow_eda_analytics_sources":
            raise ArtifactError("Analytics contract sai định danh.")
        if self.contract.get("snapshot_path") != SNAPSHOT_PATH:
            raise ArtifactError("Analytics chỉ chấp nhận snapshot 9D.3 đã khóa.")
        if self.contract.get("snapshot_sha256") != PINNED_SNAPSHOT_SHA256:
            raise ArtifactError("Analytics contract không khớp digest snapshot đã ghim trong source.")
        self.entries = self.contract.get("sources")
        if not isinstance(self.entries, dict) or set(self.entries) != set(ALLOWED_SOURCE_PATHS):
            raise ArtifactError("Analytics registry thiếu hoặc có source ngoài allowlist.")
        for source_id, expected_path in ALLOWED_SOURCE_PATHS.items():
            entry = self.entries[source_id]
            if entry.get("relative_path") != expected_path:
                raise ArtifactError(f"Analytics path không thuộc allowlist: {source_id}.")
            if entry.get("access_mode") != "content":
                raise ArtifactError(f"Analytics source không được phép đọc nội dung: {source_id}.")
        self.snapshot_path = self._safe_path(SNAPSHOT_PATH)
        snapshot_bytes = self._bootstrap_read(self.snapshot_path, "pinned_snapshot")
        if hashlib.sha256(snapshot_bytes).hexdigest() != self.contract["snapshot_sha256"]:
            raise ArtifactError("Protected snapshot 9D.3 sai SHA-256.")
        snapshot = _strict_json_bytes(snapshot_bytes)
        protected = {row["path"]: row["sha256"] for row in snapshot.get("files", [])}
        self.protected = protected
        if set(self.contract.get("required_source_ids", [])) != set(self.entries):
            raise ArtifactError("Analytics required source IDs không khớp registry.")
        if EXCLUDED_DAILY_TABLE in {entry.get("relative_path") for entry in self.entries.values()}:
            raise ArtifactError("Daily per-date aggregate bị loại khỏi content access.")

    def _bootstrap_read(self, path: Path, artifact_id: str) -> bytes:
        """Permit only fixed policy metadata needed to make later decisions."""
        expected = {
            "trusted_contract": (self.root / CONTRACT_PATH).resolve(),
            "pinned_snapshot": (self.root / SNAPSHOT_PATH).resolve(),
        }.get(artifact_id)
        event = {
            "artifact_id": artifact_id,
            "requested_operation": "bootstrap_policy_metadata_read",
            "authorization_decision": "ALLOW" if expected == path.resolve() else "DENY",
            "reason_code": "fixed_code_owned_policy_metadata" if expected == path.resolve() else "untrusted_bootstrap_path",
            "access_scope": BOOTSTRAP_SCOPE,
            "content_io_attempted": False,
            "content_io_completed": False,
            "verification_result": "PENDING",
        }
        self.access_audit.append(event)
        if expected is None or expected != path.resolve():
            raise ArtifactError("Analytics policy bootstrap path không được phép.")
        event["content_io_attempted"] = True
        try:
            content = path.read_bytes()
        except OSError:
            event["authorization_decision"] = "AUTHORIZED_BOOTSTRAP_READ_FAILED"
            event["verification_result"] = "FAIL_READ"
            raise
        event["content_io_completed"] = True
        event["authorization_decision"] = "AUTHORIZED_BOOTSTRAP_READ_COMPLETED"
        event["verification_result"] = "PASS_FIXED_PATH"
        return content

    def authorize_access(self, source_id: str, operation: str, *, scope: str = ANALYTICS_ACCESS_SCOPE) -> dict[str, Any]:
        """Authorize an artifact operation using code-owned classification before I/O."""
        entry = self.entries.get(source_id) if isinstance(source_id, str) else None
        classification = _source_classification(source_id) if isinstance(source_id, str) else None
        expected_kind = {"read_json": "json", "read_csv": "csv", "read_figure": "png"}.get(operation)
        expected_path = ALLOWED_SOURCE_PATHS.get(source_id) if isinstance(source_id, str) else None
        policy_ok = bool(
            scope == ANALYTICS_ACCESS_SCOPE
            and classification is not None
            and operation in {"read_json", "read_csv", "read_figure"}
            and entry is not None
            and entry.get("access_mode") == "content"
            and entry.get("relative_path") == expected_path
            and entry.get("kind") == expected_kind
        )
        reason = "approved_allowlist_scope_operation_and_classification" if policy_ok else "unknown_restricted_or_scope_operation_mismatch"
        event = {
            "artifact_id": source_id,
            "artifact_classification": classification or "unknown",
            "requested_operation": operation,
            "authorization_decision": "ALLOW" if policy_ok else "DENY",
            "reason_code": reason,
            "access_scope": scope,
            "content_io_attempted": False,
            "content_io_completed": False,
            "verification_result": "NOT_RUN",
        }
        self.access_audit.append(event)
        if not policy_ok:
            raise ArtifactError(f"Analytics artifact không thuộc allowlist hoặc không được phép; từ chối trước content I/O: {source_id}.")
        return event

    def _safe_path(self, relative_path: str) -> Path:
        candidate = PurePosixPath(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative_path:
            raise ArtifactError("Analytics artifact path không an toàn.")
        if not candidate.parts or candidate.parts[0].lower() == "data":
            raise ArtifactError("Analytics không được phép truy cập thư mục data/.")
        resolved = (self.root / Path(*candidate.parts)).resolve()
        if self.root not in resolved.parents or resolved == self.root:
            raise ArtifactError("Analytics artifact nằm ngoài workspace tin cậy.")
        return resolved

    def _verified_path(self, source_id: str, expected_kind: str) -> tuple[dict[str, Any], Path, dict[str, Any]]:
        operation = {"json": "read_json", "csv": "read_csv", "png": "read_figure"}.get(expected_kind, "unknown")
        event = self.authorize_access(source_id, operation)
        try:
            entry = self.entries[source_id]
            relative = entry["relative_path"]
            if relative != ALLOWED_SOURCE_PATHS[source_id]:
                raise ArtifactError(f"Analytics path không khớp mã nguồn allowlist: {source_id}.")
            path = self._safe_path(relative)
            if entry.get("kind") != expected_kind or path.suffix.lower() != f".{expected_kind}":
                raise ArtifactError(f"Analytics format không khớp contract: {source_id}.")
            digest = entry.get("sha256", "")
            if self.protected.get(relative) != digest:
                raise ArtifactError(f"Analytics SHA không khớp protected snapshot: {source_id}.")
            if not path.is_file() or path.stat().st_size != entry.get("size_bytes"):
                raise ArtifactError(f"Analytics artifact thiếu hoặc sai kích thước: {source_id}.")
            event["content_io_attempted"] = True
            if _sha256(path) != digest:
                event["verification_result"] = "FAIL_SHA256"
                raise ArtifactError(f"Analytics artifact sai SHA-256: {source_id}.")
            self.verification_count += 1
            event["verification_result"] = "PASS_SHA256"
            return entry, path, event
        except Exception:
            if event["verification_result"] == "NOT_RUN":
                event["verification_result"] = "FAIL_CLOSED"
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED" if event["content_io_attempted"] else "DENY"
            raise

    @staticmethod
    def _complete_read(event: dict[str, Any]) -> None:
        event["content_io_attempted"] = True
        event["content_io_completed"] = True
        event["authorization_decision"] = "AUTHORIZED_READ_COMPLETED"
        if event["verification_result"] == "PASS_SHA256":
            event["verification_result"] = "PASS_SHA256_AND_PARSE"

    def read_json(self, source_id: str) -> dict[str, Any]:
        _, path, event = self._verified_path(source_id, "json")
        try:
            value = _strict_json_bytes(path.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            event["content_io_completed"] = True
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_PARSE"
            raise ArtifactError(f"Analytics JSON không hợp lệ: {source_id}.") from exc
        if not isinstance(value, dict):
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_SCHEMA"
            raise ArtifactError("Analytics JSON phải là object.")
        self._complete_read(event)
        self.read_count += 1
        return value

    def read_csv(self, source_id: str) -> pd.DataFrame:
        entry, path, event = self._verified_path(source_id, "csv")
        try:
            frame = pd.read_csv(path, keep_default_na=False)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            event["content_io_completed"] = True
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_PARSE"
            raise ArtifactError(f"Analytics CSV không hợp lệ: {source_id}.") from exc
        expected = entry.get("columns", [])
        if frame.columns.duplicated().any() or list(frame.columns) != expected:
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_SCHEMA"
            raise ArtifactError(f"Analytics CSV schema không khớp: {source_id}.")
        if not set(entry.get("required_columns", [])).issubset(frame.columns):
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_REQUIRED_COLUMNS"
            raise ArtifactError(f"Analytics CSV thiếu required columns: {source_id}.")
        try:
            _finite_numeric(frame, entry.get("numeric_columns", []), source_id)
        except ArtifactError:
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_NUMERIC_VALIDATION"
            raise
        if frame.empty:
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_EMPTY"
            raise ArtifactError(f"Analytics aggregate rỗng: {source_id}.")
        self._complete_read(event)
        self.read_count += 1
        return frame

    def read_figure(self, source_id: str) -> tuple[bytes, dict[str, Any]]:
        entry, path, event = self._verified_path(source_id, "png")
        try:
            content = path.read_bytes()
            event["content_io_completed"] = True
            with Image.open(io.BytesIO(content)) as image:
                if image.format != "PNG":
                    raise ArtifactError(f"Figure không phải PNG: {source_id}.")
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                width, height = image.size
        except (OSError, ValueError) as exc:
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_IMAGE_DECODE"
            raise ArtifactError(f"EDA figure hỏng hoặc không đọc được: {source_id}.") from exc
        expected = entry.get("figure_metadata", {})
        if expected.get("width") != width or expected.get("height") != height:
            event["authorization_decision"] = "AUTHORIZED_READ_FAILED"
            event["verification_result"] = "FAIL_IMAGE_METADATA"
            raise ArtifactError(f"EDA figure dimensions không khớp report: {source_id}.")
        self._complete_read(event)
        self.figure_read_count += 1
        self.read_count += 1
        return content, entry


def _validate_correlations(pearson: pd.DataFrame, spearman: pd.DataFrame, counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrices = []
    for name, frame in (("Pearson", pearson), ("Spearman", spearman), ("pair counts", counts)):
        if frame.columns[0] != "Unnamed: 0":
            raise ArtifactError(f"Correlation {name} thiếu cột biến hàng đã lưu.")
        result = frame.set_index("Unnamed: 0")
        if list(result.index.astype(str)) != list(CORRELATION_FEATURES) or list(result.columns.astype(str)) != list(CORRELATION_FEATURES):
            raise ArtifactError(f"Correlation {name} không có đủ biến hoặc sai thứ tự.")
        if result.index.has_duplicates or result.columns.has_duplicates:
            raise ArtifactError(f"Correlation {name} có khóa trùng.")
        values = result.to_numpy(dtype=float)
        if not all(math.isfinite(float(value)) for value in values.ravel()):
            raise ArtifactError(f"Correlation {name} có giá trị không hữu hạn.")
        if name != "pair counts" and ((values < -1).any() or (values > 1).any() or not pd.DataFrame(values).equals(pd.DataFrame(values).T)):
            raise ArtifactError(f"Correlation {name} ngoài miền hoặc không đối xứng.")
        matrices.append(result)
    return matrices[0], matrices[1], matrices[2]


def load_analytics_data(workspace_root: Path) -> dict[str, Any]:
    """Load only report, aggregate tables, evidence registers, and saved PNGs."""
    service = AnalyticsArtifactService(workspace_root)
    scope = service.read_json("eda_scope")
    report = service.read_json("eda_report")
    table_ids = [key for key, entry in service.entries.items() if entry.get("kind") == "csv" and key not in {"eda_observations", "feature_evidence"}]
    tables = {key: service.read_csv(key) for key in table_ids}
    observations = service.read_csv("eda_observations")
    evidence = service.read_csv("feature_evidence")
    figures = {}
    for index, item in enumerate(report.get("figures", []), start=1):
        source_id = f"figure_{index:02d}"
        if item.get("path") != ALLOWED_SOURCE_PATHS.get(source_id):
            raise ArtifactError("EDA report figure path không khớp code allowlist.")
        content, entry = service.read_figure(source_id)
        if len(content) != item.get("bytes"):
            raise ArtifactError(f"EDA figure size không khớp report: {source_id}.")
        figures[source_id] = {"bytes": content, "metadata": item, "provenance": entry}
    if len(figures) != 12 or len(report.get("statistical_tables", [])) != 19:
        raise ArtifactError("EDA report không kê đủ inventory figure/table đã nghiệm thu.")

    train = scope.get("boundaries", {}).get("regions", {}).get("train", {})
    data_scope = report.get("data_scope", {})
    if not scope.get("scope_row_count") or int(scope["scope_row_count"]) != int(train.get("row_count", -1)):
        raise ArtifactError("EDA scope train count không nhất quán.")
    train_rows = int(scope["scope_row_count"])
    if int(data_scope.get("train_rows", -1)) != train_rows or scope.get("scope_start") != data_scope.get("train_start") or scope.get("scope_end") != data_scope.get("train_end"):
        raise ArtifactError("EDA scope JSON/report không khớp.")
    target = tables["target_statistics"]
    if len(target) != 1 or int(target.iloc[0]["count"]) != train_rows:
        raise ArtifactError("Target statistics không khớp train scope.")
    monthly = tables["monthly_demand"]
    if monthly["year_month"].duplicated().any() or (monthly["observed_hours"].astype(int) + monthly["missing_hours"].astype(int) != monthly["expected_hours"].astype(int)).any():
        raise ArtifactError("Monthly aggregate có khóa trùng hoặc coverage không nhất quán.")
    if int(monthly["observed_hours"].astype(int).sum()) != train_rows:
        raise ArtifactError("Monthly observed hours không khớp Train scope.")
    hourly = tables["hourly_demand"]
    if list(sorted(hourly["hour"].astype(int))) != list(range(24)) or hourly["hour"].duplicated().any() or int(hourly["count"].sum()) != train_rows:
        raise ArtifactError("Hourly aggregate thiếu giờ, khóa trùng hoặc count sai.")
    for table_id in ("seasonal_demand", "weather_demand", "workingday_demand", "holiday_demand"):
        frame = tables[table_id]
        if "count" not in frame or int(frame["count"].sum()) != train_rows:
            raise ArtifactError(f"Aggregate count không khớp train scope: {table_id}.")
    if sorted(tables["seasonal_demand"]["group"].astype(int).tolist()) != [1, 2, 3, 4]:
        raise ArtifactError("Season codes ngoài miền EDA đã lưu.")
    if sorted(tables["weather_demand"]["group"].astype(int).tolist()) != [1, 2, 3, 4]:
        raise ArtifactError("Weather categories ngoài miền EDA đã lưu.")
    for table_id, key in (("workingday_demand", "group"), ("holiday_demand", "group")):
        if sorted(tables[table_id][key].astype(int).tolist()) != [0, 1]:
            raise ArtifactError(f"Binary group codes sai: {table_id}.")
    for table_id, keys, expected_rows in (("workingday_hourly_demand", ["workingday", "hr"], 48), ("holiday_hourly_demand", ["holiday", "hr"], 48)):
        frame = tables[table_id]
        if frame.duplicated(keys).any() or len(frame) != expected_rows or sorted(frame[keys[0]].astype(int).unique().tolist()) != [0, 1] or sorted(frame["hr"].astype(int).unique().tolist()) != list(range(24)):
            raise ArtifactError(f"Hour × day-type aggregate thiếu ô hoặc có khóa trùng: {table_id}.")
        if int(frame["count"].astype(int).sum()) != train_rows:
            raise ArtifactError(f"Hour × day-type counts không khớp Train scope: {table_id}.")
    for table_id in ("temperature_demand", "humidity_demand", "windspeed_demand"):
        frame = tables[table_id]
        if len(frame) != 10 or (frame["bin_lower"].astype(float) >= frame["bin_upper"].astype(float)).any():
            raise ArtifactError(f"Environmental bins thiếu hoặc sai thứ tự biên: {table_id}.")
    hour_mean = tables["hour_weekday_mean"]
    hour_count = tables["hour_weekday_count"]
    if list(hour_mean.columns) != list(hour_count.columns) or hour_mean.shape != (7, 25) or hour_count.shape != (7, 25):
        raise ArtifactError("Hour-by-weekday aggregate matrix schema sai.")
    if sorted(hour_mean["weekday"].astype(int).tolist()) != list(range(7)) or sorted(hour_count["weekday"].astype(int).tolist()) != list(range(7)):
        raise ArtifactError("Weekday matrix phải dùng mã 0=Sunday đến 6=Saturday.")
    if int(hour_count.drop(columns="weekday").to_numpy(dtype=int).sum()) != train_rows:
        raise ArtifactError("Weekday/hour cell counts không khớp train scope.")
    pearson, spearman, pair_counts = _validate_correlations(tables["correlation_pearson"], tables["correlation_spearman"], tables["correlation_pair_counts"])
    if not (pair_counts.to_numpy(dtype=int) == train_rows).all():
        raise ArtifactError("Correlation pair counts không khớp train scope.")
    if len(observations) != 12 or len(evidence) != 24:
        raise ArtifactError("EDA observation/feature evidence row counts không khớp accepted report.")
    if "review_status" not in observations or observations["review_status"].astype(str).eq("").any():
        raise ArtifactError("Observation review status bị thiếu.")
    if "student_observation" not in observations or "student_decision" not in evidence:
        raise ArtifactError("Student-owned fields không còn trong EDA registers.")
    if observations["figure_id"].astype(str).str.zfill(2).duplicated().any() or observations["figure_id"].astype(str).str.zfill(2).tolist() != [f"{index:02d}" for index in range(1, 13)]:
        raise ArtifactError("Observation register figure IDs bị thiếu, trùng hoặc sai thứ tự.")
    canonical = service.read_json("canonical_application_input_contract")
    historical_schema = service.read_json("historical_engineered_schema")
    raw_schema = canonical.get("input_schema", {}).get("ordered_raw_features", [])
    engineering = canonical.get("feature_engineering_schema", {})
    if len(raw_schema) != 11 or len(engineering.get("ordered_features", [])) != 18 or len(engineering.get("derived_features", [])) != 7:
        raise ArtifactError("Canonical feature schema không khớp input contract đã khóa.")
    if len(historical_schema.get("all_feature_columns", [])) != 20:
        raise ArtifactError("Historical engineered schema không khớp cấu hình lịch sử đã lưu.")
    return {
        "read_count": service.read_count,
        "verification_count": service.verification_count,
        "figure_read_count": service.figure_read_count,
        "access_audit": service.access_audit,
        "scope": scope,
        "report": report,
        "model_schema": {
            "raw_features": [item["name"] for item in raw_schema],
            "raw_feature_definitions": raw_schema,
            "parent_features": engineering["ordered_features"],
            "derived_features": engineering["derived_features"],
            "transformed_feature_count": canonical.get("fitted_preprocessing_schema", {}).get("transformed_feature_count"),
            "historical_features": historical_schema["all_feature_columns"],
            "historical_parent_count": len(historical_schema["all_feature_columns"]),
            "excluded_from_final": engineering.get("excluded_features", []),
        },
        "tables": tables,
        "observations": observations,
        "feature_evidence": evidence,
        "figures": figures,
        "correlations": {"pearson": pearson, "spearman": spearman, "pair_counts": pair_counts},
        "provenance": {source_id: {"relative_path": entry["relative_path"], "sha256": entry["sha256"], "research_step": entry["research_step"], "statistical_scope": entry["statistical_scope"], "access_mode": entry["access_mode"]} for source_id, entry in service.entries.items()},
        "excluded_daily_aggregate": {"relative_path": EXCLUDED_DAILY_TABLE, "reason": "Per-date aggregate rows are not loaded into the application; only the accepted static figure and scope metadata are shown."},
        "student_review": report.get("student_review", {}),
    }
