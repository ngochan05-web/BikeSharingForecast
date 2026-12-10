"""Read-only, checksum-pinned access to accepted dataset summary artifacts.

The service deliberately has no access path to raw or processed datasets.
It reads reports, registries, and documentation only.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from bikeflow_app.exceptions import ArtifactError


CONTRACT_PATH = Path("outputs/application/submission_integrity/dataset_data_contract.json")
SNAPSHOT_PATH = "outputs/application/submission_integrity/dataset_snapshot.json"
PINNED_SNAPSHOT_SHA256 = "93d3ac38169f62fa1d5a4c4631e99808e7289f2d5073ace38705e192fbe96f50"
ALLOWED_SOURCE_PATHS = {
    "quality_report": "outputs/data_understanding/data_quality_report.json",
    "cleaning_report": "outputs/data_cleaning/cleaning_report.json",
    "column_summary": "outputs/data_understanding/column_summary.csv",
    "descriptive_statistics": "outputs/data_understanding/descriptive_statistics.csv",
    "cleaning_decisions": "outputs/data_cleaning/cleaning_decisions.csv",
    "outlier_summary": "outputs/data_cleaning/outlier_summary.csv",
    "split_summary": "outputs/preprocessing/split_summary.csv",
    "feature_engineering_summary": "outputs/preprocessing/feature_engineering_summary.csv",
    "final_refit_diagnostics": "outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv",
    "canonical_contract": "outputs/application/preparation/reconciliation/canonical_application_input_contract.json",
    "model_lock": "outputs/model_selection/final_selection/final_model_configuration_lock.json",
    "historical_engineered_schema": "outputs/preprocessing/engineered_feature_schema.json",
    "historical_feature_schema": "outputs/preprocessing/feature_schema.json",
    "historical_preprocessing": "outputs/preprocessing/preprocessing_report.json",
    "final_refit_report": "outputs/final_evaluation/refit/final_refit_report.json",
    "data_sources": "docs/data_sources.md",
    "data_dictionary": "docs/data_dictionary.md",
}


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


def _finite_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"Giá trị số không hợp lệ: {label}.") from exc
    if not math.isfinite(number):
        raise ArtifactError(f"Giá trị không hữu hạn: {label}.")
    return number


class DatasetArtifactService:
    """Resolve and verify only registered summaries and documentation."""

    def __init__(self, workspace_root: Path, contract_path: Path | None = None):
        self.root = workspace_root.resolve()
        self.contract_path = contract_path or self.root / CONTRACT_PATH
        self.read_count = 0
        try:
            self.contract = _strict_json_bytes(self.contract_path.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Dataset data contract không đọc được hoặc JSON không hợp lệ.") from exc
        if self.contract.get("contract_id") != "bikeflow_dataset_summary_sources":
            raise ArtifactError("Dataset data contract không đúng định danh.")
        if self.contract.get("snapshot_path") != SNAPSHOT_PATH:
            raise ArtifactError("Dataset service chỉ chấp nhận snapshot 9D.1 đã khóa.")
        if self.contract.get("snapshot_sha256") != PINNED_SNAPSHOT_SHA256:
            raise ArtifactError("Dataset contract tham chiếu snapshot digest không được source xác nhận.")
        entries = self.contract.get("sources")
        if not isinstance(entries, dict) or set(entries) != set(ALLOWED_SOURCE_PATHS):
            raise ArtifactError("Dataset source allowlist bị thiếu.")
        self.entries = entries
        for source_id, expected_path in ALLOWED_SOURCE_PATHS.items():
            if self.entries[source_id].get("relative_path") != expected_path:
                raise ArtifactError(f"Đường dẫn nguồn không thuộc allowlist code: {source_id}.")
        snapshot_path = self._safe_path(SNAPSHOT_PATH)
        expected_snapshot = self.contract.get("snapshot_sha256", "")
        if not snapshot_path.is_file() or not expected_snapshot or _sha256(snapshot_path) != expected_snapshot:
            raise ArtifactError("Snapshot nguồn 9D.1 không khớp checksum đã khóa.")
        try:
            snapshot = _strict_json_bytes(snapshot_path.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError("Snapshot nguồn không hợp lệ.") from exc
        protected_entries = snapshot.get("files", []) + snapshot.get("new_path_checksums", [])
        self.protected = {row.get("path"): row.get("sha256") for row in protected_entries}
        if set(self.entries) != set(self.contract.get("required_source_ids", [])):
            raise ArtifactError("Dataset source registry không khớp allowlist đã khai báo.")

    def _safe_path(self, relative_path: str) -> Path:
        candidate = PurePosixPath(relative_path)
        normalized = relative_path.replace("\\", "/")
        if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative_path:
            raise ArtifactError("Đường dẫn artifact Dataset không an toàn.")
        if not candidate.parts or candidate.parts[0].lower() == "data":
            raise ArtifactError("Dataset service không được phép truy cập thư mục data/.")
        resolved = (self.root / Path(*candidate.parts)).resolve()
        if self.root not in resolved.parents or normalized.lower().startswith("data/"):
            raise ArtifactError("Artifact nằm ngoài workspace hoặc trỏ tới dataset.")
        return resolved

    def _verified_source(self, source_id: str, expected_kind: str) -> tuple[dict[str, Any], Path]:
        if source_id not in self.entries:
            raise ArtifactError("Source ID không thuộc allowlist Dataset.")
        entry = self.entries[source_id]
        if entry.get("kind") != expected_kind:
            raise ArtifactError("Loại artifact không khớp contract Dataset.")
        relative_path = entry.get("relative_path", "")
        path = self._safe_path(relative_path)
        if self.protected.get(relative_path) != entry.get("sha256"):
            raise ArtifactError(f"Checksum nguồn không khớp snapshot 9D.1: {source_id}.")
        try:
            if not path.is_file() or path.stat().st_size != entry.get("size_bytes"):
                raise ArtifactError(f"Artifact summary thiếu hoặc sai kích thước: {source_id}.")
            if _sha256(path) != entry.get("sha256"):
                raise ArtifactError(f"Artifact summary sai SHA-256: {source_id}.")
        except OSError as exc:
            raise ArtifactError(f"Không thể xác minh artifact summary: {source_id}.") from exc
        self.read_count += 1
        return entry, path

    def read_json(self, source_id: str) -> dict[str, Any]:
        _, path = self._verified_source(source_id, "json")
        try:
            value = _strict_json_bytes(path.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ArtifactError(f"JSON summary không hợp lệ: {source_id}.") from exc
        if not isinstance(value, dict):
            raise ArtifactError("JSON summary phải là object.")
        return value

    def read_csv(self, source_id: str) -> pd.DataFrame:
        entry, path = self._verified_source(source_id, "csv")
        try:
            frame = pd.read_csv(path)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            raise ArtifactError(f"CSV summary không hợp lệ: {source_id}.") from exc
        if frame.columns.duplicated().any() or list(frame.columns) != entry.get("columns"):
            raise ArtifactError(f"CSV schema không khớp contract: {source_id}.")
        if not set(entry.get("required_columns", [])).issubset(frame.columns):
            raise ArtifactError(f"CSV thiếu trường bắt buộc: {source_id}.")
        for column in entry.get("numeric_columns", []):
            try:
                values = pd.to_numeric(frame[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ArtifactError(f"Cột số không hợp lệ: {source_id}.{column}.") from exc
            if not values.map(math.isfinite).all():
                raise ArtifactError(f"Cột có giá trị không hữu hạn: {source_id}.{column}.")
            frame[column] = values
        return frame

    def read_text(self, source_id: str) -> str:
        _, path = self._verified_source(source_id, "text")
        try:
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise ArtifactError(f"Tài liệu nguồn không đọc được: {source_id}.") from exc


def _markdown_table(text: str, heading: str) -> list[dict[str, str]]:
    """Read the first Markdown table after a matching heading or at document top."""
    lines = text.splitlines()
    start = 0
    for index, line in enumerate(lines):
        if line.strip().lower().startswith(heading.lower()):
            start = index + 1
            break
    table_lines = [line.strip() for line in lines[start:] if line.strip().startswith("|")]
    if len(table_lines) < 2:
        return []
    split = lambda line: [cell.strip() for cell in line.strip().strip("|").split("|")]
    headers = split(table_lines[0])
    records = []
    for line in table_lines[2:]:
        values = split(line)
        if len(values) == len(headers):
            records.append(dict(zip(headers, values)))
    return records


def _column_role(name: str, raw_features: list[str], target: str, metadata: list[str], excluded: list[str]) -> str:
    if name in raw_features:
        return "Đầu vào mô hình cuối"
    if name == target:
        return "Biến mục tiêu"
    if name in metadata:
        return "Metadata / thứ tự thời gian"
    if name in {"casual", "registered"}:
        return "Loại khỏi đầu vào — leakage trực tiếp"
    if name in excluded:
        return "Loại khỏi schema cuối"
    return "Biến mô tả, không phải đầu vào cuối"


def _source_information(text: str) -> dict[str, str]:
    rows = _markdown_table(text, "# Nguồn")
    return {row.get("Thuộc tính", ""): row.get("Thông tin đã xác minh", "").strip().strip("`") for row in rows}


def _quality_rows(report: dict[str, Any], cleaning: dict[str, Any]) -> list[dict[str, Any]]:
    overview = report["overview"]
    duplicates = report["duplicates"]
    time_series = report["time_series"]
    rows: list[dict[str, Any]] = []

    def zero_check(label: str, value: Any, evidence: str) -> None:
        count = int(_finite_number(value, label))
        rows.append({"Kiểm tra": label, "Số lượng": count, "Trạng thái": "PASS" if count == 0 else "FAIL", "Bằng chứng": evidence})

    zero_check("Missing values trong bản ghi", overview["total_missing_values"], "Báo cáo chất lượng Bước 2")
    zero_check("Dòng trùng hoàn toàn", duplicates["fully_duplicated_rows"], "Báo cáo chất lượng Bước 2")
    zero_check("Identifier instant trùng", duplicates["duplicated_instant"], "Báo cáo chất lượng Bước 2")
    zero_check("Timestamp trùng", duplicates["duplicated_timestamp"], "Báo cáo chất lượng Bước 2")
    zero_check("Timestamp không hợp lệ", time_series["invalid_timestamp_count"], "Báo cáo chất lượng Bước 2")
    for name, item in report.get("domain_checks", {}).items():
        zero_check(f"Miền giá trị: {name}", item.get("invalid_count", 0), "Domain checks đã lưu")
    target = report.get("target_checks", {})
    zero_check("cnt = casual + registered sai lệch", target.get("identity_mismatch_count", 0), "Target consistency đã lưu; casual/registered không dùng làm feature")
    gap_count = int(_finite_number(time_series["missing_hour_count"], "missing_hour_count"))
    rows.append({"Kiểm tra": "Timestamp giờ bị thiếu tự nhiên", "Số lượng": gap_count, "Trạng thái": "OBSERVED" if gap_count else "PASS", "Bằng chứng": "Naive hourly timeline; không thêm giờ hoặc gán demand bằng 0"})
    unresolved = cleaning.get("unresolved_issues", [])
    rows.append({"Kiểm tra": "Vấn đề metadata/diễn giải còn mở", "Số lượng": len(unresolved), "Trạng thái": "PENDING" if unresolved else "PASS", "Bằng chứng": "Danh sách unresolved issues từ báo cáo cleaning; không chuyển thành PASS"})
    return rows


def load_dataset_data(workspace_root: Path, contract_path: Path | None = None) -> dict[str, Any]:
    """Load verified summaries and assemble display data without opening datasets."""
    service = DatasetArtifactService(workspace_root, contract_path)
    json_ids = ["quality_report", "cleaning_report", "canonical_contract", "model_lock", "historical_engineered_schema", "historical_feature_schema", "historical_preprocessing", "final_refit_report"]
    csv_ids = ["column_summary", "descriptive_statistics", "cleaning_decisions", "outlier_summary", "split_summary", "feature_engineering_summary", "final_refit_diagnostics"]
    json_data = {key: service.read_json(key) for key in json_ids}
    csv_data = {key: service.read_csv(key) for key in csv_ids}
    data_sources_text = service.read_text("data_sources")
    dictionary_text = service.read_text("data_dictionary")

    quality = json_data["quality_report"]
    cleaning = json_data["cleaning_report"]
    lock = json_data["model_lock"]
    canonical = json_data["canonical_contract"]
    app_contract = canonical
    overview = quality.get("overview", {})
    time_series = quality.get("time_series", {})
    before_shape = cleaning.get("shape_before", [])
    after_shape = cleaning.get("shape_after", [])
    if len(before_shape) != 2 or len(after_shape) != 2:
        raise ArtifactError("Cleaning report thiếu shape before/after hợp lệ.")
    if int(overview.get("row_count", -1)) != int(before_shape[0]) or int(overview.get("column_count", -1)) != int(before_shape[1]):
        raise ArtifactError("Data understanding và cleaning dimensions không khớp.")
    split_frame = csv_data["split_summary"]
    needed_split = {"split_name", "row_count", "row_percentage", "start_timestamp", "end_timestamp", "expected_hours", "observed_hours", "missing_hours"}
    if not needed_split.issubset(split_frame.columns):
        raise ArtifactError("Temporal split summary thiếu cột bắt buộc.")
    split_count = int(pd.to_numeric(split_frame["row_count"], errors="raise").sum())
    if split_count != int(overview["row_count"]):
        raise ArtifactError("Tổng split rows không khớp row count accepted.")
    split_names = set(split_frame["split_name"].astype(str))
    if split_names != {"train", "validation", "test"}:
        raise ArtifactError("Temporal split phải có đúng Train/Validation/Test.")

    raw_features = list(lock.get("raw_feature_schema", []))
    derived_features = list(lock.get("engineered_feature_schema", []))
    input_order = canonical.get("input_schema", {}).get("required_order", [])
    final_parent = app_contract.get("feature_engineering_schema", {}).get("ordered_features", [])
    if raw_features != input_order or raw_features != app_contract.get("feature_engineering_schema", {}).get("raw_features", []):
        raise ArtifactError("Raw feature order trong model lock và input contract không khớp.")
    if len(raw_features) != 11 or len(derived_features) != 7 or final_parent != raw_features + derived_features:
        raise ArtifactError("Final feature schema không khớp 11 raw + 7 engineered features.")
    if app_contract.get("input_schema", {}).get("raw_input_count") != len(raw_features):
        raise ArtifactError("Raw feature count không khớp canonical input contract.")
    fitted_schema = app_contract.get("fitted_preprocessing_schema", {})
    final_diag = csv_data["final_refit_diagnostics"]
    final_diag = final_diag.loc[final_diag["method_id"] == lock.get("selected_method_id")]
    if len(final_diag) != 1:
        raise ArtifactError("Final refit preprocessing diagnostics không xác định duy nhất model.")
    diag = final_diag.iloc[0]
    transformed_count = int(_finite_number(diag["transformed_feature_count"], "transformed_feature_count"))
    if transformed_count != int(fitted_schema.get("transformed_feature_count", -1)):
        raise ArtifactError("Transformed feature count không khớp canonical application contract.")
    if not json_data["final_refit_report"].get("final_refit_complete", False):
        raise ArtifactError("Saved final refit report không xác nhận hoàn tất.")

    dictionary_rows = _markdown_table(dictionary_text, "# Data Dictionary")
    if not dictionary_rows:
        raise ArtifactError("Data dictionary đã lưu không có bảng hợp lệ.")
    input_fields = canonical["input_schema"]["ordered_raw_features"]
    input_by_name = {field["name"]: field for field in input_fields}
    metadata_names = list(lock.get("metadata_columns", ["instant", "dteday", "timestamp"]))
    excluded = list(json_data["historical_feature_schema"].get("excluded_columns", []))
    raw_columns = list(quality.get("overview", {}).get("data_types", {}).keys())
    dictionary = []
    for row in dictionary_rows:
        name = row.get("Cột", "").strip().strip("`")
        entry = {
            "Biến": name,
            "Ý nghĩa": row.get("Ý nghĩa tiếng Việt", ""),
            "Kiểu dữ liệu": row.get("Dtype thực tế", ""),
            "Nhóm / đơn vị": row.get("Nhóm / đơn vị", ""),
            "Miền/mã": row.get("Miền/mã theo tài liệu", ""),
            "Vai trò dự kiến": row.get("Vai trò dự kiến", ""),
            "Khả dụng / leakage": row.get("Leakage / khả dụng khi dự báo", ""),
            "Vai trò trong ứng dụng": _column_role(name, raw_features, lock.get("target_column", "cnt"), metadata_names, excluded),
            "Provenance": "docs/data_dictionary.md · Bước 2",
        }
        if name in input_by_name:
            entry["Kiểu dữ liệu"] = input_by_name[name].get("dtype", entry["Kiểu dữ liệu"])
            entry["Miền/mã"] = json.dumps(input_by_name[name].get("domain", {}), ensure_ascii=False)
        dictionary.append(entry)
    if "timestamp" not in {row["Biến"] for row in dictionary}:
        dictionary.append({"Biến": "timestamp", "Ý nghĩa": "Timestamp naive được bổ sung khi làm sạch từ dteday + hr.", "Kiểu dữ liệu": cleaning.get("data_types_after", {}).get("timestamp", "datetime"), "Nhóm / đơn vị": "Metadata thời gian", "Miền/mã": "Mốc giờ naive; không gắn timezone/DST", "Vai trò dự kiến": "Metadata / sắp thứ tự thời gian", "Khả dụng / leakage": "Metadata; không đưa trực tiếp vào model input", "Vai trò trong ứng dụng": "Metadata / thứ tự thời gian", "Provenance": "outputs/data_cleaning/cleaning_report.json · Bước 3"})
    if len(dictionary) != len(raw_columns) + 1:
        raise ArtifactError("Data dictionary không khớp số cột raw cộng timestamp metadata.")

    summary_columns = csv_data["column_summary"]
    if int(len(summary_columns)) != int(overview["column_count"]):
        raise ArtifactError("Column summary không khớp số cột raw.")
    if int(pd.to_numeric(summary_columns["total_rows"], errors="raise").nunique()) != 1 or int(pd.to_numeric(summary_columns["total_rows"], errors="raise").iloc[0]) != int(overview["row_count"]):
        raise ArtifactError("Column summary row counts không nhất quán.")

    descriptive = csv_data["descriptive_statistics"]
    if not {"column_name", "variable_group", "count", "mean", "std", "min", "25%", "50%", "75%", "max", "zero_count", "negative_count", "missing_count"}.issubset(descriptive.columns):
        raise ArtifactError("Descriptive statistics schema không hợp lệ.")
    source_info = _source_information(data_sources_text)
    if not source_info.get("Tên chính thức") or not source_info.get("DOI bộ dữ liệu"):
        raise ArtifactError("Saved data source metadata thiếu tên/DOI.")
    missing = cleaning.get("missing_timestamps", {})
    by_year = missing.get("distribution_by_year", {})
    return {
        "artifact_reads": service.read_count,
        "provenance": {key: {"artifact_id": key, "relative_path": entry["relative_path"], "research_step": entry["research_step"], "statistical_scope": entry["statistical_scope"], "sha256": entry["sha256"], "verification_status": "SHA-256 matched 9D.1 protected snapshot"} for key, entry in service.entries.items()},
        "source_information": source_info,
        "dataset": {"name": source_info.get("Tên chính thức", ""), "creator": source_info.get("Người tạo/cung cấp", ""), "repository": source_info.get("Nơi công bố", ""), "doi": source_info.get("DOI bộ dữ liệu", ""), "license": source_info.get("Giấy phép hiện tại", ""), "geography": source_info.get("Phạm vi", ""), "period": source_info.get("Thời gian", ""), "rows": int(overview["row_count"]), "raw_columns": int(overview["column_count"]), "cleaned_rows": int(after_shape[0]), "cleaned_columns": int(after_shape[1]), "missing_values": int(overview["total_missing_values"]), "duplicates": int(quality["duplicates"]["fully_duplicated_rows"]), "missing_hours": int(time_series["missing_hour_count"]), "expected_hours": int(time_series["expected_calendar_hour_count"]), "missing_ratio_pct": _finite_number(time_series["missing_hour_percentage"], "missing_hour_percentage"), "first_timestamp": time_series["timestamp_min"], "last_timestamp": time_series["timestamp_max"], "scope": "Observed hourly rows; summary from accepted Step 2/3 artifacts"},
        "dictionary": dictionary,
        "column_summary": summary_columns.to_dict(orient="records"),
        "descriptive_statistics": descriptive.to_dict(orient="records"),
        "quality_checks": _quality_rows(quality, cleaning),
        "quality_report": quality,
        "cleaning_report": cleaning,
        "cleaning_decisions": csv_data["cleaning_decisions"].to_dict(orient="records"),
        "outliers": csv_data["outlier_summary"].to_dict(orient="records"),
        "splits": split_frame.to_dict(orient="records"),
        "model_schema": {"target": lock.get("target_column", "cnt"), "raw_features": raw_features, "derived_features": derived_features, "parent_features": final_parent, "transformed_feature_count": transformed_count, "raw_count": len(raw_features), "parent_count": len(final_parent), "preprocessing": fitted_schema, "configuration_fingerprint": lock.get("configuration_fingerprint"), "historical_features": json_data["historical_engineered_schema"].get("engineered_features", []), "historical_parent_count": len(json_data["historical_engineered_schema"].get("all_feature_columns", [])), "derived_rules": app_contract.get("feature_engineering_schema", {}).get("formulas", {}), "excluded_from_final": app_contract.get("feature_engineering_schema", {}).get("excluded_features", []), "feature_groups": app_contract.get("feature_engineering_schema", {}).get("groups", {}), "historical_excluded_columns": json_data["historical_feature_schema"].get("excluded_columns", [])},
        "raw_input_fields": input_fields,
        "feature_engineering_summary": csv_data["feature_engineering_summary"].to_dict(orient="records"),
        "temporal_distribution_by_year": by_year,
        "limitations": ["2011–2012 là dữ liệu lịch sử của Washington D.C.; không tự xác nhận khả năng chuyển giao địa lý/thời gian.", "165 mốc giờ thiếu là timestamp không có bản ghi, không đồng nghĩa nhu cầu bằng 0.", "Tài liệu nguồn còn bất nhất về season mapping và công thức chuẩn hóa temp/atemp; giữ mã/giá trị gốc.", "Weather categories không phải lượng mưa vật lý; thời tiết quan sát lịch sử không phải forecast tại thời điểm dự báo.", "Không có target theo từng trạm trong phạm vi này.", "Trang chỉ đọc summary đã lưu; không đọc dataset raw/processed."],
        "artifact_reads_expected": len(service.entries),
    }


def filter_dictionary(frame: pd.DataFrame, *, search: str = "", group: str = "Tất cả", role: str = "Tất cả") -> pd.DataFrame:
    """Filter an already loaded dictionary only; never queries dataset rows."""
    result = frame.copy()
    if search.strip():
        mask = result.astype(str).apply(lambda column: column.str.contains(search.strip(), case=False, regex=False, na=False)).any(axis=1)
        result = result.loc[mask]
    if group != "Tất cả":
        result = result.loc[result["Nhóm / đơn vị"].astype(str).str.contains(group, case=False, regex=False, na=False)]
    if role != "Tất cả":
        result = result.loc[result["Vai trò trong ứng dụng"] == role]
    return result.reset_index(drop=True)

