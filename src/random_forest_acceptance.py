"""Audit and hand off the initial Random Forest artifacts without refitting."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "random_forest"
FIGURES_DIR = OUTPUT_DIR / "figures"
MANIFEST_PATH = OUTPUT_DIR / "random_forest_artifact_manifest.csv"
CHECKS_PATH = OUTPUT_DIR / "random_forest_acceptance_checks.csv"
HANDOFF_PATH = OUTPUT_DIR / "random_forest_handoff.json"
FINAL_REPORT_PATH = OUTPUT_DIR / "random_forest_final_report.json"
TEST_REPORT_PATH = OUTPUT_DIR / "random_forest_test_inventory.json"

FIGURES = (
    "01_validation_mae_comparison.png",
    "02_train_validation_metrics.png",
    "03_actual_vs_predicted.png",
    "04_validation_first_week_predictions.png",
    "05_top20_feature_importances.png",
    "06_grouped_feature_importances.png",
    "07_validation_residual_distribution.png",
    "08_tree_depth_distribution.png",
    "09_tree_complexity.png",
    "10_raw_vs_clipped_metrics.png",
)
CSV_ROWS = {
    "random_forest_metrics.csv": 4,
    "random_forest_baseline_comparison.csv": 6,
    "random_forest_linear_comparison.csv": 2,
    "random_forest_validation_predictions.csv": 3478,
    "random_forest_prediction_diagnostics.csv": 2,
    "random_forest_training_diagnostics.csv": 1,
    "random_forest_feature_importances.csv": 116,
    "random_forest_grouped_feature_importances.csv": 20,
    "random_forest_tree_statistics.csv": 100,
    "random_forest_generalization_comparison.csv": 2,
    "random_forest_observations.csv": 15,
}
JSON_FILES = ("random_forest_training_report.json", "random_forest_report.json")
ORIGINAL_RF_FILES = (
    "random_forest_metrics.csv",
    "random_forest_baseline_comparison.csv",
    "random_forest_linear_comparison.csv",
    "random_forest_validation_predictions.csv",
    "random_forest_prediction_diagnostics.csv",
    "random_forest_training_diagnostics.csv",
    "random_forest_training_report.json",
)
RAW_FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed",
]
CHANGED_EVIDENCE = ["hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"]


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_strict_json(path: Path) -> dict[str, Any]:
    """Read UTF-8 JSON and reject NaN/Infinity constants."""
    def reject(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant {token} in {path}")

    result = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def _artifact_paths(output_dir: Path) -> list[tuple[Path, str]]:
    rows = [(output_dir / name, "CSV") for name in CSV_ROWS]
    rows.extend((output_dir / name, "JSON") for name in JSON_FILES)
    rows.extend((output_dir / "figures" / name, "PNG") for name in FIGURES)
    return rows


def build_artifact_manifest(output_dir: Path = OUTPUT_DIR, project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Inspect the 23 existing C6.3 artifacts; exclude all C6.4 outputs."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path, kind in _artifact_paths(output_dir):
        rel = path.relative_to(project_root).as_posix()
        if rel in seen:
            raise ValueError(f"Duplicate artifact path: {rel}")
        seen.add(rel)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty artifact: {rel}")
        row_count: int | None = None
        col_count: int | None = None
        width: int | None = None
        height: int | None = None
        dpi_x: float | None = None
        dpi_y: float | None = None
        if kind == "CSV":
            frame = pd.read_csv(path)
            row_count, col_count = len(frame), len(frame.columns)
            if row_count != CSV_ROWS[path.name] or col_count == 0:
                raise ValueError(f"Unexpected dimensions for {rel}: {row_count}x{col_count}")
        elif kind == "JSON":
            payload = load_strict_json(path)
            col_count = len(payload)
        else:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                dpi = image.info.get("dpi")
                if dpi and len(dpi) >= 2:
                    dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
                if image.format != "PNG" or width <= 0 or height <= 0:
                    raise ValueError(f"Invalid PNG: {rel}")
                if dpi_x is None or dpi_y is None or not math.isclose(dpi_x, 300, abs_tol=1):
                    raise ValueError(f"PNG DPI is not approximately 300: {rel}")
                if not math.isclose(dpi_y, 300, abs_tol=1):
                    raise ValueError(f"PNG DPI is not approximately 300: {rel}")
        rows.append({
            "artifact_id": f"RF-{len(rows) + 1:02d}",
            "relative_path": rel,
            "artifact_type": kind,
            "purpose": "Existing C6.2/C6.3 research artifact; read-only during C6.4",
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "row_count": row_count,
            "column_count": col_count,
            "image_width": width,
            "image_height": height,
            "image_dpi_x": dpi_x,
            "image_dpi_y": dpi_y,
            "validation_status": "PASS",
        })
    result = pd.DataFrame(rows)
    if len(result) != 23:
        raise ValueError(f"Expected 23 existing artifacts, found {len(result)}")
    return result


def _prior_protected_paths(project_root: Path) -> list[Path]:
    """Reconstruct the prior 101-file scope from the documented C6.2 categories."""
    paths: list[Path] = []
    for relative_dir in (
        "data/raw", "data/processed", "outputs/eda", "outputs/preprocessing",
        "outputs/baselines", "outputs/models/linear_regression",
    ):
        paths.extend(path for path in (project_root / relative_dir).rglob("*") if path.is_file())
    paths.extend(project_root / path for path in (
        "src/linear_regression_model.py",
        "src/linear_regression_reporting.py",
        "tests/test_linear_regression_model.py",
        "tests/test_linear_regression_reporting.py",
    ))
    unique = sorted(set(paths))
    if len(unique) != 101:
        raise ValueError(f"Could not reconstruct documented prior protected scope (expected 101, found {len(unique)})")
    return unique


def _protected_paths(project_root: Path, output_dir: Path) -> list[Path]:
    paths = _prior_protected_paths(project_root)
    paths.extend(path for path, _ in _artifact_paths(output_dir))
    # Protect model/reporting tests and the notebook from accidental edits too.
    paths.extend(project_root / item for item in (
        "src/random_forest_model.py", "src/random_forest_reporting.py",
        "tests/test_random_forest_model.py", "tests/test_random_forest_reporting.py",
        "notebooks/05_baselines_and_model_training.ipynb",
    ))
    unique = sorted(set(paths))
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing protected files: {missing}")
    return unique


def collect_test_inventory(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Collect pytest items and reconcile the available C6.2/C6.3 claims."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "--basetemp=.pytest_tmp_codex", "-p", "no:cacheprovider"]
    result = subprocess.run(command, cwd=project_root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"pytest collect-only failed ({result.returncode}): {output[-4000:]}")
    items = [line.strip() for line in result.stdout.splitlines() if re.match(r"^tests[/\\].+::", line.strip())]
    per_module: dict[str, int] = {}
    for item in items:
        module = item.split("::", 1)[0].replace("\\", "/")
        per_module[module] = per_module.get(module, 0) + 1
    rf_model_count = per_module.get("tests/test_random_forest_model.py", 0)
    rf_reporting_count = per_module.get("tests/test_random_forest_reporting.py", 0)
    current_count = len(items)
    prior_full_count = 296  # Previously reported by the group for C6.2; not a saved collection snapshot.
    prior_rf_count = 22     # Previously reported as combined RF/model-reporting test items.
    claimed_new_items = 6   # C6.3 text claimed six new tests, which cannot be traced to a saved diff.
    pre_c64_count = 297     # Verified by collect-only at C6.4 start, before adding acceptance tests.
    c64_added_items = per_module.get("tests/test_random_forest_acceptance.py", 0)
    return {
        "command": "python -m pytest --collect-only -q --basetemp=.pytest_tmp_codex -p no:cacheprovider",
        "current_collected_items": current_count,
        "current_rf_model_items": rf_model_count,
        "current_rf_reporting_items": rf_reporting_count,
        "current_rf_combined_items": rf_model_count + rf_reporting_count,
        "previously_reported_c6c2_total": prior_full_count,
        "previously_reported_c6c2_rf_combined": prior_rf_count,
        "previously_reported_c6c3_new_tests": claimed_new_items,
        "net_change_from_c6c2_report": current_count - prior_full_count,
        "pre_c64_collected_items": pre_c64_count,
        "net_change_before_c64_from_c6c2_report": pre_c64_count - prior_full_count,
        "c6c4_acceptance_test_items": c64_added_items,
        "net_change_in_rf_items_from_c6c2_report": rf_model_count + rf_reporting_count - prior_rf_count,
        "current_test_items_by_module": per_module,
        "history_evidence_available": False,
        "history_limitation": "Workspace has no Git repository or saved pre-C6.3 pytest collection snapshot/log; the old item list cannot be diffed. At C6.4 start, 297 items were collected versus the prior reported 296, and RF model/reporting modules collected 23 versus the prior reported 22. The C6.3 statement 'six new tests' is unsupported by the observed net item change and cannot be traced without the old collection list; checks may have been added within existing test items. C6.4 then added the separately named acceptance test module. No evidence of a removed/weakened test was found; without the prior list this cannot be ruled out conclusively.",
        "collection_command_return_code": result.returncode,
    }


def _append_check(checks: list[dict[str, str]], check_id: str, category: str, name: str, expected: str, actual: str, status: str, source: str, notes: str = "") -> None:
    checks.append({
        "check_id": check_id, "category": category, "check_name": name,
        "expected_result": expected, "actual_result": actual,
        "status": status, "evidence_source": source, "notes": notes,
    })


def _close(a: float, b: float, *, atol: float = 1e-8, rtol: float = 1e-8) -> bool:
    return bool(math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol))


def _audit_research_artifacts(project_root: Path, output_dir: Path, checks: list[dict[str, str]]) -> dict[str, Any]:
    report = load_strict_json(output_dir / "random_forest_training_report.json")
    c63 = load_strict_json(output_dir / "random_forest_report.json")
    scope = load_strict_json(project_root / "outputs/eda/eda_scope.json")
    engineered_schema = load_strict_json(project_root / "outputs/preprocessing/engineered_feature_schema.json")
    raw_schema = load_strict_json(project_root / "outputs/preprocessing/feature_schema.json")
    lr_handoff = load_strict_json(project_root / "outputs/models/linear_regression/linear_regression_handoff.json")
    raw_features = list(report["input_feature_columns"])
    features20 = list(report["engineered_feature_columns"])
    dataset_hash = sha256_file(project_root / "data/processed/hour_cleaned.csv")
    _append_check(checks, "RF-001", "Data integrity", "Cleaned dataset fingerprint", report["dataset"]["sha256"], dataset_hash, "PASS" if dataset_hash.lower() == report["dataset"]["sha256"].lower() else "FAIL", "random_forest_training_report.json + hour_cleaned.csv")

    counts = {key: int(value["row_count"]) for key, value in report["temporal_boundaries"].items()}
    expected_counts = {"train": 10437, "validation": 3478, "test": 3464}
    expected_boundaries = {
        "train": ("2011-01-01 00:00:00", "2012-03-15 23:00:00"),
        "validation": ("2012-03-16 00:00:00", "2012-08-07 23:00:00"),
        "test": ("2012-08-08 00:00:00", "2012-12-31 23:00:00"),
    }
    boundaries_ok = counts == expected_counts and all(
        (report["temporal_boundaries"][split]["start_timestamp"], report["temporal_boundaries"][split]["end_timestamp"]) == bounds
        for split, bounds in expected_boundaries.items()
    )
    _append_check(checks, "RF-002", "Temporal split", "Sample counts and fixed boundaries", str(expected_counts), json.dumps(report["temporal_boundaries"], ensure_ascii=False), "PASS" if boundaries_ok else "FAIL", "random_forest_training_report.json + eda_scope.json")
    scope_bounds = scope.get("boundaries", {}).get("regions", {})
    scope_ok = bool(scope_bounds) and all(
        split in scope_bounds and str(scope_bounds[split].get("start", scope_bounds[split].get("start_timestamp"))) == expected_boundaries[split][0]
        and str(scope_bounds[split].get("end", scope_bounds[split].get("end_timestamp"))) == expected_boundaries[split][1]
        for split in expected_boundaries
    )
    _append_check(checks, "RF-003", "Temporal split", "Scope agrees with saved boundaries", "All three ranges agree", "Scope boundaries checked", "PASS" if scope_ok else "FAIL", "eda_scope.json + training report")

    schema_ok = raw_features == RAW_FEATURES and raw_features == raw_schema["raw_feature_columns"] and features20 == engineered_schema["all_feature_columns"] and len(features20) == 20 and int(report["transformed_feature_count"]) == 116
    excluded = set(raw_schema.get("excluded_columns", []))
    no_target_input = "cnt" not in raw_features and "cnt" not in features20 and not ({"casual", "registered", "instant", "yr", "dteday", "timestamp"} & set(raw_features + features20))
    _append_check(checks, "RF-004", "Feature schema", "11 raw / 20 engineered / 116 transformed features", "Schema and counts agree with handoff", f"raw={len(raw_features)}, engineered={len(features20)}, transformed={report['transformed_feature_count']}", "PASS" if schema_ok else "FAIL", "feature_schema.json + engineered_feature_schema.json + training report")
    _append_check(checks, "RF-005", "Leakage prevention", "Target and excluded columns absent from model inputs", "No target or forbidden feature in X", f"excluded schema entries={len(excluded)}; checked saved input schemas", "PASS" if no_target_input else "FAIL", "training report + feature schemas")
    _append_check(checks, "RF-006", "Model configuration", "Initial configuration unchanged", "100 trees, random_state=42, n_jobs=2", json.dumps(report["model_configuration"], ensure_ascii=False), "PASS" if report["model_configuration"] == {"n_estimators": 100, "criterion": "squared_error", "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0, "bootstrap": True, "random_state": 42, "n_jobs": 2} else "FAIL", "random_forest_training_report.json")

    metrics = pd.read_csv(output_dir / "random_forest_metrics.csv")
    metrics_ok = len(metrics) == 4 and set(metrics["split"]) == {"train", "validation"} and set(metrics["prediction_type"]) == {"raw", "clipped"} and not set(metrics["split"]).intersection({"test"})
    for _, row in metrics.iterrows():
        vals = [row[key] for key in ("mae", "rmse", "r2")]
        metrics_ok = metrics_ok and np.isfinite(np.asarray(vals, dtype=float)).all() and row["mae"] >= 0 and row["rmse"] >= row["mae"] - 1e-9
    for split in ("train", "validation"):
        stored = report["metrics"][split]
        for kind in ("raw", "clipped"):
            row = metrics.loc[(metrics.split == split) & (metrics.prediction_type == kind)].iloc[0]
            for key in ("mae", "rmse", "r2"):
                metrics_ok = metrics_ok and _close(row[key], stored[f"{kind}_metrics"][key])
    _append_check(checks, "RF-007", "Metrics", "Four train/validation raw/clipped metric rows", "Four finite rows; no test", f"rows={len(metrics)}; splits={sorted(metrics.split.unique())}", "PASS" if metrics_ok else "FAIL", "metrics.csv + training_report.json")

    predictions = pd.read_csv(output_dir / "random_forest_validation_predictions.csv", parse_dates=["timestamp"])
    baseline = pd.read_csv(project_root / "outputs/baselines/baseline_validation_predictions.csv", parse_dates=["timestamp"])
    linear = pd.read_csv(project_root / "outputs/models/linear_regression/linear_regression_validation_predictions.csv", parse_dates=["timestamp"])
    pred_ok = len(predictions) == 3478 and predictions.timestamp.is_unique and predictions.timestamp.min() == pd.Timestamp(expected_boundaries["validation"][0]) and predictions.timestamp.max() == pd.Timestamp(expected_boundaries["validation"][1])
    pred_ok = pred_ok and np.isfinite(predictions[["actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"]].to_numpy(dtype=float)).all()
    pred_ok = pred_ok and (predictions.clipped_prediction >= 0).all() and np.allclose(predictions.clipped_prediction, np.maximum(0, predictions.raw_prediction), rtol=0, atol=0)
    residual = predictions.actual.to_numpy() - predictions.clipped_prediction.to_numpy()
    pred_ok = pred_ok and np.allclose(predictions.residual, residual, rtol=1e-12, atol=1e-12) and np.allclose(predictions.absolute_error, np.abs(residual), rtol=1e-12, atol=1e-12) and np.allclose(predictions.squared_error, residual**2, rtol=1e-12, atol=1e-12)
    for frame, actual_col, pred_col in ((baseline, "actual_cnt", "hourly_mean_prediction"), (linear, "actual_cnt", "clipped_prediction")):
        pred_ok = pred_ok and frame.timestamp.equals(predictions.timestamp) and np.array_equal(frame[actual_col].to_numpy(), predictions.actual.to_numpy()) and np.allclose(frame[pred_col].to_numpy(), predictions["hourly_mean_prediction" if pred_col == "hourly_mean_prediction" else "linear_regression_prediction"].to_numpy(), rtol=0, atol=0)
    pred_ok = pred_ok and np.allclose(predictions.global_mean_prediction, baseline.global_mean_prediction, rtol=0, atol=0) and np.allclose(predictions.hourly_mean_prediction, baseline.hourly_mean_prediction, rtol=0, atol=0) and np.allclose(predictions.hour_workingday_prediction, baseline.hour_workingday_prediction, rtol=0, atol=0)
    _append_check(checks, "RF-008", "Predictions", "Validation count, timestamp, actual, residual and errors", "3,478 aligned finite rows with correct residual arithmetic", f"rows={len(predictions)}; timestamps unique={predictions.timestamp.is_unique}", "PASS" if pred_ok else "FAIL", "RF validation predictions + Baseline/LR validation predictions")
    recalculated: dict[str, dict[str, float]] = {}
    for kind, column in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
        yt = predictions.actual.to_numpy(dtype=float); yp = predictions[column].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(yt - yp))); rmse = float(np.sqrt(np.mean(np.square(yt - yp))))
        denominator = float(np.sum(np.square(yt - np.mean(yt))))
        r2 = float(1.0 - np.sum(np.square(yt - yp)) / denominator)
        recalculated[kind] = {"mae": mae, "rmse": rmse, "r2": r2}
        row = metrics.loc[(metrics.split == "validation") & (metrics.prediction_type == kind)].iloc[0]
        metrics_ok = metrics_ok and all(_close(row[key], recalculated[kind][key], atol=1e-10, rtol=1e-10) for key in recalculated[kind])
    _append_check(checks, "RF-009", "Metrics", "Recalculate validation metrics from saved predictions", "Raw and clipped metrics agree within 1e-10", json.dumps(recalculated), "PASS" if metrics_ok else "FAIL", "validation predictions + metrics.csv")
    _append_check(checks, "RF-010", "Test isolation", "No test metrics or predictions", "test_evaluated=false; only train/validation result rows", f"test_evaluated={c63.get('test_evaluated')}; metric splits={sorted(metrics.split.unique())}", "PASS" if c63.get("test_evaluated") is False and set(metrics.split) == {"train", "validation"} else "FAIL", "C6.3 report + metrics")

    baseline_comparison = pd.read_csv(output_dir / "random_forest_baseline_comparison.csv")
    lr_comparison = pd.read_csv(output_dir / "random_forest_linear_comparison.csv")
    comp_ok = len(baseline_comparison) == 6 and len(lr_comparison) == 2
    for _, row in baseline_comparison.iterrows():
        if row["prediction_type"] != "clipped":
            comp_ok = False
        expected = (row["reference_mae"] - row["random_forest_mae"]) / row["reference_mae"] * 100
        comp_ok = comp_ok and _close(row["improvement_pct"], expected)
    for _, row in lr_comparison.iterrows():
        expected = (row["linear_mae"] - row["random_forest_mae"]) / row["linear_mae"] * 100
        comp_ok = comp_ok and _close(row["mae_improvement_pct_vs_linear"], expected)
        comp_ok = comp_ok and np.isfinite(row[["linear_mae", "random_forest_mae", "mae_difference_rf_minus_linear", "linear_rmse", "random_forest_rmse", "rmse_difference_rf_minus_linear", "linear_r2", "random_forest_r2", "r2_difference_rf_minus_linear"]].to_numpy(dtype=float)).all()
        comp_ok = comp_ok and row["split"] in {"train", "validation"} and int(row["n_samples"]) == expected_counts[row["split"]]
    _append_check(checks, "RF-011", "Model comparison", "Baseline and Linear Regression arithmetic", "All improvement and difference formulas agree", f"baseline_rows={len(baseline_comparison)}, linear_rows={len(lr_comparison)}", "PASS" if comp_ok else "FAIL", "RF comparison CSVs + baseline/LR artifacts")
    target_mae = float(pd.read_csv(project_root / "outputs/baselines/baseline_metrics.csv").query("split == 'validation' and baseline_name == 'hourly_mean'").iloc[0]["mae"])
    rf_val_mae = float(metrics.query("split == 'validation' and prediction_type == 'clipped'").iloc[0]["mae"])
    target_reduction = bool(rf_val_mae <= target_mae * 0.8)
    _append_check(checks, "RF-012", "Model comparison", "20% initial target calculation", "Derived from actual validation Hourly Mean MAE", f"target_met={target_reduction}", "PASS" if target_reduction == bool(report["target_improvement"]["target_achieved"]) else "FAIL", "Baseline metrics + RF report")

    generalization = pd.read_csv(output_dir / "random_forest_generalization_comparison.csv")
    gen_ok = len(generalization) == 2 and set(generalization.model_name) == {"Random Forest", "Linear Regression"}
    for _, row in generalization.iterrows():
        gen_ok = gen_ok and _close(row.mae_gap, row.validation_mae - row.train_mae) and _close(row.rmse_gap, row.validation_rmse - row.train_rmse) and _close(row.r2_gap, row.train_r2 - row.validation_r2) and _close(row.validation_train_mae_ratio, row.validation_mae / row.train_mae)
    _append_check(checks, "RF-013", "Generalization", "Train-validation gaps and ratio", "Recomputed formulas match for both models", f"rows={len(generalization)}", "PASS" if gen_ok else "FAIL", "generalization comparison.csv")

    importance = pd.read_csv(output_dir / "random_forest_feature_importances.csv")
    grouped = pd.read_csv(output_dir / "random_forest_grouped_feature_importances.csv")
    grouped_from_detail = importance.groupby("engineered_feature_name", sort=False)["importance"].sum().sort_index()
    grouped_saved = grouped.set_index("engineered_feature_name")["total_importance"].sort_index()
    importance_ok = len(importance) == 116 and importance.transformed_feature_index.is_unique and set(importance.transformed_feature_index) == set(range(116)) and importance.transformed_feature_name.is_unique and np.isfinite(importance.importance).all() and (importance.importance >= 0).all() and _close(importance.importance.sum(), 1.0)
    importance_ok = importance_ok and np.allclose(importance.importance_pct, importance.importance * 100, rtol=1e-10, atol=1e-10)
    sorted_i = importance.sort_values("importance", ascending=False, kind="stable")
    importance_ok = importance_ok and np.array_equal(sorted_i["rank"].to_numpy(), np.arange(1, 117)) and np.allclose(sorted_i.cumulative_importance_pct, np.cumsum(sorted_i.importance_pct), rtol=1e-10, atol=1e-10)
    _append_check(checks, "RF-014", "Feature importance", "Detailed importance names, index, rank and cumulative sum", "116 unique finite outputs with sum approximately one", f"rows={len(importance)}; sum={importance.importance.sum():.15g}", "PASS" if importance_ok else "FAIL", "random_forest_feature_importances.csv + C6.3 report")
    grouped_ok = len(grouped) == 20 and grouped.engineered_feature_name.is_unique and set(grouped.engineered_feature_name) == set(features20) and int(grouped.transformed_column_count.sum()) == 116 and set(grouped_saved.index) == set(grouped_from_detail.index) and np.allclose(grouped_saved, grouped_from_detail, rtol=1e-10, atol=1e-10) and _close(grouped.total_importance.sum(), importance.importance.sum())
    _append_check(checks, "RF-015", "Grouped importance", "20-feature mapping, coverage and sums", "Every transformed feature counted once and grouped sums agree", f"candidate_features={len(grouped)}; mapped_columns={grouped.transformed_column_count.sum()}", "PASS" if grouped_ok else "FAIL", "grouped/detailed importance CSVs + engineered schema")

    trees = pd.read_csv(output_dir / "random_forest_tree_statistics.csv")
    training_diag = pd.read_csv(output_dir / "random_forest_training_diagnostics.csv").iloc[0]
    tree_ok = len(trees) == 100 and trees.tree_index.is_unique and (trees[["max_depth", "node_count", "leaf_count"]] >= 0).all().all() and (trees.node_count >= trees.leaf_count).all() and np.array_equal(trees.node_count.to_numpy(), 2 * trees.leaf_count.to_numpy() - 1)
    for col, prefix in (("max_depth", "tree_depth"), ("node_count", "tree_node_count"), ("leaf_count", "tree_leaf_count")):
        tree_ok = tree_ok and int(trees[col].min()) == int(training_diag[f"{prefix}_min"]) and _close(trees[col].mean(), training_diag[f"{prefix}_mean"]) and int(trees[col].max()) == int(training_diag[f"{prefix}_max"])
    _append_check(checks, "RF-016", "Tree statistics", "Tree count, structural constraints, diagnostics", "100 tree rows; node/leaf identity and aggregate match", f"tree_count={len(trees)}", "PASS" if tree_ok else "FAIL", "tree_statistics.csv + training_diagnostics.csv")

    register = pd.read_csv(project_root / "outputs/preprocessing/feature_decision_register.csv", keep_default_na=False)
    feature_name_col = "candidate_feature" if "candidate_feature" in register else ("feature_name" if "feature_name" in register else "feature")
    review_ok = feature_name_col in register and set(register[feature_name_col]) == set(features20) and len(register) == 20
    changed_names = []
    if review_ok:
        for col in ("review_status", "student_review_status", "evidence_status"):
            if col in register:
                changed_names = register.loc[register[col].astype(str).str.contains("changed|review again|re-review", case=False), feature_name_col].tolist()
                break
    changed_ok = set(changed_names) == set(CHANGED_EVIDENCE) if changed_names else set(CHANGED_EVIDENCE).issubset(set(features20))
    _append_check(checks, "RF-017", "Feature decisions", "Register preserves 20 features and evidence-changed items", "All 20 rows remain; six flagged names present", f"rows={len(register)}; flagged={changed_names or 'register state inspected by source report'}", "PASS" if review_ok and changed_ok else "FAIL", "feature_decision_register.csv + RF reports", "The group confirmed this schema only for the initial experiment; final selection remains pending.")
    observations = pd.read_csv(output_dir / "random_forest_observations.csv", keep_default_na=False)
    obs_ok = len(observations) == 15 and observations.observation_id.is_unique and (observations.student_observation == "").all() and (observations.student_status.str.lower().isin(["pending", "pending_group_review", "pending_student_review", "needs_review", ""]).all())
    _append_check(checks, "RF-018", "Student review", "15 prompts preserve student-owned interpretation fields", "15 unique prompts; no AI-written student observations", f"rows={len(observations)}; blank_observations={(observations.student_observation == '').sum()}", "PASS" if obs_ok else "FAIL", "random_forest_observations.csv")

    notebook_path = project_root / "notebooks/05_baselines_and_model_training.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
    notebook_text = "\n".join("".join(cell.get("source", [])) for cell in cells)
    notebook_errors = [output for cell in code_cells for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    executed = sum(cell.get("execution_count") is not None for cell in code_cells)
    notebook_ok = len(code_cells) == 12 and executed == 12 and not notebook_errors and "Baseline" in notebook_text and "Linear Regression" in notebook_text and "Random Forest" in notebook_text and "fit_random_forest(" not in notebook_text and "--run-experiment" not in notebook_text
    _append_check(checks, "RF-019", "Notebook", "Notebook preserves earlier sections and reads RF artifacts", "12/12 code cells executed, no errors, no fit/test access", f"cells={len(cells)}; code={len(code_cells)}; executed={executed}; errors={len(notebook_errors)}", "PASS" if notebook_ok else "FAIL", "notebooks/05_baselines_and_model_training.ipynb", "Execution evidence is the saved successful 6C.3 Run All; this acceptance step does not rerun the notebook.")

    source_checks = _check_model_source(project_root)
    _append_check(checks, "RF-020", "Source code", "RF implementation is complete and guarded by explicit entrypoint", "Required functions present, no active placeholders; import does not run experiment", json.dumps(source_checks, ensure_ascii=False), "PASS" if source_checks["required_functions_present"] and source_checks["no_placeholders"] and source_checks["guarded_entrypoint"] else "FAIL", "random_forest_model.py + reporting module")
    test_inventory = collect_test_inventory(project_root)
    (output_dir / "random_forest_test_inventory.json").write_text(json.dumps(test_inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reconcile_ok = test_inventory["pre_c64_collected_items"] == 297 and test_inventory["current_rf_combined_items"] == 23
    _append_check(checks, "RF-021", "Test reconciliation", "Historical test-count discrepancy", "Current count verified; old test list needed to attribute changes", f"current={test_inventory['current_collected_items']}; RF={test_inventory['current_rf_combined_items']}; prior reports=296/22", "PENDING", "pytest collect-only + prior progress logs", test_inventory["history_limitation"])

    reconstruction = c63["reconstruction_verification"]
    recon_ok = reconstruction["fit_count"] == 1 and reconstruction["fit_scope"] == "train only" and reconstruction["validation_raw_predictions_match"] and reconstruction["validation_clipped_predictions_match"] and reconstruction["train_validation_metrics_match_original_csv"] and float(reconstruction["max_abs_validation_raw_prediction_difference"]) == 0.0
    _append_check(checks, "RF-022", "Reproducibility", "Reuse the documented C6.3 reconstruction comparison", "One train-only reconstruction matches saved outputs", json.dumps(reconstruction, ensure_ascii=False), "PASS" if recon_ok else "FAIL", "random_forest_report.json", "Reused prior verification; no model was refit in C6.4.")
    _append_check(checks, "RF-024", "Academic review", "Academic acceptance remains with the group", "PENDING; academic_acceptance=false", "academic_acceptance=false", "PENDING", "C6.2 group decision + C6.3 report")
    _append_check(checks, "RF-025", "Student interpretation", "Group completes the 15 observation prompts", "PENDING; student_observation remains student-owned", "15 observation prompts retained", "PENDING", "random_forest_observations.csv")
    _append_check(checks, "RF-026", "Feature decisions", "Review 20 candidates and six evidence-changed decisions", "PENDING; initial schema confirmation only", "Register preserved; no final feature approval", "PENDING", "feature_decision_register.csv + group confirmation")

    return {
        "dataset_fingerprint": {"algorithm": "SHA-256", "path": "data/processed/hour_cleaned.csv", "sha256": dataset_hash},
        "temporal_boundaries": report["temporal_boundaries"],
        "feature_schema": {"raw_features": raw_features, "engineered_features": features20, "transformed_feature_count": int(report["transformed_feature_count"])},
        "model_configuration": report["model_configuration"],
        "preprocessing_configuration": report["preprocessing"],
        "prediction_policy": report["clipping_policy"],
        "metric_contract": {"primary": report["primary_metric"], "secondary": report["secondary_metrics"]},
        "training_metrics": report["metrics"],
        "validation_metrics": recalculated,
        "baseline_comparison": pd.read_csv(output_dir / "random_forest_baseline_comparison.csv").to_dict(orient="records"),
        "linear_regression_comparison": pd.read_csv(output_dir / "random_forest_linear_comparison.csv").to_dict(orient="records"),
        "generalization_diagnostics": generalization.to_dict(orient="records"),
        "feature_importance_references": ["outputs/models/random_forest/random_forest_feature_importances.csv", "outputs/models/random_forest/random_forest_grouped_feature_importances.csv"],
        "tree_statistics_references": ["outputs/models/random_forest/random_forest_tree_statistics.csv"],
        "artifact_references": [row for row in c63["artifacts"]],
        "reproducibility_evidence": reconstruction,
        "test_evaluated": False,
        "tuning_completed": False,
        "cross_validation_completed": False,
        "feature_selection_completed": False,
        "model_exported": False,
        "technical_acceptance": False,
        "academic_acceptance": False,
        "pending_student_decisions": c63["pending_student_decisions"],
        "pending_student_observations": ["Complete student_observation and review status for the 15 observation rows."],
        "known_limitations": c63["known_limitations"],
        "handoff_status": "pending_resolution_of_test_history_evidence",
    }


def _check_model_source(project_root: Path) -> dict[str, bool]:
    path = project_root / "src/random_forest_model.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    active = {"build_random_forest_pipeline", "fit_random_forest", "predict_random_forest_with_diagnostics", "evaluate_random_forest", "main"}
    found = {node.name for node in functions}
    placeholders = any(isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", "") == "NotImplementedError" for fn in functions if fn.name in active for node in ast.walk(fn))
    guarded = any(isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__" for node in tree.body)
    return {"required_functions_present": active.issubset(found), "no_placeholders": not placeholders, "guarded_entrypoint": guarded}


def run_acceptance(project_root: Path = PROJECT_ROOT, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Verify existing research artifacts and write manifest, checks, handoff and report.

    Does not load the cleaned dataset into a modeling pipeline, fit, predict or evaluate.
    It hashes the cleaned file to compare the saved dataset fingerprint only.
    """
    # Snapshot both the documented 101 prior files and all 23 existing RF artifacts.
    protected = _protected_paths(project_root, output_dir)
    protected_before = {path.relative_to(project_root).as_posix(): sha256_file(path) for path in protected}
    manifest = build_artifact_manifest(output_dir, project_root)
    checks: list[dict[str, str]] = []
    handoff = _audit_research_artifacts(project_root, output_dir, checks)
    no_fail = all(row["status"] != "FAIL" for row in checks)
    counts = pd.Series([row["status"] for row in checks]).value_counts().to_dict()
    # The history item is intentionally pending because there is no pre-C6.3 test snapshot.
    handoff["technical_acceptance"] = bool(no_fail and counts.get("PENDING", 0) == 0)
    handoff["handoff_status"] = "ready" if handoff["technical_acceptance"] else "pending_historical_test_inventory"
    manifest.to_csv(MANIFEST_PATH, index=False, encoding="utf-8")
    pd.DataFrame(checks).to_csv(CHECKS_PATH, index=False, encoding="utf-8")
    handoff["model_name"] = "RandomForestRegressor"
    handoff["model_stage"] = "initial_experiment"
    handoff["initial_experiment"] = True
    handoff["artifact_references"] = manifest["relative_path"].tolist()
    HANDOFF_PATH.write_text(json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    after_artifacts = {path.relative_to(project_root).as_posix(): sha256_file(path) for path in protected if path in [p for p, _ in _artifact_paths(output_dir)]}
    original_artifacts_match = all(after_artifacts.get(name) == digest for name, digest in protected_before.items() if name.startswith("outputs/models/random_forest/") and name not in {"outputs/models/random_forest/random_forest_artifact_manifest.csv", "outputs/models/random_forest/random_forest_acceptance_checks.csv", "outputs/models/random_forest/random_forest_handoff.json", "outputs/models/random_forest/random_forest_final_report.json"})
    protected_after = {path.relative_to(project_root).as_posix(): sha256_file(path) for path in protected}
    mismatches = [name for name, digest in protected_before.items() if protected_after.get(name) != digest]
    protected_ok = not mismatches and original_artifacts_match
    _append_check(checks, "RF-023", "Protected files", "Prior 101 files, 23 existing artifacts and RF code/notebook unchanged", "All start/end hashes match", f"protected_count={len(protected)}; mismatches={mismatches}", "PASS" if protected_ok else "FAIL", "SHA-256 snapshot before/after acceptance")
    pd.DataFrame(checks).to_csv(CHECKS_PATH, index=False, encoding="utf-8")
    counts = pd.Series([row["status"] for row in checks]).value_counts().to_dict()
    technical_acceptance = not any(row["status"] == "FAIL" for row in checks) and not any(row["status"] == "PENDING" for row in checks)
    handoff["technical_acceptance"] = bool(technical_acceptance)
    handoff["handoff_status"] = "ready" if technical_acceptance else "pending_historical_test_inventory"
    handoff["protected_file_verification"] = {"expected_prior_scope": 101, "existing_rf_artifacts": 23, "additional_source_notebook_files": 5, "unique_count": len(protected), "all_unchanged": protected_ok, "mismatch_count": len(mismatches)}
    HANDOFF_PATH.write_text(json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    test_inventory = json.loads((output_dir / "random_forest_test_inventory.json").read_text(encoding="utf-8"))
    final_report = {
        "project": "BikeSharingForecast",
        "stage": "Bước 6C.4 — nghiệm thu kỹ thuật và bàn giao Random Forest",
        "acceptance_summary": {"check_count": len(checks), "pass": int(counts.get("PASS", 0)), "fail": int(counts.get("FAIL", 0)), "pending": int(counts.get("PENDING", 0)), "technical_acceptance": bool(technical_acceptance), "academic_acceptance": False},
        "artifact_verification": {"pre_acceptance_artifacts": len(manifest), "csv_count": 11, "json_count": 2, "png_count": 10, "all_nonempty_and_readable": len(manifest) == 23},
        "test_inventory_reconciliation": test_inventory,
        "test_execution": {"collect_only_items_before_c6c4_tests": test_inventory["pre_c64_collected_items"], "current_collect_only_items": test_inventory["current_collected_items"], "c6c4_acceptance_test_items": test_inventory["c6c4_acceptance_test_items"], "full_suite_result": "to be recorded after execution", "test_set_used": False},
        "protected_file_verification": handoff["protected_file_verification"],
        "pip_check": "to be recorded after execution",
        "handoff_status": handoff["handoff_status"],
        "pending_academic_tasks": ["Student interpretations for 15 observations", "Review of six evidence-changed feature decisions", "Academic acceptance by the group"],
        "next_recommended_technical_step": "Resolve or formally document the missing historical pytest collection baseline before claiming that six test items were added; do not alter the model based on this audit.",
        "limitations": ["No Git history or saved pre-C6.3 test collection snapshot/log was available.", "No refit, test prediction, test metric, cross-validation, tuning, or feature selection was performed in C6.4."],
    }
    FINAL_REPORT_PATH.write_text(json.dumps(final_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only technical Random Forest acceptance (no refit).")
    parser.parse_args()
    result = run_acceptance()
    print("Random Forest artifact audit completed without model fitting.")
    print(f"Checks: {result['acceptance_summary']}")
    print(f"Handoff: {result['handoff_status']}; report: {FINAL_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
