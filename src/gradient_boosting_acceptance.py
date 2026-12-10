"""Read-only technical acceptance for the saved Gradient Boosting experiment.

This module audits persisted artifacts only. It never fits an estimator, calls
predict, or loads research rows into a modeling pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.metrics import calculate_regression_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "gradient_boosting"
VERIFY_DIR = PROJECT_ROOT / "outputs" / "verification"
ARTIFACT_NAMES = (
    "gradient_boosting_metrics.csv",
    "gradient_boosting_baseline_comparison.csv",
    "gradient_boosting_model_comparison.csv",
    "gradient_boosting_validation_predictions.csv",
    "gradient_boosting_prediction_diagnostics.csv",
    "gradient_boosting_training_diagnostics.csv",
    "gradient_boosting_generalization_diagnostics.csv",
    "gradient_boosting_training_report.json",
    "gradient_boosting_feature_importances.csv",
    "gradient_boosting_grouped_feature_importances.csv",
    "gradient_boosting_tree_statistics.csv",
    "gradient_boosting_training_loss.csv",
    "gradient_boosting_staged_metrics.csv",
    "gradient_boosting_generalization_comparison.csv",
    "gradient_boosting_observations.csv",
    "gradient_boosting_report.json",
    "figures/01_validation_mae_comparison.png",
    "figures/02_train_validation_metrics.png",
    "figures/03_actual_vs_predicted.png",
    "figures/04_validation_first_week_predictions.png",
    "figures/05_top20_feature_importances.png",
    "figures/06_grouped_feature_importances.png",
    "figures/07_validation_residual_distribution.png",
    "figures/08_training_loss.png",
    "figures/09_staged_mae.png",
    "figures/10_tree_complexity.png",
    "figures/11_raw_vs_clipped_metrics.png",
)
RAW_FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]
ENGINEERED_FEATURES = [
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
    "is_rush_hour", "is_nonworking_peak", "day_period", "hour_workingday",
]
EXPECTED_COUNTS = {"train": 10437, "validation": 3478}
METRIC_COLUMNS = {"mae": "mae", "rmse": "rmse", "r2": "r2"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant is not allowed: {value}")


def load_strict_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _append(checks: list[dict[str, str]], check_id: str, category: str, name: str,
            expected: str, actual: str, status: str, evidence: str, notes: str = "") -> None:
    if status not in {"PASS", "FAIL", "PENDING"}:
        raise ValueError(f"Unsupported status: {status}")
    checks.append({
        "check_id": check_id, "category": category, "check_name": name,
        "expected_result": expected, "actual_result": actual, "status": status,
        "evidence_source": evidence, "notes": notes,
    })


def _close(actual: float, expected: float, *, atol: float = 1e-8, rtol: float = 1e-8) -> bool:
    return bool(np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False))


def build_artifact_manifest(output_dir: Path = OUTPUT_DIR, project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Describe the 27 pre-acceptance artifacts without modifying them."""
    records: list[dict[str, Any]] = []
    for relative in ARTIFACT_NAMES:
        path = output_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required saved artifact is missing: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Required saved artifact is empty: {path}")
        suffix = path.suffix.lower()
        row_count: int | None = None
        column_count: int | None = None
        width: int | None = None
        height: int | None = None
        dpi_x: float | None = None
        dpi_y: float | None = None
        if suffix == ".csv":
            frame = pd.read_csv(path)
            row_count, column_count = len(frame), len(frame.columns)
            if column_count == 0:
                raise ValueError(f"CSV has no columns: {path}")
        elif suffix == ".json":
            load_strict_json(path)
        elif suffix == ".png":
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                dpi = image.info.get("dpi", (None, None))
                if len(dpi) >= 2:
                    dpi_x, dpi_y = dpi[0], dpi[1]
                if width <= 0 or height <= 0:
                    raise ValueError(f"Invalid PNG dimensions: {path}")
        records.append({
            "artifact_id": f"GB-{len(records) + 1:02d}",
            "relative_path": path.relative_to(project_root).as_posix(),
            "artifact_type": {".csv": "CSV", ".json": "JSON", ".png": "PNG"}[suffix],
            "purpose": "Saved experiment/report artifact; read-only acceptance input",
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "row_count": row_count,
            "column_count": column_count,
            "image_width": width,
            "image_height": height,
            "image_dpi_x": dpi_x,
            "image_dpi_y": dpi_y,
            "validation_status": "METADATA_CHECKED_VISUAL_QA_PENDING" if suffix == ".png" else "READABLE",
        })
    return pd.DataFrame.from_records(records)


def _read_metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"split", "prediction_type", "n_samples", "mae", "rmse", "r2"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Metrics schema missing: {sorted(required - set(frame.columns))}")
    return frame


def _metric_recalculation(predictions: pd.DataFrame) -> dict[str, dict[str, float]]:
    actual = predictions["actual"].to_numpy(dtype=float)
    result: dict[str, dict[str, float]] = {}
    for kind, column in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
        scores = calculate_regression_metrics(actual, predictions[column].to_numpy(dtype=float))
        result[kind] = {key: float(scores[key]) for key in ("mae", "rmse", "r2")}
    return result


def _audit(root: Path, checks: list[dict[str, str]]) -> dict[str, Any]:
    out = root / "outputs" / "models" / "gradient_boosting"
    training = load_strict_json(out / "gradient_boosting_training_report.json")
    report = load_strict_json(out / "gradient_boosting_report.json")
    baseline = load_strict_json(root / "outputs" / "models" / "random_forest" / "random_forest_handoff.json")
    ds_path = root / "data" / "processed" / "hour_cleaned.csv"
    ds_hash = sha256_file(ds_path)
    expected_hash = training["dataset"]["sha256"]
    _append(checks, "DATA-01", "Data", "Dataset fingerprint", expected_hash, ds_hash,
            "PASS" if ds_hash.lower() == expected_hash.lower() else "FAIL", "training_report.dataset.sha256")

    split = training["temporal_split"]
    expected_split = {
        "train": (10437, "2011-01-01 00:00:00", "2012-03-15 23:00:00"),
        "validation": (3478, "2012-03-16 00:00:00", "2012-08-07 23:00:00"),
    }
    split_ok = True
    for label, (count, start, end) in expected_split.items():
        item = split[label]
        actual_count = item.get("row_count", item.get("n_samples"))
        if int(actual_count) != count or item.get("start") != start or item.get("end") != end:
            split_ok = False
    test_meta = split.get("test_metadata_only", {})
    test_usage = split.get("test_usage", {})
    test_meta_ok = (test_meta.get("row_count") == 3464
                    and test_meta.get("start_timestamp") == "2012-08-08 00:00:00"
                    and test_meta.get("end_timestamp") == "2012-12-31 23:00:00")
    no_test = (training.get("test_evaluated") is False and test_meta_ok
               and bool(test_usage) and all(value is False for value in test_usage.values()))
    _append(checks, "DATA-02", "Data", "Temporal split and test isolation",
            "Train 10437; validation 3478; test metadata 3464; test_evaluated=false",
            json.dumps(split, ensure_ascii=False, sort_keys=True),
            "PASS" if split_ok and no_test else "FAIL", "training_report.temporal_split")

    schema = training["feature_schema"]
    raw = schema.get("raw_features", schema.get("raw_feature_schema", []))
    candidates = schema.get("candidate_features", [])
    schema_ok = raw == RAW_FEATURES and candidates == RAW_FEATURES + ENGINEERED_FEATURES
    _append(checks, "SCHEMA-01", "Schema", "11 raw + 9 engineered features",
            "Exact ordered 11 raw + 9 derived feature candidate schema", f"raw={raw}; candidates={candidates}",
            "PASS" if schema_ok else "FAIL", "training_report.feature_schema")
    leakage = {"cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"}
    no_leak = not leakage.intersection(raw) and not leakage.intersection(candidates)
    _append(checks, "SCHEMA-02", "Leakage", "Forbidden/leakage inputs absent",
            "No target, derived target parts, ID, year, or timestamp model inputs",
            f"intersection={sorted(leakage.intersection(set(raw) | set(candidates)))}",
            "PASS" if no_leak else "FAIL", "training_report.feature_schema")

    metrics = _read_metrics(out / "gradient_boosting_metrics.csv")
    metrics_ok = len(metrics) == 4 and set(zip(metrics.split, metrics.prediction_type)) == {
        ("train", "raw"), ("train", "clipped"), ("validation", "raw"), ("validation", "clipped")
    } and set(metrics.split) == {"train", "validation"} and np.isfinite(metrics[["mae", "rmse", "r2"]].to_numpy(dtype=float)).all()
    _append(checks, "METRIC-01", "Metrics", "Four train/validation raw/clipped rows; no test metric",
            "Exactly 4 finite rows", f"rows={len(metrics)}; splits={sorted(metrics.split.unique())}",
            "PASS" if metrics_ok else "FAIL", "gradient_boosting_metrics.csv")

    report_metrics = training["metrics"]
    report_match = metrics_ok
    for row in metrics.itertuples(index=False):
        expected = report_metrics[row.split][f"{row.prediction_type}_metrics"]
        report_match &= int(row.n_samples) == int(expected["n_samples"])
        for metric_name in ("mae", "rmse", "r2"):
            report_match &= _close(float(getattr(row, metric_name)), float(expected[metric_name]), atol=1e-10, rtol=1e-10)
    _append(checks, "METRIC-03", "Metrics", "Metrics CSV agrees with training report",
            "All four saved rows agree within 1e-10", f"matched={bool(report_match)}",
            "PASS" if report_match else "FAIL", "metrics.csv + training_report.json",
            "Train metrics are cross-checked against the saved report; they are not recalculated from a train-prediction file because no such artifact is present.")

    pred = pd.read_csv(out / "gradient_boosting_validation_predictions.csv", parse_dates=["timestamp"])
    req_pred = {"timestamp", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"}
    pred_schema_ok = req_pred.issubset(pred.columns) and len(pred) == EXPECTED_COUNTS["validation"]
    pred_numeric = pred[["actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"]].to_numpy(dtype=float)
    finite = np.isfinite(pred_numeric).all()
    pred_ok = bool(pred_schema_ok and finite and pred.timestamp.notna().all() and pred.timestamp.is_unique
                   and (pred.clipped_prediction >= 0).all()
                   and np.allclose(pred.clipped_prediction, np.maximum(0.0, pred.raw_prediction), rtol=0, atol=1e-12)
                   and np.allclose(pred.residual, pred.actual - pred.clipped_prediction, rtol=0, atol=1e-10)
                   and np.allclose(pred.absolute_error, np.abs(pred.residual), rtol=0, atol=1e-10)
                   and np.allclose(pred.squared_error, pred.residual ** 2, rtol=1e-12, atol=1e-10))
    _append(checks, "PRED-01", "Prediction", "Validation prediction integrity and error columns",
            "3478 unique timestamped rows; clipping/residual/errors consistent", f"rows={len(pred)}; finite={finite}; schema={pred_schema_ok}",
            "PASS" if pred_ok else "FAIL", "gradient_boosting_validation_predictions.csv")

    alignment_sources = {
        "baseline": root / "outputs/baselines/baseline_validation_predictions.csv",
        "linear": root / "outputs/models/linear_regression/linear_regression_validation_predictions.csv",
        "random_forest": root / "outputs/models/random_forest/random_forest_validation_predictions.csv",
    }
    alignment = True
    for source_name, path in alignment_sources.items():
        reference = pd.read_csv(path, parse_dates=["timestamp"])
        actual_column = "actual_cnt" if "actual_cnt" in reference.columns else "actual"
        if len(reference) != len(pred) or not reference.timestamp.reset_index(drop=True).equals(pred.timestamp.reset_index(drop=True)) or not np.array_equal(reference[actual_column].to_numpy(), pred.actual.to_numpy()):
            alignment = False
        prediction_pairs = {
            "baseline": [("global_mean_prediction", "global_mean_prediction"),
                         ("hourly_mean_prediction", "hourly_mean_prediction"),
                         ("hour_workingday_prediction", "hour_workingday_mean_prediction")],
            "linear": [("clipped_prediction", "linear_regression_prediction")],
            "random_forest": [("clipped_prediction", "random_forest_prediction")],
        }[source_name]
        for ref_col, candidate_col in prediction_pairs:
            if ref_col not in reference.columns or candidate_col not in pred.columns or not np.allclose(pred[candidate_col].to_numpy(float), reference[ref_col].to_numpy(float), rtol=0, atol=1e-12):
                alignment = False
    _append(checks, "PRED-02", "Alignment", "Baseline and prior-model validation alignment",
            "Timestamp and actual match; prior model predictions match saved artifacts",
            "Aligned" if alignment else "Mismatch detected", "PASS" if alignment else "FAIL",
            "GB validation predictions + Baseline/Linear/RF validation artifacts")

    recalculated = _metric_recalculation(pred)
    validation_match = True
    for kind, calculated in recalculated.items():
        row = metrics.loc[(metrics.split == "validation") & (metrics.prediction_type == kind)]
        if len(row) != 1 or any(not _close(float(row.iloc[0][key]), value, atol=1e-10, rtol=1e-10) for key, value in calculated.items()):
            validation_match = False
    _append(checks, "METRIC-02", "Metrics", "Recalculate validation metrics from saved prediction",
            "Raw and clipped MAE/RMSE/R2 agree within 1e-10", json.dumps(recalculated, sort_keys=True),
            "PASS" if validation_match else "FAIL", "validation_predictions + metrics.csv")

    baseline_comp = pd.read_csv(out / "gradient_boosting_baseline_comparison.csv")
    baseline_ok = len(baseline_comp) == 6 and set(baseline_comp.split) == {"train", "validation"}
    for row in baseline_comp.itertuples(index=False):
        expected_improvement = (float(row.reference_mae) - float(row.candidate_mae)) / float(row.reference_mae) * 100
        baseline_ok &= _close(float(row.improvement_pct), expected_improvement, atol=1e-9, rtol=1e-9)
    model_comp = pd.read_csv(out / "gradient_boosting_model_comparison.csv")
    model_ok = len(model_comp) == 4 and set(model_comp.split) == {"train", "validation"}
    for row in model_comp.itertuples(index=False):
        expected = (float(row.reference_mae) - float(row.candidate_mae)) / float(row.reference_mae) * 100
        model_ok &= _close(float(row.mae_improvement_pct), expected, atol=1e-9, rtol=1e-9)
    _append(checks, "COMP-01", "Comparison", "Baseline and model comparison arithmetic",
            "Six baseline rows, four prior-model rows, improvement formula consistent",
            f"baseline_rows={len(baseline_comp)}; model_rows={len(model_comp)}",
            "PASS" if baseline_ok and model_ok else "FAIL", "baseline_comparison.csv; model_comparison.csv")
    _append(checks, "COMP-02", "Comparison", "Random Forest handoff remains pending",
            "Do not promote prior RF handoff", str(baseline.get("technical_acceptance_status", baseline.get("status", "unknown"))),
            "PASS" if "PENDING" in json.dumps(baseline).upper() else "FAIL", "random_forest_handoff.json")

    general = pd.read_csv(out / "gradient_boosting_generalization_comparison.csv")
    general_ok = len(general) == 3
    for row in general.itertuples(index=False):
        general_ok &= _close(row.mae_gap_validation_minus_train, row.validation_mae - row.train_mae)
        if row.train_mae != 0:
            general_ok &= _close(row.validation_train_mae_ratio, row.validation_mae / row.train_mae)
        general_ok &= _close(row.rmse_gap_validation_minus_train, row.validation_rmse - row.train_rmse)
        general_ok &= _close(row.r2_gap_train_minus_validation, row.train_r2 - row.validation_r2)
    _append(checks, "GEN-01", "Generalization", "Saved train/validation gaps and ratios",
            "Three models; arithmetic consistent", f"rows={len(general)}", "PASS" if general_ok else "FAIL",
            "gradient_boosting_generalization_comparison.csv")

    importance = pd.read_csv(out / "gradient_boosting_feature_importances.csv")
    importance_ok = len(importance) == 116 and importance.transformed_feature_index.is_unique and importance.transformed_feature_name.is_unique
    importance_ok &= np.isfinite(importance.importance).all() and (importance.importance >= 0).all()
    importance_ok &= _close(float(importance.importance.sum()), 1.0, atol=1e-8, rtol=1e-8)
    importance_ok &= importance["rank"].astype(int).is_unique
    _append(checks, "IMP-01", "Importance", "Transformed feature importance table",
            "116 unique finite nonnegative rows; sum≈1", f"rows={len(importance)}; sum={importance.importance.sum():.12g}",
            "PASS" if importance_ok else "FAIL", "gradient_boosting_feature_importances.csv")
    grouped = pd.read_csv(out / "gradient_boosting_grouped_feature_importances.csv")
    expected_features = set(RAW_FEATURES + ENGINEERED_FEATURES)
    grouped_ok = len(grouped) == 20 and set(grouped.candidate_feature) == expected_features and grouped.candidate_feature.is_unique
    grouped_ok &= int(grouped.transformed_column_count.sum()) == len(importance)
    grouped_ok &= np.isfinite(grouped.importance).all() and _close(float(grouped.importance.sum()), float(importance.importance.sum()), atol=1e-8, rtol=1e-8)
    grouped_ok &= grouped.transformed_column_count.astype(int).gt(0).all()
    _append(checks, "IMP-02", "Importance", "Grouped importance coverage and mass",
            "20 candidate features; transformed columns total 116; importance mass conserved",
            f"groups={len(grouped)}; transformed columns={grouped.transformed_column_count.sum()}; sum={grouped.importance.sum():.12g}",
            "PASS" if grouped_ok else "FAIL", "grouped_feature_importances.csv")

    trees = pd.read_csv(out / "gradient_boosting_tree_statistics.csv")
    trees_ok = len(trees) == 100 and trees.stage.nunique() == 100 and (trees.max_depth <= 3).all()
    trees_ok &= (trees.node_count >= trees.leaf_count).all() and (trees.node_count == 2 * trees.leaf_count - 1).all()
    _append(checks, "TREE-01", "Trees", "One depth-limited tree per boosting stage",
            "100 rows, stage indices unique, depth≤3 and valid binary-tree counts",
            f"rows={len(trees)}; depth_min={trees.max_depth.min()}; depth_max={trees.max_depth.max()}",
            "PASS" if trees_ok else "FAIL", "gradient_boosting_tree_statistics.csv")

    loss = pd.read_csv(out / "gradient_boosting_training_loss.csv")
    loss_expected = float(training["training_diagnostics"]["train_score_curve"]["last_internal_training_loss"])
    loss_ok = len(loss) == 100 and loss.stage.is_unique and _close(float(loss.iloc[-1].training_loss), loss_expected, atol=1e-9, rtol=1e-9)
    _append(checks, "LOSS-01", "Training loss", "Internal training loss stages",
            "100 finite stages; final value agrees with training report (not validation metric)",
            f"rows={len(loss)}; final={float(loss.iloc[-1].training_loss):.12g}; expected={loss_expected:.12g}",
            "PASS" if loss_ok else "FAIL", "training_loss.csv + training_report.json")

    staged = pd.read_csv(out / "gradient_boosting_staged_metrics.csv")
    staged_shape = len(staged) == 200 and set(staged.split) == {"train", "validation"}
    staged_shape &= all(int((staged.split == name).sum()) == 100 for name in ("train", "validation"))
    staged_shape &= set(staged.stage) == set(range(1, 101))
    staged_shape &= {"raw_mae", "raw_rmse", "raw_r2", "clipped_mae", "clipped_rmse", "clipped_r2"}.issubset(staged.columns)
    staged_shape &= np.isfinite(staged[["raw_mae", "raw_rmse", "raw_r2", "clipped_mae", "clipped_rmse", "clipped_r2"]].to_numpy(float)).all()
    staged_final_ok = staged_shape
    for split_name in ("train", "validation"):
        final_row = staged.loc[(staged.split == split_name) & (staged.stage == 100)]
        for typ in ("raw", "clipped"):
            metric_row = metrics.loc[(metrics.split == split_name) & (metrics.prediction_type == typ)]
            for metric in ("mae", "rmse", "r2"):
                staged_final_ok &= len(final_row) == 1 and len(metric_row) == 1 and _close(float(final_row.iloc[0][f"{typ}_{metric}"]), float(metric_row.iloc[0][metric]), atol=1e-8, rtol=1e-8)
    _append(checks, "STAGE-01", "Staged metrics", "200-row wide-format staged metrics",
            "100 stages×2 splits; raw and clipped fields per row; stage 100 matches saved metrics",
            f"rows={len(staged)}; columns={list(staged.columns)}; final_match={staged_final_ok}",
            "PASS" if staged_final_ok else "FAIL", "gradient_boosting_staged_metrics.csv + metrics.csv",
            "The artifact is wide: each (stage, split) row stores both raw and clipped metrics. 200 rows therefore represent 100 stages × 2 splits, not 200 independent stage/split pairs.")

    reconstruction = report.get("reconstruction", {})
    attempts = reconstruction.get("attempt_history", [])
    recon_ok = reconstruction.get("performed") is True and len(attempts) == 3 and reconstruction.get("reconstruction_attempts_total") == 3
    recon_ok &= reconstruction.get("fit_count") == 1 and reconstruction.get("fit_scope") == "train only"
    recon_ok &= float(reconstruction.get("validation_prediction_max_abs_difference", math.inf)) == 0.0
    recon_ok &= sum("aborted" in item.get("outcome", "") for item in attempts) == 2
    recon_ok &= all(item.get("fit_scope") == "train only" for item in attempts)
    _append(checks, "RECON-01", "Reconstruction", "Transparent audit of 6D.3 reconstruction attempts",
            "Three train-only attempts recorded; two post-fit reporting failures; one successful reconstruction; no source artifact overwrite",
            f"attempts={len(attempts)}; successful_fit_count={reconstruction.get('fit_count')}; validation_max_abs_diff={reconstruction.get('validation_prediction_max_abs_difference')}",
            "PASS" if recon_ok else "FAIL", "gradient_boosting_report.json.reconstruction",
            "History is retained as reported; this acceptance run did not fit or predict.")

    notebook_path = root / "notebooks/05_baselines_and_model_training.ipynb"
    notebook = load_strict_json(notebook_path)
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    notebook_errors = [output for cell in code_cells for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    notebook_ok = len(notebook["cells"]) == 38 and len(code_cells) == 15 and all(cell.get("execution_count") is not None for cell in code_cells) and not notebook_errors
    _append(checks, "NOTE-01", "Notebook", "Notebook 05 saved execution evidence",
            "38 cells, 15 executed code cells, no error outputs", f"cells={len(notebook['cells'])}; code={len(code_cells)}; errors={len(notebook_errors)}",
            "PASS" if notebook_ok else "FAIL", "notebooks/05_baselines_and_model_training.ipynb",
            "Notebook was inspected read-only; Run All was not repeated.")

    observations = pd.read_csv(out / "gradient_boosting_observations.csv", keep_default_na=False)
    obs_cols = {"observation_id", "student_observation", "student_review_status"}
    observations_ok = len(observations) == 16 and obs_cols.issubset(observations.columns) and observations.observation_id.is_unique
    student_pending = observations.student_observation.astype(str).str.strip().eq("").all() and observations.student_review_status.str.contains("pending", case=False).all()
    _append(checks, "STUDENT-01", "Student work", "Observation register preserved for group review",
            "16 rows; no AI-authored student observations; status remains pending",
            f"rows={len(observations)}; blanks={observations.student_observation.astype(str).str.strip().eq('').sum()}",
            "PASS" if observations_ok and student_pending else "FAIL", "gradient_boosting_observations.csv")

    register = pd.read_csv(root / "outputs/preprocessing/feature_decision_register.csv", keep_default_na=False)
    changed = register[register.review_status.str.contains("evidence_changed", case=False)]
    changed_ok = len(register) == 20 and len(changed) == 6 and changed.student_decision.astype(str).str.strip().eq("").all()
    _append(checks, "FEATURE-01", "Research decisions", "20 feature decisions and six evidence-changed flags preserved",
            "20 rows; six changed-evidence flags; no AI-authored final decisions",
            f"features={len(register)}; changed={len(changed)}; changed names={changed.candidate_feature.tolist()}",
            "PASS" if changed_ok else "FAIL", "feature_decision_register.csv",
            "The group’s confirmation applies to the initial GB experiment only; final feature decisions remain pending.")

    visual = report.get("visual_inspection_status", {})
    _append(checks, "VISUAL-01", "Visual QA", "Per-image visual inspection",
            "Open and inspect all 11 PNGs at readable size", str(visual), "PENDING",
            "gradient_boosting_report.json.visual_inspection_status",
            "The image viewer was denied file access in this environment. PNG format, dimensions and DPI were checked; this does not establish visual legibility/layout.")
    _append(checks, "ACADEMIC-01", "Academic review", "Academic acceptance",
            "Must be completed by the student group", "academic_acceptance=false", "PENDING",
            "training_report/report.json", "Codex does not certify academic acceptance.")
    _append(checks, "ACADEMIC-02", "Academic review", "Student interpretation and final feature decisions",
            "Group completes observations and final decisions", "16 observation rows and 20 feature decisions remain pending", "PENDING",
            "observations.csv; feature_decision_register.csv")

    return {
        "training_report": training,
        "report": report,
        "recalculated_validation_metrics": recalculated,
        "metric_table": metrics,
        "validation_prediction_count": len(pred),
        "feature_importance_rows": len(importance),
        "grouped_importance_rows": len(grouped),
        "tree_rows": len(trees),
        "training_loss_rows": len(loss),
        "staged_rows": len(staged),
        "observations_pending": int(student_pending),
        "feature_decision_rows": len(register),
        "changed_evidence_features": changed.candidate_feature.tolist(),
        "dataset_fingerprint": ds_hash,
    }


def collect_test_inventory(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    before_path = root / "outputs/verification/gradient_boosting_6d4_test_inventory.json"
    before = load_strict_json(before_path)
    import subprocess
    import sys

    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "--basetemp=.pytest_tmp_codex", "-p", "no:cacheprovider"]
    completed = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = completed.stdout + "\n" + completed.stderr
    nodes = [line.strip() for line in output.splitlines() if line.strip().startswith("tests/") and "::" in line]
    if completed.returncode != 0 or not nodes:
        raise RuntimeError(f"pytest collection failed: {output[-3000:]}")
    old_nodes = set(before.get("before_node_ids", []))
    new_nodes = set(nodes)
    before.update({
        "after_count": len(nodes),
        "after_node_ids": sorted(nodes),
        "added_node_ids": sorted(new_nodes - old_nodes),
        "removed_node_ids": sorted(old_nodes - new_nodes),
        "collection_return_code": completed.returncode,
    })
    return before


def _file_hashes(paths: dict[str, str], root: Path) -> tuple[dict[str, str], list[str]]:
    current: dict[str, str] = {}
    mismatches: list[str] = []
    for relative, expected in paths.items():
        path = root / relative
        if not path.is_file():
            mismatches.append(f"missing:{relative}")
            continue
        value = sha256_file(path)
        current[relative] = value
        if value.lower() != str(expected).lower():
            mismatches.append(f"changed:{relative}")
    return current, mismatches


def run_acceptance(root: Path = PROJECT_ROOT, *, pytest_summary: str, pip_check_result: str,
                   protected_hash_baseline: dict[str, Any]) -> dict[str, Any]:
    out = root / "outputs/models/gradient_boosting"
    checks: list[dict[str, str]] = []
    manifest = build_artifact_manifest(out, root)
    audit = _audit(root, checks)
    png_rows = manifest.loc[manifest.artifact_type == "PNG"]
    dpi_ok = (len(png_rows) == 11 and png_rows.image_dpi_x.notna().all()
              and png_rows.image_dpi_y.notna().all()
              and np.all(np.abs(png_rows.image_dpi_x.astype(float) - 300.0) <= 1.0)
              and np.all(np.abs(png_rows.image_dpi_y.astype(float) - 300.0) <= 1.0))
    _append(checks, "FIGURE-01", "Figures", "PNG metadata and 300-DPI declaration",
            "11 readable PNGs with positive dimensions and DPI within 1 of 300",
            f"png_count={len(png_rows)}; dpi_ok={dpi_ok}", "PASS" if dpi_ok else "FAIL",
            "gradient_boosting_artifact_manifest.csv",
            "Metadata check only; visual layout/legibility remains a separate pending item.")
    baseline_hashes = protected_hash_baseline.get("files", protected_hash_baseline)
    protected_hashes, mismatches = _file_hashes(baseline_hashes, root)
    checksum_ok = not mismatches and len(protected_hashes) == len(baseline_hashes)
    _append(checks, "HASH-01", "Protected files", "Protected-file SHA-256 unchanged",
            f"{len(baseline_hashes)} unique files unchanged", f"compared={len(protected_hashes)}; mismatches={mismatches}",
            "PASS" if checksum_ok else "FAIL", "gradient_boosting_6d4_protected_sha256_before.json")

    test_inventory = collect_test_inventory(root)
    node_ids_preserved = not test_inventory["removed_node_ids"]
    prior6d3 = load_strict_json(root / "outputs/verification/gradient_boosting_6d3_test_inventory.json")
    prior_ids_preserved = set(prior6d3["after_node_ids"]).issubset(set(test_inventory["after_node_ids"]))
    test_inventory["prior_6d3_after_count"] = prior6d3["after_count"]
    test_inventory["prior_6d3_node_ids_preserved"] = prior_ids_preserved
    write_strict_json(root / "outputs/verification/gradient_boosting_6d4_test_inventory.json", test_inventory)
    _append(checks, "TEST-01", "Test inventory", "Pre/post node ID reconciliation",
            "All prior 346 node IDs retained; new IDs identified", f"before={test_inventory['before_count']}; after={test_inventory['after_count']}; added={len(test_inventory['added_node_ids'])}; removed={len(test_inventory['removed_node_ids'])}",
            "PASS" if node_ids_preserved and prior_ids_preserved else "FAIL", "gradient_boosting_6d4_test_inventory.json")

    manifest_path = out / "gradient_boosting_artifact_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8")
    checks_path = out / "gradient_boosting_acceptance_checks.csv"
    pd.DataFrame(checks).to_csv(checks_path, index=False, encoding="utf-8")
    # Recheck the protected set after creating the acceptance records.
    _, post_mismatches = _file_hashes(baseline_hashes, root)
    if post_mismatches:
        raise RuntimeError(f"Protected files changed during acceptance output: {post_mismatches}")

    counts = pd.Series([row["status"] for row in checks]).value_counts().to_dict()
    fail_count = int(counts.get("FAIL", 0))
    pending_count = int(counts.get("PENDING", 0))
    technical_checks = [row for row in checks if row["category"] not in {"Academic review", "Student work", "Research decisions", "Visual QA"}]
    technical_status = "FAIL" if any(row["status"] == "FAIL" for row in technical_checks) else (
        "PENDING" if any(row["status"] == "PENDING" for row in checks if row["category"] == "Visual QA") else "PASS"
    )
    handoff_status = "PENDING" if fail_count == 0 and pending_count else ("READY" if fail_count == 0 else "BLOCKED")
    test_payload = load_strict_json(root / "outputs/verification/gradient_boosting_6d4_test_inventory.json")
    handoff = {
        "model_name": "Gradient Boosting Regressor",
        "model_stage": "initial_experiment",
        "dataset_fingerprint": audit["dataset_fingerprint"],
        "temporal_split": audit["training_report"]["temporal_split"],
        "feature_schema": audit["training_report"]["feature_schema"],
        "model_configuration": audit["training_report"]["model_configuration"],
        "prediction_policy": audit["training_report"]["prediction_policy"],
        "metric_summary": audit["metric_table"].to_dict(orient="records"),
        "validation_metrics_recalculated_from_saved_predictions": audit["recalculated_validation_metrics"],
        "staged_metrics_format": "wide: one row per stage and split with raw and clipped metrics in separate columns",
        "staged_metrics_rows": audit["staged_rows"],
        "reconstruction_audit": audit["report"].get("reconstruction"),
        "test_evaluated": False,
        "tuning_completed": False,
        "cross_validation_completed": False,
        "feature_selection_completed": False,
        "model_exported": False,
        "academic_acceptance": False,
        "technical_acceptance_status": technical_status,
        "handoff_status": handoff_status,
        "pending_student_work": {"feature_decisions": "20 candidate decisions remain group-owned", "changed_evidence_features": audit["changed_evidence_features"], "observations": 16},
        "known_limitations": audit["report"].get("known_limitations", []),
        "artifact_references": [f"outputs/models/gradient_boosting/{name}" for name in ARTIFACT_NAMES],
        "acceptance_artifacts": ["gradient_boosting_artifact_manifest.csv", "gradient_boosting_acceptance_checks.csv", "gradient_boosting_test_inventory.json", "gradient_boosting_final_report.json", "gradient_boosting_handoff.json"],
    }
    handoff_path = out / "gradient_boosting_handoff.json"
    write_strict_json(handoff_path, handoff)
    final = {
        "project_name": "BikeSharingForecast",
        "model_name": "Gradient Boosting Regressor",
        "stage": "6D.4_read_only_technical_acceptance",
        "technical_acceptance_status": technical_status,
        "overall_handoff_status": handoff_status,
        "academic_acceptance": False,
        "test_evaluated": False,
        "model_fit_or_prediction_performed_during_acceptance": False,
        "pre_acceptance_artifact_count": len(manifest),
        "artifact_count_successfully_read": len(manifest),
        "acceptance_check_count": len(checks),
        "check_status_counts": {key: int(value) for key, value in counts.items()},
        "pending_check_ids": [row["check_id"] for row in checks if row["status"] == "PENDING"],
        "failed_check_ids": [row["check_id"] for row in checks if row["status"] == "FAIL"],
        "dataset_fingerprint": audit["dataset_fingerprint"],
        "validation_metrics_recalculated_from_saved_predictions": audit["recalculated_validation_metrics"],
        "staged_metrics": {"row_count": audit["staged_rows"], "format": "wide; 100 stages × 2 splits, raw and clipped metrics per row"},
        "reconstruction_attempts_6d3": audit["report"].get("reconstruction"),
        "test_inventory": {"before_count": test_payload["before_count"], "after_count": test_payload["after_count"], "added": len(test_payload["added_node_ids"]), "removed": len(test_payload["removed_node_ids"]), "prior_6d3_ids_preserved": prior_ids_preserved},
        "test_execution": pytest_summary,
        "pip_check": pip_check_result,
        "protected_sha256": {"files_compared": len(protected_hashes), "all_unchanged": checksum_ok, "mismatches": mismatches},
        "visual_qa": "PENDING: image viewer denied access; metadata only was checked.",
        "pending_student_work": handoff["pending_student_work"],
        "outputs_created": [manifest_path.relative_to(root).as_posix(), checks_path.relative_to(root).as_posix(), handoff_path.relative_to(root).as_posix(), (out / "gradient_boosting_final_report.json").relative_to(root).as_posix(), (root / "outputs/verification/gradient_boosting_6d4_test_inventory.json").relative_to(root).as_posix()],
        "fit_or_predict_calls_during_acceptance": 0,
        "random_forest_handoff_changed": False,
    }
    write_strict_json(out / "gradient_boosting_final_report.json", final)
    return {"manifest": manifest, "checks": checks, "handoff": handoff, "final_report": final}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-summary", required=True)
    parser.add_argument("--pip-check-result", required=True)
    parser.add_argument("--hash-baseline", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_strict_json(args.hash_baseline)
    result = run_acceptance(pytest_summary=args.pytest_summary, pip_check_result=args.pip_check_result, protected_hash_baseline=baseline)
    counts = result["final_report"]["check_status_counts"]
    print(f"Gradient Boosting acceptance: {len(result['manifest'])} artifacts read; checks={counts}; technical={result['final_report']['technical_acceptance_status']}; handoff={result['final_report']['overall_handoff_status']}; academic_acceptance=false; test_evaluated=false.")


if __name__ == "__main__":
    main()
