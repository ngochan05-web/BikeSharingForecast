"""Read-only technical acceptance for the saved Linear Regression CV artifacts.

This module never loads the research dataset and never fits or predicts a model.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE = Path("outputs/cross_validation/linear_regression")
VERIFICATION = Path("outputs/verification")
REPORTING_FILES = [
    "linear_cv_method_comparison.csv", "linear_cv_fold_analysis.csv",
    "linear_cv_clipping_analysis.csv", "linear_cv_stability_analysis.csv",
    "linear_cv_residual_summary.csv", "linear_cv_preprocessing_summary.csv",
    "linear_cv_coefficient_stability.csv", "linear_cv_observations.csv",
    "linear_cv_reporting_checks.csv", "linear_cv_report.json",
]
FIGURE_NAMES = [
    "01_mean_fold_mae_comparison.png", "02_fold_mae_comparison.png",
    "03_raw_vs_clipped_mae.png", "04_fold_rmse_and_r2.png",
    "05_mae_stability.png", "06_oof_actual_vs_predicted.png",
    "07_oof_time_series.png", "08_oof_residual_distribution.png",
    "09_negative_prediction_rate.png", "10_transformed_feature_dimensions.png",
    "11_unknown_category_diagnostics.png", "12_coefficient_stability.png",
]
AUTHORIZED_DOCS = {
    "README.md", "docs/project_progress.md", "docs/AI_USAGE.md",
    "docs/temporal_cross_validation.md", "docs/linear_regression_cv.md",
}


def strict_json_load(path: Path) -> Any:
    """Load RFC-compliant JSON and reject NaN/Infinity tokens."""
    def reject(value: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def strict_json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate_statuses(statuses: list[str]) -> dict[str, int]:
    return {name: statuses.count(name) for name in ("PASS", "FAIL", "PENDING")}


def technical_acceptance(checks: list[dict[str, str]]) -> bool:
    """Academic pending items do not fail technical acceptance; technical pending does."""
    return not any(
        item["blocking_scope"] == "technical" and item["status"] in {"FAIL", "PENDING"}
        for item in checks
    )


def regression_metrics(actual: pd.Series, prediction: pd.Series) -> dict[str, float | None]:
    if not actual.index.equals(prediction.index):
        raise ValueError("Actual/prediction index mismatch")
    y = actual.to_numpy(dtype=float)
    pred = prediction.to_numpy(dtype=float)
    if len(y) == 0 or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require non-empty finite vectors")
    r2 = float(r2_score(y, pred)) if len(y) >= 2 and np.var(y) > 0 else None
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(math.sqrt(mean_squared_error(y, pred))), "r2": r2}


def _check(rows: list[dict[str, str]], check_id: str, category: str, name: str,
           expected: str, actual: str, passed: bool | None, source: str, notes: str = "") -> None:
    rows.append({"check_id": check_id, "category": category, "check_name": name,
                 "expected": expected, "actual": actual,
                 "status": "PENDING" if passed is None else ("PASS" if passed else "FAIL"),
                 "evidence_source": source, "blocking_scope": "academic" if passed is None else "technical",
                 "notes": notes})


def _metrics_by_group(frame: pd.DataFrame, target: str, prediction: str, group: str | None = None):
    result = {}
    iterator = [("all", frame)] if group is None else frame.groupby(group, sort=True)
    for key, subset in iterator:
        result[str(key)] = regression_metrics(subset[target], subset[prediction])
    return result


def _csv_dimensions(path: Path) -> tuple[int | None, int | None]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            return None, None
        return sum(1 for _ in reader), len(header)


def create_manifest(root: Path, paths: list[str]) -> list[dict[str, Any]]:
    manifest = []
    handoff_path = root / BASE / "step7c4_handoff.json"
    source_step_2 = set()
    if handoff_path.is_file():
        source_step_2 = {item["path"] for item in strict_json_load(handoff_path).get("source_artifacts", [])}
    for index, rel in enumerate(paths, start=1):
        path = root / rel
        ext = path.suffix.lower()
        entry: dict[str, Any] = {
            "artifact_id": f"LCV-{index:03d}", "relative_path": rel,
            "artifact_type": {".csv": "CSV", ".json": "JSON", ".png": "PNG"}.get(ext, "OTHER"),
            "source_step": "7C.2" if rel in source_step_2 else "7C.3",
            "file_size_bytes": path.stat().st_size, "sha256": sha256(path),
            "row_count": None, "column_count": None, "image_width": None,
            "image_height": None, "image_dpi": None, "validation_status": "PASS", "notes": "",
        }
        if ext == ".csv":
            entry["row_count"], entry["column_count"] = _csv_dimensions(path)
        elif ext == ".png":
            with Image.open(path) as image:
                entry["image_width"], entry["image_height"] = image.size
                dpi = image.info.get("dpi")
                entry["image_dpi"] = list(dpi) if dpi else None
        manifest.append(entry)
    return manifest


def validate_artifacts(root: Path = Path(".")) -> dict[str, Any]:
    """Recompute read-only acceptance evidence from saved 7C.2/7C.3 outputs."""
    base = root / BASE
    checks: list[dict[str, str]] = []
    handoff = strict_json_load(base / "step7c4_handoff.json")
    report = strict_json_load(base / "linear_cv_report.json")
    train_report = strict_json_load(base / "linear_cv_training_report.json")
    contract = strict_json_load(root / "outputs/cross_validation/temporal_cv_contract_confirmed.json")
    schema = strict_json_load(root / "outputs/cross_validation/cv_feature_schema_confirmed.json")

    source_paths = [item["path"] for item in handoff["source_artifacts"] + handoff["reporting_artifacts"]]
    source_paths.append("outputs/cross_validation/linear_regression/step7c4_handoff.json")
    source_paths = sorted(set(source_paths))
    source_meta = {item["path"]: item for item in handoff["source_artifacts"] + handoff["reporting_artifacts"]}
    artifact_failures = []
    for rel in source_paths:
        path = root / rel
        if not path.is_file() or path.stat().st_size == 0:
            artifact_failures.append(f"missing/empty: {rel}")
            continue
        expected = source_meta.get(rel, {}).get("sha256")
        if expected and sha256(path).lower() != expected.lower():
            artifact_failures.append(f"checksum mismatch: {rel}")
        if path.suffix.lower() == ".json":
            strict_json_load(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
            if frame.empty or len(frame.columns) == 0:
                artifact_failures.append(f"empty table: {rel}")
        elif path.suffix.lower() == ".png":
            with Image.open(path) as image:
                image.verify()
    _check(checks, "source_inventory", "artifact", "40 source artifacts readable and unchanged",
           "40 files; 23 CSV, 5 JSON, 12 PNG", f"{len(source_paths)} files", not artifact_failures and len(source_paths) == 40,
           "step7c4_handoff.json + actual filesystem", "; ".join(artifact_failures))

    fingerprint = handoff["dataset_fingerprint_sha256"]
    contract_ok = fingerprint == contract["dataset_fingerprint_sha256"] == schema["dataset_fingerprint_sha256"] == train_report["dataset_fingerprint_sha256"]
    _check(checks, "fingerprint", "contract", "Dataset fingerprint consistent", fingerprint,
           "contract/schema/training report match" if contract_ok else "mismatch", contract_ok,
           "7C.3 handoff, confirmed CV contract, feature schema, training report")

    expected_raw = schema["raw_input_features"]
    expected_derived = schema["derived_features"]
    candidates = schema["candidate_features"]
    schema_ok = len(expected_raw) == 11 and len(expected_derived) == 7 and len(candidates) == 18 and len(set(candidates)) == 18 and not set(schema["excluded_features"]).intersection(candidates)
    _check(checks, "feature_schema", "contract", "Confirmed 18-feature schema and exclusions",
           "11 raw + 7 derived; peak flags excluded", f"{len(expected_raw)} raw + {len(expected_derived)} derived = {len(candidates)}",
           schema_ok, "cv_feature_schema_confirmed.json")

    folds = pd.read_csv(root / "outputs/cross_validation/temporal_cv_fold_summary.csv")
    fold_metrics = pd.read_csv(base / "linear_cv_fold_metrics.csv")
    fold_ok = len(folds) == 5 and folds["fold_id"].is_unique and (folds["gap_hours"] == 0).all() and folds["validation_rows"].sum() == 5251 and set(fold_metrics["fold_id"]) == set(folds["fold_id"])
    membership = pd.read_csv(root / "outputs/cross_validation/temporal_cv_membership.csv", parse_dates=["timestamp"])
    membership_ok = not membership.duplicated(["fold_id", "row_identifier"]).any()
    for _, fold in folds.iterrows():
        member = membership[membership.fold_id == fold.fold_id]
        tr = member[member.split_role == "train"]
        va = member[member.split_role == "validation"]
        membership_ok &= len(tr) == int(fold.train_rows) and len(va) == int(fold.validation_rows)
        membership_ok &= tr.timestamp.max() < va.timestamp.min()
        membership_ok &= va.timestamp.min().strftime("%Y-%m-%d") == pd.Timestamp(fold.validation_start).strftime("%Y-%m-%d")
        membership_ok &= va.timestamp.max().strftime("%Y-%m-%d") == pd.Timestamp(fold.validation_end).strftime("%Y-%m-%d")
        membership_ok &= va.timestamp.dt.normalize().nunique() == 44
    membership_ok &= set(membership.split_role.unique()) == {"train", "validation"}
    membership_ok &= int(folds.validation_expected_hours.sum()) == 5280 and int(folds.validation_missing_hours.sum()) == 29
    _check(checks, "fold_contract", "temporal", "Five confirmed expanding folds / gap zero",
           "5 folds; 5,251 observed OOF; 5,280 expected/29 missing; gap=0", f"{len(folds)} folds; {int(folds['validation_rows'].sum())} observed; membership valid={membership_ok}; gaps={sorted(folds['gap_hours'].unique().tolist())}",
           fold_ok and membership_ok, "temporal_cv_contract_confirmed.json, temporal_cv_fold_summary.csv, temporal_cv_membership.csv, linear_cv_fold_metrics.csv")

    oof = pd.read_csv(base / "linear_cv_oof_predictions.csv", parse_dates=["timestamp", "forecast_origin"])
    required = {"timestamp", "actual", "fold_id", "raw_prediction", "clipped_prediction", "raw_residual", "clipped_residual", "raw_absolute_error", "clipped_absolute_error", "raw_squared_error", "clipped_squared_error", "forecast_origin", "forecast_hour_index"}
    oof_schema_ok = required.issubset(oof.columns) and len(oof) == 5251 and oof["timestamp"].is_unique and set(oof["fold_id"]) == set(folds["fold_id"])
    finite_cols = ["actual", "raw_prediction", "clipped_prediction", "clipped_residual", "clipped_absolute_error", "clipped_squared_error"]
    finite_ok = np.isfinite(oof[finite_cols].to_numpy(dtype=float)).all()
    _check(checks, "oof_schema", "predictions", "OOF rows, timestamps, folds, finite values",
           "5,251 rows; unique timestamps; all five folds", f"{len(oof)} rows; unique={oof['timestamp'].is_unique}; folds={oof['fold_id'].nunique()}",
           oof_schema_ok and finite_ok, "linear_cv_oof_predictions.csv")

    clip = np.maximum(oof["raw_prediction"].to_numpy(dtype=float), 0.0)
    residual = oof["actual"].to_numpy(dtype=float) - clip
    clip_ok = np.allclose(oof["clipped_prediction"], clip, rtol=0, atol=1e-12) and np.allclose(oof["clipped_residual"], residual, rtol=0, atol=1e-12)
    clip_ok &= np.allclose(oof["clipped_absolute_error"], np.abs(residual), rtol=0, atol=1e-12)
    clip_ok &= np.allclose(oof["clipped_squared_error"], residual ** 2, rtol=1e-12, atol=1e-10)
    raw_residual = oof["actual"].to_numpy(dtype=float) - oof["raw_prediction"].to_numpy(dtype=float)
    clip_ok &= np.allclose(oof["raw_residual"], raw_residual, rtol=0, atol=1e-12)
    _check(checks, "clip_residual", "predictions", "Clipping and error columns recompute",
           "max(0, raw); residual=actual-clipped", f"negative raw={int((oof.raw_prediction < 0).sum())}; changed={int((oof.raw_prediction != oof.clipped_prediction).sum())}",
           bool(clip_ok), "linear_cv_oof_predictions.csv", "Tolerance: rtol=1e-12, atol=1e-10 for squared error; 1e-12 otherwise")

    metric_recomputed = {}
    for policy, col in [("raw", "raw_prediction"), ("clipped", "clipped_prediction")]:
        metric_recomputed[policy] = {"pooled": regression_metrics(oof["actual"], oof[col]),
                                     "folds": _metrics_by_group(oof, "actual", col, "fold_id")}
    summary = pd.read_csv(base / "linear_cv_summary_metrics.csv").set_index("prediction_policy")
    metric_ok = True
    tol = {"rtol": 1e-10, "atol": 1e-10}
    for policy, key in [("raw", "raw"), ("clipped", "clipped")]:
        row = summary.loc[key]
        metrics = metric_recomputed[policy]
        for metric in ("mae", "rmse", "r2"):
            metric_ok &= bool(np.isclose(float(row[f"pooled_oof_{metric}"]), metrics["pooled"][metric], **tol))
            fold_values = [m[metric] for m in metrics["folds"].values()]
            metric_ok &= bool(np.isclose(float(row[f"mean_fold_{metric}" if metric != "mae" else "mean_fold_mae"]), np.mean(fold_values), **tol))
        fold_records = fold_metrics[fold_metrics["prediction_policy"].str.lower() == key]
        recomputed_fold = metric_recomputed[policy]["folds"]
        for _, rowf in fold_records.iterrows():
            for metric in ("mae", "rmse", "r2"):
                metric_ok &= bool(np.isclose(float(rowf[metric]), recomputed_fold[str(rowf.fold_id)][metric], **tol))
    _check(checks, "metric_recompute", "metrics", "Recomputed raw/clipped fold and pooled metrics",
           "match saved metrics at rtol=atol=1e-10", "recomputed directly from 5,251 saved OOF rows", bool(metric_ok),
           "linear_cv_oof_predictions.csv, linear_cv_fold_metrics.csv, linear_cv_summary_metrics.csv")

    baseline = pd.read_csv(root / "outputs/cross_validation/baselines/baseline_cv_oof_predictions.csv", parse_dates=["timestamp"])
    baseline_wide = baseline.pivot(index=["timestamp", "fold_id"], columns="method", values="prediction")
    oof_keyed = oof.set_index(["timestamp", "fold_id"])
    baseline_ok = len(baseline) == 15753 and baseline_wide.index.equals(oof_keyed.index)
    for method, col in [("global_mean", "global_mean_prediction"), ("hourly_mean", "hourly_mean_prediction"), ("hour_workingday_mean", "hour_workingday_mean_prediction")]:
        baseline_ok &= method in baseline_wide.columns and np.allclose(baseline_wide[method], oof_keyed[col], rtol=0, atol=1e-12)
    baseline_actual = baseline.drop_duplicates(["timestamp", "fold_id"]).set_index(["timestamp", "fold_id"])["actual"]
    baseline_ok &= np.allclose(baseline_actual, oof_keyed["actual"], rtol=0, atol=0)
    _check(checks, "baseline_alignment", "comparison", "Baseline predictions and actuals align",
           "15,753 baseline rows; exact fold/timestamp/actual alignment", f"{len(baseline)} baseline rows", bool(baseline_ok),
           "baseline_cv_oof_predictions.csv and linear_cv_oof_predictions.csv")

    checks7 = pd.read_csv(base / "linear_cv_integrity_checks.csv")
    preprocess = pd.read_csv(base / "linear_cv_preprocessing_diagnostics.csv")
    prep_ok = len(checks7) == 54 and (checks7.status == "PASS").all() and len(preprocess) == 5 and preprocess[["encoder_isolation_pass", "scaler_isolation_pass", "feature_names_alignment_pass", "fitted_state_unchanged_after_predict", "finite_values_pass"]].astype(bool).all().all()
    _check(checks, "preprocessing_evidence", "leakage", "Fold preprocessing isolation evidence",
           "54 saved integrity checks and all five fold diagnostics pass", f"checks={len(checks7)} pass={int((checks7.status == 'PASS').sum())}; preprocess folds={len(preprocess)}",
           bool(prep_ok), "linear_cv_integrity_checks.csv, linear_cv_preprocessing_diagnostics.csv",
           "Read saved evidence; estimator objects were not persisted and were not re-opened.")

    names = pd.read_csv(base / "linear_cv_transformed_feature_names.csv")
    coef = pd.read_csv(base / "linear_cv_coefficients.csv")
    coefficient_ok = len(coef) == 560 and len(names) == 560 and not coef.duplicated(["fold_id", "transformed_feature_name"]).any()
    coefficient_ok &= np.isfinite(coef["coefficient"].to_numpy(dtype=float)).all()
    aligned = coef.merge(names[["fold_id", "transformed_feature_name", "transformed_feature_index"]], on=["fold_id", "transformed_feature_name"], suffixes=("_coef", "_name"), validate="one_to_one")
    coefficient_ok &= len(aligned) == len(coef) and (aligned.transformed_feature_index_coef == aligned.transformed_feature_index_name).all()
    _check(checks, "coefficients", "model_artifacts", "Coefficient values and transformed names align",
           "560 finite coefficient rows, unique per fold/name", f"{len(coef)} rows; aligned={len(aligned)}", bool(coefficient_ok),
           "linear_cv_coefficients.csv, linear_cv_transformed_feature_names.csv")

    report_checks = pd.read_csv(base / "linear_cv_reporting_checks.csv")
    reporting_ok = len(report_checks) == 70 and (report_checks.status == "PASS").all()
    _check(checks, "reporting_integrity", "reporting", "Saved reporting checks remain passing",
           "70 PASS", f"{len(report_checks)} checks; {int((report_checks.status == 'PASS').sum())} PASS", bool(reporting_ok),
           "linear_cv_reporting_checks.csv")

    visual_evidence = strict_json_load(root / "outputs/verification/linear_cv_7c3_visual_review.json")
    prior_hashes = strict_json_load(root / "outputs/verification/linear_cv_7c3_protected_sha256.json")["files"]
    figure_paths = [f"outputs/cross_validation/linear_regression/figures/{name}" for name in FIGURE_NAMES]
    figure_ok = visual_evidence.get("reviewed_all") is True and len(visual_evidence.get("figures", [])) == 12
    visual_map = {item["figure"]: item for item in visual_evidence.get("figures", [])}
    figure_details = []
    for rel, name in zip(figure_paths, FIGURE_NAMES):
        path = root / rel
        digest = sha256(path) if path.is_file() else ""
        # 7C.3's protected checksum set did not include the reporting figures;
        # the 7C.3 handoff stores their exact artifact hashes instead.
        prior = source_meta.get(rel, {}).get("sha256", "") or prior_hashes.get(rel, {}).get("after_sha256", "")
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0)); dimensions = image.size
        same_as_reviewed_snapshot = bool(prior and digest.lower() == prior.lower())
        figure_ok &= same_as_reviewed_snapshot and visual_map.get(name, {}).get("status") == "PASS" and dimensions[0] > 0 and dimensions[1] > 0 and all(abs(float(v) - 300) <= 2 for v in dpi)
        figure_details.append({"path": rel, "sha256": digest, "size": list(dimensions), "dpi": [float(x) for x in dpi], "reused_visual_qa_evidence": same_as_reviewed_snapshot, "visual_status": visual_map.get(name, {}).get("status", "PENDING")})
    _check(checks, "figure_qa", "visual", "Twelve unchanged PNGs match prior visual QA",
           "12 PNG; prior visual review PASS; ~300 DPI", f"{len(figure_details)} PNG checked; reviewed hashes match={sum(x['reused_visual_qa_evidence'] for x in figure_details)}",
           bool(figure_ok), "7C.3 visual review evidence + protected SHA snapshot", "Images were not reopened; previous direct visual QA is reused only when SHA-256 matches.")

    notebook_path = root / "notebooks/06_cross_validation_and_tuning.ipynb"
    notebook = strict_json_load(notebook_path)
    notebook_snapshot = strict_json_load(root / "outputs/verification/linear_cv_7c3_notebook_sources_before.json")
    notebook_cells = notebook.get("cells", [])
    old_sources_match = True
    for snap in notebook_snapshot["cells"]:
        i = snap["index"]
        source = "".join(notebook_cells[i].get("source", []))
        old_sources_match &= hashlib.sha256(source.encode("utf-8")).hexdigest() == snap["source_sha256"]
    code_cells = [c for c in notebook_cells if c.get("cell_type") == "code"]
    error_outputs = [o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    notebook_model_calls = []
    notebook_syntax_errors = 0
    for cell in code_cells:
        try:
            tree = ast.parse("".join(cell.get("source", [])))
        except SyntaxError:
            notebook_syntax_errors += 1
            continue
        notebook_model_calls.extend(node.func.attr for node in ast.walk(tree)
                                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                    and node.func.attr in {"fit", "predict", "fit_transform"})
    notebook_evidence = handoff["notebook_execution"]
    notebook_ok = len(notebook_cells) == 36 and len(code_cells) == 17 and not error_outputs and not notebook_syntax_errors and old_sources_match and notebook_evidence.get("executed_code_cells") == 17 and not notebook_evidence.get("error_outputs") and not notebook_model_calls
    _check(checks, "notebook", "reproducibility", "Notebook 06 source and execution evidence",
           "36 cells; 17/17 executed; 24 old cell sources preserved; no errors/model fit calls", f"{len(notebook_cells)} cells; {len(code_cells)} code; errors={len(error_outputs)}; model calls={notebook_model_calls}; old source preserved={old_sources_match}",
           bool(notebook_ok), "Notebook 06, 7C.3 source snapshot, 7C.3 execution evidence")

    execution = strict_json_load(base / "linear_cv_execution_log.json")
    attempts = execution.get("attempts", [])
    cumulative_fit = sum(int(a.get("fit_calls", 0)) for a in attempts)
    cumulative_predict = sum(int(a.get("predict_calls", 0)) for a in attempts)
    completed = [a for a in attempts if a.get("status") == "completed"]
    exec_ok = len(completed) == 1 and cumulative_fit == 6 and cumulative_predict == 6 and completed[0].get("fit_calls") == 5 and completed[0].get("predict_calls") == 5
    _check(checks, "execution_history", "execution", "Research attempt log reconciles; no refit in acceptance",
           "one successful attempt: 5 fits/5 predicts; cumulative 6/6; acceptance adds 0", f"attempts={len(attempts)}; cumulative fit/predict={cumulative_fit}/{cumulative_predict}",
           bool(exec_ok), "linear_cv_execution_log.json", "This acceptance module only reads saved artifacts; no estimator call is made.")

    observations = pd.read_csv(base / "linear_cv_observations.csv", keep_default_na=False)
    obs_ok = len(observations) == 16 and observations.observation_id.is_unique and {"student_observation", "student_status"}.issubset(observations.columns)
    _check(checks, "student_observations", "academic", "Observation register retained without Codex-authored conclusions",
           "16 prompts; preserve student fields", f"{len(observations)} rows; student-filled rows={int(observations.student_observation.astype(bool).sum()) if obs_ok else 'unknown'}",
           bool(obs_ok), "linear_cv_observations.csv", "This check confirms structure/preservation only; student interpretation remains their responsibility.")
    _check(checks, "academic_acceptance", "academic", "Academic acceptance remains with the group",
           "academic_acceptance=false", "PENDING group review", None, "7C.3 report and group observation register",
           "Pending academic review is not a technical failure.")

    inventory_before = strict_json_load(root / VERIFICATION / "linear_cv_7c4_test_inventory_before.json")
    test_inventory = {"before_count": inventory_before["before_count"], "after_count": None,
                      "before_node_ids": inventory_before["before_node_ids"], "after_node_ids": [],
                      "added_node_ids": [], "removed_node_ids": [], "old_node_ids_preserved": None,
                      "comparison_status": "PENDING until post-change pytest collection"}

    collect_cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q",
                   "--basetemp=.pytest_tmp_codex", "-p", "no:cacheprovider"]
    collected = subprocess.run(collect_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    after_ids = [line.strip() for line in collected.stdout.splitlines() if line.startswith("tests/") and "::" in line]
    before_ids = inventory_before["before_node_ids"]
    added_ids = sorted(set(after_ids) - set(before_ids))
    removed_ids = sorted(set(before_ids) - set(after_ids))
    old_preserved = not removed_ids and set(before_ids).issubset(after_ids)
    test_inventory.update({"after_count": len(after_ids), "after_node_ids": after_ids,
                           "added_node_ids": added_ids, "removed_node_ids": removed_ids,
                           "old_node_ids_preserved": old_preserved,
                           "comparison_status": "PASS" if collected.returncode == 0 and old_preserved else "FAIL",
                           "collection_returncode": collected.returncode})
    strict_json_dump(root / VERIFICATION / "linear_cv_7c4_test_inventory.json", test_inventory)
    _check(checks, "test_inventory", "tests", "All prior pytest node IDs retained",
           f"{len(before_ids)} prior IDs preserved; added tests identified", f"before={len(before_ids)}; after={len(after_ids)}; added={len(added_ids)}; removed={len(removed_ids)}",
           collected.returncode == 0 and old_preserved, "7C.3 test snapshot and live pytest collection")

    test_results_path = root / VERIFICATION / "linear_cv_7c4_test_results.json"
    test_results = strict_json_load(test_results_path) if test_results_path.is_file() else None
    executed_ok = bool(test_results and test_results.get("passed") == len(after_ids)
                       and test_results.get("failed") == 0 and test_results.get("skipped") == 0
                       and test_results.get("before_count") == len(before_ids)
                       and test_results.get("after_count") == len(after_ids)
                       and test_results.get("old_node_ids_preserved") == len(before_ids))
    _check(checks, "full_test_execution", "tests", "Full pytest suite completed without failure",
           "all collected tests passed; no failures or skips",
           f"{test_results.get('passed')}/{len(after_ids)} passed" if test_results else "execution evidence missing",
           executed_ok, "outputs/verification/linear_cv_7c4_test_results.json")

    pip_result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
    pip_status = "PASS" if pip_result.returncode == 0 else "FAIL"
    _check(checks, "pip_check", "environment", "Installed package requirements are consistent",
           "pip check exits 0", (pip_result.stdout + pip_result.stderr).strip(),
           pip_result.returncode == 0, "python -m pip check")

    manifest = create_manifest(root, source_paths)
    manifest_path = base / "linear_cv_artifact_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False, encoding="utf-8")
    _check(checks, "manifest", "artifact", "Artifact manifest lists exactly the source inventory",
           "40 unique rows, no self-reference", f"{len(manifest)} rows; unique paths={len({x['relative_path'] for x in manifest})}",
           len(manifest) == 40 and len({x["relative_path"] for x in manifest}) == 40, "linear_cv_artifact_manifest.csv")

    checks_path = base / "linear_cv_acceptance_checks.csv"
    pd.DataFrame(checks).to_csv(checks_path, index=False, encoding="utf-8")

    counts = aggregate_statuses([item["status"] for item in checks])
    technical_pass = technical_acceptance(checks)
    report_out = {
        "step": "7C.4", "acceptance_scope": "read-only technical validation of saved Linear Regression temporal CV outputs",
        "source_artifacts": source_paths, "source_artifact_count": len(source_paths),
        "source_artifact_types": {"csv": sum(p.endswith(".csv") for p in source_paths), "json": sum(p.endswith(".json") for p in source_paths), "png": sum(p.endswith(".png") for p in source_paths)},
        "dataset_fingerprint_sha256": fingerprint, "evaluation_contract": report["evaluation_contract"],
        "feature_schema": {"raw_count": len(expected_raw), "derived_count": len(expected_derived), "candidate_count": len(candidates), "excluded_features": schema["excluded_features"]},
        "fold_summary": folds.to_dict(orient="records"), "oof_rows": len(oof), "negative_prediction_count": int((oof.raw_prediction < 0).sum()),
        "metric_recomputation": metric_recomputed, "metric_tolerance": tol,
        "baseline_cv_reference": strict_json_load(root / "outputs/cross_validation/baselines/baseline_cv_report.json").get("summary_metrics", []),
        "target_assessment": report["target_assessment"], "preprocessing_evidence": preprocess.to_dict(orient="records"),
        "coefficient_rows": len(coef), "reporting_check_count": len(report_checks), "figure_verification": figure_details,
        "reused_visual_qa_evidence": bool(figure_ok), "notebook": {"total_cells": len(notebook_cells), "code_cells": len(code_cells), "error_outputs": len(error_outputs), "old_cell_sources_preserved": bool(old_sources_match), "execution_evidence": notebook_evidence},
        "execution_history": {"attempt_count": len(attempts), "successful_attempt_count": len(completed), "cumulative_research_fit_calls_before_acceptance": cumulative_fit, "cumulative_research_predict_calls_before_acceptance": cumulative_predict, "acceptance_research_fit_calls": 0, "acceptance_research_predict_calls": 0},
        "test_inventory": test_inventory, "acceptance_checks": checks, "acceptance_check_counts": counts,
        "test_execution": test_results,
        "pip_check": {"status": pip_status, "returncode": pip_result.returncode,
                       "output": (pip_result.stdout + pip_result.stderr).strip()},
        "technical_acceptance": technical_pass, "operational_readiness": False,
        "pending_student_observations": int((~observations.student_observation.astype(bool)).sum()),
        "pending_academic_review": True, "known_limitations": report["known_limitations"],
        "flags": {"retrospective_linear_cv_completed": True, "research_refit_performed": False, "research_prediction_recomputed": False,
                  "operational_readiness": False, "random_forest_cv_completed": False, "gradient_boosting_cv_completed": False,
                  "tuning_completed": False, "test_evaluated": False, "final_model_selected": False, "academic_acceptance": False},
    }
    strict_json_dump(base / "linear_cv_final_report.json", report_out)

    handoff_out = {
        "step": "7D handoff", "dataset_fingerprint_sha256": fingerprint,
        "confirmed_contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "confirmed_feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "fold_membership_reference": contract["fold_membership_reference"],
        "fold_summary_reference": contract["fold_summary_reference"],
        "fold_count": len(folds), "gap_hours": contract["gap_hours"], "forecast_horizon_hours": contract["forecast_horizon_hours"] if "forecast_horizon_hours" in contract else 24,
        "feature_count": len(candidates), "feature_selection_completed": False,
        "reference_metrics": report["summary_metrics"], "baseline_cv_reference_targets": "outputs/cross_validation/baselines/baseline_cv_reference_targets.csv",
        "linear_cv_summary_metrics": "outputs/cross_validation/linear_regression/linear_cv_summary_metrics.csv",
        "clipping_policy": report["evaluation_contract"]["prediction_policy"], "metric_aggregation_policy": "mean fold MAE primary; population SD ddof=0; pooled OOF metrics supplementary",
        "pipeline_isolation_requirements": "fit fresh preprocessing and estimator per fold; no validation fitting",
        "research_refit_performed": False, "research_prediction_recomputed": False,
        "technical_acceptance": technical_pass, "ready_for_random_forest_cv_preparation": technical_pass,
        "ready_for_random_forest_cv_execution": False, "operational_readiness": False,
        "pending_academic_items": ["Group review of observations and interpretation", "Final feature decision/academic acceptance", "Operational weather forecast and label timing evidence"],
        "known_limits": ["Retrospective scoring uses observed historical weather", "Gap zero relies on unverified vendor label publication assumption", "No evidence of forecast performance in Vietnam or 2026-2028"],
        "flags": report_out["flags"], "final_report_reference": "outputs/cross_validation/linear_regression/linear_cv_final_report.json",
    }
    strict_json_dump(base / "step7d_handoff.json", handoff_out)
    return report_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-acceptance", action="store_true", help="validate saved CV artifacts and write acceptance records")
    args = parser.parse_args()
    if not args.run_acceptance:
        print("Linear CV acceptance module ready. Pass --run-acceptance to inspect saved artifacts; no model is fitted or predicted.")
        return 0
    result = validate_artifacts()
    counts = result["acceptance_check_counts"]
    print(f"7C.4 checks: {counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['PENDING']} PENDING; technical_acceptance={result['technical_acceptance']}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
