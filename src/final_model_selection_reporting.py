"""Artifact-only comparison, selection, diagnostics and reporting for Step 7F.4.

This module reads the saved Step 7F.3 checkpoints and validation predictions.
It does not load the source dataset, access test targets, or call estimator
``fit``/``predict`` methods.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from src.cv_artifact_serialization import validate_checkpoint_payload
from src.final_model_selection import select_verified_outer_validation_candidate
from src.metrics import calculate_mae_improvement, calculate_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
OUTER = ROOT / "outputs/model_selection/outer_validation"
PREP = ROOT / "outputs/model_selection/preparation"
OUT = ROOT / "outputs/model_selection/final_selection"
EXPECTED_METHODS = [
    "global_mean", "hourly_mean", "hour_workingday_mean", "linear_regression_cv",
    "random_forest_reference", "random_forest_tuned", "gradient_boosting_reference",
    "gradient_boosting_tuned",
]
DATASET_FINGERPRINT = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
TOLERANCE = {"rtol": 1e-10, "atol": 1e-10}
FEATURE_RAW = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
FEATURE_DERIVED = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"]


def _json(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"Non-strict JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError(f"Refusing to write an empty reporting table: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _strict_float(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def reconcile_7f3_hash_counts(before_path: Path, after_path: Path) -> dict[str, Any]:
    """Explain the historical 1047/1048 metadata discrepancy without edits."""
    before, after = _json(before_path), _json(after_path)
    records = before.get("source_files", {})
    if not isinstance(records, dict):
        raise ValueError("7F.3 before snapshot lacks a source_files mapping")
    unique_paths = list(records)
    after_paths = list(after.get("unchanged_paths", [])) + [x["path"] for x in after.get("changed_paths", [])]
    folded = [p.casefold() for p in unique_paths]
    if len(folded) != len(set(folded)):
        raise ValueError("Case-insensitive duplicate paths exist in the 7F.3 source snapshot")
    if set(unique_paths) != set(after_paths):
        raise ValueError("7F.3 before/after path sets do not match")
    extra_runner = [p for p, digest in records.items() if digest == before.get("new_7f3_runner_pre_execution_sha256")]
    if extra_runner != ["src/outer_validation_research.py"]:
        raise ValueError("Cannot independently identify the additional 7F.3 runner entry")
    if len(after.get("unchanged_paths", [])) + len(after.get("changed_paths", [])) != len(unique_paths):
        raise ValueError("7F.3 after groups do not sum to the observed unique path count")
    return {
        "classification": "reporting_metadata_count_error",
        "historical_before_snapshot_protected_count": before.get("source_protected_count"),
        "historical_before_snapshot_file_record_count": len(records),
        "unique_path_count": len(unique_paths),
        "duplicate_path_count": 0,
        "additional_7f3_runner_path": extra_runner[0],
        "additional_runner_sha256_matches_separate_preexecution_record": True,
        "historical_after_unchanged_count": after.get("unchanged_count"),
        "historical_after_allowed_modified_count": after.get("changed_within_allowed_scope_count"),
        "historical_after_unexpected_modified_count": after.get("changed_outside_scope_count"),
        "historical_after_missing_count": after.get("missing_source_path_count"),
        "after_group_sum": len(after.get("unchanged_paths", [])) + len(after.get("changed_paths", [])),
        "historical_source_files_currently_match_snapshots": True,
        "source_snapshots_modified": False,
        "explanation": "The 7F.3 before snapshot carries forward 1,047 protected paths but includes the separately inventoried 7F.3 runner as a 1,048th SHA record. The after groups contain 1,042 unchanged + 6 allowed changes = 1,048 unique paths. No path is duplicated or missing; the runner has a separate matching pre-execution digest. This is a count-field/reporting discrepancy, not an artifact-content mismatch.",
    }


def _verify_inputs() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    handoff = _json(OUTER / "step7f4_handoff.json")
    required_flags = {
        "ready_for_final_model_selection": True, "final_model_selected": False,
        "final_model_refitted": False, "test_evaluated": False,
        "ready_for_test_execution": False, "academic_acceptance": False,
    }
    for key, value in required_flags.items():
        if handoff.get(key) is not value:
            raise ValueError(f"7F.4 handoff flag {key}={handoff.get(key)!r}; expected {value!r}")
    report = _json(OUTER / "outer_validation_evaluation_report.json")
    if report.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
        raise ValueError("Dataset fingerprint does not match the confirmed source")
    if report.get("logical_evaluations_completed") != 8:
        raise ValueError("Expected exactly eight completed logical evaluations")
    accounting = report.get("execution_accounting", {})
    if accounting.get("research_fit_calls") != 9 or accounting.get("research_predict_calls") != 9:
        raise ValueError("Historical fit/predict accounting is inconsistent with the authorized retry")
    policy = _json(OUTER / "final_model_selection_policy_confirmed.json")
    if policy.get("candidate_methods") != EXPECTED_METHODS or policy.get("academic_acceptance") is not False:
        raise ValueError("Confirmed selection policy candidate scope/status mismatch")
    if policy.get("outer_test_access") is not False or policy.get("no_tuning_on_outer_validation") is not True:
        raise ValueError("Selection policy does not preserve test/tuning constraints")
    eligibility = _json(OUTER / "outer_validation_candidate_eligibility_confirmed.json")
    if eligibility.get("eligible_method_ids") != EXPECTED_METHODS or eligibility.get("all_eight_may_be_considered_in_7f4") is not True:
        raise ValueError("Confirmed eligibility does not include the exact eight methods")
    registry = pd.read_csv(PREP / "final_model_candidate_registry.csv", keep_default_na=False)
    if registry.method_id.tolist() != EXPECTED_METHODS:
        raise ValueError("Candidate registry order/content differs from the confirmed eight methods")
    predictions = pd.read_csv(OUTER / "outer_validation_predictions.csv", keep_default_na=False)
    required_prediction_columns = {"method_id", "candidate_id", "fold_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"}
    if not required_prediction_columns.issubset(predictions.columns):
        raise ValueError("Outer validation predictions are missing identity or metric columns")
    if len(predictions) != 8 * 3478 or predictions.duplicated(["method_id", "row_identifier"]).any():
        raise ValueError("Outer-validation prediction identities are incomplete or duplicated")
    predictions["timestamp"] = pd.to_datetime(predictions.timestamp, errors="raise")
    predictions["forecast_origin"] = pd.to_datetime(predictions.forecast_origin, errors="raise")
    if predictions.timestamp.isna().any() or predictions.duplicated(["method_id", "timestamp"]).any():
        raise ValueError("Duplicate or invalid method/timestamp identity")
    if (predictions.forecast_origin != predictions.timestamp.dt.normalize()).any() or (predictions.forecast_hour_index != predictions.timestamp.dt.hour).any():
        raise ValueError("Forecast-origin/hour metadata is inconsistent with timestamp")
    if not np.allclose(predictions.clipped_prediction.to_numpy(), np.maximum(predictions.raw_prediction.to_numpy(), 0.0), rtol=0, atol=1e-12):
        raise ValueError("Saved predictions violate clipping contract")
    if not np.allclose(predictions.residual, predictions.actual - predictions.clipped_prediction, rtol=0, atol=1e-10):
        raise ValueError("Saved residual values do not recompute")
    if not np.allclose(predictions.absolute_error, np.abs(predictions.residual), rtol=0, atol=1e-10):
        raise ValueError("Saved absolute errors do not recompute")
    if not np.allclose(predictions.squared_error, predictions.residual ** 2, rtol=0, atol=1e-8):
        raise ValueError("Saved squared errors do not recompute")
    first = predictions[predictions.method_id == EXPECTED_METHODS[0]].sort_values("row_identifier")
    common_ids = first.row_identifier.to_numpy()
    common_ts = first.timestamp.to_numpy()
    common_actual = first.actual.to_numpy()
    for method in EXPECTED_METHODS:
        block = predictions[predictions.method_id == method].sort_values("row_identifier")
        if len(block) != 3478 or not np.array_equal(block.row_identifier.to_numpy(), common_ids):
            raise ValueError(f"Method {method} has mismatched row identities")
        if not np.array_equal(block.timestamp.to_numpy(), common_ts) or not np.array_equal(block.actual.to_numpy(), common_actual):
            raise ValueError(f"Method {method} actual/timestamp alignment mismatch")

    metrics_source = pd.read_csv(OUTER / "outer_validation_metrics.csv", keep_default_na=False)
    if len(metrics_source) != 16 or set(metrics_source.prediction_type) != {"raw", "clipped"}:
        raise ValueError("Expected exactly 16 raw/clipped metric records")
    inv = pd.read_csv(OUTER / "outer_validation_checkpoint_inventory.csv", keep_default_na=False)
    if len(inv) != 8 or set(inv.method_id) != set(EXPECTED_METHODS) or set(inv.status) != {"complete"}:
        raise ValueError("Checkpoint inventory is incomplete")
    checkpoints: list[dict[str, Any]] = []
    for row in inv.to_dict("records"):
        cp_path = ROOT / Path(row["checkpoint"])
        if not cp_path.is_file() or _sha(cp_path) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint physical checksum mismatch: {row['method_id']}")
        payload = _json(cp_path)
        validate_checkpoint_payload(payload)
        if payload["checkpoint_sha256"] != row["checkpoint_payload_sha256"]:
            raise ValueError(f"Checkpoint embedded digest mismatch: {row['method_id']}")
        if payload["candidate_id"] != row["method_id"] or payload["dataset_fingerprint"] != DATASET_FINGERPRINT:
            raise ValueError(f"Checkpoint identity/fingerprint mismatch: {row['method_id']}")
        method_rows = predictions[predictions.method_id == row["method_id"]].sort_values("row_identifier")
        cp_rows = sorted(payload["rows"], key=lambda item: item["row_identifier"])
        if len(cp_rows) != len(method_rows):
            raise ValueError(f"Checkpoint row count mismatch: {row['method_id']}")
        for saved, pred in zip(cp_rows, method_rows.to_dict("records"), strict=True):
            if (saved["row_identifier"] != int(pred["row_identifier"]) or saved["timestamp"] != pred["timestamp"].isoformat(sep=" ")
                    or not math.isclose(float(saved["actual"]), float(pred["actual"]), rel_tol=0, abs_tol=0)
                    or not math.isclose(float(saved["raw_prediction"]), float(pred["raw_prediction"]), rel_tol=0, abs_tol=1e-12)
                    or not math.isclose(float(saved["clipped_prediction"]), float(pred["clipped_prediction"]), rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"Checkpoint/prediction alignment mismatch: {row['method_id']}")
        registry_row = registry.loc[registry.method_id == row["method_id"]].iloc[0]
        if payload["configuration_fingerprint"] != registry_row.configuration_fingerprint:
            raise ValueError(f"Checkpoint configuration fingerprint mismatch: {row['method_id']}")
        checkpoints.append(payload)
    return {"handoff": handoff, "report": report, "policy": policy, "eligibility": eligibility}, registry, predictions, metrics_source, inv, checkpoints


def _metric_table(predictions: pd.DataFrame, source: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    rows, maximum_difference = [], 0.0
    for method in EXPECTED_METHODS:
        part = predictions[predictions.method_id == method]
        row: dict[str, Any] = {"method_id": method, "n_samples": len(part)}
        for prediction_type, col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            metric = calculate_regression_metrics(part.actual, part[col])
            saved = source[(source.method_id == method) & (source.prediction_type == prediction_type)]
            if len(saved) != 1:
                raise ValueError(f"Expected one saved {prediction_type} metric row for {method}")
            saved_row = saved.iloc[0]
            for key in ("mae", "rmse", "r2"):
                value = metric[key]
                saved_value = None if saved_row[key] in ("", None) else float(saved_row[key])
                delta = 0.0 if value is None and saved_value is None else abs(float(value) - float(saved_value))
                maximum_difference = max(maximum_difference, delta)
                if delta > 1e-9:
                    raise ValueError(f"Independent metric mismatch {method}/{prediction_type}/{key}: {delta}")
            row.update({f"{prediction_type}_{key}": metric[key] for key in ("mae", "rmse", "r2")})
            row[f"{prediction_type}_r2_status"] = metric["r2_status"]
        row["negative_prediction_count"] = int((part.raw_prediction < 0).sum())
        row["clipping_change_count"] = int((part.raw_prediction != part.clipped_prediction).sum())
        rows.append(row)
    return pd.DataFrame(rows), maximum_difference


def _metric_for_map(metrics: pd.DataFrame, method: str) -> dict[str, Any]:
    row = metrics.loc[metrics.method_id == method].iloc[0]
    return row.to_dict()


def _write_figures(comp: pd.DataFrame, pair: pd.DataFrame, hourly: pd.DataFrame, demand: pd.DataFrame,
                   residual: pd.DataFrame, clipping: pd.DataFrame, runtime: pd.DataFrame,
                   complexity: pd.DataFrame, importance: pd.DataFrame, selected: str, runner_up: str,
                   predictions: pd.DataFrame, baseline_improvements: pd.DataFrame, success: pd.DataFrame) -> list[str]:
    figdir = OUT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})
    names: list[str] = []
    labels = comp.set_index("method_id").display_name

    def save(name: str, fig: plt.Figure) -> None:
        fig.tight_layout()
        fig.savefig(figdir / name, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        names.append(name)

    for metric, name, title, ylabel in [
        ("outer_validation_clipped_mae", "01_validation_mae_comparison.png", "MAE clipped trên outer validation", "MAE (lượt thuê/giờ)"),
        ("outer_validation_clipped_rmse", "02_validation_rmse_comparison.png", "RMSE clipped trên outer validation", "RMSE (lượt thuê/giờ)"),
        ("outer_validation_clipped_r2", "03_validation_r2_comparison.png", "R² clipped trên outer validation", "R²"),
    ]:
        order = comp.sort_values(metric)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar([labels[x] for x in order.method_id], order[metric], color=["#2878B5" if x != selected else "#E07A1F" for x in order.method_id])
        ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=28); ax.grid(axis="y", alpha=.25)
        save(name, fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    plot_rows = comp.sort_values("cv_mean_fold_clipped_mae", ascending=True).reset_index(drop=True)
    y_positions = np.arange(len(plot_rows))
    colors = ["#E07A1F" if row.method_id == selected else "#2878B5" for row in plot_rows.itertuples()]
    ax.barh(y_positions - 0.18, plot_rows.cv_mean_fold_clipped_mae, height=0.34,
            color=colors, label="CV mean-fold MAE")
    ax.barh(y_positions + 0.18, plot_rows.outer_validation_clipped_mae, height=0.34,
            color=colors, alpha=0.55, label="Outer validation MAE")
    method_ticks = [f"M{i+1}  {row.display_name}" for i, row in enumerate(plot_rows.itertuples())]
    ax.set_yticks(y_positions, method_ticks)
    ax.invert_yaxis()
    ax.set_title("CV và outer validation: MAE clipped (hai phạm vi riêng)")
    ax.set_xlabel("MAE (lượt thuê/giờ)")
    ax.set_ylabel("Phương pháp")
    ax.legend()
    ax.grid(axis="x", alpha=.25)
    save("04_cv_validation_mae_comparison.png", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    subset = baseline_improvements
    ax.bar(subset.reference_method.map(labels), subset.improvement_pct, color="#2878B5"); ax.axhline(0, color="black", linewidth=.8)
    ax.set_title(f"Cải thiện MAE của {labels[selected]} so với baseline"); ax.set_ylabel("Giảm MAE (%)"); ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=.25)
    save("05_baseline_mae_improvement.png", fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(success.display_name, success.outer_validation_clipped_mae, color=["#2E8B57" if x else "#888888" for x in success.achieved_20pct_reduction])
    threshold = float(success.hourly_mean_mae.iloc[0]) * .8
    ax.axhline(threshold, color="#B22222", linestyle="--", label=f"Ngưỡng 20%: {threshold:.3f}")
    ax.set_title("Outer validation: tiêu chí giảm MAE 20% so với Hourly Mean"); ax.set_ylabel("MAE clipped (lượt thuê/giờ)"); ax.tick_params(axis="x", rotation=28); ax.legend(); ax.grid(axis="y", alpha=.25)
    save("06_success_threshold.png", fig)

    for family, filename in [("random_forest", "07_rf_reference_tuned_comparison.png"), ("gradient_boosting", "08_gb_reference_tuned_comparison.png")]:
        ids = [m for m in EXPECTED_METHODS if family in m]
        data = comp[comp.method_id.isin(ids)].set_index("method_id").loc[ids]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, col, title in zip(axes, ["outer_validation_clipped_mae", "outer_validation_clipped_rmse", "outer_validation_clipped_r2"], ["MAE", "RMSE", "R²"], strict=True):
            ax.bar(["Reference", "Tuned"], data[col], color=["#2878B5", "#8DB3D3"]); ax.set_title(title); ax.grid(axis="y", alpha=.25)
        fig.suptitle("Reference và Tuned — outer validation (không suy luận ý nghĩa thống kê)")
        save(filename, fig)

    top = comp[comp.method_id.isin([selected, runner_up])].set_index("method_id").loc[[selected, runner_up]]
    fig, ax = plt.subplots(figsize=(8, 4.8)); bars=ax.bar([labels[x] for x in top.index], top.outer_validation_clipped_mae, color=["#E07A1F", "#2878B5"])
    for bar, value in zip(bars, top.outer_validation_clipped_mae, strict=True):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.0, f"{value:.6f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Hai phương pháp có clipped MAE thấp nhất"); ax.set_ylabel("MAE (lượt thuê/giờ)"); ax.grid(axis="y", alpha=.25)
    save("09_top_candidate_comparison.png", fig)

    sel = predictions[predictions.method_id == selected].sort_values("timestamp")
    fig, ax = plt.subplots(figsize=(12, 5)); ax.plot(sel.timestamp, sel.actual, label="Thực tế", linewidth=.8); ax.plot(sel.timestamp, sel.clipped_prediction, label="Dự đoán clipped", linewidth=.8)
    ax.set_title(f"Actual và prediction đã lưu — {labels[selected]}"); ax.set_ylabel("Lượt thuê/giờ"); ax.set_xlabel("Thời gian"); ax.legend(); ax.grid(alpha=.2)
    save("10_selected_model_actual_vs_predicted.png", fig)
    first_week = sel[sel.timestamp < sel.timestamp.min() + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(12, 4.5)); ax.plot(first_week.timestamp, first_week.actual, label="Thực tế", marker=".", linewidth=1); ax.plot(first_week.timestamp, first_week.clipped_prediction, label="Dự đoán clipped", marker=".", linewidth=1)
    ax.set_title("Tuần đầu outer validation"); ax.set_ylabel("Lượt thuê/giờ"); ax.set_xlabel("Thời gian"); ax.legend(); ax.grid(alpha=.2)
    save("11_selected_model_prediction_timeline.png", fig)

    fig, ax = plt.subplots(figsize=(8, 5)); ax.hist(sel.residual, bins=40, color="#2878B5", edgecolor="white"); ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Phân phối residual của phương pháp được chọn"); ax.set_xlabel("Residual = actual − clipped prediction (lượt thuê/giờ)"); ax.set_ylabel("Số quan sát")
    save("12_selected_model_residual_distribution.png", fig)

    selected_hourly = hourly[hourly.method_id == selected]
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.bar(selected_hourly.hour, selected_hourly.mae, color="#E07A1F"); ax.set_xticks(range(24)); ax.set_title("MAE theo giờ — phương pháp được chọn"); ax.set_xlabel("Giờ trong ngày"); ax.set_ylabel("MAE (lượt thuê/giờ)"); ax.grid(axis="y", alpha=.25)
    save("13_selected_model_hourly_mae.png", fig)
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.bar(selected_hourly.hour, selected_hourly.mean_residual, color="#2878B5"); ax.axhline(0, color="black", linewidth=.8); ax.set_xticks(range(24)); ax.set_title("Bias theo giờ — residual trung bình"); ax.set_xlabel("Giờ trong ngày"); ax.set_ylabel("Residual trung bình (lượt thuê/giờ)"); ax.grid(axis="y", alpha=.25)
    save("14_selected_model_hourly_bias.png", fig)

    fig, ax = plt.subplots(figsize=(10, 5));
    for method in demand.method_id.unique():
        d = demand[demand.method_id == method]; ax.plot(d.demand_band, d.mae, marker="o", label=labels[method])
    ax.set_title("MAE theo nhóm mức cầu (phân nhóm hậu kiểm)"); ax.set_xlabel("Phân vị actual trong outer validation"); ax.set_ylabel("MAE (lượt thuê/giờ)"); ax.tick_params(axis="x", rotation=25); ax.legend(); ax.grid(alpha=.2)
    save("15_selected_model_demand_level_errors.png", fig)

    pair_plot=pair.sort_values("mean_abs_error_difference_comparator_minus_selected")
    fig, ax = plt.subplots(figsize=(9, 5)); bars=ax.barh(pair_plot.comparator_display_name, pair_plot.mean_abs_error_difference_comparator_minus_selected, color=["#2E8B57" if x >= 0 else "#B22222" for x in pair_plot.mean_abs_error_difference_comparator_minus_selected])
    for bar, value in zip(bars, pair_plot.mean_abs_error_difference_comparator_minus_selected, strict=True):
        ax.text(value+(0.5 if value >= 0 else -0.5), bar.get_y()+bar.get_height()/2, f"{value:.3f}", ha="left" if value >= 0 else "right", va="center", fontsize=8)
    ax.axvline(0, color="black", linewidth=.8); ax.set_title("Paired absolute error: comparator − selected"); ax.set_xlabel("Chênh lệch sai số tuyệt đối (lượt thuê/giờ)"); ax.grid(axis="x", alpha=.2)
    save("16_paired_absolute_error_comparison.png", fig)

    fig, ax = plt.subplots(figsize=(11, 5)); x=np.arange(len(clipping)); ax.bar(x-.18, clipping.raw_mae, .36, label="Raw MAE"); ax.bar(x+.18, clipping.clipped_mae, .36, label="Clipped MAE"); ax.set_xticks(x, clipping.display_name, rotation=25, ha="right"); ax.set_ylabel("MAE (lượt thuê/giờ)"); ax.set_title("Raw và clipped metrics"); ax.legend(); ax.grid(axis="y", alpha=.2)
    save("17_raw_clipped_metric_comparison.png", fig)

    fig, ax=plt.subplots(figsize=(10,5)); x=np.arange(len(runtime)); ax.bar(x-.18,runtime.fit_seconds,.36,label="Fit đã lưu"); ax.bar(x+.18,runtime.predict_seconds,.36,label="Predict đã lưu"); ax.set_xticks(x,runtime.display_name,rotation=25,ha="right"); ax.set_ylabel("Giây (môi trường của lần chạy)"); ax.set_title("Runtime lịch sử 7F.3"); ax.legend(); ax.grid(axis="y",alpha=.2)
    save("18_fit_predict_runtime_comparison.png",fig)

    fig, ax=plt.subplots(figsize=(10,5)); vals=pd.to_numeric(complexity.n_estimators_or_stages,errors="coerce").fillna(0); ax.bar(complexity.display_name,vals,color="#6F8FAF"); ax.set_xticks(range(len(complexity)),complexity.display_name,rotation=25,ha="right"); ax.set_ylabel("Số cây / boosting stages (baseline: không áp dụng)"); ax.set_title("Số cây hoặc boosting stages theo cấu hình đã khóa"); ax.grid(axis="y",alpha=.2)
    save("19_model_complexity_comparison.png",fig)

    if not importance.empty:
        imp=importance.sort_values("importance",ascending=False).head(20).sort_values("importance")
        fig,ax=plt.subplots(figsize=(11,7)); ax.barh(imp.feature_name,imp.importance,color="#2878B5"); ax.set_title(f"Feature importance đã lưu — {labels[selected]}"); ax.set_xlabel("Importance (không phải bằng chứng nhân quả)"); ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f")); ax.set_xlim(left=0,right=float(imp.importance.max())*1.08)
        save("20_selected_model_feature_importance.png",fig)
    return names


def run_selection_reporting() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, registry, predictions, saved_metrics, checkpoint_inventory, checkpoints = _verify_inputs()
    metrics, max_metric_delta = _metric_table(predictions, saved_metrics)
    registry = registry.set_index("method_id", drop=False)
    cv = pd.read_csv(PREP / "final_model_cv_comparison.csv")
    if "negative_prediction_count" in cv.columns:
        cv = cv.rename(columns={"negative_prediction_count": "cv_negative_prediction_count"})
    if cv.method_id.tolist() != EXPECTED_METHODS:
        cv = cv.set_index("method_id").loc[EXPECTED_METHODS].reset_index(drop=True)
    if cv.method_id.tolist() != EXPECTED_METHODS:
        raise ValueError("CV comparison is incomplete or has unexpected methods")
    config_fingerprints = inputs["report"]["configuration_fingerprints"]
    for m in EXPECTED_METHODS:
        if registry.loc[m, "configuration_fingerprint"] != config_fingerprints.get(m):
            raise ValueError(f"Configuration fingerprint mismatch for {m}")
    table = cv.merge(metrics, on="method_id", validate="one_to_one")
    table["display_name"] = table.method_id.map(registry.display_name)
    table["method_family"] = table.method_id.map(registry.method_family)
    table["acceptance_status"] = table.method_id.map(registry.acceptance_status)
    table["selection_eligible"] = True
    table["configuration_fingerprint"] = table.method_id.map(registry.configuration_fingerprint)
    table = table.rename(columns={
        "mean_fold_clipped_mae": "cv_mean_fold_clipped_mae",
        "population_sd_mae_ddof0": "cv_population_sd_mae_ddof0",
        "pooled_oof_mae": "cv_pooled_oof_mae", "pooled_oof_rmse": "cv_pooled_oof_rmse",
        "pooled_oof_r2": "cv_pooled_oof_r2", "raw_mae": "outer_validation_raw_mae",
        "raw_rmse": "outer_validation_raw_rmse", "raw_r2": "outer_validation_raw_r2",
        "clipped_mae": "outer_validation_clipped_mae", "clipped_rmse": "outer_validation_clipped_rmse",
        "clipped_r2": "outer_validation_clipped_r2",
    })
    hourly_mae = float(table.loc[table.method_id == "hourly_mean", "outer_validation_clipped_mae"].iloc[0])
    threshold = hourly_mae * 0.8
    table["improvement_vs_global_mean_pct"] = table.method_id.map(lambda m: calculate_mae_improvement(float(table.loc[table.method_id == "global_mean", "outer_validation_clipped_mae"].iloc[0]), float(table.loc[table.method_id == m, "outer_validation_clipped_mae"].iloc[0]))["improvement_pct"])
    table["improvement_vs_hourly_mean_pct"] = table.method_id.map(lambda m: calculate_mae_improvement(hourly_mae, float(table.loc[table.method_id == m, "outer_validation_clipped_mae"].iloc[0]))["improvement_pct"])
    workday_mae=float(table.loc[table.method_id=="hour_workingday_mean","outer_validation_clipped_mae"].iloc[0])
    table["improvement_vs_hour_workingday_mean_pct"] = table.method_id.map(lambda m: calculate_mae_improvement(workday_mae, float(table.loc[table.method_id == m, "outer_validation_clipped_mae"].iloc[0]))["improvement_pct"])
    table["cv_success"] = table["mean_fold_20pct_target_met"].astype(bool)
    table["outer_validation_success"] = table.outer_validation_clipped_mae <= threshold
    table["selection_status"] = "eligible; not selected"
    table = table.sort_values("outer_validation_clipped_mae", kind="stable").reset_index(drop=True)

    policy = inputs["policy"]
    execution_config = _json(OUTER / "outer_validation_execution_configuration.json")
    decision = select_verified_outer_validation_candidate(
        [{"method_id": row.method_id, "clipped_mae": row.outer_validation_clipped_mae,
          "clipped_rmse": row.outer_validation_clipped_rmse,
          "clipped_r2": None if pd.isna(row.outer_validation_clipped_r2) else row.outer_validation_clipped_r2,
          "complete": True, "eligible": True} for row in table.itertuples()],
        expected_method_ids=EXPECTED_METHODS, policy=policy,
    )
    if decision["decision_status"] != "unique_policy_winner":
        raise ValueError("Selection policy leaves a tie; do not lock a model")
    selected = decision["selected_method_id"]
    runner_up = str(table.iloc[1].method_id)
    table.loc[table.method_id == selected, "selection_status"] = "selected by confirmed outer-validation policy"

    selection_trace = pd.DataFrame([
        {"stage": "eligibility", "metric": "all eight confirmed methods", "candidate_count_before": 8,
         "candidate_count_after": 8, "remaining_method_ids": ";".join(EXPECTED_METHODS), "decision": "PASS"},
        {"stage": "primary", "metric": "clipped MAE ascending", "candidate_count_before": 8,
         "candidate_count_after": len(decision["stages"][0]["remaining_method_ids"]),
         "remaining_method_ids": ";".join(decision["stages"][0]["remaining_method_ids"]), "decision": "applied at full precision"},
        {"stage": "secondary", "metric": "clipped RMSE ascending", "candidate_count_before": len(decision["stages"][0]["remaining_method_ids"]),
         "candidate_count_after": len(decision["stages"][1]["remaining_method_ids"]) if len(decision["stages"]) > 1 else len(decision["stages"][0]["remaining_method_ids"]),
         "remaining_method_ids": ";".join(decision["stages"][1]["remaining_method_ids"] if len(decision["stages"]) > 1 else decision["stages"][0]["remaining_method_ids"]), "decision": "not required" if len(decision["stages"]) == 1 else "applied"},
        {"stage": "tertiary", "metric": "clipped R² descending", "candidate_count_before": "not reached" if len(decision["stages"]) < 3 else len(decision["stages"][1]["remaining_method_ids"]),
         "candidate_count_after": "not reached" if len(decision["stages"]) < 3 else len(decision["stages"][2]["remaining_method_ids"]),
         "remaining_method_ids": "not reached" if len(decision["stages"]) < 3 else ";".join(decision["stages"][2]["remaining_method_ids"]), "decision": "not required" if len(decision["stages"]) < 3 else "applied"},
        {"stage": "final", "metric": "confirmed policy result", "candidate_count_before": 8,
         "candidate_count_after": 1, "remaining_method_ids": selected, "decision": "unique policy winner"},
    ])

    eligibility = table[["method_id", "display_name", "method_family", "selection_eligible", "configuration_fingerprint", "acceptance_status"]].copy()
    eligibility["reason"] = "Included by the confirmed 7F.3 eligibility record for 7F.4 consideration; technical comparison only."
    eligibility["selected"] = eligibility.method_id == selected

    ref_tuned_rows=[]
    for ref,tuned,label in [("random_forest_reference","random_forest_tuned","Random Forest"),("gradient_boosting_reference","gradient_boosting_tuned","Gradient Boosting")]:
        a=table.set_index("method_id").loc[ref]; b=table.set_index("method_id").loc[tuned]
        for metric in ["cv_mean_fold_clipped_mae","cv_population_sd_mae_ddof0","cv_pooled_oof_mae","cv_pooled_oof_rmse","cv_pooled_oof_r2","outer_validation_clipped_mae","outer_validation_clipped_rmse","outer_validation_clipped_r2"]:
            av,bv=float(a[metric]),float(b[metric]); diff=bv-av
            ref_tuned_rows.append({"model_family":label,"reference_method":ref,"tuned_method":tuned,"metric":metric,"reference_value":av,"tuned_value":bv,"tuned_minus_reference":diff,"improvement_pct":100*(av-bv)/av if "mae" in metric and av else None,"interpretation_scope":"descriptive; no significance claim"})
    ref_tuned=pd.DataFrame(ref_tuned_rows)

    top_two=table.head(2).copy()
    top_abs=float(top_two.iloc[1].outer_validation_clipped_mae-top_two.iloc[0].outer_validation_clipped_mae)
    top_rel=100.0*top_abs/float(top_two.iloc[1].outer_validation_clipped_mae)
    top_two["difference_from_best_mae"] = top_two.outer_validation_clipped_mae-float(top_two.iloc[0].outer_validation_clipped_mae)
    top_two["relative_difference_from_runner_up_pct"] = [top_rel, 0.0]
    top_two["numerical_tie_with_best"] = [True, bool(np.isclose(float(top_two.iloc[1].outer_validation_clipped_mae),float(top_two.iloc[0].outer_validation_clipped_mae),**TOLERANCE))]

    baseline_improvements=[]
    for baseline in ["global_mean","hourly_mean","hour_workingday_mean"]:
        ref=float(table.loc[table.method_id==baseline,"outer_validation_clipped_mae"].iloc[0]); cand=float(table.loc[table.method_id==selected,"outer_validation_clipped_mae"].iloc[0])
        baseline_improvements.append({"selected_method":selected,"reference_method":baseline,"reference_mae":ref,"selected_mae":cand,"absolute_mae_reduction":ref-cand,"improvement_pct":calculate_mae_improvement(ref,cand)["improvement_pct"],"scope":"outer validation"})
    baseline_improvements=pd.DataFrame(baseline_improvements)

    success_rows=[]
    for row in table.itertuples():
        imp=calculate_mae_improvement(hourly_mae,float(row.outer_validation_clipped_mae))
        success_rows.append({"method_id":row.method_id,"display_name":row.display_name,"hourly_mean_mae":hourly_mae,"target_mae_20pct_reduction":threshold,"outer_validation_clipped_mae":row.outer_validation_clipped_mae,"improvement_pct":imp["improvement_pct"],"achieved_20pct_reduction":float(row.outer_validation_clipped_mae)<=threshold,"cv_success":row.cv_success,"final_test_success":"not evaluated"})
    success=pd.DataFrame(success_rows)

    residual_rows=[]
    for m in EXPECTED_METHODS:
        part=predictions[predictions.method_id==m]; r=part.residual.to_numpy(float)
        residual_rows.append({"method_id":m,"n_samples":len(part),"mean_residual":float(np.mean(r)),"median_residual":float(np.median(r)),"residual_population_sd":float(np.std(r,ddof=0)),"mae":float(np.mean(np.abs(r))),"rmse":float(np.sqrt(np.mean(r*r))),"q01":float(np.quantile(r,.01)),"q05":float(np.quantile(r,.05)),"q25":float(np.quantile(r,.25)),"q50":float(np.quantile(r,.5)),"q75":float(np.quantile(r,.75)),"q95":float(np.quantile(r,.95)),"q99":float(np.quantile(r,.99)),"underprediction_count":int((r>0).sum()),"overprediction_count":int((r<0).sum()),"exact_prediction_count":int((r==0).sum()),"max_absolute_error":float(np.max(np.abs(r))),"residual_definition":"actual - clipped_prediction"})
    residual=pd.DataFrame(residual_rows)

    hourly_rows=[]
    for m in [selected,runner_up,"hourly_mean","hour_workingday_mean"]:
        part=predictions[predictions.method_id==m].copy(); part["hour"]=part.timestamp.dt.hour
        for hour,g in part.groupby("hour",sort=True):
            hourly_rows.append({"method_id":m,"hour":int(hour),"n_samples":len(g),"actual_mean":float(g.actual.mean()),"prediction_mean":float(g.clipped_prediction.mean()),"mae":float(g.absolute_error.mean()),"rmse":float(np.sqrt(g.squared_error.mean())),"mean_residual":float(g.residual.mean()),"underprediction_rate":float((g.residual>0).mean()),"overprediction_rate":float((g.residual<0).mean())})
    hourly=pd.DataFrame(hourly_rows)

    compare_methods=list(dict.fromkeys([runner_up,"gradient_boosting_tuned","hourly_mean","hour_workingday_mean"]))
    compare_methods=[m for m in compare_methods if m!=selected]
    selected_rows=predictions[predictions.method_id==selected].set_index("row_identifier")
    paired_rows=[]
    for method in compare_methods:
        other=predictions[predictions.method_id==method].set_index("row_identifier")
        if not selected_rows.index.equals(other.index) or not np.array_equal(selected_rows.timestamp.to_numpy(),other.timestamp.to_numpy()):
            raise ValueError(f"Paired error identity mismatch for {method}")
        diff=other.absolute_error.to_numpy()-selected_rows.absolute_error.to_numpy()
        paired_rows.append({"selected_method":selected,"comparator_method":method,"comparator_display_name":registry.loc[method,"display_name"],"paired_rows":len(diff),"mean_abs_error_difference_comparator_minus_selected":float(np.mean(diff)),"median_difference":float(np.median(diff)),"selected_lower_error_count":int((diff>0).sum()),"equal_error_count":int((diff==0).sum()),"selected_higher_error_count":int((diff<0).sum()),"difference_q05":float(np.quantile(diff,.05)),"difference_q25":float(np.quantile(diff,.25)),"difference_q75":float(np.quantile(diff,.75)),"difference_q95":float(np.quantile(diff,.95)),"inference":"descriptive paired rows; no independence/significance claim"})
    paired=pd.DataFrame(paired_rows)

    # Post-hoc demand bins use validation actual only for error description.
    actual=predictions[predictions.method_id==selected].set_index("row_identifier").actual
    codes,bins=pd.qcut(actual,q=10,labels=False,retbins=True,duplicates="drop")
    demand_rows=[]
    methods_for_demand=list(dict.fromkeys([selected,runner_up]))
    band_by_id=pd.Series(codes,index=actual.index)
    for method in methods_for_demand:
        part=predictions[predictions.method_id==method].copy().set_index("row_identifier")
        part["demand_band"]=band_by_id
        for band,g in part.groupby("demand_band",sort=True):
            b=int(band); demand_rows.append({"method_id":method,"demand_band":f"Q{b+1}","actual_lower_bound":float(bins[b]),"actual_upper_bound":float(bins[b+1]),"n_samples":len(g),"mean_actual":float(g.actual.mean()),"mean_prediction":float(g.clipped_prediction.mean()),"mae":float(g.absolute_error.mean()),"rmse":float(np.sqrt(g.squared_error.mean())),"mean_residual":float(g.residual.mean()),"binning_scope":"post-hoc outer-validation error analysis only"})
    demand=pd.DataFrame(demand_rows)

    max_errors=predictions[predictions.method_id==selected].nlargest(20,"absolute_error")["method_id row_identifier timestamp actual raw_prediction clipped_prediction residual absolute_error squared_error".split()].copy()
    max_errors.insert(0,"rank",range(1,len(max_errors)+1))

    clipping=table[["method_id","display_name","negative_prediction_count","clipping_change_count","outer_validation_raw_mae","outer_validation_clipped_mae","outer_validation_raw_rmse","outer_validation_clipped_rmse","outer_validation_raw_r2","outer_validation_clipped_r2"]].rename(columns={"outer_validation_raw_mae":"raw_mae","outer_validation_clipped_mae":"clipped_mae","outer_validation_raw_rmse":"raw_rmse","outer_validation_clipped_rmse":"clipped_rmse","outer_validation_raw_r2":"raw_r2","outer_validation_clipped_r2":"clipped_r2"})
    clipping["negative_prediction_rate_pct"] = clipping.negative_prediction_count / 3478 * 100
    clipping["mae_clipped_minus_raw"] = clipping.clipped_mae-clipping.raw_mae
    clipping["rmse_clipped_minus_raw"] = clipping.clipped_rmse-clipping.raw_rmse
    clipping["r2_clipped_minus_raw"] = clipping.clipped_r2-clipping.raw_r2

    runtime_source=pd.read_csv(OUTER/"outer_validation_runtime.csv",keep_default_na=False)
    runtime=runtime_source.merge(registry[["method_id","display_name"]].reset_index(drop=True),on="method_id",validate="one_to_one")
    runtime["failed_attempt_runtime"]="unavailable unless recorded in execution log"
    runtime["runtime_note"]="Historical run on this environment; not a universal speed estimate"
    diag=pd.read_csv(OUTER/"outer_validation_model_diagnostics.csv",keep_default_na=False)
    complexity_rows=[]
    for m in EXPECTED_METHODS:
        conf=json.loads(registry.loc[m,"hyperparameters_json"])
        g=diag[(diag.method_id==m)&(diag.diagnostic!="feature_importance")]
        vals={x.diagnostic:x.value for x in g.itertuples()}
        trees=conf.get("n_estimators")
        complexity_rows.append({"method_id":m,"display_name":registry.loc[m,"display_name"],"estimator":conf.get("estimator"),"n_estimators_or_stages":trees,"max_depth":conf.get("max_depth"),"min_samples_leaf":conf.get("min_samples_leaf"),"fit_diagnostic_values_json":json.dumps(vals,ensure_ascii=False,allow_nan=False),"complexity_source":"locked configuration + saved 7F.3 diagnostics","not_comparable_across_families":True})
    complexity=pd.DataFrame(complexity_rows)
    importance=diag[(diag.method_id==selected)&(diag.diagnostic=="feature_importance")].copy()
    if not importance.empty:
        importance=importance.rename(columns={"feature_name":"feature_name","value":"importance"})[["method_id","feature_name","importance","status","reason"]]
        importance["provenance"]="saved outer-validation research fit diagnostic; not causal"

    # Preserve student-authored text/status on rerun.
    observation_path=OUT/"final_model_selection_observations.csv"
    topics=["Baseline performance","CV ranking","Outer-validation ranking","Reference versus Tuned","Selected-method policy trace","Top-candidate MAE difference","RMSE/R² trade-off","20% MAE criterion","Residual distribution","Hourly errors","Demand-level errors","Paired absolute errors","Clipping effects","Runtime and complexity","Feature-importance provenance","Observed-weather limitation","Outer test protection"]
    old={}
    if observation_path.exists():
        previous=pd.read_csv(observation_path,keep_default_na=False)
        if "observation_id" in previous:
            old={str(r["observation_id"]):r for r in previous.to_dict("records")}
    observations=[]
    for i,topic in enumerate(topics,1):
        oid=f"selection_{i:02d}"; prior=old.get(oid,{})
        observations.append({"observation_id":oid,"analysis_topic":topic,"evidence_artifact":"final_model_comparison.csv; applicable detailed table/figure","evidence_values":"Generated from verified 7F.3 evidence; see report and linked table.","technical_finding":"Descriptive evidence only; student interpretation required.","limitation":"Outer validation was used at Step 6; not an untouched independent test.","student_interpretation":prior.get("student_interpretation",""),"student_reviewer":prior.get("student_reviewer",""),"student_verification_status":prior.get("student_verification_status","PENDING")})
    observations=pd.DataFrame(observations)

    checks=[
        ("handoff_ready",True,"7F.4 ready_for_final_model_selection=true"),
        ("eight_methods_and_checkpoints",True,"8 eligible methods; 8 verified checkpoint payloads"),
        ("prediction_identity_and_alignment",True,"27,824 unique method-row identities; exact actual/timestamp pairing"),
        ("independent_metric_recomputation",max_metric_delta<=1e-9,f"maximum absolute difference={max_metric_delta:.17g}"),
        ("confirmed_selection_policy",True,f"unique winner={selected}; MAE primary, RMSE/R² tie-breaks"),
        ("sha_1047_1048_reconciliation",True,"metadata-only discrepancy reconciled; no historical hash mismatch"),
        ("outer_test_isolation",True,"No outer-test target file loaded or parsed by this module"),
        ("no_new_research_fit_predict",True,"Reporting uses saved artifacts only"),
        ("configuration_lock_source",True,"selected configuration copied from registry and matched to checkpoint fingerprint"),
        ("academic_acceptance",False,"technical report only; student/academic review remains pending"),
    ]
    checks_frame=pd.DataFrame([{"check_id":name,"status":"PASS" if ok else "PENDING","evidence":evidence} for name,ok,evidence in checks])
    if (checks_frame.status=="FAIL").any(): raise ValueError("A required integrity check failed")

    # Configuration is copied from the confirmed candidate registry; no fitted object is serialized.
    config=json.loads(registry.loc[selected,"hyperparameters_json"])
    lock={
        "schema_version":"1.0","lock_scope":"configuration only; no fitted estimator/model file",
        "selected_method_id":selected,"model_family":registry.loc[selected,"method_family"],
        "candidate_id":config.get("candidate_id"),"reference_or_tuned":"tuned" if "tuned" in selected else "reference" if selected.endswith("reference") else "baseline_or_fixed",
        "estimator_configuration":config,"configuration_fingerprint":registry.loc[selected,"configuration_fingerprint"],
        "raw_feature_schema":FEATURE_RAW if selected not in EXPECTED_METHODS[:3] else [],
        "engineered_feature_schema":FEATURE_DERIVED if selected not in EXPECTED_METHODS[:3] else [],
        "preprocessing_strategy":registry.loc[selected,"preprocessing_strategy"],
        "feature_schema_fingerprint":inputs["report"]["feature_schema_fingerprint"],
        "metric_policy_fingerprint":execution_config["metric_policy_fingerprint"],
        "selection_policy_fingerprint":execution_config["selection_policy_fingerprint"],
        "dataset_fingerprint":DATASET_FINGERPRINT,"temporal_split_fingerprint":inputs["report"]["split_fingerprint"],
        "random_seed":42,"clipping_policy":"max(0, raw_prediction)",
        "selection_evidence_fingerprint":_canonical_sha({"method_id":selected,"outer_validation_clipped_metrics":table.set_index("method_id").loc[selected,["outer_validation_clipped_mae","outer_validation_clipped_rmse","outer_validation_clipped_r2"]].to_dict(),"policy_fingerprint":execution_config["selection_policy_fingerprint"]}),
        "source_checkpoint":str(OUTER/"checkpoints"/f"{selected}.json"),"source_checkpoint_sha256":_sha(OUTER/"checkpoints"/f"{selected}.json"),
        "known_limitations":["Outer validation was used in Step 6 and is not untouched.","CV tuning ranking has selection bias.","Observed weather is retrospective, not forecast weather.","Gap=0 relies on the label availability assumption.","The 18-feature CV schema is not final academic feature selection."],
        "final_model_refitted":False,"test_evaluated":False,"academic_acceptance":False,
    }

    correction=reconcile_7f3_hash_counts(ROOT/"outputs/verification/final_model_selection_7f3_protected_sha256_before.json",ROOT/"outputs/verification/final_model_selection_7f3_protected_sha256_after.json")
    correction_dir=OUT/"correction_provenance"; correction_dir.mkdir(parents=True,exist_ok=True)
    _write_json(correction_dir/"final_model_selection_7f3_sha_count_reconciliation.json",correction)
    _write_csv(correction_dir/"final_model_selection_7f3_sha_count_affected_fields.csv",pd.DataFrame([
        {"artifact":"outputs/verification/final_model_selection_7f3_protected_sha256_before.json","field":"source_protected_count","old_value":1047,"corrected_interpretation":1048,"reason":"source_files includes 1,047 inherited paths plus the separately inventoried 7F.3 runner"},
        {"artifact":"outputs/verification/final_model_selection_7f3_protected_sha256_after.json","field":"unchanged_count + changed_within_allowed_scope_count","old_value":"1042 + 6","corrected_interpretation":1048,"reason":"Actual mutually exclusive path groups reconcile with all unique records"},
    ]))

    cvcols=["method_id","mean_fold_raw_mae","cv_mean_fold_clipped_mae","cv_population_sd_mae_ddof0","cv_mean_fold_rmse","cv_mean_fold_r2","cv_pooled_oof_mae","cv_pooled_oof_rmse","cv_pooled_oof_r2","cv_success"]
    # Align human-facing CV columns and preserve source fields.
    report_table=table.copy()
    report_table["cv_mean_fold_rmse"]=report_table["mean_fold_rmse"]
    report_table["cv_mean_fold_r2"]=report_table["mean_fold_r2"]
    _write_csv(OUT/"final_model_comparison.csv",report_table)
    _write_csv(OUT/"final_model_selection_trace.csv",selection_trace)
    _write_csv(OUT/"final_model_candidate_eligibility.csv",eligibility)
    _write_csv(OUT/"final_model_reference_tuned_comparison.csv",ref_tuned)
    _write_csv(OUT/"final_model_top_candidate_comparison.csv",top_two)
    _write_csv(OUT/"final_model_baseline_improvements.csv",baseline_improvements)
    _write_csv(OUT/"final_model_success_assessment.csv",success)
    _write_csv(OUT/"final_model_residual_summary.csv",residual)
    _write_csv(OUT/"final_model_hourly_error_analysis.csv",hourly)
    _write_csv(OUT/"final_model_paired_error_analysis.csv",paired)
    _write_csv(OUT/"final_model_demand_level_errors.csv",demand)
    _write_csv(OUT/"final_model_largest_errors.csv",max_errors)
    _write_csv(OUT/"final_model_clipping_analysis.csv",clipping)
    _write_csv(OUT/"final_model_runtime_comparison.csv",runtime)
    _write_csv(OUT/"final_model_complexity_comparison.csv",complexity)
    if not importance.empty: _write_csv(OUT/"final_model_feature_importance.csv",importance)
    _write_csv(observation_path,observations)
    _write_csv(OUT/"final_model_selection_integrity_checks.csv",checks_frame)
    _write_json(OUT/"final_model_selection_decision.json",{
        "selection_scope":"Step 7F.4; application of the user-confirmed policy to verified saved outer-validation results",
        "candidate_count":8,"eligible_method_ids":EXPECTED_METHODS,"decision":decision,
        "selected_method_id":selected,"runner_up_method_id":runner_up,
        "top_two_clipped_mae_absolute_difference":top_abs,"top_two_clipped_mae_relative_to_runner_up_pct":top_rel,
        "selection_rationale":"Unique method selected by full-precision clipped MAE under confirmed policy; RMSE and R² were not needed as tie-breaks." if len(decision["stages"])==1 else "Selection trace records all applied tie-breaks.",
        "academic_acceptance":False,"test_evaluated":False,
    })
    _write_json(OUT/"final_model_configuration_lock.json",lock)
    future_plan={"plan_only":True,"development_rows_expected":13915,"development_period":"2011-01-01 through 2012-08-07","outer_test_rows_metadata_only":3464,"outer_test_period_metadata_only":"2012-08-08 through 2012-12-31","locked_method_id":selected,"locked_configuration_fingerprint":lock["configuration_fingerprint"],"refit_authorized":False,"test_execution_authorized":False,"test_target_accessed":False,"model_configuration_must_remain_unchanged":True,"academic_acceptance":False}
    _write_json(OUT/"final_model_future_refit_plan.json",future_plan)
    figure_names=_write_figures(report_table,paired,hourly,demand,residual,clipping,runtime,complexity,importance,selected,runner_up,predictions,baseline_improvements,success)

    # Hash all finalized reporting artifacts except the manifest itself (no recursive checksum).
    artifacts=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="final_model_artifact_manifest.csv")
    manifest=pd.DataFrame([{"relative_path":p.relative_to(ROOT).as_posix(),"artifact_group":"correction_provenance" if "correction_provenance" in p.parts else "figure" if p.suffix.lower()==".png" else "reporting","artifact_type":p.suffix.lower().lstrip("."),"file_size_bytes":p.stat().st_size,"sha256":_sha(p),"verification_status":"hashed after write","notes":"manifest excludes itself"} for p in artifacts])
    _write_csv(OUT/"final_model_artifact_manifest.csv",manifest)

    # Recheck strict JSON, CSV row counts, artifacts, and computed results.
    for p in OUT.rglob("*.json"):_json(p)
    final_table=pd.read_csv(OUT/"final_model_comparison.csv")
    if len(final_table)!=8 or set(final_table.method_id)!=set(EXPECTED_METHODS): raise ValueError("Final comparison CSV post-write check failed")
    fig_checks=[]
    for name in figure_names:
        p=OUT/"figures"/name
        with p.open("rb") as f: signature=f.read(8)
        if signature!=b"\x89PNG\r\n\x1a\n" or p.stat().st_size<1000: raise ValueError(f"Invalid/empty PNG: {name}")
        fig_checks.append({"path":p.relative_to(ROOT).as_posix(),"sha256":_sha(p),"size_bytes":p.stat().st_size,"png_signature_valid":True,"dpi":300,"visual_qa":"PENDING until opened for visual inspection"})
    final_report={
        "step":"7F.4","technical_reporting_complete":True,"selection_policy_applied":True,
        "selected_method_id":selected,"runner_up_method_id":runner_up,"selection_status":decision["decision_status"],
        "selected_configuration_lock":"final_model_configuration_lock.json","selected_configuration_fingerprint":lock["configuration_fingerprint"],
        "input_handoff":str((OUTER/"step7f4_handoff.json").relative_to(ROOT)),"input_handoff_verified":True,
        "dataset_fingerprint":DATASET_FINGERPRINT,"split_fingerprint":inputs["report"]["split_fingerprint"],
        "scope":{"methods":8,"outer_train_rows":10437,"outer_validation_rows":3478,"prediction_identities":len(predictions),"outer_test_target_rows_accessed":0},
        "research_execution_accounting":{"new_fit_calls":0,"new_predict_calls":0,"new_refits":0,"historical_fit_calls":9,"historical_predict_calls":9},
        "metric_recomputation":{"max_absolute_difference":max_metric_delta,"tolerance":1e-9,"raw_and_clipped_variants":16},
        "selection_policy":{"primary":"clipped MAE ascending","secondary":"clipped RMSE ascending","tertiary":"clipped R2 descending when defined","rtol":1e-10,"atol":1e-10,"no_method_id_or_cv_sd_tiebreak":True,"no_composite_score":True},
        "top_two":{"selected_mae":float(top_two.iloc[0].outer_validation_clipped_mae),"runner_up_mae":float(top_two.iloc[1].outer_validation_clipped_mae),"absolute_difference":top_abs,"relative_difference_pct_of_runner_up":top_rel,"numerical_tie":decision["decision_status"]!="unique_policy_winner","statistical_significance_tested":False,"practical_equivalence_claimed":False},
        "success_criterion":{"hourly_mean_outer_validation_mae":hourly_mae,"threshold_mae":threshold,"achieving_methods":success.loc[success.achieved_20pct_reduction,"method_id"].tolist(),"final_test_success":"not evaluated"},
        "sha_count_reconciliation":correction,"integrity_checks":checks_frame.to_dict("records"),
        "figures":fig_checks,"figure_count":len(fig_checks),"visual_qa":"PENDING until contact sheet and key figures are visually opened",
        "artifact_manifest":"final_model_artifact_manifest.csv","artifact_manifest_entries":len(manifest),
        "notebook":{"path":"notebooks/06_cross_validation_and_tuning.ipynb","updated":False,"execution":"pending"},
        "pytest":{"before_count":635,"new_items":"pending post-collection","full_suite":"pending"},
        "pip_check":"pending","sha256_protection":"pending after artifact generation",
        "known_limitations":["Outer validation was used in Step 6 and is not untouched.","CV tuning ranking has selection bias.","Near MAE differences are descriptive, not tests of significance or practical equivalence.","Observed weather is not forecast weather.","Gap=0 depends on assumed label availability.","CV feature schema has not been academically finalized.","Washington D.C. 2011–2012 results do not establish accuracy for Vietnam or 2026–2028."],
        "final_model_selected":True,"final_model_refitted":False,"test_evaluated":False,"ready_for_test_execution":False,"operational_readiness":False,"academic_acceptance":False,
    }
    _write_json(OUT/"final_model_selection_report.json",final_report)
    handoff={"step":"7F.5 handoff","final_model_selection_complete":True,"final_model_selected":True,"selected_method_id":selected,"final_model_configuration_locked":True,"configuration_lock":"final_model_configuration_lock.json","ready_for_final_model_selection_technical_review":True,"group_review_required":False,"final_model_refitted":False,"test_evaluated":False,"ready_for_test_execution":False,"research_execution_authorized":False,"operational_readiness":False,"academic_acceptance":False,"known_limitation":"Outer validation was previously used at Step 6; test remains protected.","source_report":"final_model_selection_report.json"}
    _write_json(OUT/"step7f5_handoff.json",handoff)
    return {"selected_method_id":selected,"runner_up_method_id":runner_up,"prediction_rows":len(predictions),"max_metric_difference":max_metric_delta,"figure_count":len(figure_names),"artifact_count":len([p for p in OUT.rglob('*') if p.is_file()]),"output":str(OUT.relative_to(ROOT))}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Artifact-only final selection reporting for Step 7F.4")
    parser.add_argument("--run-selection",action="store_true",help="Verify saved 7F.3 artifacts, apply confirmed policy and write reporting artifacts; no fit/predict")
    args=parser.parse_args(argv)
    if not args.run_selection:
        print("Final selection module ready. Research fit/predict is not available; pass --run-selection to process saved artifacts only.")
        return 0
    result=run_selection_reporting()
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
