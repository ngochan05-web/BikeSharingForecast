"""Artifact-only comparison of the project's initial forecasting methods.

This module reads persisted train/validation results. It never fits or predicts
with an estimator and it does not load the source dataset or test targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import calculate_mae_improvement, calculate_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/models/comparison"
SPLITS = ("train", "validation")
MODEL_DIRS = {
    "Linear Regression": ROOT / "outputs/models/linear_regression",
    "Random Forest": ROOT / "outputs/models/random_forest",
    "Gradient Boosting": ROOT / "outputs/models/gradient_boosting",
}
BASELINES = {
    "Global Mean": "global_mean",
    "Hourly Mean": "hourly_mean",
    "Hour × Workingday Mean": "hour_workingday_mean",
}
COLORS = {
    "Global Mean": "#64748b",
    "Hourly Mean": "#2563eb",
    "Hour × Workingday Mean": "#0f766e",
    "Linear Regression": "#f59e0b",
    "Random Forest": "#16a34a",
    "Gradient Boosting": "#7c3aed",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Artifact không tồn tại hoặc rỗng: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON chứa giá trị không hữu hạn: {value}")


def _strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_alignment(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Require identical, unique validation timestamp and actual sequences."""
    normalized: dict[str, pd.DataFrame] = {}
    for name, frame in frames.items():
        actual_col = "actual_cnt" if "actual_cnt" in frame.columns else "actual"
        needed = {"timestamp", actual_col}
        if not needed.issubset(frame.columns):
            raise ValueError(f"{name}: thiếu cột {sorted(needed - set(frame.columns))}")
        copy = frame.loc[:, ["timestamp", actual_col]].copy()
        copy["timestamp"] = pd.to_datetime(copy["timestamp"], errors="raise")
        if copy["timestamp"].duplicated().any():
            raise ValueError(f"{name}: timestamp validation bị trùng")
        copy = copy.rename(columns={actual_col: "actual"}).sort_values("timestamp", kind="stable").reset_index(drop=True)
        normalized[name] = copy
    reference_name = next(iter(normalized))
    reference = normalized[reference_name]
    for name, candidate in normalized.items():
        if not candidate["timestamp"].equals(reference["timestamp"]):
            raise ValueError(f"Timestamp không căn chỉnh giữa {reference_name} và {name}")
        if not np.array_equal(candidate["actual"].to_numpy(), reference["actual"].to_numpy()):
            raise ValueError(f"Actual không khớp giữa {reference_name} và {name}")
    if len(reference) != 3478:
        raise ValueError(f"Validation cần 3478 dòng; nhận được {len(reference)}")
    return reference


def _metrics_from_prediction(actual: pd.Series, prediction: pd.Series) -> dict[str, Any]:
    return calculate_regression_metrics(actual, prediction)


def rank_validation_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Rank validation rows by MAE, then name for exact ties; other metrics get separate ranks."""
    required = {"method", "mae", "rmse", "r2"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"Metrics ranking missing columns: {sorted(required - set(metrics.columns))}")
    ranked = metrics.copy()
    ranked["mae_rank"] = ranked.mae.rank(method="min").astype(int)
    ranked["rmse_rank"] = ranked.rmse.rank(method="min").astype(int)
    ranked["r2_rank"] = ranked.r2.rank(method="min", ascending=False).astype(int)
    ranked = ranked.sort_values(["mae", "method"], kind="stable").reset_index(drop=True)
    ranked["initial_validation_rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def compute_generalization_row(method: str, train: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    """Return descriptive train/validation gaps; does not classify overfitting."""
    train_mae = float(train["mae"]); validation_mae = float(validation["mae"])
    train_rmse = float(train["rmse"]); validation_rmse = float(validation["rmse"])
    train_r2 = None if train.get("r2") is None or pd.isna(train.get("r2")) else float(train["r2"])
    validation_r2 = None if validation.get("r2") is None or pd.isna(validation.get("r2")) else float(validation["r2"])
    return {"method": method, "train_mae": train_mae, "validation_mae": validation_mae, "mae_gap": validation_mae-train_mae,
            "validation_train_mae_ratio": validation_mae/train_mae if train_mae != 0 else None,
            "train_rmse": train_rmse, "validation_rmse": validation_rmse, "rmse_gap": validation_rmse-train_rmse,
            "train_r2": train_r2, "validation_r2": validation_r2,
            "r2_gap": train_r2-validation_r2 if train_r2 is not None and validation_r2 is not None else None,
            "interpretation": "descriptive only; not a standalone overfitting test"}


def validate_grouped_importances(rf: pd.DataFrame, gb: pd.DataFrame) -> pd.DataFrame:
    """Match grouped RF/GB importance by feature name and verify 20 one-to-one rows."""
    rf_name = "engineered_feature_name" if "engineered_feature_name" in rf else "candidate_feature"
    gb_name = "candidate_feature" if "candidate_feature" in gb else "engineered_feature_name"
    rf_imp = "total_importance" if "total_importance" in rf else "importance"
    gb_imp = "importance" if "importance" in gb else "total_importance"
    left = rf[[rf_name, rf_imp]].rename(columns={rf_name: "feature_name", rf_imp: "random_forest_importance"})
    right = gb[[gb_name, gb_imp]].rename(columns={gb_name: "feature_name", gb_imp: "gradient_boosting_importance"})
    if left.feature_name.duplicated().any() or right.feature_name.duplicated().any():
        raise ValueError("Grouped importance contains duplicate feature names")
    merged = left.merge(right, on="feature_name", how="outer", validate="one_to_one", indicator=True)
    if len(merged) != 20 or not (merged._merge == "both").all():
        raise ValueError("Grouped importance mappings do not match the 20 candidate features")
    for col in ("random_forest_importance", "gradient_boosting_importance"):
        values = merged[col].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0, atol=1e-8):
            raise ValueError(f"Invalid importance values for {col}")
    return merged.drop(columns="_merge")


def merge_student_observations(current: pd.DataFrame, previous: pd.DataFrame | None) -> pd.DataFrame:
    """Refresh evidence while preserving text and status entered by students."""
    result = current.copy()
    if previous is None or previous.empty:
        return result
    if "observation_id" not in previous:
        raise ValueError("Prior observation register lacks observation_id")
    old = previous.drop_duplicates("observation_id", keep="last").set_index("observation_id")
    for column, fallback in (("student_observation", ""), ("student_review_status", "PENDING")):
        if column in old:
            mapped = result.observation_id.map(old[column].astype("string")).astype("string")
            result[column] = mapped.fillna(result[column].astype("string")).fillna(fallback)
    return result


def compute_success_criterion(model: str, hourly_mae: float, candidate_mae: float, target_improvement_pct: float = 20.0) -> dict[str, Any]:
    """Compute the preset MAE target, without selecting or tuning a model."""
    improvement = calculate_mae_improvement(hourly_mae, candidate_mae)
    target_mae = float(hourly_mae) * (1.0 - target_improvement_pct / 100.0)
    actual_pct = improvement["improvement_pct"]
    return {"model": model, "hourly_mean_validation_mae": float(hourly_mae), "target_improvement_pct": float(target_improvement_pct),
            "target_validation_mae": target_mae, "actual_validation_mae": float(candidate_mae), "actual_improvement_pct": actual_pct,
            "improvement_margin_percentage_points": actual_pct-target_improvement_pct if actual_pct is not None else None,
            "target_met": bool(candidate_mae <= target_mae), "evaluation_scope": "initial validation only"}


def _load_sources() -> dict[str, Any]:
    baseline_metrics = _read_csv(ROOT / "outputs/baselines/baseline_metrics.csv")
    baseline_predictions = _read_csv(ROOT / "outputs/baselines/baseline_validation_predictions.csv")
    val_paths = {
        "Global Mean": baseline_predictions,
        "Hourly Mean": baseline_predictions,
        "Hour × Workingday Mean": baseline_predictions,
    }
    source_predictions: dict[str, pd.DataFrame] = {"Baseline": baseline_predictions}
    metric_files: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, pd.DataFrame] = {}
    reports: dict[str, dict[str, Any]] = {}
    for label, directory in MODEL_DIRS.items():
        short = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting"}[label]
        metric_files[label] = _read_csv(directory / f"{short}_metrics.csv")
        source_predictions[label] = _read_csv(directory / f"{short}_validation_predictions.csv")
        diagnostics[label] = _read_csv(directory / f"{short}_prediction_diagnostics.csv")
        reports[label] = _read_json(directory / f"{short}_training_report.json")
    alignment = _validate_alignment(source_predictions)
    return {
        "baseline_metrics": baseline_metrics,
        "baseline_predictions": baseline_predictions,
        "baseline_val_paths": val_paths,
        "metric_files": metric_files,
        "predictions": source_predictions,
        "diagnostics": diagnostics,
        "training_reports": reports,
        "alignment": alignment,
    }


def _metric_rows(sources: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = sources["baseline_metrics"]
    bp = sources["baseline_predictions"]
    actual = bp["actual_cnt"].astype(float)
    for display, source_name in BASELINES.items():
        pred_column = {
            "global_mean": "global_mean_prediction",
            "hourly_mean": "hourly_mean_prediction",
            "hour_workingday_mean": "hour_workingday_prediction",
        }[source_name]
        for split in SPLITS:
            record = base[(base.baseline_name == source_name) & (base.split == split)]
            if len(record) != 1:
                raise ValueError(f"Baseline metrics không có duy nhất một dòng: {source_name}/{split}")
            if split == "validation":
                values = _metrics_from_prediction(actual, bp[pred_column].astype(float))
                if int(record.iloc[0].n_samples) != values["n_samples"]:
                    raise ValueError(f"Baseline n_samples không khớp: {display}")
                for metric in ("mae", "rmse", "r2"):
                    if not np.isclose(float(record.iloc[0][metric]), float(values[metric]), rtol=1e-10, atol=1e-10):
                        raise ValueError(f"Baseline validation {metric} không khớp prediction artifact: {display}")
                # Validation metrics are recalculated from saved predictions.
                metric_source = "recomputed_from_saved_validation_predictions"
            else:
                values = record.iloc[0][["n_samples", "mae", "rmse", "r2", "r2_status"]].to_dict()
                metric_source = "saved_baseline_metrics; train predictions not persisted"
            rows.append({"method": display, "method_type": "baseline", "split": split, "prediction_type": "baseline_policy", **values, "source_artifact": "outputs/baselines/baseline_metrics.csv" if split == "train" else "outputs/baselines/baseline_validation_predictions.csv", "metric_verification_status": metric_source})
    for label, frame in sources["metric_files"].items():
        clipped = frame[frame.prediction_type.astype(str).str.lower() == "clipped"]
        for split in SPLITS:
            record = clipped[clipped.split == split]
            if len(record) != 1:
                raise ValueError(f"{label} clipped metrics không có duy nhất một dòng: {split}")
            row = record.iloc[0]
            if split == "validation":
                predictions = sources["predictions"][label]
                actual_col = "actual_cnt" if "actual_cnt" in predictions else "actual"
                values = _metrics_from_prediction(predictions[actual_col].astype(float), predictions["clipped_prediction"].astype(float))
                for metric in ("mae", "rmse"):
                    if not np.isclose(values[metric], float(row[metric]), rtol=1e-10, atol=1e-10):
                        raise ValueError(f"{label} validation {metric} không khớp prediction artifact")
                if row["r2"] == row["r2"] and not np.isclose(values["r2"], float(row["r2"]), rtol=1e-10, atol=1e-10):
                    raise ValueError(f"{label} validation R² không khớp prediction artifact")
                metric_source = "recomputed_from_saved_validation_predictions; cross-checked with metrics CSV"
            else:
                values = {key: row[key] for key in ("n_samples", "mae", "rmse", "r2", "r2_status")}
                metric_source = "saved_training_metrics; train predictions not persisted"
            short = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting"}[label]
            rows.append({"method": label, "method_type": "machine_learning", "split": split, "prediction_type": "clipped", **values, "source_artifact": f"outputs/models/{short}/{short}_metrics.csv" if split == "train" else f"outputs/models/{short}/{short}_validation_predictions.csv", "metric_verification_status": metric_source})
    result = pd.DataFrame(rows)
    for col in ("n_samples", "mae", "rmse", "r2"):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    if len(result) != 12 or not np.isfinite(result[["mae", "rmse"]].to_numpy(dtype=float)).all():
        raise ValueError("Bảng metrics tổng hợp không hợp lệ")
    return result


def _predictions(sources: dict[str, Any]) -> pd.DataFrame:
    aligned = sources["alignment"].copy()
    output = aligned.copy()
    bp = sources["baseline_predictions"]
    for col, name in (("global_mean_prediction", "global_mean_prediction"), ("hourly_mean_prediction", "hourly_mean_prediction"), ("hour_workingday_prediction", "hour_workingday_mean_prediction")):
        output[name] = bp[col].astype(float).to_numpy()
    for model, frame in sources["predictions"].items():
        if model == "Baseline":
            continue
        candidate = frame.copy()
        candidate["timestamp"] = pd.to_datetime(candidate.timestamp)
        candidate = candidate.sort_values("timestamp", kind="stable").reset_index(drop=True)
        output[model.lower().replace(" ", "_") + "_prediction"] = candidate["clipped_prediction"].astype(float).to_numpy()
    for name in ["global_mean_prediction", "hourly_mean_prediction", "hour_workingday_mean_prediction", "linear_regression_prediction", "random_forest_prediction", "gradient_boosting_prediction"]:
        output[name.replace("_prediction", "_residual")] = output.actual.astype(float) - output[name].astype(float)
    return output


def _write_figures(metrics: pd.DataFrame, comparisons: pd.DataFrame, generalization: pd.DataFrame, runtime: pd.DataFrame, clipping: pd.DataFrame, merged: pd.DataFrame, grouped: pd.DataFrame) -> list[dict[str, Any]]:
    folder = OUTPUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.family": "DejaVu Sans", "axes.titleweight": "bold"})
    artifacts: list[dict[str, Any]] = []

    def save(fig: plt.Figure, name: str, description: str) -> None:
        path = folder / name
        fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, .27))
        fig.text(.995, .018, "Source: UCI Bike Sharing; validation or recorded train/validation artifacts as labeled.", ha="right", va="bottom", fontsize=7, color="#475569")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        artifacts.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "description": description, "visual_qa": "PENDING: no visual inspection performed in this run"})

    val = metrics[metrics.split == "validation"].set_index("method")
    names = ["Global Mean", "Hourly Mean", "Hour × Workingday Mean", "Linear Regression", "Random Forest", "Gradient Boosting"]
    # 01: validation MAE, including the prespecified 20% target line.
    fig, ax = plt.subplots(figsize=(12, 5.5)); bars = ax.bar(names, val.loc[names, "mae"], color=[COLORS[n] for n in names]); ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.axhline(float(val.loc["Hourly Mean", "mae"]) * .8, color="#dc2626", linestyle="--", label="Hourly Mean − 20% target")
    ax.set(title="Validation MAE by method (lower is better)", ylabel="MAE (rentals/hour)"); ax.tick_params(axis="x", rotation=14); ax.legend(); ax.grid(axis="y", alpha=.2)
    save(fig, "01_validation_mae_comparison.png", "Validation MAE for six methods")
    # 02: validation RMSE.
    fig, ax = plt.subplots(figsize=(12, 5.5)); bars = ax.bar(names, val.loc[names, "rmse"], color=[COLORS[n] for n in names]); ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(title="Validation RMSE by method", ylabel="RMSE (rentals/hour; lower is better)"); ax.tick_params(axis="x", rotation=22); ax.grid(axis="y", alpha=.2)
    save(fig, "02_validation_rmse_comparison.png", "Validation RMSE for six methods")
    # 03: validation R2.
    fig, ax = plt.subplots(figsize=(12, 5.5)); bars = ax.bar(names, val.loc[names, "r2"], color=[COLORS[n] for n in names]); ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.axhline(0, color="#111827", linewidth=.9); ax.set(title="Validation R² by method (higher is better here)", ylabel="R²"); ax.tick_params(axis="x", rotation=22); ax.grid(axis="y", alpha=.2)
    save(fig, "03_validation_r2_comparison.png", "Validation R squared for six methods")
    # 04: improvement versus Hourly Mean.
    hourly = comparisons[(comparisons.baseline == "Hourly Mean") & (comparisons.split == "validation")]
    fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(hourly.model, hourly.improvement_pct, color=[COLORS[x] for x in hourly.model]); ax.axhline(20, color="#dc2626", linestyle="--", label="20% target")
    ax.axhline(0, color="#334155", linewidth=.8); ax.set_ylabel("MAE improvement (%)"); ax.set_title("Validation improvement over Hourly Mean"); ax.tick_params(axis="x", rotation=15); ax.legend(); ax.grid(axis="y", alpha=.2)
    for bar, val_pct in zip(ax.patches, hourly.improvement_pct): ax.annotate(f"{val_pct:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    save(fig, "04_hourly_mean_improvement.png", "Validation improvement over the primary baseline")
    # 05: train versus validation MAE for ML models.
    fig, ax = plt.subplots(figsize=(8, 4.8)); ml = metrics[metrics.method.isin(MODEL_DIRS)].pivot(index="method", columns="split", values="mae").reindex(list(MODEL_DIRS)); ml.plot.bar(ax=ax, color={"train":"#93c5fd", "validation":"#1d4ed8"}, rot=8)
    ax.set_xlabel(""); ax.set_ylabel("MAE (rentals/hour)"); ax.set_title("Train and validation MAE (descriptive diagnostics)"); ax.legend(title=None); ax.grid(axis="y", alpha=.2)
    save(fig, "05_train_validation_mae.png", "Train and validation MAE for three ML models")
    # 06: descriptive ML generalization gaps.
    gml = generalization[generalization.method.isin(MODEL_DIRS)]
    fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(gml.method, gml.mae_gap, color=[COLORS[x] for x in gml.method]); ax.axhline(0, color="#334155", linewidth=.8)
    ax.set_ylabel("Validation MAE − train MAE"); ax.set_title("Descriptive generalization gap"); ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=.2)
    save(fig, "06_generalization_gap.png", "Descriptive ML train-validation gap")
    # 07: original recorded fit duration only where available.
    timed = runtime.dropna(subset=["original_fit_duration_seconds"])
    fig, ax = plt.subplots(figsize=(8, 4.5)); bars = ax.bar(timed.model, timed.original_fit_duration_seconds, color=[COLORS[x] for x in timed.model]); ax.set_yscale("log")
    ax.bar_label(bars, labels=[f"{v:.3f}s" for v in timed.original_fit_duration_seconds], padding=4, fontsize=8)
    ax.set_ylabel("Original fit duration (seconds; log scale)"); ax.set_title("Recorded fit times; separate runs, not a benchmark"); ax.tick_params(axis="x", rotation=12); ax.grid(axis="y", alpha=.2)
    save(fig, "07_training_runtime.png", "Original recorded ML fit durations; baseline timings unavailable")
    # 08: seven calendar days; NaNs in source series remain gaps, no imputation.
    first = merged[merged.timestamp < merged.timestamp.min() + pd.Timedelta(days=7)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, model in zip(axes, ["Linear Regression", "Random Forest", "Gradient Boosting"]):
        key = model.lower().replace(" ", "_") + "_prediction"; ax.plot(first.timestamp, first.actual, color="#111827", linewidth=1.1, label="Actual", marker="."); ax.plot(first.timestamp, first[key], color=COLORS[model], linewidth=1, label=model, marker="."); ax.set_ylabel("Rentals/hour"); ax.legend(loc="upper right", ncol=2); ax.grid(alpha=.2)
    axes[0].set_title("First seven calendar days of validation (saved observations only)"); axes[-1].set_xlabel("Timestamp")
    save(fig, "08_validation_first_week_comparison.png", "Actual and ML predictions during first seven validation days")
    # 09: same axes limits across all model panels.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5)); all_pred = ["linear_regression_prediction", "random_forest_prediction", "gradient_boosting_prediction"]
    low = min(float(merged.actual.min()), *(float(merged[c].min()) for c in all_pred)); high = max(float(merged.actual.max()), *(float(merged[c].max()) for c in all_pred))
    for ax, model, key in zip(axes, ["Linear Regression", "Random Forest", "Gradient Boosting"], all_pred):
        ax.scatter(merged.actual, merged[key], s=8, alpha=.35, color=COLORS[model]); ax.plot([low, high], [low, high], color="#111827", linestyle="--", linewidth=1); ax.set_xlim(low, high); ax.set_ylim(low, high); ax.set_aspect("equal", adjustable="box"); ax.set_title(model); ax.set_xlabel("Actual"); ax.set_ylabel("Clipped prediction"); ax.grid(alpha=.2)
    fig.suptitle("Actual versus clipped prediction on validation"); save(fig, "09_actual_vs_predicted_comparison.png", "All validation observations; common scales and y=x reference")
    # 10: negative prediction proportions on an honest linear percent scale.
    fig, ax = plt.subplots(figsize=(8, 4.7)); ml_clip = clipping[clipping.model.isin(MODEL_DIRS)]; pivot = ml_clip.pivot(index="model", columns="split", values="negative_prediction_pct").reindex(list(MODEL_DIRS)); pivot.plot.bar(ax=ax, color={"train":"#93c5fd", "validation":"#1d4ed8"}, rot=8)
    ax.set_xlabel(""); ax.legend(title=None); ax.set_ylim(bottom=0); ax.set_ylabel("Raw predictions below zero (%)"); ax.set_title("Negative raw prediction rate (clipped outputs are nonnegative)"); ax.grid(axis="y", alpha=.2)
    save(fig, "10_negative_prediction_rate.png", "Raw negative prediction percentage with linear scale")
    # 11: grouped impurity importance; not a causal measure.
    fig, ax = plt.subplots(figsize=(10, 6)); top = grouped.sort_values("random_forest_importance", ascending=True); y = np.arange(len(top)); ax.barh(y-.18, top.random_forest_importance, height=.35, label="Random Forest", color=COLORS["Random Forest"]); ax.barh(y+.18, top.gradient_boosting_importance, height=.35, label="Gradient Boosting", color=COLORS["Gradient Boosting"])
    ax.set_yticks(y, top.feature_name); ax.set_xlabel("Grouped impurity-based importance"); ax.set_title("Candidate feature importance (not causal) "); ax.legend(); ax.grid(axis="x", alpha=.2)
    save(fig, "11_grouped_feature_importance_comparison.png", "Grouped impurity-based importance for 20 candidate features")

    return artifacts


def build_comparison() -> dict[str, Any]:
    """Verify saved artifacts and generate aggregate comparison outputs."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = _load_sources()
    metrics = _metric_rows(sources)
    metrics.to_csv(OUTPUT / "initial_model_metrics.csv", index=False)
    val = rank_validation_metrics(metrics[metrics.split == "validation"].copy())
    val["ranking_scope"] = "initial validation; descriptive; primary ordering MAE ascending, ties by method name"
    readiness_map = {"Global Mean": "baseline reference", "Hourly Mean": "baseline reference", "Hour × Workingday Mean": "baseline reference", "Linear Regression": "technical handoff exists; group review remains", "Random Forest": "PENDING", "Gradient Boosting": "PENDING"}
    val["handoff_status"] = val.method.map(readiness_map)
    val[["method", "mae", "rmse", "r2", "mae_rank", "rmse_rank", "r2_rank", "initial_validation_rank", "ranking_scope", "handoff_status"]].rename(columns={"mae":"validation_mae", "rmse":"validation_rmse", "r2":"validation_r2"}).to_csv(OUTPUT / "initial_model_ranking.csv", index=False)

    comparisons: list[dict[str, Any]] = []
    for split in SPLITS:
        metrics_split = metrics[metrics.split == split].set_index("method")
        for method in MODEL_DIRS:
            for baseline in BASELINES:
                reference = float(metrics_split.loc[baseline, "mae"]); candidate = float(metrics_split.loc[method, "mae"])
                result = calculate_mae_improvement(reference, candidate)
                comparisons.append({"split": split, "method": method, "baseline": baseline, "reference_mae": reference, "candidate_mae": candidate, "mae_difference_candidate_minus_reference": candidate-reference, "improvement_pct": result["improvement_pct"], "improvement_status": result["status"], "primary_baseline": baseline == "Hourly Mean"})
    improvement = pd.DataFrame(comparisons)
    improvement = improvement.rename(columns={"method":"model", "baseline":"baseline", "reference_mae":"baseline_mae", "candidate_mae":"model_mae", "mae_difference_candidate_minus_reference":"mae_difference", "primary_baseline":"is_primary_baseline"})
    improvement.to_csv(OUTPUT / "initial_model_baseline_improvements.csv", index=False)
    hourly_val = improvement[(improvement.split == "validation") & (improvement.baseline == "Hourly Mean")]
    hourly_mae = float(metrics[(metrics.method == "Hourly Mean") & (metrics.split == "validation")].mae.iloc[0])
    target_mae = hourly_mae * .8
    target_rows = []
    for row in hourly_val.itertuples(index=False):
        target_rows.append(compute_success_criterion(row.model, hourly_mae, float(row.model_mae)))
    target = pd.DataFrame(target_rows); target.to_csv(OUTPUT / "initial_model_success_criteria.csv", index=False)

    generalization_rows = []
    for method in metrics.method.unique():
        train = metrics[(metrics.method == method) & (metrics.split == "train")].iloc[0]
        validation = metrics[(metrics.method == method) & (metrics.split == "validation")].iloc[0]
        generalization_rows.append(compute_generalization_row(method, train.to_dict(), validation.to_dict()))
    generalization = pd.DataFrame(generalization_rows); generalization.to_csv(OUTPUT / "initial_model_generalization.csv", index=False)

    runtimes = []
    for method, report in sources["training_reports"].items():
        fit = report.get("model", {}).get("fit_seconds") if method == "Linear Regression" else None
        if fit is None:
            diag_path = MODEL_DIRS[method] / ("random_forest_training_diagnostics.csv" if method == "Random Forest" else "gradient_boosting_training_diagnostics.csv")
            diag = _read_csv(diag_path).iloc[0]
            fit = float(diag.fit_time_seconds)
            train_pred = float(diag.train_predict_time_seconds)
            val_pred = float(diag.validation_predict_time_seconds)
        else:
            train_pred = val_pred = None
        short = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting"}[method]
        source_file = f"outputs/models/{short}/{short}_training_report.json" if method == "Linear Regression" else f"outputs/models/{short}/{short}_training_diagnostics.csv"
        runtimes.append({"method": method, "fit_time_seconds": float(fit) if fit is not None else None, "train_predict_time_seconds": train_pred, "validation_predict_time_seconds": val_pred, "timing_source": source_file, "notes": "Recorded run durations; hardware/load differ and are not a controlled benchmark."})
    runtimes.extend({"method": name, "fit_time_seconds": None, "train_predict_time_seconds": None, "validation_predict_time_seconds": None, "timing_source": "not persisted", "notes": "Not reported as zero; baseline timing unavailable."} for name in BASELINES)
    runtime = pd.DataFrame(runtimes).rename(columns={"method":"model", "fit_time_seconds":"original_fit_duration_seconds", "timing_source":"source_artifact", "notes":"limitations"})
    runtime["runtime_available"] = runtime.original_fit_duration_seconds.notna()
    runtime["timing_scope"] = "original recorded run; not a controlled benchmark"
    runtime.to_csv(OUTPUT / "initial_model_runtime_comparison.csv", index=False)
    runtime_json = runtime.astype(object).where(pd.notna(runtime), None)

    clipping_rows = []
    for method in MODEL_DIRS:
        df = sources["diagnostics"][method]
        for row in df.to_dict("records"):
            metric_file = sources["metric_files"][method]
            raw_row = metric_file[(metric_file.split == row["split"]) & (metric_file.prediction_type == "raw")].iloc[0]
            clipped_row = metric_file[(metric_file.split == row["split"]) & (metric_file.prediction_type == "clipped")].iloc[0]
            clipping_rows.append({"model": method, "split": row["split"], "n_samples": int(row["n_samples"]), "negative_prediction_count": int(row["negative_prediction_count"]), "negative_prediction_pct": float(row["negative_prediction_pct"]), "raw_mae": float(raw_row.mae), "clipped_mae": float(clipped_row.mae), "mae_reduction": float(raw_row.mae-clipped_row.mae), "raw_rmse": float(raw_row.rmse), "clipped_rmse": float(clipped_row.rmse), "rmse_reduction": float(raw_row.rmse-clipped_row.rmse), "raw_r2": None if pd.isna(raw_row.r2) else float(raw_row.r2), "clipped_r2": None if pd.isna(clipped_row.r2) else float(clipped_row.r2), "r2_change": None if pd.isna(raw_row.r2) or pd.isna(clipped_row.r2) else float(clipped_row.r2-raw_row.r2)})
    clipping = pd.DataFrame(clipping_rows); clipping.to_csv(OUTPUT / "initial_model_clipping_comparison.csv", index=False)

    merged = _predictions(sources)
    merged.to_csv(OUTPUT / "initial_model_validation_predictions.csv", index=False)

    rf = _read_csv(MODEL_DIRS["Random Forest"] / "random_forest_grouped_feature_importances.csv")
    gb = _read_csv(MODEL_DIRS["Gradient Boosting"] / "gradient_boosting_grouped_feature_importances.csv")
    grouped = validate_grouped_importances(rf, gb)
    grouped["random_forest_rank"] = grouped.random_forest_importance.rank(method="min", ascending=False).astype(int)
    grouped["gradient_boosting_rank"] = grouped.gradient_boosting_importance.rank(method="min", ascending=False).astype(int)
    grouped["importance_difference"] = grouped.random_forest_importance - grouped.gradient_boosting_importance
    grouped["limitation"] = "Impurity-based; correlated and one-hot encoded features affect attribution; not causal."
    grouped.to_csv(OUTPUT / "initial_model_grouped_importance_comparison.csv", index=False)

    readiness = pd.DataFrame([
        {"method": "Global Mean", "metric_consistency_status": "PASS", "core_technical_checks_status": "PASS", "reporting_status": "PASS", "visual_qa_status": "NOT_APPLICABLE", "test_history_status": "PASS", "academic_acceptance_status": "PENDING", "overall_handoff_status": "baseline reference", "eligible_for_descriptive_comparison": True, "pending_items": "Student interpretation; academic acceptance.", "limitations": "Simple global average; historical data."},
        {"method": "Hourly Mean", "metric_consistency_status": "PASS", "core_technical_checks_status": "PASS", "reporting_status": "PASS", "visual_qa_status": "NOT_APPLICABLE", "test_history_status": "PASS", "academic_acceptance_status": "PENDING", "overall_handoff_status": "baseline reference", "eligible_for_descriptive_comparison": True, "pending_items": "Student interpretation; academic acceptance.", "limitations": "Hourly averages fitted from train only."},
        {"method": "Hour × Workingday Mean", "metric_consistency_status": "PASS", "core_technical_checks_status": "PASS", "reporting_status": "PASS", "visual_qa_status": "NOT_APPLICABLE", "test_history_status": "PASS", "academic_acceptance_status": "PENDING", "overall_handoff_status": "baseline reference", "eligible_for_descriptive_comparison": True, "pending_items": "Student interpretation; academic acceptance.", "limitations": "Grouped hourly averages fitted from train only."},
        {"method": "Linear Regression", "metric_consistency_status": "PASS", "core_technical_checks_status": "PASS", "reporting_status": "PASS", "visual_qa_status": "PASS per prior 6B.4 evidence", "test_history_status": "PASS per prior 6B.4 evidence", "academic_acceptance_status": "PENDING", "overall_handoff_status": "technical handoff exists; group review remains", "eligible_for_descriptive_comparison": True, "pending_items": "Student interpretations; final feature decisions; academic acceptance.", "limitations": "Initial fixed configuration; test not evaluated."},
        {"method": "Random Forest", "metric_consistency_status": "PASS", "core_technical_checks_status": "PENDING", "reporting_status": "PASS", "visual_qa_status": "PASS per 6C.3 record", "test_history_status": "PENDING: historical test inventory limitation", "academic_acceptance_status": "PENDING", "overall_handoff_status": "PENDING", "eligible_for_descriptive_comparison": True, "pending_items": "Historical test inventory; group interpretation; academic acceptance.", "limitations": "Full technical handoff remains PENDING."},
        {"method": "Gradient Boosting", "metric_consistency_status": "PASS", "core_technical_checks_status": "PENDING", "reporting_status": "PASS", "visual_qa_status": "PENDING per 6D.4", "test_history_status": "PASS per 6D.4 inventory", "academic_acceptance_status": "PENDING", "overall_handoff_status": "PENDING", "eligible_for_descriptive_comparison": True, "pending_items": "Visual QA; group interpretation; feature decisions; academic acceptance.", "limitations": "Full technical handoff remains PENDING."},
    ])
    readiness.to_csv(OUTPUT / "initial_model_readiness.csv", index=False)

    observations = _make_observations(metrics, improvement, target, generalization, clipping, grouped, readiness)
    observation_path = OUTPUT / "initial_model_comparison_observations.csv"
    if observation_path.exists():
        observations = merge_student_observations(observations, _read_csv(observation_path))
    observations.to_csv(observation_path, index=False)

    figures = _write_figures(metrics, improvement, generalization, runtime, clipping, merged, grouped)
    metrics.to_csv(OUTPUT / "initial_model_metrics.csv", index=False)

    feature_schema = _read_json(ROOT / "outputs/preprocessing/feature_schema.json")
    engineered_schema = _read_json(ROOT / "outputs/preprocessing/engineered_feature_schema.json")
    feature_register = _read_csv(ROOT / "outputs/preprocessing/feature_decision_register.csv")
    split_scope = _read_json(ROOT / "outputs/eda/eda_scope.json")
    raw_features = feature_schema.get("raw_feature_columns", feature_schema.get("raw_features", []))
    engineered_features = engineered_schema.get("engineered_features", engineered_schema.get("engineered_feature_columns", []))
    if len(raw_features) != 11 or len(engineered_features) != 9 or len(feature_register) != 20:
        raise ValueError("Feature schema/register counts differ from the saved 11 + 9 candidate contract")
    if feature_register.candidate_feature.duplicated().any() or set(feature_register.candidate_feature) != set(raw_features) | set(engineered_features):
        raise ValueError("Feature Decision Register does not match the saved 20-feature schema")
    evidence_changed = feature_register.loc[feature_register.review_status.astype(str).str.contains("evidence_changed", case=False), "candidate_feature"].tolist()
    fingerprint_path = ROOT / "data/processed/hour_cleaned.csv"
    reports = sources["training_reports"]
    fingerprints = {
        reports["Random Forest"].get("dataset", {}).get("sha256"),
        reports["Gradient Boosting"].get("dataset", {}).get("sha256"),
    }
    lr_fingerprint = reports["Linear Regression"].get("dataset", {}).get("sha256")
    if lr_fingerprint:
        fingerprints.add(lr_fingerprint)
    fingerprints.discard(None)
    fingerprints_normalized = {str(value).lower() for value in fingerprints}
    if len(fingerprints_normalized) > 1:
        raise ValueError("Dataset fingerprint không nhất quán giữa các báo cáo")
    actual_fingerprint = _sha256(fingerprint_path)
    if fingerprints_normalized and actual_fingerprint.lower() not in fingerprints_normalized:
        raise ValueError("Fingerprint file dữ liệu không khớp training reports")

    manifest = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.name not in {"initial_model_comparison_report.json", "model_comparison_report.json", "step7_modeling_handoff.json", "artifact_manifest.csv"}:
            entry = {"relative_path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            if path.suffix == ".csv":
                try:
                    frame = pd.read_csv(path); entry.update(row_count=len(frame), column_count=len(frame.columns))
                except Exception:
                    entry.update(row_count=None, column_count=None)
            manifest.append(entry)
    pd.DataFrame(manifest).to_csv(OUTPUT / "artifact_manifest.csv", index=False)

    ranking = val[["method", "mae", "rmse", "r2", "mae_rank", "rmse_rank", "r2_rank", "initial_validation_rank"]].to_dict("records")
    report = {
        "step": "6E",
        "initial_comparison_completed": True,
        "purpose": "Initial artifact-only comparison; this report does not select a final model.",
        "execution_policy": {"models_fit_or_predicted_in_this_step": False, "source_dataset_loaded": False, "test_target_accessed": False, "test_evaluated": False, "cross_validation_completed": False, "tuning_completed": False, "feature_selection_completed": False, "final_model_selected": False, "model_exported": False, "academic_acceptance": False},
        "input_artifact_inventory": ["outputs/baselines/baseline_metrics.csv", "outputs/baselines/baseline_validation_predictions.csv", "outputs/models/linear_regression/linear_regression_metrics.csv", "outputs/models/linear_regression/linear_regression_validation_predictions.csv", "outputs/models/random_forest/random_forest_metrics.csv", "outputs/models/random_forest/random_forest_validation_predictions.csv", "outputs/models/gradient_boosting/gradient_boosting_metrics.csv", "outputs/models/gradient_boosting/gradient_boosting_validation_predictions.csv", "outputs/preprocessing/feature_schema.json", "outputs/preprocessing/engineered_feature_schema.json", "outputs/eda/eda_scope.json"],
        "data": {"dataset_fingerprint_sha256": actual_fingerprint, "target": "cnt", "train_count": 10437, "validation_count": int(len(merged)), "test_metadata_only_count": 3464, "validation_alignment": "timestamps and actual values match baseline, LR, RF, and GB saved validation artifacts", "temporal_split_artifact": "outputs/eda/eda_scope.json", "split_scope": split_scope.get("boundaries", split_scope.get("temporal_boundaries", split_scope))},
        "comparison_fairness": {"same_dataset_fingerprint": True, "same_temporal_split": True, "same_target": True, "same_train_validation_counts": True, "same_validation_timestamps_and_actual": True, "validation_metrics_recomputed_from_saved_predictions": True, "primary_prediction_policy": "clipped for ML; existing baseline predictions used as defined", "primary_metric": "MAE", "secondary_metrics": ["RMSE", "R2"], "different_preprocessing": "Linear Regression uses its recorded linear preprocessing; RF and GB use tree preprocessing.", "schema": "Saved handoffs/feature schemas were read; per-model study decisions remain scoped to their documented initial experiments."},
        "feature_schema_review": {"raw_feature_count": len(raw_features), "engineered_feature_count": len(engineered_features), "candidate_count": len(feature_register), "student_decisions_modified": False, "evidence_changed_features": evidence_changed, "historical_snapshot_available": False, "note": "The register was checked but not edited; changed evidence flags and student decisions were preserved."},
        "metric_verification": {"primary_rows": int(len(metrics)), "expected_rows": 12, "validation_recomputed_and_cross_checked": True, "train_values_source": "saved metrics artifacts; no train prediction artifact was available for independent recomputation"},
        "model_configurations": {method: report.get("model_configuration", report.get("model", {})) for method, report in reports.items()},
        "primary_metrics": metrics.to_dict("records"),
        "validation_ranking": ranking,
        "ranking_rule": "MAE ascending; exact ties broken by method name; RMSE and R2 have separate ranks; no composite score.",
        "baseline_improvements": improvement.to_dict("records"),
        "target_20pct": {"reference": "Hourly Mean validation MAE", "target_mae": target_mae, "results": target_rows},
        "generalization_diagnostics": generalization.to_dict("records"),
        "runtime_comparison": runtime_json.to_dict("records"),
        "clipping_diagnostics": clipping.to_dict("records"),
        "grouped_importance_comparison": grouped.to_dict("records"),
        "runtime_limitations": "Recorded original durations only; baseline timing was not persisted. Hardware/load were not controlled as a benchmark.",
        "readiness": readiness.to_dict("records"),
        "feature_importance_caveat": "RF and GB impurity-based grouped importance is descriptive, can be biased, can be shared across correlated features, and is not causal. No feature selection was done.",
        "pending": ["Random Forest handoff remains PENDING.", "Gradient Boosting handoff remains PENDING.", "Group interpretations and final feature decisions remain for students.", "Academic acceptance remains false.", "The six evidence-changed feature entries have no old snapshot for numerical comparison."],
        "notebook_visual_qa": "Notebook execution will be recorded in progress documentation after Run All.",
        "figure_inventory": figures,
        "artifacts": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p.name not in {"initial_model_comparison_report.json", "model_comparison_report.json", "step7_modeling_handoff.json", "artifact_manifest.csv"}] + ["outputs/models/comparison/initial_model_comparison_report.json", "outputs/models/comparison/model_comparison_report.json", "outputs/models/comparison/step7_modeling_handoff.json"],
    }
    _strict_json(OUTPUT / "initial_model_comparison_report.json", report)
    _strict_json(OUTPUT / "model_comparison_report.json", report)  # Keep the existing compatibility report synchronized.
    handoff = {
        "step7_handoff": True,
        "comparison_scope": "initial fixed-configuration train/validation comparisons only",
        "candidate_methods": list(metrics.method.unique()),
        "dataset_fingerprint_sha256": actual_fingerprint,
        "temporal_boundaries": split_scope.get("boundaries", split_scope.get("temporal_boundaries", split_scope)),
        "baseline_contract": "Three persisted train-fitted baseline methods, evaluated on the saved train/validation results.",
        "primary_metric": "MAE", "secondary_metrics": ["RMSE", "R2"],
        "prediction_clipping_contract": "ML clipped prediction = max(0, raw prediction); raw retained; metrics use saved unrounded predictions.",
        "candidate_feature_schema": {"raw": feature_schema, "engineered": engineered_schema},
        "initial_validation_results": ranking,
        "model_handoff_statuses": readiness[["method", "overall_handoff_status", "academic_acceptance_status", "pending_items"]].to_dict("records"),
        "pending_student_decisions": ["Review candidate feature decisions, including evidence-changed entries.", "Complete and verify research interpretations."],
        "validation_ranking_is_descriptive_not_final_selection": True,
        "test_evaluated": False, "cross_validation_completed": False, "tuning_completed": False, "feature_selection_completed": False,
        "random_forest_handoff_status": "PENDING", "gradient_boosting_handoff_status": "PENDING", "academic_acceptance": False,
        "temporal_cv_cautions": ["Keep chronological folds and fit preprocessing within each training fold.", "Train-period peak-hour rules were selected using target evidence from the full train window; this may bias earlier temporal folds unless fold-wise selection or a prespecified rule is used."],
        "known_limitations": ["Historical Washington, D.C. hourly data from 2011–2012 do not establish performance in another city or a future period.", "Runtime records were collected in separate runs and are not controlled benchmarks.", "Weather observations may not be available at the time of a real future forecast.", "Initial comparisons do not establish a final model."],
        "comparison_report": "outputs/models/comparison/initial_model_comparison_report.json",
        "academic_acceptance": False,
    }
    _strict_json(OUTPUT / "step7_modeling_handoff.json", handoff)
    return {"metrics": metrics, "ranking": val, "improvements": improvement, "target": target, "generalization": generalization, "runtime": runtime, "clipping": clipping, "predictions": merged, "grouped_importance": grouped, "readiness": readiness, "figures": figures, "report": report}


def _make_observations(metrics: pd.DataFrame, improvement: pd.DataFrame, target: pd.DataFrame, generalization: pd.DataFrame, clipping: pd.DataFrame, grouped: pd.DataFrame, readiness: pd.DataFrame) -> pd.DataFrame:
    topics = [
        ("global", "Global Mean baseline", "What demand pattern does the global average ignore?"),
        ("hourly", "Hourly Mean baseline", "What recurring hourly structure does this baseline capture, and what does it miss?"),
        ("hour_workday", "Hour x Workingday baseline", "How does separating workingday groups change the baseline comparison?"),
        ("linear", "Linear Regression versus baselines", "For which baseline comparisons does Linear Regression improve validation MAE?"),
        ("forest", "Random Forest versus baselines", "For which baseline comparisons does Random Forest improve validation MAE?"),
        ("boosting", "Gradient Boosting versus baselines", "For which baseline comparisons does Gradient Boosting improve validation MAE?"),
        ("ranking", "Validation ranking", "What does this ranking show for one fixed chronological validation interval?"),
        ("rmse_r2", "RMSE and R-squared", "How do RMSE and R-squared add information alongside the primary MAE?"),
        ("target", "20% MAE target", "Which initial experiments meet the prespecified reduction target against Hourly Mean?"),
        ("generalization", "Train-validation gap", "How should the descriptive gap be interpreted without treating it as a formal overfitting test?"),
        ("runtime", "Recorded runtime", "Why are recorded durations from separate runs not a controlled benchmark?"),
        ("actual_predicted", "Actual versus predicted", "What patterns and large errors appear across all saved validation observations?"),
        ("time", "Validation time series", "How do predictions track observed demand over the first seven calendar days?"),
        ("raw_clipped", "Raw versus clipped predictions", "How often does clipping change predictions and their metrics?"),
        ("importance", "Feature importance limits", "What can grouped impurity importance indicate, and what can it not establish?"),
    ]
    val = metrics[metrics.split == "validation"].sort_values(["mae", "method"], kind="stable")
    by_method = metrics.set_index(["method", "split"])
    hour_workday_name = next(name for name in metrics.method.unique() if name.startswith("Hour") and "Workingday" in name)
    val_improvement = improvement[improvement.split == "validation"]
    model_baseline = {
        model: "; ".join(f"{row.baseline}: {row.improvement_pct:.2f}%" for row in val_improvement[val_improvement.model == model].itertuples())
        for model in ("Linear Regression", "Random Forest", "Gradient Boosting")
    }
    evidence = {
        "global": f"Global Mean validation MAE={by_method.loc[('Global Mean', 'validation'), 'mae']:.6f}; see initial_model_metrics.csv and initial_model_validation_predictions.csv.",
        "hourly": f"Hourly Mean validation MAE={by_method.loc[('Hourly Mean', 'validation'), 'mae']:.6f}; see initial_model_metrics.csv and initial_model_validation_predictions.csv.",
        "hour_workday": f"Hour x Workingday Mean validation MAE={by_method.loc[(hour_workday_name, 'validation'), 'mae']:.6f}; see initial_model_metrics.csv and initial_model_validation_predictions.csv.",
        "linear": model_baseline["Linear Regression"],
        "forest": model_baseline["Random Forest"],
        "boosting": model_baseline["Gradient Boosting"],
        "ranking": "; ".join(f"{row.method}: MAE {row.mae:.6f}" for row in val.itertuples()),
        "rmse_r2": "; ".join(f"{row.method}: RMSE {row.rmse:.6f}, R-squared {row.r2:.6f}" for row in val.itertuples()),
        "target": "; ".join(f"{row.model}: {row.actual_improvement_pct:.2f}% (target achieved={row.target_met})" for row in target.itertuples()),
        "generalization": "; ".join(f"{row.method}: MAE gap {row.mae_gap:.4f}" for row in generalization.itertuples()),
        "runtime": "See runtime_comparison.csv; baseline durations were unavailable.",
        "actual_predicted": "initial_model_validation_predictions.csv contains actual and prediction columns for all six methods; inspect the full set including large errors.",
        "time": "Saved timestamps cover the first seven calendar days of validation; no missing hours were imputed.",
        "raw_clipped": "; ".join(f"{row.model}/{row.split}: {int(row.negative_prediction_count)} negatives ({row.negative_prediction_pct:.3f}%)" for row in clipping.itertuples()),
        "importance": "; ".join(f"{row.feature_name}: RF {row.random_forest_importance:.4f}; GB {row.gradient_boosting_importance:.4f}" for row in grouped.sort_values("random_forest_importance", ascending=False).head(5).itertuples()),
    }
    return pd.DataFrame([{"observation_id": f"MC-{i:02d}", "topic": title, "evidence": evidence[key], "evidence_source": "outputs/models/comparison/", "split": "validation/train as stated in evidence", "guiding_question": question, "interpretation_caution": "Evidence is descriptive; it does not establish causation, final model selection, or academic acceptance.", "student_observation": "", "student_review_status": "PENDING"} for i, (key, title, question) in enumerate(topics, 1)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Artifact-only model comparison for Step 6E")
    parser.add_argument("--run-comparison", action="store_true", help="Read saved artifacts and write comparison outputs")
    args = parser.parse_args()
    if not args.run_comparison:
        print("Step 6E comparison module ready. No artifacts were processed. Use --run-comparison to build the report.")
        return
    result = build_comparison()
    print("Step 6E artifact comparison complete.")
    print(result["ranking"][["method", "mae", "rmse", "r2"]].to_string(index=False))
    print(f"Wrote outputs to {OUTPUT.relative_to(ROOT)}; no model fit/predict was run and test was not evaluated.")


if __name__ == "__main__":
    main()
