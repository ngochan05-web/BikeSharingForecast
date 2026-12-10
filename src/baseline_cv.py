"""Retrospective temporal cross-validation for the three project baselines.

The research entrypoint reads only the outer-train rows, fits each baseline
once per fold, and scores observed fold-validation targets. Importing this
module never loads research data or fits an estimator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import GlobalMeanRegressor, HourlyMeanRegressor, HourWorkingdayMeanRegressor
from src.metrics import calculate_mae_improvement, calculate_regression_metrics


ROOT = Path(__file__).resolve().parents[1]
CV_DIR = ROOT / "outputs" / "cross_validation"
OUT_DIR = CV_DIR / "baselines"
FIGURE_DIR = OUT_DIR / "figures"
TRAIN_DATA_PATH = ROOT / "data" / "processed" / "hour_cleaned.csv"
BASELINE_METHODS = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
}
HOUR_VALUES = range(24)


def _strict_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"JSON constant không hợp lệ: {value}")),
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _finite_nonnegative_target(values: Any, name: str) -> pd.Series:
    result = pd.Series(values, copy=True, dtype=float)
    if result.empty or not np.isfinite(result.to_numpy()).all() or (result < 0).any():
        raise ValueError(f"{name} phải không rỗng, hữu hạn và không âm.")
    return result


def _new_estimators() -> dict[str, Any]:
    return {
        "global_mean": GlobalMeanRegressor(),
        "hourly_mean": HourlyMeanRegressor(),
        "hour_workingday_mean": HourWorkingdayMeanRegressor(),
    }


def evaluate_baseline_fold(
    fold_id: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    fold_metadata: dict[str, Any],
    fit_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Fit three fresh baselines on one fold and evaluate observed validation rows."""
    required = ["hr", "workingday"]
    if list(X_train.columns) != required or list(X_validation.columns) != required:
        raise ValueError("Baseline CV input must contain only hr and workingday, in that order.")
    if X_train.empty or X_validation.empty:
        raise ValueError("Fold train and validation must both be nonempty.")
    if not X_train.index.is_unique or not X_validation.index.is_unique:
        raise ValueError("Fold timestamps must be unique.")
    if not X_train.index.equals(y_train.index) or not X_validation.index.equals(y_validation.index):
        raise ValueError("X/y index alignment failed within fold.")
    if X_train.index.max() >= X_validation.index.min():
        raise ValueError("Fold train must end before validation begins.")
    train_y = _finite_nonnegative_target(y_train, "y_train")
    valid_y = _finite_nonnegative_target(y_validation, "y_validation")
    results: dict[str, Any] = {"estimators": {}, "metric_rows": [], "oof_frames": [], "fallback_rows": []}

    for method, estimator in _new_estimators().items():
        # Each instance is new for this fold; validation targets are not passed to fit.
        estimator.fit(X_train.copy(deep=True), train_y.copy(deep=True))
        if fit_callback is not None:
            fit_callback(fold_id, method)
        prediction = np.asarray(estimator.predict(X_validation.copy(deep=True)), dtype=float)
        if prediction.ndim != 1 or len(prediction) != len(X_validation):
            raise ValueError(f"{method}/{fold_id}: prediction shape mismatch.")
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError(f"{method}/{fold_id}: baseline predictions must be finite and nonnegative.")
        pred_series = pd.Series(prediction.copy(), index=X_validation.index, name="prediction")
        actual_series = pd.Series(valid_y.to_numpy(copy=True), index=y_validation.index, name="actual")
        metrics = calculate_regression_metrics(actual_series, pred_series)
        fallback_rows = _fallback_diagnostics(method, fold_id, estimator, X_validation)
        source_by_timestamp = _prediction_sources(method, estimator, X_validation)
        oof = pd.DataFrame({
            "method": method,
            "fold_id": fold_id,
            "timestamp": X_validation.index,
            "forecast_origin": X_validation.index.normalize(),
            "forecast_hour_index": X_validation.index.hour.astype(int),
            "actual": actual_series.to_numpy(),
            "prediction": pred_series.to_numpy(),
            "residual": actual_series.to_numpy() - pred_series.to_numpy(),
            "absolute_error": np.abs(actual_series.to_numpy() - pred_series.to_numpy()),
            "squared_error": np.square(actual_series.to_numpy() - pred_series.to_numpy()),
            "prediction_source": source_by_timestamp,
        })
        row = {
            "method": method,
            "fold_id": fold_id,
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "train_start": _timestamp_string(fold_metadata["train_start"]),
            "train_end": _timestamp_string(fold_metadata["train_end"]),
            "validation_start": _timestamp_string(fold_metadata["validation_start"]),
            "validation_end": _timestamp_string(fold_metadata["validation_end"]),
            **metrics,
            "r2_defined": metrics["r2"] is not None,
            "r2_undefined_reason": "" if metrics["r2"] is not None else metrics["r2_status"],
            "prediction_policy": "unclipped baseline mean; verified nonnegative; no rounding",
            "evaluation_scope": "observed fold-validation rows; retrospective",
        }
        results["metric_rows"].append(row)
        results["oof_frames"].append(oof)
        results["fallback_rows"].append(fallback_rows)
        results["estimators"][method] = estimator
    return results


def _timestamp_string(value: Any) -> str:
    return pd.Timestamp(value).isoformat(sep=" ")


def _fallback_diagnostics(method: str, fold_id: str, estimator: Any, X: pd.DataFrame) -> dict[str, Any]:
    n_rows = len(X)
    if method == "global_mean":
        global_fallback = hourly_fallback = 0
        direct = n_rows
    elif method == "hourly_mean":
        global_fallback = int(estimator.count_fallbacks(X))
        hourly_fallback = 0
        direct = n_rows - global_fallback
    else:
        levels = [estimator.fallback_level(int(hour), int(day)) for hour, day in zip(X["hr"], X["workingday"], strict=True)]
        hourly_fallback = levels.count("hourly_mean")
        global_fallback = levels.count("global_mean")
        direct = levels.count("none")
    fallback = hourly_fallback + global_fallback
    return {
        "method": method,
        "fold_id": fold_id,
        "validation_rows": int(n_rows),
        "direct_prediction_count": int(direct),
        "hourly_fallback_count": int(hourly_fallback),
        "global_fallback_count": int(global_fallback),
        "fallback_count": int(fallback),
        "fallback_pct": float(fallback / n_rows * 100.0),
    }


def _prediction_sources(method: str, estimator: Any, X: pd.DataFrame) -> list[str]:
    if method == "global_mean":
        return ["global_mean_definition"] * len(X)
    if method == "hourly_mean":
        return ["fallback_global_mean" if int(h) not in estimator.hour_mean_ else "hourly_profile" for h in X["hr"]]
    sources = []
    for hour, workingday in zip(X["hr"], X["workingday"], strict=True):
        level = estimator.fallback_level(int(hour), int(workingday))
        sources.append({"none": "hour_workingday_profile", "hourly_mean": "fallback_hourly_mean", "global_mean": "fallback_global_mean"}[level])
    return sources


def _load_train_only() -> tuple[pd.DataFrame, dict[str, Any], str]:
    handoff = _strict_json(CV_DIR / "step7b_handoff_confirmed.json")
    contract = _strict_json(CV_DIR / "temporal_cv_contract_confirmed.json")
    confirmation = _strict_json(CV_DIR / "cv_policy_confirmation.json")
    scope = _strict_json(ROOT / "outputs" / "eda" / "eda_scope.json")
    checks = pd.read_csv(CV_DIR / "temporal_cv_confirmation_checks.csv")
    membership = pd.read_csv(CV_DIR / "temporal_cv_membership.csv", parse_dates=["timestamp"])
    if handoff.get("ready_for_baseline_cv") is not True:
        raise RuntimeError("7A.1 handoff chưa cho phép Baseline CV.")
    if contract.get("gap_hours") != 0 or confirmation.get("label_availability_assumption", {}).get("gap_hours") != 0:
        raise RuntimeError("Gap contract không khớp xác nhận 7A.1.")
    required_check = checks.loc[checks["check_id"] == "7a1_test_isolation", "status"]
    if len(required_check) != 1 or required_check.iloc[0] != "PASS":
        raise RuntimeError("Kiểm tra cô lập test trong contract chưa PASS.")

    train_boundary = scope["boundaries"]["regions"]["train"]
    train_count = int(train_boundary["row_count"])
    # Read only the first outer-train rows and only the columns needed by baselines.
    data = pd.read_csv(
        TRAIN_DATA_PATH,
        nrows=train_count,
        usecols=["timestamp", "hr", "workingday", "cnt"],
        parse_dates=["timestamp"],
    )
    if len(data) != train_count:
        raise ValueError("Số dòng đã đọc không khớp outer-train.")
    data = data.set_index("timestamp")
    if not data.index.is_unique:
        raise ValueError("Outer-train timestamps must be unique.")
    if not data.index.is_monotonic_increasing:
        raise ValueError("Outer-train rows không tăng dần theo timestamp.")
    if data.index.min() != pd.Timestamp(train_boundary["start"]) or data.index.max() != pd.Timestamp(train_boundary["end"]):
        raise ValueError("Rows đầu/cuối đọc được không khớp outer-train boundary.")
    if data[["hr", "workingday"]].isna().any().any() or not data["hr"].between(0, 23).all() or not data["workingday"].isin([0, 1]).all():
        raise ValueError("Calendar inputs outer-train không hợp lệ.")
    if not np.isfinite(data["cnt"].to_numpy(dtype=float)).all() or (data["cnt"] < 0).any():
        raise ValueError("Train target phải hữu hạn và không âm.")
    fingerprint = hashlib.sha256(TRAIN_DATA_PATH.read_bytes()).hexdigest()
    if fingerprint != contract.get("dataset_fingerprint_sha256") or fingerprint != confirmation.get("dataset_fingerprint_sha256"):
        raise ValueError("Dataset fingerprint không khớp handoff 7A.1.")
    if set(membership["split_role"].unique()) != {"train", "validation"}:
        raise ValueError("Fold membership chứa split role không hợp lệ.")
    if membership["timestamp"].max() > data.index.max() or not set(membership["timestamp"]).issubset(set(data.index)):
        raise ValueError("Membership chứa timestamp ngoài outer-train hoặc không có trong train rows.")
    read_audit = {
        "rows_requested": train_count,
        "rows_read": int(len(data)),
        "columns_read": ["timestamp", "hr", "workingday", "cnt"],
        "read_start": _timestamp_string(data.index.min()),
        "read_end": _timestamp_string(data.index.max()),
        "outer_train_end": _timestamp_string(train_boundary["end"]),
        "validation_start": _timestamp_string(scope["boundaries"]["regions"]["validation"]["start"]),
    }
    return data, {"handoff": handoff, "contract": contract, "scope": scope, "membership": membership, "read_audit": read_audit}, fingerprint


def _fold_metadata(handoff: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = handoff.get("fold_boundaries")
    if not isinstance(metadata, list) or len(metadata) != 5:
        raise ValueError("Confirmed contract phải chứa năm fold boundaries.")
    return metadata


def _make_profiles(fold_results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global_rows: list[dict[str, Any]] = []
    hourly_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    for result in fold_results:
        fold = result["fold_id"]
        train_y = result["train_y"]
        global_mean = float(train_y.mean())
        global_rows.append({"fold_id": fold, "train_rows": len(train_y), "target_sum": float(train_y.sum()), "global_mean": global_mean})
        hourly = result["estimators"]["hourly_mean"]
        for hour in HOUR_VALUES:
            count = int(hourly.hour_count_.get(hour, 0))
            mean = hourly.hour_mean_.get(hour)
            hourly_rows.append({"fold_id": fold, "hr": hour, "train_count": count, "target_sum": float(mean * count) if count else 0.0, "hourly_mean": float(mean) if count else None, "observed_group": bool(count)})
        combined = result["estimators"]["hour_workingday_mean"]
        for hour in HOUR_VALUES:
            for workingday in (0, 1):
                key = (hour, workingday)
                count = int(combined.group_count_.get(key, 0))
                mean = combined.group_mean_.get(key)
                interaction_rows.append({"fold_id": fold, "hr": hour, "workingday": workingday, "train_count": count, "target_sum": float(mean * count) if count else 0.0, "group_mean": float(mean) if count else None, "observed_group": bool(count)})
    return pd.DataFrame(global_rows), pd.DataFrame(hourly_rows), pd.DataFrame(interaction_rows)


def _aggregate_metrics(fold_metrics: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method in BASELINE_METHODS:
        rows = fold_metrics.loc[fold_metrics["method"] == method]
        method_oof = oof.loc[oof["method"] == method].sort_values("timestamp")
        pooled = calculate_regression_metrics(method_oof["actual"], method_oof["prediction"])
        mae_values = rows["mae"].to_numpy(dtype=float)
        rmse_values = rows["rmse"].to_numpy(dtype=float)
        r2_values = rows["r2"].dropna().to_numpy(dtype=float)
        records.append({
            "method": method,
            "n_folds": int(len(rows)),
            "total_oof_samples": int(len(method_oof)),
            "mean_fold_mae": float(np.mean(mae_values)),
            "std_fold_mae": float(np.std(mae_values, ddof=0)),
            "min_fold_mae": float(np.min(mae_values)),
            "max_fold_mae": float(np.max(mae_values)),
            "mean_fold_rmse": float(np.mean(rmse_values)),
            "std_fold_rmse": float(np.std(rmse_values, ddof=0)),
            "mean_fold_r2": float(np.mean(r2_values)) if len(r2_values) else None,
            "std_fold_r2": float(np.std(r2_values, ddof=0)) if len(r2_values) else None,
            "defined_r2_folds": int(len(r2_values)),
            "undefined_r2_folds": int(len(rows) - len(r2_values)),
            "pooled_oof_mae": pooled["mae"],
            "pooled_oof_rmse": pooled["rmse"],
            "pooled_oof_r2": pooled["r2"],
            "pooled_oof_r2_status": pooled["r2_status"],
            "mean_mae_rank": 0,
            "evaluation_scope": "outer-train temporal folds; observed validation targets only",
        })
    summary = pd.DataFrame(records).sort_values("mean_fold_mae").reset_index(drop=True)
    summary["mean_mae_rank"] = np.arange(1, len(summary) + 1)
    return summary


def _improvement_table(fold_metrics: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("global_mean", "hourly_mean"),
        ("global_mean", "hour_workingday_mean"),
        ("hourly_mean", "hour_workingday_mean"),
    ]
    rows = []
    for reference, candidate in pairs:
        ref_summary = summary.set_index("method").loc[reference]
        candidate_summary = summary.set_index("method").loc[candidate]
        candidates = [("mean_fold", float(ref_summary["mean_fold_mae"]), float(candidate_summary["mean_fold_mae"]))]
        candidates.append(("pooled_oof", float(ref_summary["pooled_oof_mae"]), float(candidate_summary["pooled_oof_mae"])))
        for fold in sorted(fold_metrics["fold_id"].unique()):
            pair = fold_metrics.loc[fold_metrics["fold_id"] == fold].set_index("method")
            candidates.append((fold, float(pair.loc[reference, "mae"]), float(pair.loc[candidate, "mae"])))
        for aggregation, ref_mae, cand_mae in candidates:
            improvement = calculate_mae_improvement(ref_mae, cand_mae)
            rows.append({
                "reference_method": reference,
                "candidate_method": candidate,
                "aggregation_scope": aggregation,
                "reference_mae": ref_mae,
                "candidate_mae": cand_mae,
                "difference_candidate_minus_reference": cand_mae - ref_mae,
                "improvement_pct": improvement["improvement_pct"],
                "improvement_status": improvement["status"],
                "evaluation_scope": "outer-train temporal folds; retrospective",
            })
    return pd.DataFrame(rows)


def _integrity_checks(
    fingerprint: str,
    contract: dict[str, Any],
    fold_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    oof: pd.DataFrame,
    profiles: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    fit_count: int,
    read_audit: dict[str, Any],
) -> pd.DataFrame:
    global_profile, hourly_profile, interaction_profile = profiles
    check_specs = []
    check_specs.append(("dataset_fingerprint", fingerprint == contract["dataset_fingerprint_sha256"], f"sha256={fingerprint}"))
    check_specs.append(("five_folds_and_three_methods", len(fold_metrics) == 15 and set(fold_metrics.method) == set(BASELINE_METHODS), f"rows={len(fold_metrics)}"))
    check_specs.append(("fit_isolation", fit_count == 15, f"baseline_fit_operations={fit_count}"))
    expected_oof = int(fold_metrics[["fold_id", "validation_rows"]].drop_duplicates()["validation_rows"].sum() * len(BASELINE_METHODS))
    check_specs.append(("oof_count", len(oof) == expected_oof, f"oof_rows={len(oof)}; expected_from_fold_metadata={expected_oof}"))
    check_specs.append(("oof_key_unique", not oof.duplicated(["method", "timestamp"]).any(), "unique(method, timestamp)"))
    check_specs.append(("three_predictions_per_timestamp", bool((oof.groupby("timestamp").method.nunique() == 3).all()), "all observed outer-train validation timestamps have 3 methods"))
    formula_ok = bool(np.allclose(oof["residual"], oof["actual"] - oof["prediction"]) and np.allclose(oof["absolute_error"], np.abs(oof["residual"])) and np.allclose(oof["squared_error"], np.square(oof["residual"])))
    check_specs.append(("oof_error_formulas", formula_ok, "residual=actual-prediction; absolute/squared errors recomputed"))
    finite = bool(np.isfinite(oof[["actual", "prediction", "residual", "absolute_error", "squared_error"]].to_numpy(dtype=float)).all() and np.isfinite(fold_metrics[["mae", "rmse"]].to_numpy(dtype=float)).all())
    check_specs.append(("finite_metrics_and_predictions", finite, "all OOF values and MAE/RMSE finite"))
    nonnegative = bool((oof["prediction"] >= 0).all() and (oof["actual"] >= 0).all())
    check_specs.append(("nonnegative_no_clipping", nonnegative, "mean baselines produce nonnegative values; clipping not applied"))
    profile_ok = True
    for global_row in global_profile.to_dict(orient="records"):
        hourly = hourly_profile.loc[hourly_profile.fold_id == global_row["fold_id"]]
        grouped = interaction_profile.loc[interaction_profile.fold_id == global_row["fold_id"]]
        profile_ok &= int(hourly.train_count.sum()) == int(global_row["train_rows"])
        profile_ok &= int(grouped.train_count.sum()) == int(global_row["train_rows"])
        profile_ok &= np.isclose(float(hourly.train_count.mul(hourly.hourly_mean.fillna(0)).sum()), float(global_row["target_sum"]))
        profile_ok &= np.isclose(float(grouped.train_count.mul(grouped.group_mean.fillna(0)).sum()), float(global_row["target_sum"]))
        profile_ok &= np.isclose(float(global_row["target_sum"]) / int(global_row["train_rows"]), float(global_row["global_mean"]))
    check_specs.append(("fold_profile_weighted_means", bool(profile_ok), "group counts/sums reconcile to each fold train target"))
    metric_ok = True
    for (method, fold), rows in oof.groupby(["method", "fold_id"]):
        expected = calculate_regression_metrics(rows["actual"], rows["prediction"])
        actual = fold_metrics.loc[(fold_metrics.method == method) & (fold_metrics.fold_id == fold)].iloc[0]
        metric_ok &= np.isclose(expected["mae"], actual["mae"]) and np.isclose(expected["rmse"], actual["rmse"])
        if expected["r2"] is None:
            metric_ok &= pd.isna(actual["r2"])
        else:
            metric_ok &= np.isclose(expected["r2"], actual["r2"])
    check_specs.append(("metric_recomputation", bool(metric_ok), "fold metrics recomputed from saved OOF values"))
    check_specs.append(("pooled_sample_totals", bool((summary.total_oof_samples == oof.groupby("method").size().reindex(summary.method).to_numpy()).all()), "summary sample count equals saved OOF count"))
    train_only_read = (
        read_audit["rows_read"] == read_audit["rows_requested"]
        and read_audit["read_end"] == read_audit["outer_train_end"]
        and pd.Timestamp(read_audit["read_end"]) < pd.Timestamp(read_audit["validation_start"])
        and read_audit["columns_read"] == ["timestamp", "hr", "workingday", "cnt"]
    )
    check_specs.append(("outer_validation_and_test_isolation", train_only_read, f"read_audit={json.dumps(read_audit, allow_nan=False)}; nrows-limited train slice only"))
    return pd.DataFrame([
        {"check_id": key, "category": "technical_integrity", "check_name": key, "expected": "PASS", "actual": evidence, "status": "PASS" if ok else "FAIL", "evidence_source": "generated baseline CV artifacts / verified training slice", "notes": "" if ok else "Review and stop before handoff."}
        for key, ok, evidence in check_specs
    ])


def _reference_targets(summary: pd.DataFrame) -> pd.DataFrame:
    hourly = summary.set_index("method").loc["hourly_mean"]
    return pd.DataFrame([
        {"reference_method": "hourly_mean", "aggregation_scope": "mean_fold_mae", "reference_mae": hourly["mean_fold_mae"], "target_reduction_pct": 20.0, "target_mae": float(hourly["mean_fold_mae"]) * 0.8, "evaluation_scope": "outer-train temporal CV; future ML CV only"},
        {"reference_method": "hourly_mean", "aggregation_scope": "pooled_oof_mae", "reference_mae": hourly["pooled_oof_mae"], "target_reduction_pct": 20.0, "target_mae": float(hourly["pooled_oof_mae"]) * 0.8, "evaluation_scope": "outer-train temporal CV; future ML CV only"},
    ])


def _plot_baseline_cv(fold_metrics: pd.DataFrame, summary: pd.DataFrame, oof: pd.DataFrame, profiles: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], improvements: pd.DataFrame, reference_targets: pd.DataFrame) -> list[str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    navy, blue, orange = "#0B1F3A", "#2563EB", "#F97316"
    colors = {"global_mean": navy, "hourly_mean": blue, "hour_workingday_mean": orange}
    paths: list[str] = []

    fig, ax = plt.subplots(figsize=(9, 5))
    for method, group in fold_metrics.groupby("method", sort=False):
        group = group.sort_values("fold_id")
        ax.plot(group.fold_id, group.mae, marker="o", linewidth=2, color=colors[method], label=BASELINE_METHODS[method])
    ax.set(title="Baseline CV: MAE theo fold validation", ylabel="MAE (lượt thuê/giờ)", xlabel="Temporal fold")
    ax.grid(axis="y", alpha=.25); ax.legend()
    paths.append(_save_figure(fig, "01_baseline_cv_fold_mae.png"))

    ordered = summary.sort_values("mean_mae_rank")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ordered))
    ax.bar(x, ordered.mean_fold_mae, yerr=ordered.std_fold_mae, capsize=6, color=[colors[m] for m in ordered.method])
    for i, row in enumerate(ordered.itertuples()): ax.text(i, row.mean_fold_mae, f"{row.mean_fold_mae:.2f}", ha="center", va="bottom")
    ax.set_xticks(x, [BASELINE_METHODS[m] for m in ordered.method]); ax.set_ylabel("Mean fold MAE (lượt thuê/giờ)")
    ax.set_title("Mean fold MAE ± 1 population SD (không phải confidence interval)"); ax.grid(axis="y", alpha=.25)
    paths.append(_save_figure(fig, "02_baseline_cv_mean_mae.png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, group in fold_metrics.groupby("method", sort=False):
        group = group.sort_values("fold_id")
        axes[0].plot(group.fold_id, group.rmse, marker="o", color=colors[method], label=BASELINE_METHODS[method])
        axes[1].plot(group.fold_id, group.r2, marker="o", color=colors[method], label=BASELINE_METHODS[method])
    axes[0].set(title="RMSE", ylabel="RMSE (lượt thuê/giờ)"); axes[1].set(title="R²", ylabel="R² (không đơn vị)")
    for ax in axes: ax.set_xlabel("Temporal fold"); ax.grid(alpha=.25)
    axes[1].axhline(0, color="black", linewidth=.8); axes[1].legend()
    fig.suptitle("Baseline CV: RMSE và R² theo fold")
    paths.append(_save_figure(fig, "03_baseline_cv_rmse_r2.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    xx = np.arange(len(ordered)); width = .36
    ax.bar(xx-width/2, ordered.mean_fold_mae, width, color=blue, label="Mean fold MAE")
    ax.bar(xx+width/2, ordered.pooled_oof_mae, width, color=orange, label="Pooled OOF MAE")
    ax.set_xticks(xx, [BASELINE_METHODS[m] for m in ordered.method]); ax.set_ylabel("MAE (lượt thuê/giờ)")
    ax.set_title("Mean fold và pooled OOF MAE"); ax.legend(); ax.grid(axis="y", alpha=.25)
    paths.append(_save_figure(fig, "04_baseline_cv_mean_vs_pooled_mae.png"))

    _, hourly_profile, _ = profiles
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True)
    for index, ax in enumerate(axes.flat):
        if index >= 5: ax.axis("off"); continue
        fold = f"fold_{index+1}"
        line = hourly_profile.loc[hourly_profile.fold_id == fold].sort_values("hr")
        ax.plot(line.hr, line.hourly_mean, marker="o", markersize=3, color=blue)
        ax.set_title(f"{fold}: hourly profile từ fold train"); ax.grid(alpha=.2)
        ax.set_xticks(range(0,24,3))
    axes[-1,0].set_xlabel("Giờ trong ngày"); axes[0,0].set_ylabel("Mean cnt (lượt thuê/giờ)")
    fig.suptitle("Hourly Mean profile được fit riêng theo từng fold-train")
    paths.append(_save_figure(fig, "05_baseline_cv_hourly_profiles.png"))

    fold1 = oof.loc[oof.fold_id == "fold_1"].copy()
    start = pd.Timestamp(fold1.timestamp.min()).normalize()
    calendar = pd.date_range(start, start + pd.Timedelta(days=6, hours=23), freq="h")
    fig, ax = plt.subplots(figsize=(13, 5))
    for method, group in fold1.groupby("method", sort=False):
        series = group.set_index("timestamp")["prediction"].reindex(calendar)
        ax.plot(calendar, series, linewidth=1.2, label=BASELINE_METHODS[method], color=colors[method])
    actual = fold1.drop_duplicates("timestamp").set_index("timestamp")["actual"].reindex(calendar)
    ax.plot(calendar, actual, color="#15803D", linewidth=1.5, alpha=.9, label="Actual")
    ax.set(title="Fold 1 — 7 ngày đầu (chỉ timestamp có actual; khoảng thiếu để trống)", ylabel="Lượt thuê/giờ", xlabel="Timestamp")
    ax.grid(alpha=.2); ax.legend(ncol=2); fig.autofmt_xdate()
    paths.append(_save_figure(fig, "06_baseline_cv_oof_first_week.png"))

    mean_improvements = improvements.loc[improvements.aggregation_scope == "mean_fold"]
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{BASELINE_METHODS[r.candidate_method]}\nvs {BASELINE_METHODS[r.reference_method]}" for r in mean_improvements.itertuples()]
    values = mean_improvements.improvement_pct.to_numpy(dtype=float)
    bars = ax.bar(np.arange(len(values)), values, color=["#15803D" if value >= 0 else orange for value in values])
    ax.axhline(0, color="black", linewidth=.8)
    for bar, value in zip(bars, values, strict=True): ax.text(bar.get_x()+bar.get_width()/2, value, f"{value:.2f}%", ha="center", va="bottom" if value>=0 else "top")
    ax.set_xticks(np.arange(len(labels)), labels); ax.set_ylabel("MAE improvement (%)")
    ax.set_title("Mean fold MAE improvement; giá trị âm được giữ nguyên"); ax.grid(axis="y", alpha=.25)
    paths.append(_save_figure(fig, "07_baseline_cv_improvements.png"))

    targets = reference_targets.set_index("aggregation_scope")
    vals = [float(targets.loc["mean_fold_mae", "reference_mae"]), float(targets.loc["mean_fold_mae", "target_mae"])]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["Hourly Mean", "Ngưỡng −20% cho ML CV"], vals, color=[blue, orange])
    for bar, value in zip(bars, vals, strict=True): ax.text(bar.get_x()+bar.get_width()/2, value, f"{value:.2f}", ha="center", va="bottom")
    ax.set_ylabel("Mean fold MAE (lượt thuê/giờ)"); ax.set_title("Mốc tham chiếu CV cho thí nghiệm ML tiếp theo")
    ax.grid(axis="y", alpha=.25)
    paths.append(_save_figure(fig, "08_baseline_cv_reference_targets.png"))
    return paths


def _save_figure(fig: plt.Figure, filename: str) -> str:
    fig.tight_layout()
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def _observations(summary: pd.DataFrame, improvements: pd.DataFrame, fallback: pd.DataFrame, existing_path: Path) -> pd.DataFrame:
    ranked = summary.sort_values("mean_mae_rank")
    fold_mae = summary.set_index("method")["mean_fold_mae"].to_dict()
    best = ranked.iloc[0]
    topics = [
        ("Global Mean qua folds", f"mean_fold_mae={fold_mae['global_mean']:.12g}; pooled_oof_mae={float(summary.set_index('method').loc['global_mean','pooled_oof_mae']):.12g}", "Global Mean thay đổi thế nào giữa các giai đoạn?"),
        ("Hourly Mean", f"mean_fold_mae={fold_mae['hourly_mean']:.12g}; rank={int(summary.set_index('method').loc['hourly_mean','mean_mae_rank'])}", "Hourly profile có ổn định giữa các fold không?"),
        ("Hour × Workingday Mean", f"mean_fold_mae={fold_mae['hour_workingday_mean']:.12g}; rank={int(summary.set_index('method').loc['hour_workingday_mean','mean_mae_rank'])}", "Phân nhóm theo workingday có ích ra sao qua thời gian?"),
        ("Baseline xếp hạng", f"lowest mean fold MAE method={best['method']}; mae={best['mean_fold_mae']:.12g}", "Kết quả này có đủ để chọn baseline tham chiếu không?"),
        ("Biến động MAE", f"fold MAE ranges: {json.dumps({k: [float(v.min()),float(v.max())] for k,v in summary.groupby('method').mean_fold_mae},allow_nan=False)}", "Những giai đoạn nào cần được giải thích thêm?"),
        ("RMSE", f"mean fold RMSE: {json.dumps(summary.set_index('method').mean_fold_rmse.to_dict(),allow_nan=False)}", "RMSE thay đổi tương đối với MAE thế nào?"),
        ("R²", f"mean fold R2: {json.dumps(summary.set_index('method').mean_fold_r2.to_dict(),allow_nan=False)}", "R² phản ánh điều gì và có giới hạn nào?"),
        ("Mean fold và pooled OOF", f"MAE pairs: {json.dumps({r.method:[float(r.mean_fold_mae),float(r.pooled_oof_mae)] for r in summary.itertuples()},allow_nan=False)}", "Vì sao hai cách tổng hợp có thể khác nhau?"),
        ("Độ biến động giữa folds", f"population SD MAE: {json.dumps(summary.set_index('method').std_fold_mae.to_dict(),allow_nan=False)}", "Độ lệch chuẩn mô tả gì, và không mô tả gì?"),
        ("Hourly profiles", "Five fold-specific profiles are stored; each profile uses only its fold-train targets.", "Hourly mean thay đổi theo thời gian thế nào?"),
        ("Fallback behavior", f"fallback counts by method: {json.dumps({m:int(g.fallback_count.sum()) for m,g in fallback.groupby('method')},allow_nan=False)}", "Fallback có ảnh hưởng cách đọc so sánh không?"),
        ("Mốc ML CV", f"Hourly Mean mean-fold target={float(summary.set_index('method').loc['hourly_mean','mean_fold_mae'])*.8:.12g}; pooled target={float(summary.set_index('method').loc['hourly_mean','pooled_oof_mae'])*.8:.12g}", "Mốc nào được dùng khi so sánh ML CV và vì sao?"),
    ]
    rows = []
    for index, (topic, evidence, question) in enumerate(topics, 1):
        rows.append({"observation_id": f"BCV-{index:02d}", "topic": topic, "evidence_file": "baseline_cv_summary_metrics.csv; baseline_cv_fold_metrics.csv; baseline_cv_fallback_diagnostics.csv", "verified_evidence": evidence, "guiding_question": question, "limitation": "Kết quả hồi cứu trên outer-train; không phải forecast validation/test và không tự chọn mô hình.", "student_observation": "", "student_review_status": "PENDING"})
    generated = pd.DataFrame(rows)
    if existing_path.exists():
        old = pd.read_csv(existing_path, keep_default_na=False)
        if {"observation_id", "student_observation", "student_review_status", "verified_evidence"}.issubset(old.columns):
            old_map = old.set_index("observation_id")
            for idx, row in generated.iterrows():
                oid = row["observation_id"]
                if oid in old_map.index:
                    generated.at[idx, "student_observation"] = old_map.at[oid, "student_observation"]
                    previous_status = old_map.at[oid, "student_review_status"]
                    generated.at[idx, "student_review_status"] = previous_status or "PENDING"
                    if old_map.at[oid, "verified_evidence"] != row["verified_evidence"] and generated.at[idx, "student_observation"]:
                        generated.at[idx, "student_review_status"] = "REVIEW_REQUIRED"
    return generated


def run_baseline_cv() -> dict[str, Any]:
    """Run five-fold baseline CV on outer-train only and write artifacts."""
    started = time.perf_counter()
    data, context, fingerprint = _load_train_only()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    execution_log_path = OUT_DIR / "baseline_cv_execution_log.json"
    if execution_log_path.exists():
        execution_log = _strict_json(execution_log_path)
    else:
        execution_log = {"scope": "Execution attempts for Step 7B; fit counts include failed runs.", "attempts": []}
    for prior in execution_log["attempts"]:
        if prior.get("status") == "running":
            prior["status"] = "failed_unhandled_exception"
            prior["failure"] = "A previous process ended before recording a completion status."
    attempt = {"attempt": len(execution_log["attempts"]) + 1, "status": "running", "fit_operations": 0, "failure": None}
    execution_log["attempts"].append(attempt)
    _write_json(execution_log_path, execution_log)

    def record_fit(fold_id: str, method: str) -> None:
        attempt["fit_operations"] += 1
        attempt.setdefault("fit_events", []).append({"fold_id": fold_id, "method": method})
        _write_json(execution_log_path, execution_log)

    contract, membership = context["contract"], context["membership"]
    folds = _fold_metadata(context["handoff"])
    train_frame = data[["hr", "workingday", "cnt"]]
    fold_results: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    fallback_rows: list[dict[str, Any]] = []
    fit_count = 0
    for fold in folds:
        fold_id = fold["fold_id"]
        fold_membership = membership.loc[membership["fold_id"] == fold_id]
        train_times = pd.DatetimeIndex(fold_membership.loc[fold_membership.split_role == "train", "timestamp"])
        validation_times = pd.DatetimeIndex(fold_membership.loc[fold_membership.split_role == "validation", "timestamp"])
        if len(train_times) != int(fold["train_rows"]) or len(validation_times) != int(fold["validation_rows"]):
            raise ValueError(f"{fold_id}: membership row count does not match confirmed handoff.")
        expected_bounds = {
            "train_start": pd.Timestamp(fold["train_start"]), "train_end": pd.Timestamp(fold["train_end"]),
            "validation_start": pd.Timestamp(fold["validation_start"]), "validation_end": pd.Timestamp(fold["validation_end"]),
        }
        if (train_times.min(), train_times.max(), validation_times.min(), validation_times.max()) != tuple(expected_bounds.values()):
            raise ValueError(f"{fold_id}: membership timestamps do not match confirmed boundaries.")
        observed_gap = int((validation_times.min() - train_times.max()) / pd.Timedelta(hours=1)) - 1
        if observed_gap != int(fold["gap_hours"]) or observed_gap != 0:
            raise ValueError(f"{fold_id}: timestamp gap does not match confirmed gap=0.")
        train_rows = train_frame.loc[train_times]
        validation_rows = train_frame.loc[validation_times]
        X_train, y_train = train_rows[["hr", "workingday"]].copy(), train_rows["cnt"].copy()
        X_validation, y_validation = validation_rows[["hr", "workingday"]].copy(), validation_rows["cnt"].copy()
        result = evaluate_baseline_fold(fold_id, X_train, y_train, X_validation, y_validation, fold, fit_callback=record_fit)
        result["fold_id"] = fold_id
        fit_count += len(result["estimators"])
        result["train_y"] = y_train
        fold_results.append(result)
        metric_rows.extend(result["metric_rows"])
        oof_frames.extend(result["oof_frames"])
        fallback_rows.extend(result["fallback_rows"])

    fold_metrics = pd.DataFrame(metric_rows).sort_values(["method", "fold_id"]).reset_index(drop=True)
    oof = pd.concat(oof_frames, ignore_index=True).sort_values(["method", "timestamp"]).reset_index(drop=True)
    fallback = pd.DataFrame(fallback_rows).sort_values(["method", "fold_id"]).reset_index(drop=True)
    summary = _aggregate_metrics(fold_metrics, oof)
    improvements = _improvement_table(fold_metrics, summary)
    profiles = _make_profiles(fold_results)
    global_profile, hourly_profile, interaction_profile = profiles
    reference_targets = _reference_targets(summary)
    integrity = _integrity_checks(fingerprint, contract, fold_metrics, summary, oof, profiles, fit_count, context["read_audit"])
    if (integrity["status"] != "PASS").any():
        raise RuntimeError("Baseline CV integrity check failed; reporting artifacts were not written.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = _plot_baseline_cv(fold_metrics, summary, oof, profiles, improvements, reference_targets)
    observation_path = OUT_DIR / "baseline_cv_observations.csv"
    observations = _observations(summary, improvements, fallback, observation_path)
    artifacts = {
        "baseline_cv_fold_metrics.csv": fold_metrics,
        "baseline_cv_summary_metrics.csv": summary,
        "baseline_cv_oof_predictions.csv": oof,
        "baseline_cv_global_mean_profile.csv": global_profile,
        "baseline_cv_hourly_mean_profile.csv": hourly_profile,
        "baseline_cv_hour_workingday_profile.csv": interaction_profile,
        "baseline_cv_fallback_diagnostics.csv": fallback,
        "baseline_cv_improvements.csv": improvements,
        "baseline_cv_reference_targets.csv": reference_targets,
        "baseline_cv_integrity_checks.csv": integrity,
        "baseline_cv_observations.csv": observations,
    }
    for filename, frame in artifacts.items():
        frame.to_csv(OUT_DIR / filename, index=False, encoding="utf-8")

    report = {
        "model_name": "Three simple baselines",
        "dataset_fingerprint_sha256": fingerprint,
        "contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "evaluation_mode": "retrospective",
        "outer_train_only": True,
        "outer_train_rows_read": int(len(data)),
        "train_only_read_audit": context["read_audit"],
        "outer_validation_or_test_targets_loaded": False,
        "feature_columns_used": ["hr", "workingday"],
        "fold_boundaries": [{k: fold[k] for k in ("fold_id", "train_start", "train_end", "train_rows", "validation_start", "validation_end", "validation_rows", "gap_hours")} for fold in folds],
        "baseline_configurations": {method: {"class": type(_new_estimators()[method]).__name__, "fit_scope": "fold_train_only"} for method in BASELINE_METHODS},
        "fit_operations": int(fit_count),
        "expected_fit_operations": 15,
        "fold_metrics": fold_metrics.to_dict(orient="records"),
        "summary_metrics": summary.to_dict(orient="records"),
        "improvements": improvements.to_dict(orient="records"),
        "reference_targets": reference_targets.to_dict(orient="records"),
        "fallback_diagnostics": fallback.to_dict(orient="records"),
        "integrity_checks": integrity.to_dict(orient="records"),
        "artifact_references": [f"outputs/cross_validation/baselines/{name}" for name in artifacts] + figures + ["outputs/cross_validation/baselines/baseline_cv_execution_log.json", "outputs/cross_validation/baselines/baseline_cv_report.json"],
        "figure_inventory": figures,
        "forecast_origin": "00:00 daily; validation rows are scored only where actual targets are observed; no model re-fit/update within fold.",
        "weather_limitation": "Baselines use calendar fields only. Historical observed weather is not used or claimed as forecast weather.",
        "known_limitations": ["Retrospective outer-train fold scores are not operational 24-hour forecast validation.", "29 missing timestamps are not imputed or scored.", "No ML CV, outer validation evaluation, test evaluation, tuning or final model selection was performed."],
        "pending_items": ["Student interpretation and academic review remain group-owned.", "Operational weather source remains unverified for future model CV."],
        "baseline_cv_completed": True,
        "ml_cv_completed": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "final_model_selected": False,
        "academic_acceptance": False,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    attempt["status"] = "completed"
    attempt["failure"] = None
    execution_log["cumulative_fit_operations"] = int(sum(int(run.get("fit_operations", 0)) for run in execution_log["attempts"]))
    _write_json(execution_log_path, execution_log)
    report["successful_run_fit_operations"] = int(fit_count)
    report["fit_operations"] = int(execution_log["cumulative_fit_operations"])
    report["execution_attempts"] = execution_log["attempts"]
    _write_json(OUT_DIR / "baseline_cv_report.json", report)
    handoff = {
        "step7c_handoff": True,
        "dataset_fingerprint_sha256": fingerprint,
        "confirmed_cv_contract": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
        "fold_membership": "outputs/cross_validation/temporal_cv_membership.csv",
        "baseline_cv_summary": "outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv",
        "hourly_mean_reference": summary.set_index("method").loc["hourly_mean"].to_dict(),
        "reference_targets": "outputs/cross_validation/baselines/baseline_cv_reference_targets.csv",
        "feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "preprocessing_fit_per_fold_requirement": "Fresh model Pipeline/preprocessor per fold; fit only on fold-train; transform validation only.",
        "weather_limitation": "Historical weather observations are not forecast/scenario weather; operational model CV readiness remains false.",
        "baseline_cv_completed": True,
        "ml_cv_completed": False,
        "ready_for_baseline_cv": False,
        "ready_for_ml_cv": False,
        "tuning_completed": False,
        "test_evaluated": False,
        "final_model_selected": False,
        "academic_acceptance": False,
    }
    _write_json(OUT_DIR / "step7c_handoff.json", handoff)
    return {"report": report, "handoff": handoff, "fold_metrics": fold_metrics, "summary": summary, "oof": oof, "fallback": fallback, "integrity": integrity, "figures": figures}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline Temporal CV (research run is explicit).")
    parser.add_argument("--run-cv", action="store_true", help="Run the five-fold baseline CV on outer-train only.")
    args = parser.parse_args(argv)
    if not args.run_cv:
        print("Baseline CV module ready. Use --run-cv to run retrospective outer-train CV; no fit was performed.")
        return 0
    result = run_baseline_cv()
    print(f"Baseline CV completed: {result['report']['fit_operations']} fit operations; {len(result['oof'])} OOF rows.")
    print(result["summary"][["method", "mean_fold_mae", "std_fold_mae", "pooled_oof_mae", "mean_mae_rank"]].to_string(index=False))
    print(f"Integrity checks: {result['integrity']['status'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI guard
    raise SystemExit(main())
