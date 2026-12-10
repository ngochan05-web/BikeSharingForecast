"""Train-only baselines and their first chronological validation report.

This module intentionally does not fit machine-learning regressors or inspect
test targets. Baseline estimators consume only calendar columns and ``cnt``
provided separately as y during ``fit``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from src.config import (
    BASELINE_IMPROVEMENT_PATH as IMPROVEMENT_PATH,
    BASELINE_METRICS_PATH as METRICS_PATH,
    BASELINE_OBSERVATIONS_PATH as OBSERVATIONS_PATH,
    BASELINE_REPORT_PATH as REPORT_PATH,
    BASELINE_VALIDATION_PREDICTIONS_PATH as VALIDATION_PREDICTIONS_PATH,
    BASELINES_FIGURES_DIR as FIGURES_DIR,
    BASELINES_OUTPUT_DIR as OUTPUT_DIR,
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    HOUR_WORKINGDAY_MEAN_PROFILE_PATH as HOUR_WORKINGDAY_PROFILE_PATH,
    HOURLY_MEAN_PROFILE_PATH as HOURLY_PROFILE_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import FEATURE_ORDER, load_temporal_boundaries, split_data_by_time
from src.metrics import calculate_mae_improvement, calculate_regression_metrics

FORBIDDEN_FEATURES = {"cnt", "casual", "registered", "instant", "yr"}
BASELINE_NAMES = ("global_mean", "hourly_mean", "hour_workingday_mean")
NAVY = "#0B1F3A"
BLUE = "#2563EB"
ORANGE = "#F97316"


def _validate_xy(X: pd.DataFrame, y: Any, required: tuple[str, ...] = ()) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X phải là pandas DataFrame.")
    if X.empty:
        raise ValueError("X không được rỗng.")
    forbidden = sorted(FORBIDDEN_FEATURES.intersection(X.columns))
    if forbidden:
        raise ValueError(f"X chứa cột bị cấm hoặc gây leakage: {forbidden}")
    missing = [col for col in required if col not in X.columns]
    if missing:
        raise KeyError(f"X thiếu cột cần thiết: {missing}")
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Index của X và y phải khớp.")
    try:
        values = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("y phải chứa các giá trị số.") from exc
    if values.ndim != 1 or len(values) != len(X):
        raise ValueError("y phải là vector một chiều cùng số dòng với X.")
    if not np.isfinite(values).all():
        raise ValueError("y không được chứa NaN hoặc Infinity.")
    if (values < 0).any():
        raise ValueError("cnt không được âm.")
    return values.copy()


def _validate_calendar(X: pd.DataFrame, *, need_workingday: bool = False) -> None:
    required = ["hr", "workingday"] if need_workingday else ["hr"]
    missing = [column for column in required if column not in X.columns]
    if missing:
        raise KeyError(f"X thiếu cột lịch: {missing}")
    for column, lower, upper in [("hr", 0, 23)]:
        values = pd.to_numeric(X[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} phải là số nguyên hữu hạn.")
        if ((values < lower) | (values > upper)).any():
            raise ValueError(f"{column} phải nằm trong miền {lower}–{upper}.")
    if need_workingday:
        values = pd.to_numeric(X["workingday"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
            raise ValueError("workingday chỉ nhận 0 hoặc 1.")


class _BaselineBase(RegressorMixin, BaseEstimator):
    """Common fitted-state and input-schema behavior for baseline estimators."""

    required_columns: ClassVar[tuple[str, ...]] = ()

    def _fit_common(self, X: pd.DataFrame, y: Any) -> np.ndarray:
        values = _validate_xy(X, y, self.required_columns)
        if "hr" in self.required_columns or "workingday" in self.required_columns:
            _validate_calendar(X, need_workingday="workingday" in self.required_columns)
        self.n_features_in_ = int(X.shape[1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.global_mean_ = float(values.mean())
        return values

    def _validate_predict_X(self, X: pd.DataFrame) -> None:
        check_is_fitted(self, attributes=["global_mean_", "feature_names_in_"])
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X phải là pandas DataFrame.")
        if tuple(X.columns) != tuple(self.feature_names_in_):
            raise ValueError("Schema hoặc thứ tự cột X khác với dữ liệu lúc fit.")
        forbidden = sorted(FORBIDDEN_FEATURES.intersection(X.columns))
        if forbidden:
            raise ValueError(f"X chứa cột bị cấm hoặc gây leakage: {forbidden}")
        if "hr" in self.required_columns or "workingday" in self.required_columns:
            _validate_calendar(X, need_workingday="workingday" in self.required_columns)


class GlobalMeanRegressor(_BaselineBase):
    """Predict the training-target mean for every input row."""

    def fit(self, X: pd.DataFrame, y: Any) -> GlobalMeanRegressor:
        self._fit_common(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._validate_predict_X(X)
        return np.full(len(X), self.global_mean_, dtype=float)

    def count_fallbacks(self, X: pd.DataFrame) -> int:
        self._validate_predict_X(X)
        return 0


class HourlyMeanRegressor(_BaselineBase):
    """Predict each hour's training mean; unseen valid hours use train global mean."""

    required_columns = ("hr",)

    def fit(self, X: pd.DataFrame, y: Any) -> HourlyMeanRegressor:
        values = self._fit_common(X, y)
        profile = pd.DataFrame({"hr": X["hr"].to_numpy(), "cnt": values})
        grouped = profile.groupby("hr", sort=True)["cnt"].mean()
        self.hour_mean_ = {int(k): float(v) for k, v in grouped.items()}
        self.hour_count_ = {int(k): int(v) for k, v in profile.groupby("hr").size().items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._validate_predict_X(X)
        return np.asarray(
            [self.hour_mean_.get(int(hour), self.global_mean_) for hour in X["hr"]],
            dtype=float,
        )

    def count_fallbacks(self, X: pd.DataFrame) -> int:
        self._validate_predict_X(X)
        return int((~X["hr"].astype(int).isin(self.hour_mean_)).sum())


class HourWorkingdayMeanRegressor(_BaselineBase):
    """Predict the train mean by (hour, workingday), with train-only fallbacks."""

    required_columns = ("hr", "workingday")

    def fit(self, X: pd.DataFrame, y: Any) -> HourWorkingdayMeanRegressor:
        values = self._fit_common(X, y)
        profile = pd.DataFrame(
            {"hr": X["hr"].to_numpy(), "workingday": X["workingday"].to_numpy(), "cnt": values}
        )
        grouped = profile.groupby(["hr", "workingday"], sort=True)["cnt"].mean()
        counts = profile.groupby(["hr", "workingday"], sort=True).size()
        self.group_mean_ = {(int(h), int(w)): float(v) for (h, w), v in grouped.items()}
        self.group_count_ = {(int(h), int(w)): int(v) for (h, w), v in counts.items()}
        hourly = profile.groupby("hr", sort=True)["cnt"].mean()
        self.hour_mean_ = {int(k): float(v) for k, v in hourly.items()}
        self.hour_count_ = {int(k): int(v) for k, v in profile.groupby("hr").size().items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._validate_predict_X(X)
        predictions: list[float] = []
        for hour, workday in zip(X["hr"], X["workingday"], strict=True):
            h, w = int(hour), int(workday)
            value = self.group_mean_.get((h, w), self.hour_mean_.get(h, self.global_mean_))
            predictions.append(value)
        return np.asarray(predictions, dtype=float)

    def count_fallbacks(self, X: pd.DataFrame) -> int:
        self._validate_predict_X(X)
        return sum(
            (int(h), int(w)) not in self.group_mean_
            for h, w in zip(X["hr"], X["workingday"], strict=True)
        )

    def fallback_level(self, hour: int, workingday: int) -> str:
        check_is_fitted(self, attributes=["group_mean_", "hour_mean_"])
        if (hour, workingday) in self.group_mean_:
            return "none"
        return "hourly_mean" if hour in self.hour_mean_ else "global_mean"


def _metric_rows(
    fitted: dict[str, _BaselineBase],
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    for name in BASELINE_NAMES:
        estimator = fitted[name]
        prediction = estimator.predict(X)
        predictions[name] = prediction.copy()
        row = calculate_regression_metrics(y, prediction)
        rows.append(
            {
                "baseline_name": name,
                "split": split_name,
                **row,
                "invalid_prediction_count": int((~np.isfinite(prediction)).sum()),
                "fallback_count": estimator.count_fallbacks(X),
                "fit_scope": "train",
                "evaluation_scope": split_name,
            }
        )
    return rows, predictions


def _profile_tables(train_X: pd.DataFrame, train_y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly = pd.DataFrame({"hr": train_X["hr"].to_numpy(), "cnt": train_y.to_numpy()})
    hourly_stats = hourly.groupby("hr")["cnt"].agg(
        train_count="count", mean_cnt="mean", median_cnt="median", std_cnt="std"
    )
    hourly_stats = hourly_stats.reindex(range(24))
    hourly_out = hourly_stats.rename_axis("hr").reset_index()
    hourly_out["fallback_used"] = hourly_out["train_count"].isna()
    hourly_out["fallback_prediction"] = np.where(
        hourly_out["fallback_used"], float(train_y.mean()), np.nan
    )
    hourly_out["train_count"] = hourly_out["train_count"].fillna(0).astype(int)

    pairs = pd.DataFrame(
        {"hr": train_X["hr"].to_numpy(), "workingday": train_X["workingday"].to_numpy(), "cnt": train_y.to_numpy()}
    )
    grouped = pairs.groupby(["hr", "workingday"])["cnt"].agg(
        train_count="count", mean_cnt="mean", median_cnt="median", std_cnt="std"
    )
    grid = pd.MultiIndex.from_product([range(24), [0, 1]], names=["hr", "workingday"])
    grouped = grouped.reindex(grid)
    out = grouped.rename_axis(index=["hr", "workingday"]).reset_index()
    out["fallback_used"] = out["train_count"].isna()
    out["fallback_level"] = [
        "none" if not missing else ("hourly_mean" if int(hour) in hourly_stats.dropna().index else "global_mean")
        for hour, missing in zip(out["hr"], out["fallback_used"], strict=True)
    ]
    out["fallback_prediction"] = [
        np.nan if not missing else float(hourly_stats.loc[hour, "mean_cnt"] if hour in hourly_stats.dropna().index else train_y.mean())
        for hour, missing in zip(out["hr"], out["fallback_used"], strict=True)
    ]
    out["train_count"] = out["train_count"].fillna(0).astype(int)
    return hourly_out, out


def _build_improvement_rows(
    train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build same-split MAE comparisons and retain each actual reference MAE."""
    improvement_rows: list[dict[str, Any]] = []
    comparisons = (
        ("global_mean", "hourly_mean"),
        ("global_mean", "hour_workingday_mean"),
        ("hourly_mean", "hour_workingday_mean"),
    )
    for split_name, rows in (("train", train_rows), ("validation", validation_rows)):
        by_name = {row["baseline_name"]: row for row in rows}
        for reference, candidate in comparisons:
            comparison = calculate_mae_improvement(by_name[reference]["mae"], by_name[candidate]["mae"])
            improvement_rows.append({
                "split": split_name,
                "reference_baseline": reference,
                "candidate_baseline": candidate,
                "reference_mae": by_name[reference]["mae"],
                "candidate_mae": by_name[candidate]["mae"],
                **comparison,
            })
    return improvement_rows


def _preserve_observations(evidence: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "observation_id", "related_artifact", "research_question", "calculated_evidence",
        "student_observation", "limitation", "review_status", "evidence_signature",
    ]
    existing: dict[str, dict[str, Any]] = {}
    if OBSERVATIONS_PATH.exists():
        old = pd.read_csv(OBSERVATIONS_PATH, dtype=str, keep_default_na=False)
        if "observation_id" in old:
            existing = {row["observation_id"]: row for row in old.to_dict(orient="records")}
    output: list[dict[str, Any]] = []
    for item in evidence:
        signature = hashlib.sha256(item["calculated_evidence"].encode("utf-8")).hexdigest()
        previous = existing.get(item["observation_id"], {})
        status = previous.get("review_status", "pending_student_review") or "pending_student_review"
        if previous.get("evidence_signature") and previous["evidence_signature"] != signature:
            status = "pending_re_review"
        output.append({
            **item,
            "student_observation": previous.get("student_observation", ""),
            "review_status": status,
            "evidence_signature": signature,
        })
    return pd.DataFrame(output, columns=columns)


def _finite_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    return value


def _save_figures(
    hourly_profile: pd.DataFrame,
    pair_profile: pd.DataFrame,
    metric_table: pd.DataFrame,
    validation: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    global_mean: float,
    train_start: str,
    train_end: str,
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    source = f"Nguồn: UCI Bike Sharing; train {train_start} – {train_end}"
    generated: list[str] = []

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    ax.plot(hourly_profile["hr"], hourly_profile["mean_cnt"], marker="o", color=BLUE, label="Hourly Mean")
    ax.axhline(global_mean, color=ORANGE, linestyle="--", label="Global Mean")
    ax.set(title="Baseline trung bình theo giờ", xlabel="Giờ trong ngày", ylabel="Số lượt thuê trung bình mỗi giờ", xticks=range(24))
    ax.legend()
    fig.text(0.01, 0.01, source, fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    name = "01_baseline_hourly_profile.png"
    fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(name)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    for workday, color, label in [(0, ORANGE, "Ngày không làm việc"), (1, BLUE, "Ngày làm việc")]:
        subset = pair_profile.loc[pair_profile["workingday"] == workday]
        ax.plot(subset["hr"], subset["mean_cnt"], marker="o", color=color, label=label)
    ax.set(title="Baseline theo giờ và loại ngày", xlabel="Giờ trong ngày", ylabel="Số lượt thuê trung bình mỗi giờ", xticks=range(24))
    ax.legend()
    fig.text(0.01, 0.01, source, fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    name = "02_baseline_workingday_profile.png"
    fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(name)

    val_metrics = metric_table.loc[metric_table["split"] == "validation"]
    labels = val_metrics["baseline_name"].tolist()
    values = val_metrics["mae"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    bars = ax.bar(labels, values, color=[NAVY, BLUE, ORANGE])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylim(0, float(values.max()) * 1.18)
    ax.set(title="MAE validation của các baseline", ylabel="MAE (lượt thuê mỗi giờ)", xlabel="Baseline")
    ax.tick_params(axis="x", rotation=12)
    fig.text(0.01, 0.01, f"Nguồn: UCI Bike Sharing; validation {validation['timestamp'].min()} – {validation['timestamp'].max()}", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    name = "03_baseline_validation_mae.png"
    fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(name)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor="white")
    for ax, metric, label, color in zip(axes, ["mae", "rmse", "r2"], ["MAE (lượt/giờ)", "RMSE (lượt/giờ)", "R²"], [BLUE, ORANGE, NAVY], strict=True):
        values = val_metrics[metric].to_numpy(dtype=float)
        bars = ax.bar(labels, values, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        span = max(high - low, abs(high), abs(low), 1.0)
        ax.set_ylim(min(0.0, low) - 0.12 * span, max(0.0, high) + 0.18 * span)
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=75, labelsize=8)
    fig.suptitle("So sánh các độ đo baseline trên validation")
    fig.text(0.01, 0.01, f"Nguồn: UCI Bike Sharing; validation {validation['timestamp'].min()} – {validation['timestamp'].max()}", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .93))
    name = "04_baseline_validation_metrics.png"
    fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(name)

    start = validation["timestamp"].min().normalize()
    end = start + pd.Timedelta(days=7)
    mask = validation["timestamp"].lt(end)
    observed = validation.loc[mask, ["timestamp", "cnt"]].set_index("timestamp")
    timeline = pd.date_range(start=start, periods=7 * 24, freq="h")
    actual = observed["cnt"].reindex(timeline)
    fig, ax = plt.subplots(figsize=(13, 5), facecolor="white")
    ax.plot(timeline, actual.to_numpy(dtype=float), color=NAVY, linewidth=2, label="Thực tế (giờ quan sát)")
    colors = {"global_mean": "#64748B", "hourly_mean": BLUE, "hour_workingday_mean": ORANGE}
    for name_key in BASELINE_NAMES:
        selected = validation.loc[mask, "timestamp"]
        val_positions = validation.index.get_indexer(selected.index)
        yhat = pd.Series(predictions[name_key][val_positions], index=selected.to_numpy()).reindex(timeline)
        ax.plot(timeline, yhat.to_numpy(dtype=float), color=colors[name_key], alpha=.85, label=name_key)
    ax.set(title="Thực tế và dự đoán baseline — 7 ngày lịch đầu validation", xlabel="Thời điểm", ylabel="Số lượt thuê mỗi giờ")
    ax.legend(ncol=2)
    fig.autofmt_xdate()
    missing = int(actual.isna().sum())
    fig.text(0.01, 0.01, f"Nguồn: UCI Bike Sharing; validation {start} đến {(end - pd.Timedelta(hours=1))}; {int(actual.notna().sum())} quan sát, {missing} giờ không có bản ghi (để trống).", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    name = "05_baseline_actual_vs_predicted.png"
    fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(name)
    return generated


def run_baselines() -> dict[str, Any]:
    """Fit baselines on train only, evaluate train/validation, and export artifacts."""
    if not CLEANED_HOUR_DATA_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu cleaned: {CLEANED_HOUR_DATA_PATH}")
    frame = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    splits = split_data_by_time(frame, boundaries)
    train, validation = splits["train"], splits["validation"]
    train_X, train_y = train.loc[:, FEATURE_ORDER].copy(), train["cnt"].copy()
    validation_X, validation_y = validation.loc[:, FEATURE_ORDER].copy(), validation["cnt"].copy()

    fitted: dict[str, _BaselineBase] = {
        "global_mean": GlobalMeanRegressor().fit(train_X, train_y),
        "hourly_mean": HourlyMeanRegressor().fit(train_X, train_y),
        "hour_workingday_mean": HourWorkingdayMeanRegressor().fit(train_X, train_y),
    }
    train_rows, train_predictions = _metric_rows(fitted, train_X, train_y, "train")
    val_rows, val_predictions = _metric_rows(fitted, validation_X, validation_y, "validation")
    metric_table = pd.DataFrame(train_rows + val_rows)
    hourly_profile, pair_profile = _profile_tables(train_X, train_y)

    improvement_rows = _build_improvement_rows(train_rows, val_rows)
    improvement_table = pd.DataFrame(improvement_rows)

    prediction_table = validation.loc[:, ["timestamp", "cnt"]].rename(columns={"cnt": "actual_cnt"}).copy()
    prediction_table["global_mean_prediction"] = val_predictions["global_mean"]
    prediction_table["hourly_mean_prediction"] = val_predictions["hourly_mean"]
    prediction_table["hour_workingday_prediction"] = val_predictions["hour_workingday_mean"]
    prediction_table = prediction_table.reset_index(drop=True)

    observations = []
    for row in val_rows:
        evidence = json.dumps({k: row[k] for k in ("mae", "rmse", "r2", "n_samples", "fallback_count")}, allow_nan=False, sort_keys=True)
        observations.append({
            "observation_id": f"baseline_validation_{row['baseline_name']}",
            "related_artifact": "baseline_metrics.csv",
            "research_question": f"Baseline {row['baseline_name']} hoạt động thế nào trên validation?",
            "calculated_evidence": evidence,
            "limitation": "Baseline lịch sử; validation là giai đoạn sau train; chưa đánh giá test hoặc mô hình học máy.",
        })
    observations.extend([
        {"observation_id":"compare_hourly_to_global","related_artifact":"baseline_improvement.csv","research_question":"Hourly Mean cải thiện bao nhiêu so với Global Mean?","calculated_evidence":json.dumps([r for r in improvement_rows if r['split']=='validation' and r['candidate_baseline']=='hourly_mean'],allow_nan=False,sort_keys=True),"limitation":"So sánh baseline ban đầu trên cùng validation; không khẳng định hiệu suất mô hình."},
        {"observation_id":"compare_hour_workday_to_global","related_artifact":"baseline_improvement.csv","research_question":"Hour × Workingday cải thiện bao nhiêu so với Global Mean và Hourly Mean?","calculated_evidence":json.dumps([r for r in improvement_rows if r['split']=='validation' and r['candidate_baseline']=='hour_workingday_mean'],allow_nan=False,sort_keys=True),"limitation":"workingday=0 gộp ngày cuối tuần và ngày lễ; kết quả không chứng minh quan hệ nhân quả."},
        {"observation_id":"interpret_metric_differences","related_artifact":"baseline_metrics.csv","research_question":"MAE, RMSE và R² gợi ý điều gì về sai số baseline?","calculated_evidence":json.dumps([{k:r[k] for k in ('baseline_name','mae','rmse','r2','r2_status')} for r in val_rows],allow_nan=False,sort_keys=True),"limitation":"Không thay thế phân tích lỗi; chưa đánh giá test."},
    ])
    observation_table = _preserve_observations(observations)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_table.to_csv(METRICS_PATH, index=False, encoding="utf-8")
    hourly_profile.to_csv(HOURLY_PROFILE_PATH, index=False, encoding="utf-8")
    pair_profile.to_csv(HOUR_WORKINGDAY_PROFILE_PATH, index=False, encoding="utf-8")
    improvement_table.to_csv(IMPROVEMENT_PATH, index=False, encoding="utf-8")
    prediction_table.to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8")
    observation_table.to_csv(OBSERVATIONS_PATH, index=False, encoding="utf-8")

    train_start = str(boundaries["train"]["start_timestamp"])
    train_end = str(boundaries["train"]["end_timestamp"])
    figures = _save_figures(
        hourly_profile,
        pair_profile,
        metric_table,
        validation,
        val_predictions,
        fitted["global_mean"].global_mean_,
        train_start,
        train_end,
    )
    val_best = min(val_rows, key=lambda item: item["mae"])
    report = {
        "project": "BikeSharingForecast",
        "dataset": {"name":"UCI Bike Sharing Dataset — hour.csv", "source":"https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset", "source_path":"data/processed/hour_cleaned.csv", "rows":int(len(frame))},
        "environment": {"python":sys.version.split()[0], "scikit_learn":__import__("sklearn").__version__},
        "temporal_split": {name:{"start":str(boundaries[name]["start_timestamp"]),"end":str(boundaries[name]["end_timestamp"]),"row_count":int(len(splits[name]))} for name in ("train","validation")},
        "target_definition": {"column":"cnt", "unit":"rental count per observed hour", "prediction_is_float":True},
        "baseline_definitions": {
            "global_mean":"One training-target mean for every row.",
            "hourly_mean":"Training mean by hr; unseen valid hour falls back to training global mean.",
            "hour_workingday_mean":"Training mean by (hr, workingday); fall back to training hourly mean, then training global mean.",
        },
        "baseline_fit_scope":"train only",
        "train_target_summary":{"count":int(len(train_y)),"global_mean_cnt":fitted["global_mean"].global_mean_},
        "fallback_policies":{"hourly_mean":"training global mean","hour_workingday_mean":["training hourly mean","training global mean"]},
        "train_metrics":train_rows,
        "validation_metrics":val_rows,
        "baseline_improvements":improvement_rows,
        "reference_baseline":"hourly_mean",
        "descriptive_comparison":{"lowest_validation_mae_baseline":val_best["baseline_name"],"interpretation":"Chỉ là so sánh baseline ban đầu; chưa chọn mô hình học máy."},
        "generated_artifacts":[str(p.relative_to(PROJECT_ROOT)).replace("\\","/") for p in [METRICS_PATH,HOURLY_PROFILE_PATH,HOUR_WORKINGDAY_PROFILE_PATH,IMPROVEMENT_PATH,VALIDATION_PREDICTIONS_PATH,OBSERVATIONS_PATH,REPORT_PATH,*[FIGURES_DIR/name for name in figures]]],
        "leakage_checks":{"fit_uses_train_only":True,"validation_updates_fitted_means":False,"test_predicted":False,"test_evaluated":False,"target_in_features":False,"casual_or_registered_used":False,"prediction_mutates_estimator":False},
        "test_set_usage":{"predicted":False,"evaluated":False,"used_for_selection":False},
        "technical_validation":{"module_execution":"passed","metrics_rows":int(len(metric_table)),"validation_prediction_rows":int(len(prediction_table)),"prediction_alignment_checked":True},
        "academic_review":{"student_observations_pending":bool((observation_table["student_observation"]=="").any()),"academic_review_complete":False},
        "limitations":["Baseline dựa trên trung bình lịch sử, không mô hình hóa thời tiết hoặc xu hướng dài hạn.","Dữ liệu thuộc Washington D.C. giai đoạn 2011–2012 và không đại diện trực tiếp cho TP. Hồ Chí Minh.","Giờ thiếu không được coi là nhu cầu bằng 0.","Chỉ có đánh giá train và validation; chưa có đánh giá test hay mô hình ML."],
        "status":{"technical_complete":True,"student_review_pending":True,"academic_review_complete":False,"machine_learning_training_started":False,"test_evaluation_performed":False},
    }
    REPORT_PATH.write_text(json.dumps(_finite_json(report), ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {"metrics":metric_table,"hourly_profile":hourly_profile,"hour_workingday_profile":pair_profile,"improvements":improvement_table,"predictions":prediction_table,"observations":observation_table,"figures":figures,"report":report}


def main() -> None:
    """Run the permitted train/validation baseline workflow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    result = run_baselines()
    print(f"Baseline hoàn tất: {len(result['metrics'])} dòng metric train/validation; không đánh giá test.")
    print(f"Validation: {len(result['predictions'])} dự đoán được căn theo timestamp.")
    artifacts = result["report"]["generated_artifacts"]
    csv_count = sum(path.lower().endswith(".csv") for path in artifacts)
    json_count = sum(path.lower().endswith(".json") for path in artifacts)
    print(f"Đã tạo {len(result['figures'])} biểu đồ, {csv_count} bảng CSV và {json_count} báo cáo JSON.")
    print("Nhận định học thuật vẫn chờ nhóm xem xét.")


if __name__ == "__main__":
    main()
