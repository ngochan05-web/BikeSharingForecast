"""Báo cáo kỹ thuật cho thí nghiệm Linear Regression ban đầu.

Module này đọc và kiểm tra các artifact 6B.2.4, tái fit cùng cấu hình trên
train chỉ khi cần trích hệ số (không đụng đến test), rồi xuất bảng, biểu đồ
và câu hỏi nhận định để nhóm tự hoàn thiện.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn

from src.config import (
    BASELINE_METRICS_PATH,
    BASELINE_VALIDATION_PREDICTIONS_PATH,
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import FEATURE_ORDER, load_temporal_boundaries, split_data_by_time
from src.eda import configure_plot_style, load_cleaned_data, save_figure
from src.linear_regression_model import (
    DIAGNOSTICS_PATH,
    METRIC_PATH,
    OUTPUT_DIR,
    TRAINING_REPORT_PATH,
    VALIDATION_PREDICTIONS_PATH,
    fit_linear_regression,
    predict_with_diagnostics,
    evaluate_linear_regression,
)
from src.metrics import calculate_regression_metrics

FIGURES_DIR = OUTPUT_DIR / "figures"
COEFFICIENTS_PATH = OUTPUT_DIR / "linear_regression_coefficients.csv"
OBSERVATIONS_PATH = OUTPUT_DIR / "linear_regression_observations.csv"
REPORT_PATH = OUTPUT_DIR / "linear_regression_report.json"
PROTECTED_TRAINING_ARTIFACTS = (
    METRIC_PATH,
    OUTPUT_DIR / "linear_regression_baseline_comparison.csv",
    VALIDATION_PREDICTIONS_PATH,
    DIAGNOSTICS_PATH,
    TRAINING_REPORT_PATH,
)
FIGURE_NAMES = (
    "01_validation_mae_comparison.png",
    "02_train_validation_metrics.png",
    "03_actual_vs_predicted.png",
    "04_validation_first_week_predictions.png",
    "05_top20_linear_coefficients.png",
    "06_raw_vs_clipped_metrics.png",
)
OBSERVATION_SCHEMA = (
    "observation_id",
    "topic",
    "evidence",
    "source_artifact",
    "split",
    "guiding_question",
    "limitation",
    "student_observation",
    "student_review_status",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _finite_frame(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    values = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} có NaN hoặc Infinity trong {columns}.")


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"{label} không khớp artifact: {actual} != {expected}.")


def validate_training_artifacts(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    *,
    expected_train_rows: int = 10437,
    expected_validation_rows: int = 3478,
) -> dict[str, Any]:
    """Kiểm tra metric, prediction, baseline alignment và mọi sai số lưu trữ."""
    required_metrics = {"split", "prediction_type", "n_samples", "mae", "rmse", "r2"}
    required_predictions = {
        "timestamp", "actual_cnt", "raw_prediction", "clipped_prediction",
        "residual", "absolute_error", "squared_error",
    }
    required_baseline = {
        "timestamp", "actual_cnt", "hourly_mean_prediction",
        "global_mean_prediction", "hour_workingday_prediction",
    }
    if not required_metrics.issubset(metrics.columns):
        raise ValueError("linear_regression_metrics.csv thiếu cột bắt buộc.")
    if len(metrics) != 4 or set(metrics["split"]) != {"train", "validation"}:
        raise ValueError("Metrics phải có đúng bốn dòng train/validation raw/clipped.")
    if not required_predictions.issubset(predictions.columns):
        raise ValueError("Validation predictions thiếu cột bắt buộc.")
    if not required_baseline.issubset(baseline_predictions.columns):
        raise ValueError("Baseline validation predictions thiếu cột bắt buộc.")
    if len(predictions) != expected_validation_rows or len(baseline_predictions) != expected_validation_rows:
        raise ValueError(f"Hai bảng validation phải có đúng {expected_validation_rows} dòng.")
    if len(diagnostics) != 2 or set(diagnostics["split"]) != {"train", "validation"}:
        raise ValueError("Diagnostics phải có đúng hai dòng train/validation.")
    if not set(metrics["prediction_type"]).issubset({"raw", "clipped"}):
        raise ValueError("Metrics chứa loại prediction ngoài raw/clipped.")
    _finite_frame(metrics, ["mae", "rmse", "r2"], "Metrics")
    _finite_frame(predictions, [
        "actual_cnt", "raw_prediction", "clipped_prediction", "residual",
        "absolute_error", "squared_error",
    ], "Validation predictions")
    _finite_frame(baseline_predictions, [
        "actual_cnt", "hourly_mean_prediction", "global_mean_prediction",
        "hour_workingday_prediction",
    ], "Baseline predictions")
    if predictions["timestamp"].duplicated().any():
        raise ValueError("Timestamp validation bị trùng.")
    if not predictions["timestamp"].equals(baseline_predictions["timestamp"]):
        raise ValueError("Timestamp không khớp baseline validation.")
    if not np.array_equal(predictions["actual_cnt"].to_numpy(), baseline_predictions["actual_cnt"].to_numpy()):
        raise ValueError("actual_cnt không khớp baseline validation.")
    raw = predictions["raw_prediction"].to_numpy(dtype=float)
    clipped = predictions["clipped_prediction"].to_numpy(dtype=float)
    actual = predictions["actual_cnt"].to_numpy(dtype=float)
    if not np.array_equal(clipped, np.maximum(raw, 0.0)):
        raise ValueError("Clipped prediction không bằng maximum(raw, 0).")
    _assert_close(float(np.max(np.abs(predictions["residual"] - (actual - clipped)))), 0.0, "Residual")
    _assert_close(float(np.max(np.abs(predictions["absolute_error"] - np.abs(actual - clipped)))), 0.0, "Absolute error")
    _assert_close(float(np.max(np.abs(predictions["squared_error"] - (actual - clipped) ** 2))), 0.0, "Squared error")
    recalculated: dict[str, dict[str, float]] = {}
    for kind, values in (("raw", raw), ("clipped", clipped)):
        computed = calculate_regression_metrics(actual, values)
        row = metrics.loc[(metrics["split"] == "validation") & (metrics["prediction_type"] == kind)]
        if len(row) != 1:
            raise ValueError(f"Không tìm thấy duy nhất validation {kind} metrics.")
        row = row.iloc[0]
        for name in ("mae", "rmse", "r2"):
            _assert_close(float(row[name]), float(computed[name]), f"Validation {kind} {name}")
        recalculated[kind] = {k: float(computed[k]) for k in ("mae", "rmse", "r2")}
    if not (metrics["n_samples"].astype(int).eq(expected_train_rows).where(metrics["split"].eq("train"), metrics["n_samples"].astype(int).eq(expected_validation_rows)).all()):
        raise ValueError("n_samples trong metrics không khớp train/validation.")
    allowed_splits = {"train", "validation"}
    if set(metrics["split"]) != allowed_splits:
        raise ValueError("Metrics chứa split không được phép.")
    if "test" in set(baseline_metrics["split"].astype(str)):
        raise ValueError("Artifact baseline metrics có test; dừng kiểm tra.")
    return {
        "metrics_rows": int(len(metrics)),
        "validation_prediction_rows": int(len(predictions)),
        "timestamp_and_actual_match_baseline": True,
        "residual_and_error_columns_valid": True,
        "validation_metrics_recalculated": recalculated,
        "test_data_in_artifacts": False,
    }


def reconstruct_coefficients() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tái fit cấu hình ban đầu chỉ trên train để trích hệ số thực tế."""
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    splits = split_data_by_time(load_cleaned_data(CLEANED_HOUR_DATA_PATH), boundaries)
    if {k: len(v) for k, v in splits.items()} != {"train": 10437, "validation": 3478, "test": 3464}:
        raise ValueError("Temporal split khác ranh giới/số dòng đã xác nhận.")
    train = splits["train"]
    validation = splits["validation"]
    X_train = train.loc[:, list(FEATURE_ORDER)].copy()
    y_train = train.loc[:, "cnt"].copy()
    X_val = validation.loc[:, list(FEATURE_ORDER)].copy()
    y_val = validation.loc[:, "cnt"].copy()

    started = time.perf_counter()
    pipeline = fit_linear_regression(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    preprocessing = pipeline.named_steps["preprocessing"]
    estimator = pipeline.named_steps["regressor"]
    names = np.asarray(preprocessing.get_feature_names_out(), dtype=str)
    coefficients = np.asarray(estimator.coef_, dtype=np.float64).reshape(-1)
    if len(names) != coefficients.size:
        raise ValueError(f"Feature names ({len(names)}) và coefficients ({coefficients.size}) lệch nhau.")
    if not np.isfinite(coefficients).all() or not math.isfinite(float(estimator.intercept_)):
        raise ValueError("Intercept hoặc coefficient không hữu hạn.")
    if estimator.n_features_in_ != coefficients.size:
        raise ValueError("Số hệ số không khớp số đặc trưng estimator.")
    transformed_train = preprocessing.transform(X_train)
    transformed_val = preprocessing.transform(X_val)
    if not sp.issparse(transformed_train) or not sp.issparse(transformed_val):
        raise TypeError("Preprocessing Linear Regression không trả CSR/sparse như báo cáo gốc.")
    if transformed_train.shape[1] != len(names) or transformed_val.shape[1] != len(names):
        raise ValueError("Chiều ma trận transformed không khớp tên hệ số.")

    # Tái lập prediction của artifact hiện có bằng đúng cấu hình, không dùng test.
    from src.linear_regression_model import predict_with_diagnostics
    train_result = predict_with_diagnostics(pipeline, X_train)
    val_result = predict_with_diagnostics(pipeline, X_val)
    train_eval = evaluate_linear_regression(
        y_train, train_result["raw_prediction"], train_result["clipped_prediction"], split="train"
    )
    val_eval = evaluate_linear_regression(
        y_val, val_result["raw_prediction"], val_result["clipped_prediction"], split="validation"
    )
    metrics = pd.read_csv(METRIC_PATH)
    for split_name, evaluation in (("train", train_eval), ("validation", val_eval)):
        for kind in ("raw", "clipped"):
            row = metrics.loc[(metrics["split"] == split_name) & (metrics["prediction_type"] == kind)]
            if len(row) != 1:
                raise ValueError(f"Không có duy nhất metric {split_name}/{kind} trong artifact gốc.")
            saved = row.iloc[0]
            for metric_name in ("mae", "rmse", "r2"):
                _assert_close(float(evaluation[f"{kind}_metrics"][metric_name]), float(saved[metric_name]), f"Tái fit {split_name}/{kind}/{metric_name}")
    existing_predictions = pd.read_csv(VALIDATION_PREDICTIONS_PATH, parse_dates=["timestamp"])
    if not np.allclose(val_result["raw_prediction"].to_numpy(), existing_predictions["raw_prediction"].to_numpy(), rtol=1e-8, atol=1e-8):
        raise ValueError("Tái fit không tái lập raw validation predictions; artifact không được ghi đè.")
    if not np.allclose(val_result["clipped_prediction"].to_numpy(), existing_predictions["clipped_prediction"].to_numpy(), rtol=1e-8, atol=1e-8):
        raise ValueError("Tái fit không tái lập clipped validation predictions; artifact không được ghi đè.")

    table = pd.DataFrame({"feature_name": names, "coefficient": coefficients})
    table["absolute_coefficient"] = table["coefficient"].abs()
    table["sign"] = np.where(table["coefficient"] > 0, "positive", np.where(table["coefficient"] < 0, "negative", "zero"))
    table["rank"] = table["absolute_coefficient"].rank(method="min", ascending=False).astype(int)
    table = table.sort_values(["rank", "feature_name"], kind="stable").reset_index(drop=True)
    return table, {
        "fit_seconds_for_coefficient_reconstruction": float(fit_seconds),
        "refit_scope": "train only",
        "validation_used_for_fit": False,
        "test_used": False,
        "transformed_matrix_type": type(transformed_train).__name__,
        "train_transformed_shape": list(transformed_train.shape),
        "validation_transformed_shape": list(transformed_val.shape),
        "coefficient_count": int(coefficients.size),
        "intercept": float(estimator.intercept_),
        "coefficients_finite": True,
        "feature_names_match_coefficients": True,
        "refit_metrics_match_original_artifact": True,
        "refit_validation_predictions_match_original_artifact": True,
    }


def _observation_rows(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> pd.DataFrame:
    val = metrics.loc[metrics["split"].eq("validation")].set_index("prediction_type")
    train = metrics.loc[metrics["split"].eq("train")].set_index("prediction_type")
    val_diag = diagnostics.loc[diagnostics["split"].eq("validation")].iloc[0]
    train_diag = diagnostics.loc[diagnostics["split"].eq("train")].iloc[0]
    baseline = comparison.loc[
        comparison["split"].eq("validation") & comparison["prediction_type"].eq("clipped")
    ].set_index("baseline_name")
    hourly = float(baseline.loc["hourly_mean", "baseline_mae"])
    twenty_target = 0.8 * hourly
    week_end = pd.to_datetime(predictions["timestamp"]).min() + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
    week = predictions.loc[pd.to_datetime(predictions["timestamp"]).le(week_end)]
    rows = [
        ("01", "Global Mean comparison", f"Validation clipped MAE={float(val.loc['clipped','mae']):.12g}; Global Mean MAE={float(baseline.loc['global_mean','baseline_mae']):.12g}; improvement={float(baseline.loc['global_mean','improvement_pct']):.8g}%.", "linear_regression_baseline_comparison.csv", "validation", "So sánh cùng split và cùng số quan sát ra sao?", "Baseline comparison không chứng minh khả năng dự báo ngoài giai đoạn validation."),
        ("02", "Hourly Mean comparison", f"Validation clipped MAE={float(val.loc['clipped','mae']):.12g}; Hourly Mean MAE={hourly:.12g}; improvement={float(baseline.loc['hourly_mean','improvement_pct']):.8g}%.", "linear_regression_baseline_comparison.csv", "validation", "Mức giảm MAE so với baseline chính có ý nghĩa gì đối với câu hỏi nghiên cứu?", "Chỉ là một lần đánh giá chronological validation."),
        ("03", "Hour × Workingday comparison", f"Validation clipped MAE={float(val.loc['clipped','mae']):.12g}; Hour × Workingday MAE={float(baseline.loc['hour_workingday_mean','baseline_mae']):.12g}; improvement={float(baseline.loc['hour_workingday_mean','improvement_pct']):.8g}%.", "linear_regression_baseline_comparison.csv", "validation", "Kết quả so với baseline phân nhóm lịch khác Hourly Mean như thế nào?", "Không dùng validation để thay đổi đặc trưng hoặc cấu hình."),
        ("04", "20% MAE target", f"Reference Hourly Mean MAE={hourly:.12g}; threshold={twenty_target:.12g}; clipped Linear Regression MAE={float(val.loc['clipped','mae']):.12g}; threshold_met={float(val.loc['clipped','mae']) <= twenty_target}.", "linear_regression_baseline_comparison.csv", "validation", "Mục tiêu giảm 20% đạt trong lần validation này; điều đó cho phép kết luận gì và không cho phép kết luận gì?", "Mục tiêu nghiên cứu không thay thế đánh giá trên giai đoạn khác hoặc test."),
        ("05", "Train-validation gap", f"Clipped MAE train={float(train.loc['clipped','mae']):.12g}; validation={float(val.loc['clipped','mae']):.12g}; difference={float(val.loc['clipped','mae']-train.loc['clipped','mae']):.12g}.", "linear_regression_metrics.csv", "train/validation", "Khoảng cách sai số giữa hai giai đoạn gợi ra câu hỏi nào cần xem xét?", "Không kết luận overfitting chỉ từ một chênh lệch metric."),
        ("06", "R² interpretation", f"Validation clipped R²={float(val.loc['clipped','r2']):.12g}; train clipped R²={float(train.loc['clipped','r2']):.12g}.", "linear_regression_metrics.csv", "train/validation", "R² mô tả điều gì trong tập đánh giá này, và khác MAE ra sao?", "R² phụ thuộc phân tán target trong split; không thay thế MAE."),
        ("07", "Actual versus predicted", f"Validation n={len(predictions)}; clipped MAE={float(val.loc['clipped','mae']):.12g}; RMSE={float(val.loc['clipped','rmse']):.12g}; R²={float(val.loc['clipped','r2']):.12g}.", "linear_regression_validation_predictions.csv; linear_regression_metrics.csv", "validation", "Các điểm lệch đường y=x tập trung ở miền nhu cầu nào?", "Scatter plot có thể che điểm chồng lấn; không xóa các sai số lớn."),
        ("08", "First validation week", f"Khoảng thời gian được chọn trước: {pd.to_datetime(predictions['timestamp']).min()} đến {week_end}; quan sát thực tế trong cửa sổ={len(week)}.", "linear_regression_validation_predictions.csv; baseline_validation_predictions.csv", "validation first 7 calendar days", "Sai số thay đổi theo thời gian trong tuần đầu validation như thế nào?", "Chỉ xem cửa sổ đầu tiên, không chọn cửa sổ đẹp nhất; giờ vắng mặt không được nội suy."),
        ("09", "Negative predictions", f"Train negative={int(train_diag['negative_prediction_count'])}/{int(train_diag['n_samples'])} ({float(train_diag['negative_prediction_pct']):.8g}%); validation={int(val_diag['negative_prediction_count'])}/{int(val_diag['n_samples'])} ({float(val_diag['negative_prediction_pct']):.8g}%).", "linear_regression_prediction_diagnostics.csv", "train/validation", "Tỷ lệ prediction âm đặt ra lưu ý nào về mô hình hồi quy tuyến tính cho count?", "Clipping là quy tắc hậu xử lý đã định trước, không làm thay đổi estimator đã fit."),
        ("10", "Clipping effect", f"Validation raw MAE={float(val.loc['raw','mae']):.12g}; clipped MAE={float(val.loc['clipped','mae']):.12g}; changed predictions={int(val_diag['changed_prediction_count'])}.", "linear_regression_metrics.csv; linear_regression_prediction_diagnostics.csv", "train/validation", "Clipping thay đổi sai số dự đoán ra sao, và vì sao không nên gọi đó là estimator học tốt hơn?", "Raw metrics vẫn cần giữ để đối chiếu; chính sách này không phải model fitting change."),
        ("11", "Coefficients and collinearity", f"Coefficient count={len(coefficients)}; top absolute coefficient names={coefficients.head(5)['feature_name'].tolist()}.", "linear_regression_coefficients.csv", "fit on train", "Các hệ số lớn có thể diễn giải trực tiếp không khi có One-Hot đầy đủ và biến dư thừa?", "Hệ số không phải feature importance hay quan hệ nhân quả; scale và đa cộng tuyến ảnh hưởng diễn giải."),
        ("12", "Limitations and next checks", "Validation only; no test evaluation, cross-validation, tuning, or second model in this phase. Feature candidates include redundant calendar encodings; rush-hour rules were informed by train EDA.", "linear_regression_training_report.json", "train/validation", "Nhóm cần kiểm tra điều gì trước khi tổng hợp kết luận mô hình?", "Không suy rộng trực tiếp sang TP.HCM hoặc giai đoạn tương lai; test còn được giữ kín."),
    ]
    result = pd.DataFrame(rows, columns=OBSERVATION_SCHEMA[:7])
    result["student_observation"] = ""
    result["student_review_status"] = "pending_student_review"
    return result.loc[:, list(OBSERVATION_SCHEMA)]


def _merge_student_observations(generated: pd.DataFrame, path: Path) -> pd.DataFrame:
    if not path.exists():
        generated["student_observation"] = ""
        generated["student_review_status"] = "pending_student_review"
        return generated
    existing = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(OBSERVATION_SCHEMA).issubset(existing.columns):
        raise ValueError("linear_regression_observations.csv hiện có schema không tương thích; không ghi đè.")
    if existing["observation_id"].duplicated().any():
        raise ValueError("observation_id hiện có bị trùng; không ghi đè.")
    old = existing.set_index("observation_id")
    generated["student_observation"] = ""
    generated["student_review_status"] = "pending_student_review"
    for index, row in generated.iterrows():
        key = row["observation_id"]
        if key not in old.index:
            continue
        previous = old.loc[key]
        generated.at[index, "student_observation"] = previous["student_observation"]
        prior_status = previous["student_review_status"]
        evidence_changed = any(str(previous.get(col, "")) != str(row[col]) for col in ("evidence", "source_artifact", "split", "limitation"))
        if evidence_changed and str(previous["student_observation"]).strip():
            generated.at[index, "student_review_status"] = "pending_student_review_evidence_changed"
        else:
            generated.at[index, "student_review_status"] = prior_status or "pending_student_review"
    return generated


def _first_week_aligned_series(
    predictions: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Align observed validation rows to the first 168 calendar hours without filling gaps."""
    timestamps = pd.to_datetime(predictions["timestamp"])
    if timestamps.empty:
        raise ValueError("Không thể chọn tuần đầu khi predictions rỗng.")
    start = timestamps.min().floor("D")
    hours = pd.date_range(start, periods=7 * 24, freq="h", name="timestamp")
    lr = predictions.assign(timestamp=timestamps).set_index("timestamp").reindex(hours)
    baseline = baseline_predictions.assign(
        timestamp=pd.to_datetime(baseline_predictions["timestamp"])
    ).set_index("timestamp").reindex(hours)
    result = pd.DataFrame(
        {
            "actual_cnt": lr["actual_cnt"],
            "clipped_prediction": lr["clipped_prediction"],
            "hourly_mean_prediction": baseline["hourly_mean_prediction"],
        },
        index=hours,
    )
    return result


def create_figures(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    predictions: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
    coefficients: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Vẽ đúng sáu biểu đồ chính thức từ artifact train/validation."""
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    navy, blue, orange, green, gray = "#17365D", "#2F75B5", "#ED7D31", "#548235", "#7F8C8D"
    created: list[Path] = []

    val_cmp = comparison.loc[comparison["split"].eq("validation") & comparison["prediction_type"].eq("clipped")].copy()
    order = ["global_mean", "hourly_mean", "hour_workingday_mean"]
    val_cmp = val_cmp.set_index("baseline_name").loc[order].reset_index()
    val_row = metrics.loc[metrics["split"].eq("validation") & metrics["prediction_type"].eq("clipped")].iloc[0]
    hourly_mae = float(val_cmp.loc[val_cmp["baseline_name"].eq("hourly_mean"), "baseline_mae"].iloc[0])
    values = val_cmp["baseline_mae"].tolist() + [float(val_row["mae"])]
    labels = ["Global Mean", "Hourly Mean", "Hour × Workingday", "Linear Regression\n(clipped)"]
    colors = [gray, blue, navy, green]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, values, color=colors)
    target = hourly_mae * 0.8
    ax.axhline(target, color=orange, linestyle="--", label=f"Mục tiêu −20% so với Hourly Mean: {target:.2f}")
    hourly_improvements = [100.0 * (hourly_mae - value) / hourly_mae for value in values]
    for i, bar in enumerate(bars):
        if i == 3 and abs(target - values[i]) < 10:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()-4, f"{values[i]:.2f}\n{hourly_improvements[i]:+.1f}% vs Hourly", ha="center", va="top", fontsize=8, color="white", fontweight="bold")
        else:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f"{values[i]:.2f}\n{hourly_improvements[i]:+.1f}% vs Hourly", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(values) * 1.23)
    ax.set(title="MAE trên tập validation", ylabel="MAE (lượt thuê/giờ)")
    ax.set_xlabel("Phương pháp")
    ax.legend(loc="upper right")
    fig.text(.01,.01,"Nguồn: UCI Bike Sharing | Validation: 2012-03-16 đến 2012-08-07 | n=3.478",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1)); path=output_dir/FIGURE_NAMES[0]; save_figure(fig,path); created.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metric_titles = [("mae","MAE (lượt thuê/giờ)"),("rmse","RMSE (lượt thuê/giờ)"),("r2","R²")]
    metric_legend_handles = None
    for ax,(metric,title) in zip(axes,metric_titles):
        for split,color,marker in (("train",blue,"o"),("validation",orange,"s")):
            sub=metrics.loc[metrics["split"].eq(split)&metrics["prediction_type"].eq("clipped")]
            scatter = ax.scatter([split],sub.iloc[0][metric],color=color,marker=marker,s=70,label=split.title())
            ax.text(0,float(sub.iloc[0][metric]),f" {float(sub.iloc[0][metric]):.3f}",va="bottom",fontsize=8)
            if metric_legend_handles is None:
                metric_legend_handles = []
            if len(metric_legend_handles) < 2:
                metric_legend_handles.append(scatter)
        ax.set_title(title); ax.set_ylabel(title)
    fig.suptitle("Linear Regression clipped — train và validation")
    fig.legend(metric_legend_handles,["Train","Validation"],loc="upper center",ncol=2,bbox_to_anchor=(.5,.88))
    fig.text(.01,.01,"Nguồn: UCI Bike Sharing | Fit train: 2011-01-01–2012-03-15 | Validation: 2012-03-16–2012-08-07",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.82)); path=output_dir/FIGURE_NAMES[1]; save_figure(fig,path); created.append(path)

    actual=predictions["actual_cnt"].to_numpy(dtype=float); predicted=predictions["clipped_prediction"].to_numpy(dtype=float)
    low=float(min(actual.min(),predicted.min())); high=float(max(actual.max(),predicted.max()))
    fig,ax=plt.subplots(figsize=(7,7)); ax.scatter(actual,predicted,alpha=.35,s=18,color=blue,edgecolors="none"); ax.plot([low,high],[low,high],color=orange,linestyle="--",label="y = x")
    ax.set(xlim=(low,high),ylim=(low,high),xlabel="Lượt thuê thực tế/giờ",ylabel="Dự đoán clipped/giờ",title="Thực tế và dự đoán trên validation"); ax.set_aspect("equal",adjustable="box"); ax.legend()
    ax.text(.04,.96,f"n={len(actual):,}\nMAE={float(val_row['mae']):.3f}\nRMSE={float(val_row['rmse']):.3f}\nR²={float(val_row['r2']):.4f}",transform=ax.transAxes,va="top",bbox={"facecolor":"white","alpha":.8})
    fig.text(.01,.01,"Nguồn: UCI Bike Sharing | Validation 2012-03-16–2012-08-07",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1)); path=output_dir/FIGURE_NAMES[2]; save_figure(fig,path); created.append(path)

    first_week = _first_week_aligned_series(predictions, baseline_predictions)
    hours = first_week.index
    val_start = hours[0]
    fig,ax=plt.subplots(figsize=(13,5)); ax.plot(hours,first_week["actual_cnt"],label="Thực tế",color=navy,linewidth=1.5); ax.plot(hours,first_week["clipped_prediction"],label="Linear Regression clipped",color=green,linewidth=1.4); ax.plot(hours,first_week["hourly_mean_prediction"],label="Hourly Mean",color=orange,linewidth=1.2)
    ax.set(title="Dự đoán trong bảy ngày lịch đầu của validation",xlabel="Thời điểm",ylabel="Lượt thuê mỗi giờ"); ax.legend(ncol=3,loc="upper center"); ax.tick_params(axis="x",rotation=25)
    fig.text(.01,.01,f"Nguồn: UCI Bike Sharing | {val_start} đến {hours[-1]} | n quan sát={int(first_week['actual_cnt'].notna().sum())}; giờ không quan sát để trống",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1)); path=output_dir/FIGURE_NAMES[3]; save_figure(fig,path); created.append(path)

    top=coefficients.nsmallest(min(20,len(coefficients)),"rank").sort_values("coefficient")
    fig,ax=plt.subplots(figsize=(11,8)); bar_colors=[orange if x<0 else blue for x in top["coefficient"]]; ax.barh(top["feature_name"],top["coefficient"],color=bar_colors); ax.axvline(0,color=navy,linewidth=.8)
    ax.set(title="20 hệ số có trị tuyệt đối lớn nhất",xlabel="Hệ số Linear Regression",ylabel="Tên đặc trưng transformed")
    fig.text(.01,.01,"Nguồn: UCI Bike Sharing | Estimator fit trên train 2011-01-01–2012-03-15. Hệ số không phải feature importance/nhân quả; chịu ảnh hưởng scale và đa cộng tuyến.",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1)); path=output_dir/FIGURE_NAMES[4]; save_figure(fig,path); created.append(path)

    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,(metric,title) in zip(axes,metric_titles):
        x=np.arange(2); width=.35
        for offset,kind,color in ((-.18,"raw",gray),(.18,"clipped",green)):
            vals=[float(metrics.loc[metrics["split"].eq(split)&metrics["prediction_type"].eq(kind),metric].iloc[0]) for split in ("train","validation")]
            ax.bar(x+offset,vals,width,label=kind.title(),color=color)
            for xx,v in zip(x+offset,vals): ax.text(xx,v,f"{v:.3f}",ha="center",va="bottom",fontsize=7,rotation=90 if max(vals)>1000 else 0)
        ax.set_xticks(x,["Train","Validation"]); ax.set_title(title); ax.set_ylabel(title); ax.legend()
    diag=diagnostics.set_index("split")
    fig.suptitle(f"Raw và clipped | prediction âm: train {int(diag.loc['train','negative_prediction_count']):,} ({float(diag.loc['train','negative_prediction_pct']):.2f}%), validation {int(diag.loc['validation','negative_prediction_count']):,} ({float(diag.loc['validation','negative_prediction_pct']):.2f}%)")
    fig.text(.01,.01,"Nguồn: UCI Bike Sharing | Fit train 2011-01-01–2012-03-15; validation 2012-03-16–2012-08-07. Clipping là hậu xử lý, không đổi estimator.",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.9)); path=output_dir/FIGURE_NAMES[5]; save_figure(fig,path); created.append(path)
    return created


def run_linear_regression_reporting() -> dict[str, Any]:
    """Xác minh artifact 6B.2.4, tái fit train để lấy hệ số và xuất báo cáo."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): _sha256(path) for path in PROTECTED_TRAINING_ARTIFACTS}
    if not all(path.is_file() for path in PROTECTED_TRAINING_ARTIFACTS):
        raise FileNotFoundError("Thiếu một hoặc nhiều artifact huấn luyện gốc 6B.2.4.")
    metrics=pd.read_csv(METRIC_PATH)
    predictions=pd.read_csv(VALIDATION_PREDICTIONS_PATH,parse_dates=["timestamp"])
    diagnostics=pd.read_csv(DIAGNOSTICS_PATH)
    comparison=pd.read_csv(OUTPUT_DIR/"linear_regression_baseline_comparison.csv")
    baseline_metrics=pd.read_csv(BASELINE_METRICS_PATH)
    baseline_predictions=pd.read_csv(BASELINE_VALIDATION_PREDICTIONS_PATH,parse_dates=["timestamp"])
    checks=validate_training_artifacts(metrics,predictions,diagnostics,baseline_metrics,baseline_predictions)
    coefficients, refit= reconstruct_coefficients()
    if len(coefficients)!=refit["coefficient_count"]:
        raise ValueError("Coefficient table row count mismatch.")
    # Only now write the derived coefficient table; original training artifacts remain read-only.
    coefficients.to_csv(COEFFICIENTS_PATH,index=False,encoding="utf-8")
    figures=create_figures(metrics,comparison,predictions,baseline_predictions,diagnostics,coefficients)
    observations=_observation_rows(metrics,comparison,predictions,diagnostics,coefficients)
    observations=_merge_student_observations(observations,OBSERVATIONS_PATH)
    observations.to_csv(OBSERVATIONS_PATH,index=False,encoding="utf-8")
    report={
        "project":"BikeSharingForecast",
        "dataset":"UCI Bike Sharing hour.csv",
        "model":{"estimator":"LinearRegression","fit_intercept":True,"positive":False,"feature_count":int(len(coefficients)),"coefficient_count":int(len(coefficients)),"intercept":float(refit["intercept"]),"fit_scope":"train only","coefficient_interpretation":"coefficients, not feature importance or causal effects"},
        "data_scope":{"train_rows":10437,"validation_rows":3478,"test_rows":3464,"test_evaluated":False,"test_artifact_created":False},
        "evaluation_policy":{"primary_prediction":"clipped=max(0, raw)","primary_metric":"MAE","supplementary_metrics":["RMSE","R2"],"round_before_metric":False,"group_confirmed_before_initial_fit":True},
        "metrics":json.loads(metrics.to_json(orient="records")),
        "baseline_comparison":json.loads(comparison.to_json(orient="records")),
        "train_validation_gap":{"clipped_mae":float(metrics.loc[(metrics.split=="validation")&(metrics.prediction_type=="clipped"),"mae"].iloc[0]-metrics.loc[(metrics.split=="train")&(metrics.prediction_type=="clipped"),"mae"].iloc[0])},
        "prediction_diagnostics":json.loads(diagnostics.to_json(orient="records")),
        "coefficients":{"path":str(COEFFICIENTS_PATH.relative_to(PROJECT_ROOT)),"rows":int(len(coefficients)),"top20_path":FIGURE_NAMES[4],"intercept":float(refit["intercept"]),"reconstruction":refit,"limitations":["Multicollinearity and deterministic feature redundancy limit interpretation.","Full One-Hot encoding with intercept can induce linear dependence.","Numerical variables were scaled; coefficient magnitudes are not directly comparable across all feature types."]},
        "changed_feature_review":{"features":["hr","weekday","workingday","is_weekend","is_rush_hour","day_period"],"prior_snapshot_available":False,"limitation":"Register stores changed evidence signatures but not previous numeric evidence payloads.","review_status":"pending student review"},
        "checks":checks,
        "refit_reconstruction":refit,
        "generated_artifacts":[str(COEFFICIENTS_PATH.relative_to(PROJECT_ROOT)),str(OBSERVATIONS_PATH.relative_to(PROJECT_ROOT)),str(REPORT_PATH.relative_to(PROJECT_ROOT)),*[str(p.relative_to(PROJECT_ROOT)) for p in figures]],
        "limitations":["One chronological validation period only; no test evaluation.","No cross-validation, hyperparameter tuning, or other model in this phase.","Rush-hour candidate rules were informed by train EDA and can bias later within-train cross-validation folds.","Historical weather observations are not future-known; operations require weather forecasts/scenarios.","Six changed-evidence items lack stored prior numeric snapshots; final feature decisions remain with the group."],
        "technical_validation":{"artifact_validation":"passed","coefficient_name_alignment":"passed","refit_matches_training_artifact":"passed","test_evaluated":False,"student_observations_preserved":True},
        "academic_acceptance":False,
        "status":"technical_reporting_complete_student_review_pending",
    }
    # JSON strictness: convert numpy scalars and reject non-finite values.
    REPORT_PATH.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    after_hashes={str(path.relative_to(PROJECT_ROOT)):_sha256(path) for path in PROTECTED_TRAINING_ARTIFACTS}
    if source_hashes!=after_hashes:
        raise RuntimeError("Artifact huấn luyện gốc đã thay đổi trong quá trình reporting.")
    loaded=json.loads(REPORT_PATH.read_text(encoding="utf-8"),parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    return {"checks":checks,"coefficient_count":len(coefficients),"intercept":refit["intercept"],"figures":[p.name for p in figures],"observations":len(observations),"report_path":str(REPORT_PATH.relative_to(PROJECT_ROOT)),"protected_training_artifacts_unchanged":source_hashes==after_hashes,"report_status":loaded["status"]}


def main() -> None:
    result=run_linear_regression_reporting()
    print(f"Linear Regression reporting complete: {result['coefficient_count']} coefficients, {len(result['figures'])} figures, {result['observations']} observation prompts.")
    print("Original training artifacts unchanged; test set not evaluated.")


if __name__ == "__main__":
    main()
