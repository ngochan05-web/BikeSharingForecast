"""Khung EDA Bước 4 - triển khai theo từng nhóm chức năng.

Phần A-C đã hoàn thiện kỹ thuật: xác định train scope, thống kê và tạo biểu đồ
01-09. Phần D-E và các nhận định nghiên cứu vẫn do nhóm triển khai/xác nhận.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLEANED_HOUR_DATA_PATH,
    EDA_FIGURES_DIR,
    EDA_OUTPUT_DIR,
    EDA_SCOPE_PATH,
    EDA_TABLES_DIR,
    EXPECTED_HOUR_COLUMNS,
)
from src.data_inspection import build_quality_report


EXPECTED_CLEANED_COLUMNS = (*EXPECTED_HOUR_COLUMNS, "timestamp")


def load_cleaned_data(path: Path = CLEANED_HOUR_DATA_PATH) -> pd.DataFrame:
    """Đọc processed CSV với hai cột ngày-giờ đúng kiểu."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cleaned data: {path}")
    return pd.read_csv(path, parse_dates=["dteday", "timestamp"])


def validate_eda_input(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Kiểm tra EDA input mà không sửa DataFrame."""
    if tuple(dataframe.columns) != EXPECTED_CLEANED_COLUMNS:
        raise ValueError(
            "Schema cleaned data không đúng 18 cột dự kiến: "
            f"{tuple(dataframe.columns)}"
        )
    if not pd.api.types.is_datetime64_any_dtype(dataframe["dteday"]):
        raise TypeError("dteday phải được đọc bằng parse_dates.")
    if not pd.api.types.is_datetime64_any_dtype(dataframe["timestamp"]):
        raise TypeError("timestamp phải được đọc bằng parse_dates.")
    if not dataframe["timestamp"].is_monotonic_increasing:
        raise ValueError("Cleaned data chưa sắp xếp tăng dần theo timestamp.")

    quality = build_quality_report(dataframe)
    errors = {
        "missing_values": quality["overview"]["total_missing_values"],
        "invalid_timestamps": quality["time_series"]["invalid_timestamp_count"],
        "timestamp_duplicates": quality["duplicates"]["duplicated_timestamp"],
        "domain_errors": sum(
            item.get("invalid_count", 0) for item in quality["domain_checks"].values()
        ),
        "target_identity_errors": quality["target_checks"]["identity_mismatch_count"],
    }
    detected = {name: count for name, count in errors.items() if count}
    if detected:
        raise ValueError(f"Phát hiện vấn đề chất lượng mới; dừng EDA: {detected}")
    return quality


def determine_temporal_boundaries(
    dataframe: pd.DataFrame,
    train_ratio: float = 0.60,
    validation_ratio: float = 0.20,
) -> dict[str, Any]:
    """Chọn mốc gần 60/20/20 nhất theo số dòng, nhưng chỉ cắt giữa các ngày.

    Thuật toán chỉ dùng timestamp và số bản ghi, tuyệt đối không dùng ``cnt``.
    """
    if dataframe.empty:
        raise ValueError("Không thể xác định ranh giới từ DataFrame rỗng.")
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Tỷ lệ phải dương và tổng train+validation phải nhỏ hơn 1.")

    dates = dataframe["timestamp"].dt.normalize()
    daily_counts = dates.value_counts().sort_index()
    cumulative = daily_counts.cumsum()
    total = int(len(dataframe))

    train_target = total * train_ratio
    validation_end_target = total * (train_ratio + validation_ratio)
    train_end_date = (cumulative - train_target).abs().idxmin()
    eligible = cumulative[cumulative.index > train_end_date]
    if eligible.empty:
        raise ValueError("Không còn ngày cho validation/test sau mốc train.")
    validation_end_date = (eligible - validation_end_target).abs().idxmin()

    regions = {
        "train": dates <= train_end_date,
        "validation": (dates > train_end_date) & (dates <= validation_end_date),
        "test": dates > validation_end_date,
    }
    if any(int(mask.sum()) == 0 for mask in regions.values()):
        raise ValueError("Ít nhất một vùng thời gian rỗng.")

    def region_record(mask: pd.Series) -> dict[str, Any]:
        part = dataframe.loc[mask, "timestamp"]
        return {
            "start": str(part.min()),
            "end": str(part.max()),
            "start_date": str(part.min().date()),
            "end_date": str(part.max().date()),
            "row_count": int(mask.sum()),
            "actual_ratio": float(mask.mean()),
        }

    return {
        "method": (
            "Chọn cumulative row count gần 60% và 80% nhất tại ranh giới ngày; "
            "không dùng cnt và không shuffle."
        ),
        "requested_ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": 1 - train_ratio - validation_ratio,
        },
        "total_rows": total,
        "train_end_date": str(train_end_date.date()),
        "validation_end_date": str(validation_end_date.date()),
        "regions": {name: region_record(mask) for name, mask in regions.items()},
    }


def select_eda_scope(
    dataframe: pd.DataFrame, boundaries: dict[str, Any]
) -> pd.DataFrame:
    """Trả bản sao phần train dự kiến; validation/test không tham gia EDA."""
    train_end = pd.Timestamp(boundaries["train_end_date"])
    scope = dataframe.loc[dataframe["timestamp"].dt.normalize() <= train_end].copy()
    if scope.empty:
        raise ValueError("Phạm vi EDA rỗng.")
    return scope


def configure_plot_style() -> None:
    """Thiết lập phong cách chung, font có sẵn và nền trắng."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Lưu PNG 300 dpi và đóng figure để giải phóng bộ nhớ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summarize_target(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Trả bảng một dòng thống kê ``cnt``.

    Đầu vào
    -------
    dataframe:
        Bản sao phạm vi train do ``select_eda_scope`` trả về.

    Đầu ra bắt buộc
    ----------------
    DataFrame một dòng, đúng thứ tự cột:
    ``count, mean, median, std, min, max, q1, q3, iqr, skewness``.

    Quy tắc
    -------
    - Không sửa ``dataframe``.
    - Raise ``KeyError`` nếu thiếu ``cnt``; raise ``ValueError`` nếu rỗng.
    - Chuyển ``cnt`` bằng ``pd.to_numeric(errors='raise')``.
    - ``std`` dùng ddof=1. Nếu chỉ có một quan sát, giữ NaN thay vì bịa 0.
    - Không bỏ ngoại lai và không dùng thống kê của toàn bộ cleaned data.

    Dùng ``mean``, ``median``, ``std(ddof=1)``, ``quantile`` và ``skew``.
    """
    cnt = _validated_numeric(dataframe, "cnt")
    q1, q3 = cnt.quantile([0.25, 0.75])
    return pd.DataFrame([{
        "count": int(cnt.count()), "mean": cnt.mean(), "median": cnt.median(),
        "std": cnt.std(ddof=1), "min": cnt.min(), "max": cnt.max(),
        "q1": q1, "q3": q3, "iqr": q3 - q1, "skewness": cnt.skew(),
    }])


def _validated_numeric(dataframe: pd.DataFrame, column: str) -> pd.Series:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe phải là pandas DataFrame.")
    if column not in dataframe.columns:
        raise KeyError(f"DataFrame thiếu cột bắt buộc '{column}'.")
    if dataframe.empty:
        raise ValueError("Không thể thống kê từ DataFrame rỗng.")
    numeric = pd.to_numeric(dataframe[column], errors="raise")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Cột '{column}' chứa NaN hoặc Infinity.")
    return numeric


def summarize_temporal_demand(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tổng hợp ngày/tháng trong đúng phạm vi train, không điền cnt giờ thiếu."""
    _validated_numeric(dataframe, "cnt")
    if "timestamp" not in dataframe:
        raise KeyError("Thiếu cột timestamp.")
    timestamps = pd.to_datetime(dataframe["timestamp"], errors="raise")
    work = dataframe.assign(_timestamp=timestamps, _date=timestamps.dt.normalize())
    start, end = timestamps.min(), timestamps.max()
    all_dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    daily = work.groupby("_date")["cnt"].agg(
        observed_total="sum", observed_mean="mean", observed_hours="count"
    ).reindex(all_dates)
    daily.index.name = "date"
    daily["expected_hours"] = 24
    daily["missing_hours"] = daily["expected_hours"] - daily["observed_hours"].fillna(0)
    daily["coverage_rate"] = daily["observed_hours"] / daily["expected_hours"]
    daily = daily.reset_index()

    period_index = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
    monthly = work.assign(period=timestamps.dt.to_period("M")).groupby("period")["cnt"].agg(
        observed_total="sum", observed_mean="mean", observed_hours="count"
    ).reindex(period_index)
    expected = []
    for period in monthly.index:
        period_start = max(period.start_time, start)
        period_end = min(period.end_time.floor("h"), end)
        expected.append(int((period_end - period_start) / pd.Timedelta(hours=1)) + 1)
    monthly["expected_hours"] = expected
    monthly["missing_hours"] = monthly["expected_hours"] - monthly["observed_hours"].fillna(0)
    monthly["coverage_rate"] = monthly["observed_hours"] / monthly["expected_hours"]
    monthly["is_complete_scope_month"] = [
        start <= p.start_time and end >= p.end_time.floor("h") for p in monthly.index
    ]
    monthly = monthly.reset_index(names="year_month")
    monthly["year_month"] = monthly["year_month"].astype(str)
    return daily, monthly


def summarize_hourly_demand(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Groupby hr, tính mean/median/count, không tạo rush-hour flag."""
    _validated_numeric(dataframe, "cnt")
    if "hr" not in dataframe:
        raise KeyError("Thiếu cột hr.")
    result = dataframe.groupby("hr")["cnt"].agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    ).reindex(range(24))
    result.index.name = "hour"
    result["count"] = result["count"].fillna(0).astype(int)
    return result.reset_index()


def summarize_weekday_hour(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot mean và count; ô mean thiếu giữ NaN, không điền 0."""
    _validated_numeric(dataframe, "cnt")
    required = {"weekday", "hr", "dteday"}
    if not required.issubset(dataframe.columns):
        raise KeyError(f"Thiếu cột: {sorted(required - set(dataframe.columns))}")
    dates = pd.to_datetime(dataframe["dteday"], errors="raise")
    expected_uci_weekday = (dates.dt.day_of_week + 1) % 7
    if not expected_uci_weekday.eq(dataframe["weekday"]).all():
        raise ValueError("Mã weekday không khớp quy ước thực nghiệm UCI.")
    mean = dataframe.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="mean")
    count = dataframe.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="count")
    mean = mean.reindex(index=range(7), columns=range(24))
    count = count.reindex(index=range(7), columns=range(24)).fillna(0).astype(int)
    return mean, count


def summarize_grouped_demand(
    dataframe: pd.DataFrame,
    group: str,
    expected_groups: list[int] | tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Thống kê ``cnt`` theo nhóm, giữ nhóm dự kiến không có quan sát.

    Tỷ lệ được tính trên số ``cnt`` hợp lệ. Nhóm rỗng có count/percentage bằng
    0 nhưng các thống kê nhu cầu vẫn là NaN.
    """
    cnt = _validated_numeric(dataframe, "cnt")
    if group not in dataframe.columns:
        raise KeyError(f"DataFrame thiếu cột phân nhóm '{group}'.")
    if dataframe[group].isna().any():
        raise ValueError(f"Cột phân nhóm '{group}' chứa giá trị thiếu.")
    work = pd.DataFrame({group: dataframe[group].copy(), "cnt": cnt})
    grouped = work.groupby(group, observed=False)["cnt"]
    result = grouped.agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    )
    result["q1"] = grouped.quantile(0.25)
    result["q3"] = grouped.quantile(0.75)
    if expected_groups is not None:
        result = result.reindex(expected_groups)
    result["count"] = result["count"].fillna(0).astype(int)
    result.insert(1, "percentage", result["count"] / int(cnt.count()) * 100)
    result.index.name = "group"
    return result.reset_index()[
        ["group", "count", "percentage", "mean", "median", "std", "min", "max", "q1", "q3"]
    ]


def summarize_correlations(
    dataframe: pd.DataFrame,
    features: tuple[str, ...] = ("temp", "atemp", "hum", "windspeed"),
    target: str = "cnt",
) -> pd.DataFrame:
    """Tính Pearson/Spearman từng biến thời tiết với mục tiêu trên cặp hợp lệ."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("Không thể tính tương quan từ DataFrame rỗng.")
    missing = [column for column in (*features, target) if column not in dataframe]
    if missing:
        raise KeyError(f"Thiếu cột để tính tương quan: {missing}")
    rows: list[dict[str, Any]] = []
    for feature in features:
        pair = dataframe[[feature, target]].apply(pd.to_numeric, errors="raise")
        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
        sample_count = int(len(pair))
        constant = sample_count >= 2 and (
            pair[feature].nunique() < 2 or pair[target].nunique() < 2
        )
        enough = sample_count >= 2 and not constant
        rows.append({
            "feature": feature,
            "target": target,
            "pearson": pair[feature].corr(pair[target], method="pearson") if enough else np.nan,
            "spearman": pair[feature].corr(pair[target], method="spearman") if enough else np.nan,
            "sample_count": sample_count,
            "status": "ok" if enough else ("constant" if constant else "insufficient_data"),
        })
    return pd.DataFrame(rows)


def summarize_binned_demand(
    dataframe: pd.DataFrame, feature: str, bin_count: int = 10
) -> pd.DataFrame:
    """Tổng hợp ``cnt`` theo các khoảng đều của biến chuẩn hóa.

    Khoảng rỗng được giữ với count=0 và mean/median=NaN. Đây là đường trung
    bình mô tả theo khoảng, không phải đường hồi quy.
    """
    values = _validated_numeric(dataframe, feature)
    cnt = _validated_numeric(dataframe, "cnt")
    if bin_count < 1:
        raise ValueError("bin_count phải từ 1 trở lên.")
    lower, upper = float(values.min()), float(values.max())
    if lower == upper:
        edges = np.array([lower - 0.5, upper + 0.5])
    else:
        edges = np.linspace(lower, upper, bin_count + 1)
    categories = pd.cut(values, bins=edges, include_lowest=True, duplicates="drop")
    work = pd.DataFrame({"bin": categories, "cnt": cnt})
    grouped = work.groupby("bin", observed=False)["cnt"]
    result = grouped.agg(count="count", mean_cnt="mean", median_cnt="median").reset_index()
    result.insert(0, "bin_lower", result["bin"].map(lambda interval: float(interval.left)).astype(float))
    result.insert(1, "bin_upper", result["bin"].map(lambda interval: float(interval.right)).astype(float))
    result["count"] = result["count"].astype(int)
    return result.drop(columns="bin")


def summarize_calendar_consistency(dataframe: pd.DataFrame) -> dict[str, int]:
    """Đối chiếu weekday UCI và quy tắc workingday = ngày thường không lễ."""
    required = {"dteday", "weekday", "holiday", "workingday"}
    missing = required - set(dataframe.columns)
    if dataframe.empty:
        raise ValueError("Không thể kiểm tra lịch từ DataFrame rỗng.")
    if missing:
        raise KeyError(f"Thiếu cột lịch: {sorted(missing)}")
    dates = pd.to_datetime(dataframe["dteday"], errors="raise")
    weekday_expected = (dates.dt.day_of_week + 1) % 7
    workingday_expected = ((dataframe["weekday"].between(1, 5)) & dataframe["holiday"].eq(0)).astype(int)
    return {
        "weekday_mismatch_count": int((dataframe["weekday"] != weekday_expected).sum()),
        "workingday_mismatch_count": int((dataframe["workingday"] != workingday_expected).sum()),
        "holiday_workingday_conflict_count": int((dataframe["holiday"].eq(1) & dataframe["workingday"].eq(1)).sum()),
    }


def _summarize_binary_hourly(
    dataframe: pd.DataFrame, group: str
) -> pd.DataFrame:
    _validated_numeric(dataframe, "cnt")
    required = {group, "hr"}
    missing = required - set(dataframe.columns)
    if missing:
        raise KeyError(f"Thiếu cột: {sorted(missing)}")
    grouped = dataframe.groupby([group, "hr"])["cnt"]
    result = grouped.agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
    result["q1"] = grouped.quantile(0.25)
    result["q3"] = grouped.quantile(0.75)
    index = pd.MultiIndex.from_product([[0, 1], range(24)], names=[group, "hr"])
    result = result.reindex(index)
    result["count"] = result["count"].fillna(0).astype(int)
    return result.reset_index()


def summarize_workingday_hourly_demand(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả thống kê tổng hợp workingday và lưới 2×24 theo giờ."""
    summary = summarize_grouped_demand(dataframe, "workingday", (0, 1))
    days = dataframe.groupby("workingday")["dteday"].nunique().reindex([0, 1], fill_value=0)
    summary["unique_days"] = summary["group"].map(days).astype(int)
    return summary, _summarize_binary_hourly(dataframe, "workingday")


def summarize_holiday_hourly_demand(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả thống kê holiday, coverage quan sát và lưới 2×24 theo giờ."""
    summary = summarize_grouped_demand(dataframe, "holiday", (0, 1))
    days = dataframe.groupby("holiday")["dteday"].nunique().reindex([0, 1], fill_value=0)
    summary["unique_days"] = summary["group"].map(days).astype(int)
    summary["observed_hours"] = summary["count"]
    summary["expected_hours"] = summary["unique_days"] * 24
    summary["missing_hours"] = summary["expected_hours"] - summary["observed_hours"]
    summary["coverage_rate"] = np.where(
        summary["expected_hours"].gt(0),
        summary["observed_hours"] / summary["expected_hours"],
        np.nan,
    )
    return summary, _summarize_binary_hourly(dataframe, "holiday")


def summarize_correlation_matrices(
    dataframe: pd.DataFrame,
    columns: tuple[str, ...] = ("temp", "atemp", "hum", "windspeed", "cnt"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tạo Pearson, Spearman và số cặp hợp lệ cho các biến định lượng chính."""
    if dataframe.empty:
        raise ValueError("Không thể tính ma trận từ DataFrame rỗng.")
    missing = [column for column in columns if column not in dataframe]
    if missing:
        raise KeyError(f"Thiếu cột cho ma trận tương quan: {missing}")
    numeric = dataframe.loc[:, columns].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    pearson = numeric.corr(method="pearson", min_periods=2)
    spearman = numeric.corr(method="spearman", min_periods=2)
    valid = numeric.notna().astype(int)
    pair_counts = valid.T.dot(valid)
    return pearson, spearman, pair_counts


def plot_target_distribution(dataframe: pd.DataFrame) -> plt.Figure:
    """Tạo histogram ``cnt`` và trả ``Figure``.

    Yêu cầu tối thiểu: gọi ``configure_plot_style``; dùng train; chọn số bins
    bằng quy tắc Freedman-Diaconis (fallback căn bậc hai khi IQR=0); vẽ đường
    mean/median tính từ ``summarize_target``; tiêu đề/nhãn/chú giải; hiển thị n,
    phạm vi timestamp và nguồn UCI. Không gọi ``save_figure`` trong hàm để test
    có thể kiểm tra title/xlabel/ylabel trước khi lưu.
    """
    configure_plot_style()
    cnt = _validated_numeric(dataframe, "cnt")
    stats = summarize_target(dataframe).iloc[0]
    n = len(cnt)
    width = 2 * stats["iqr"] * n ** (-1 / 3) if n else 0
    if width > 0 and cnt.max() > cnt.min():
        bins = math.ceil((cnt.max() - cnt.min()) / width)
    else:
        bins = math.ceil(math.sqrt(n))
    bins = max(10, min(100, bins))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(cnt, bins=bins, color="#2563EB", edgecolor="white", alpha=0.85)
    ax.axvline(stats["mean"], color="#F97316", linestyle="--", linewidth=2, label=f"Mean: {stats['mean']:.2f}")
    ax.axvline(stats["median"], color="#0F172A", linestyle=":", linewidth=2, label=f"Median: {stats['median']:.2f}")
    ax.set(title="Phân bố nhu cầu thuê xe đạp theo giờ", xlabel="Số lượt thuê xe mỗi giờ", ylabel="Số giờ quan sát")
    ax.legend()
    _add_figure_note(fig, dataframe, f"n={n:,}; bins={bins} (Freedman-Diaconis, fallback căn bậc hai)")
    return fig


def _add_figure_note(fig: plt.Figure, dataframe: pd.DataFrame, extra: str = "") -> None:
    start, end = dataframe["timestamp"].min(), dataframe["timestamp"].max()
    fig.text(0.01, 0.01, f"Phạm vi train: {start} - {end} | Nguồn: UCI Bike Sharing | {extra}", fontsize=8, color="#475569")


def plot_demand_over_time(daily: pd.DataFrame, monthly: pd.DataFrame) -> plt.Figure:
    configure_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    axes[0].plot(daily["date"], daily["observed_total"], color="#1D4ED8", linewidth=1)
    axes[0].set(title="Tổng lượt thuê quan sát theo ngày", xlabel="Ngày", ylabel="Tổng lượt thuê trên giờ có bản ghi")
    axes[1].plot(monthly["year_month"], monthly["observed_mean"], marker="o", color="#0F172A")
    incomplete = ~monthly["is_complete_scope_month"]
    axes[1].scatter(monthly.loc[incomplete, "year_month"], monthly.loc[incomplete, "observed_mean"], color="#F97316", s=70, label="Tháng chưa đầy đủ trong scope")
    axes[1].set(title="Nhu cầu trung bình mỗi giờ quan sát theo tháng", xlabel="Tháng", ylabel="Lượt thuê trung bình/giờ")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()
    fig.text(0.01, 0.005, "Không gán cnt=0 cho giờ thiếu | Nguồn: UCI Bike Sharing", fontsize=8)
    return fig


def plot_hourly_demand(hourly: pd.DataFrame, scope: pd.DataFrame) -> plt.Figure:
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(hourly["hour"], hourly["mean"], marker="o", color="#2563EB", label="Mean")
    ax.plot(hourly["hour"], hourly["median"], marker="s", color="#0F172A", alpha=.75, label="Median")
    valid = hourly.dropna(subset=["mean"])
    high, low = valid.loc[valid["mean"].idxmax()], valid.loc[valid["mean"].idxmin()]
    ax.scatter([high["hour"], low["hour"]], [high["mean"], low["mean"]], color="#F97316", s=80, zorder=3)
    ax.set(title="Nhu cầu thuê xe trung bình theo giờ", xlabel="Giờ trong ngày", ylabel="Lượt thuê trung bình mỗi giờ", xticks=range(24))
    ax.legend()
    _add_figure_note(fig, scope, f"Cao nhất: {int(high['hour'])}h; thấp nhất: {int(low['hour'])}h")
    return fig


def plot_hour_weekday_heatmap(mean: pd.DataFrame, scope: pd.DataFrame) -> plt.Figure:
    configure_plot_style()
    labels = ["Chủ nhật", "Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy"]
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.heatmap(mean, mask=mean.isna(), cmap="Blues", ax=ax, cbar_kws={"label": "Lượt thuê trung bình mỗi giờ"})
    ax.set(title="Nhu cầu trung bình theo giờ và thứ trong tuần", xlabel="Giờ trong ngày", ylabel="Thứ trong tuần")
    ax.set_yticklabels(labels, rotation=0)
    _add_figure_note(fig, scope, "weekday UCI: 0=Chủ nhật, 6=Thứ bảy (xác minh thực nghiệm)")
    return fig


def _plot_grouped_demand(
    summary: pd.DataFrame,
    scope: pd.DataFrame,
    labels: dict[int, str],
    title: str,
    xlabel: str,
    rare_threshold: int = 30,
) -> plt.Figure:
    """Vẽ mean theo nhóm và ghi n; không tạo CI từ các giờ phụ thuộc thời gian."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    names = [labels.get(int(group), f"Mã {group}") for group in summary["group"]]
    colors = ["#F97316" if count < rare_threshold else "#2563EB" for count in summary["count"]]
    bars = ax.bar(names, summary["mean"], color=colors, alpha=0.88)
    for bar, count in zip(bars, summary["count"], strict=True):
        y = bar.get_height()
        label_y = 0 if pd.isna(y) else y
        ax.annotate(f"n={int(count):,}", (bar.get_x() + bar.get_width() / 2, label_y),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel="Số lượt thuê trung bình mỗi giờ")
    ax.tick_params(axis="x", rotation=10)
    fig.subplots_adjust(bottom=0.24, top=0.88)
    _add_figure_note(fig, scope, f"Màu cam: nhóm n<{rare_threshold}; không phải khoảng tin cậy")
    return fig


def plot_seasonal_demand(summary: pd.DataFrame, scope: pd.DataFrame) -> plt.Figure:
    """Biểu đồ 05 với nhãn season trung tính do metadata còn xung đột."""
    labels = {code: f"Mùa — mã {code}" for code in range(1, 5)}
    return _plot_grouped_demand(
        summary, scope, labels, "Nhu cầu thuê xe trung bình theo mã mùa", "Nhóm mùa"
    )


def plot_weather_demand(summary: pd.DataFrame, scope: pd.DataFrame) -> plt.Figure:
    """Biểu đồ 06; weathersit là nhóm tình trạng, không phải lượng mưa mm."""
    labels = {code: f"Thời tiết — mã {code}" for code in range(1, 5)}
    return _plot_grouped_demand(
        summary, scope, labels, "Nhu cầu thuê xe theo nhóm tình trạng thời tiết",
        "Nhóm tình trạng thời tiết"
    )


def _plot_weather_scatter(
    dataframe: pd.DataFrame,
    binned: pd.DataFrame,
    correlations: pd.DataFrame,
    feature: str,
    title: str,
    xlabel: str,
) -> plt.Figure:
    """Scatter dùng chung với mean theo khoảng đều; không phải hồi quy."""
    x = _validated_numeric(dataframe, feature)
    y = _validated_numeric(dataframe, "cnt")
    row = correlations.loc[correlations["feature"].eq(feature)]
    if row.empty:
        raise ValueError(f"Bảng tương quan thiếu biến '{feature}'.")
    corr = row.iloc[0]
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x, y, s=12, alpha=0.18, color="#2563EB", edgecolors="none", label="Quan sát theo giờ")
    centers = (binned["bin_lower"] + binned["bin_upper"]) / 2
    ax.plot(centers, binned["mean_cnt"], color="#F97316", marker="o", linewidth=2,
            label="Mean cnt theo 10 khoảng đều (không phải hồi quy)")
    ax.set(title=title, xlabel=xlabel, ylabel="Số lượt thuê xe mỗi giờ")
    ax.legend()
    fig.subplots_adjust(top=0.88)
    pearson = "NaN" if pd.isna(corr["pearson"]) else f"{corr['pearson']:.4f}"
    spearman = "NaN" if pd.isna(corr["spearman"]) else f"{corr['spearman']:.4f}"
    _add_figure_note(
        fig, dataframe,
        f"n={int(corr['sample_count']):,}; Pearson={pearson}; Spearman={spearman}"
    )
    return fig


def plot_temperature_demand(
    dataframe: pd.DataFrame, binned: pd.DataFrame, correlations: pd.DataFrame
) -> plt.Figure:
    return _plot_weather_scatter(
        dataframe, binned, correlations, "temp",
        "Nhiệt độ chuẩn hóa và nhu cầu thuê xe", "Nhiệt độ chuẩn hóa"
    )


def plot_humidity_demand(
    dataframe: pd.DataFrame, binned: pd.DataFrame, correlations: pd.DataFrame
) -> plt.Figure:
    return _plot_weather_scatter(
        dataframe, binned, correlations, "hum",
        "Độ ẩm chuẩn hóa và nhu cầu thuê xe", "Độ ẩm chuẩn hóa"
    )


def plot_windspeed_demand(
    dataframe: pd.DataFrame, binned: pd.DataFrame, correlations: pd.DataFrame
) -> plt.Figure:
    return _plot_weather_scatter(
        dataframe, binned, correlations, "windspeed",
        "Tốc độ gió chuẩn hóa và nhu cầu thuê xe", "Tốc độ gió chuẩn hóa"
    )


def plot_workingday_hourly_demand(
    hourly: pd.DataFrame, summary: pd.DataFrame, scope: pd.DataFrame
) -> plt.Figure:
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    styles = {0: ("Ngày không làm việc", "#F97316"), 1: ("Ngày làm việc", "#2563EB")}
    for code, (label, color) in styles.items():
        part = hourly.loc[hourly["workingday"].eq(code)]
        n = int(summary.loc[summary["group"].eq(code), "count"].iloc[0])
        ax.plot(part["hr"], part["mean"], marker="o", color=color, label=f"{label} (n={n:,})")
    ax.set(title="Nhu cầu trung bình theo giờ và loại ngày làm việc", xlabel="Giờ trong ngày",
           ylabel="Số lượt thuê trung bình mỗi giờ", xticks=range(24))
    ax.legend()
    _add_figure_note(fig, scope, "workingday=0 gồm cuối tuần hoặc ngày lễ; không điền điểm thiếu")
    return fig


def plot_holiday_demand(summary: pd.DataFrame, scope: pd.DataFrame) -> plt.Figure:
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(9, 6))
    labels = ["Không phải ngày lễ", "Ngày lễ"]
    bars = ax.bar(labels, summary["mean"], color=["#2563EB", "#F97316"], alpha=0.88)
    ax.plot(labels, summary["median"], marker="s", color="#0F172A", label="Median")
    for bar, row in zip(bars, summary.itertuples(index=False), strict=True):
        ax.annotate(f"n={row.count:,}; {row.unique_days} ngày", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set(title="Nhu cầu thuê xe theo trạng thái ngày lễ", xlabel="Nhóm ngày",
           ylabel="Số lượt thuê trung bình mỗi giờ")
    ax.legend()
    fig.subplots_adjust(bottom=0.20)
    _add_figure_note(fig, scope, "So sánh mean/median; không so sánh tổng cnt giữa hai nhóm")
    return fig


def plot_correlation_heatmap(
    pearson: pd.DataFrame, spearman: pd.DataFrame, scope: pd.DataFrame
) -> plt.Figure:
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, matrix, title in zip(axes, (pearson, spearman), ("Pearson", "Spearman"), strict=True):
        sns.heatmap(matrix, mask=matrix.isna(), cmap="vlag", vmin=-1, vmax=1, center=0,
                    annot=True, fmt=".2f", square=True, ax=ax,
                    cbar_kws={"label": "Hệ số tương quan"})
        ax.set_title(f"Ma trận tương quan {title}")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
    fig.subplots_adjust(bottom=0.22, wspace=0.38)
    _add_figure_note(fig, scope, f"n={len(scope):,}; tương quan không hàm ý quan hệ nhân quả")
    return fig


def build_scope_report(dataframe: pd.DataFrame, boundaries: dict[str, Any]) -> dict[str, Any]:
    """Tạo báo cáo phạm vi EDA phần A."""
    train = select_eda_scope(dataframe, boundaries)
    return {
        "source": "data/processed/hour_cleaned.csv",
        "cleaned_shape": [int(dataframe.shape[0]), int(dataframe.shape[1])],
        "scope_policy": "Chỉ train dự kiến được dùng để khám phá cnt và tạo biểu đồ.",
        "scope_row_count": int(len(train)),
        "scope_start": str(train["timestamp"].min()),
        "scope_end": str(train["timestamp"].max()),
        "boundaries": boundaries,
        "leakage_controls": [
            "Không shuffle.",
            "Không dùng cnt để chọn mốc.",
            "Không khám phá cnt của validation/test để chọn đặc trưng/mô hình.",
            "Không dùng casual, registered hoặc cnt làm đầu vào dự đoán.",
        ],
        "implementation_status": {
            "phase_A_scope": "completed",
            "phase_B_temporal_patterns": "completed_technical",
            "phase_C_season_weather": "completed_technical",
            "phase_D_calendar_correlations": "completed_technical",
            "phase_E_reports_observations": "student_todo",
        },
    }


def main() -> None:
    """Chạy phần A-D; phần E chưa được gọi."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dataframe = load_cleaned_data()
    validate_eda_input(dataframe)
    boundaries = determine_temporal_boundaries(dataframe)
    report = build_scope_report(dataframe, boundaries)
    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EDA_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    EDA_SCOPE_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    train = select_eda_scope(dataframe, boundaries)
    target = summarize_target(train)
    daily, monthly = summarize_temporal_demand(train)
    hourly = summarize_hourly_demand(train)
    weekday_mean, weekday_count = summarize_weekday_hour(train)
    seasonal = summarize_grouped_demand(train, "season", (1, 2, 3, 4))
    weather = summarize_grouped_demand(train, "weathersit", (1, 2, 3, 4))
    correlations = summarize_correlations(train)
    temperature = summarize_binned_demand(train, "temp")
    humidity = summarize_binned_demand(train, "hum")
    windspeed = summarize_binned_demand(train, "windspeed")
    workingday, workingday_hourly = summarize_workingday_hourly_demand(train)
    holiday, holiday_hourly = summarize_holiday_hourly_demand(train)
    pearson, spearman, pair_counts = summarize_correlation_matrices(train)

    target.to_csv(EDA_TABLES_DIR / "target_statistics.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(EDA_TABLES_DIR / "daily_demand.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(EDA_TABLES_DIR / "monthly_demand.csv", index=False, encoding="utf-8-sig")
    hourly.to_csv(EDA_TABLES_DIR / "hourly_demand.csv", index=False, encoding="utf-8-sig")
    weekday_mean.to_csv(EDA_TABLES_DIR / "hour_weekday_mean.csv", encoding="utf-8-sig")
    weekday_count.to_csv(EDA_TABLES_DIR / "hour_weekday_count.csv", encoding="utf-8-sig")
    seasonal.to_csv(EDA_TABLES_DIR / "seasonal_demand.csv", index=False, encoding="utf-8-sig")
    weather.to_csv(EDA_TABLES_DIR / "weather_demand.csv", index=False, encoding="utf-8-sig")
    correlations.to_csv(EDA_TABLES_DIR / "weather_correlations.csv", index=False, encoding="utf-8-sig")
    temperature.to_csv(EDA_TABLES_DIR / "temperature_demand.csv", index=False, encoding="utf-8-sig")
    humidity.to_csv(EDA_TABLES_DIR / "humidity_demand.csv", index=False, encoding="utf-8-sig")
    windspeed.to_csv(EDA_TABLES_DIR / "windspeed_demand.csv", index=False, encoding="utf-8-sig")
    workingday.to_csv(EDA_TABLES_DIR / "workingday_demand.csv", index=False, encoding="utf-8-sig")
    workingday_hourly.to_csv(EDA_TABLES_DIR / "workingday_hourly_demand.csv", index=False, encoding="utf-8-sig")
    holiday.to_csv(EDA_TABLES_DIR / "holiday_demand.csv", index=False, encoding="utf-8-sig")
    holiday_hourly.to_csv(EDA_TABLES_DIR / "holiday_hourly_demand.csv", index=False, encoding="utf-8-sig")
    pearson.to_csv(EDA_TABLES_DIR / "correlation_pearson.csv", encoding="utf-8-sig")
    spearman.to_csv(EDA_TABLES_DIR / "correlation_spearman.csv", encoding="utf-8-sig")
    pair_counts.to_csv(EDA_TABLES_DIR / "correlation_pair_counts.csv", encoding="utf-8-sig")

    save_figure(plot_target_distribution(train), EDA_FIGURES_DIR / "01_target_distribution.png")
    save_figure(plot_demand_over_time(daily, monthly), EDA_FIGURES_DIR / "02_demand_over_time.png")
    save_figure(plot_hourly_demand(hourly, train), EDA_FIGURES_DIR / "03_hourly_demand.png")
    save_figure(plot_hour_weekday_heatmap(weekday_mean, train), EDA_FIGURES_DIR / "04_hour_weekday_heatmap.png")
    save_figure(plot_seasonal_demand(seasonal, train), EDA_FIGURES_DIR / "05_seasonal_demand.png")
    save_figure(plot_weather_demand(weather, train), EDA_FIGURES_DIR / "06_weather_demand.png")
    save_figure(plot_temperature_demand(train, temperature, correlations), EDA_FIGURES_DIR / "07_temperature_vs_demand.png")
    save_figure(plot_humidity_demand(train, humidity, correlations), EDA_FIGURES_DIR / "08_humidity_vs_demand.png")
    save_figure(plot_windspeed_demand(train, windspeed, correlations), EDA_FIGURES_DIR / "09_windspeed_vs_demand.png")
    save_figure(plot_workingday_hourly_demand(workingday_hourly, workingday, train), EDA_FIGURES_DIR / "10_workingday_hourly_demand.png")
    save_figure(plot_holiday_demand(holiday, train), EDA_FIGURES_DIR / "11_holiday_demand.png")
    save_figure(plot_correlation_heatmap(pearson, spearman, train), EDA_FIGURES_DIR / "12_correlation_heatmap.png")
    print(f"Đã xác định phạm vi EDA train: {report['scope_row_count']} bản ghi")
    print(f"Từ {report['scope_start']} đến {report['scope_end']}")
    from src.eda_reporting import export_eda_summary
    export_eda_summary(report)
    print("Đã tạo 12 biểu đồ, 19 bảng thống kê và 3 báo cáo tổng hợp Phần A-E từ train.")
    print("Hoàn thành kỹ thuật; nhận định và quyết định học thuật vẫn chờ nhóm xác nhận.")


if __name__ == "__main__":
    main()

