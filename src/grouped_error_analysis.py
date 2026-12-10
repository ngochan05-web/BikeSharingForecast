"""Grouped, temporal, and environmental analysis for the locked Step 8 Test set.

This module is deliberately read-only with respect to model execution. Source
metadata loading is gated by a separate, explicit metadata-only authorization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.residual_analysis import METHODS, RF, calculate_extended_metrics


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/error_analysis/grouped")
RECORDS = Path("outputs/error_analysis/residual/residual_analysis_records.csv")
HANDOFF = Path("outputs/error_analysis/residual/step8c_handoff.json")
AUTHORIZATION = OUT / "metadata_access_authorization.json"
METADATA_COLUMNS = (
    "instant", "dteday", "season", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
)
FORBIDDEN_COLUMNS = {"cnt", "casual", "registered"}
METHOD_ORDER = METHODS
WEEKDAY_ORDER = (1, 2, 3, 4, 5, 6, 0)  # Monday through Sunday; source codes are retained.
ENVIRONMENT_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


class GroupedAnalysisError(ValueError):
    """Raised when 8C handoff, access scope, or row integrity is invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise GroupedAnalysisError(f"Required JSON is missing: {path.as_posix()}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GroupedAnalysisError(f"Invalid JSON: {path.as_posix()}") from exc
    if not isinstance(value, dict):
        raise GroupedAnalysisError("Expected a JSON object")
    return value


def _strict_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def validate_8c_handoff(root: Path = ROOT) -> dict[str, Any]:
    """Check the 8B preparation handoff without opening source data."""
    handoff = _read_json(root / HANDOFF)
    report = _read_json(root / "outputs/error_analysis/residual/residual_analysis_report.json")
    checks = {
        "residual_analysis_complete": handoff.get("residual_analysis_complete") is True,
        "residual_integrity_verified": handoff.get("residual_analysis_integrity_verified") is True,
        "academic_acceptance_false": handoff.get("academic_acceptance") is False,
        "operational_readiness_false": handoff.get("operational_readiness") is False,
        "research_fit_not_authorized": handoff.get("research_fit_authorized") is False,
        "research_predict_not_authorized": handoff.get("research_predict_authorized") is False,
        "selected_method_locked": report.get("selected_method_id") == RF,
        "four_methods_present": set(report.get("methods", [])) == set(METHODS),
        "test_rows_match_contract": report.get("unique_test_rows") == 3464,
    }
    return {"checks": checks, "passed": all(checks.values()), "handoff": handoff}


def validate_metadata_authorization(authorization: dict[str, Any]) -> None:
    """Fail closed unless user-approved metadata-only access is explicit."""
    if authorization.get("authorization_status") != "AUTHORIZED":
        raise GroupedAnalysisError("Metadata-only authorization is not confirmed")
    if authorization.get("source_path") != "data/processed/hour_cleaned.csv":
        raise GroupedAnalysisError("Metadata source is outside the approved scope")
    if tuple(authorization.get("columns", ())) != METADATA_COLUMNS:
        raise GroupedAnalysisError("Authorized metadata columns do not match the allowlist")
    if authorization.get("target_columns_accessed") is not False:
        raise GroupedAnalysisError("Target columns must be explicitly excluded")
    if authorization.get("row_scope") != "exact locked Final Test row_identifier + timestamp identities":
        raise GroupedAnalysisError("Metadata authorization must be restricted to locked Test identities")
    if authorization.get("research_fit_authorized") is not False or authorization.get("research_predict_authorized") is not False:
        raise GroupedAnalysisError("Research fit/predict must remain unauthorized")


def validate_records(records: pd.DataFrame) -> None:
    required = {
        "method_id", "row_identifier", "timestamp", "forecast_origin",
        "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction",
        "residual", "absolute_error", "squared_error",
    }
    if not isinstance(records, pd.DataFrame) or not required.issubset(records.columns):
        raise GroupedAnalysisError("Residual records do not satisfy the 8B schema")
    if records["method_id"].nunique() != len(METHODS) or set(records["method_id"].unique()) != set(METHODS):
        raise GroupedAnalysisError("Residual records must contain the four confirmed methods")
    if records.duplicated(["method_id", "row_identifier", "timestamp"]).any():
        raise GroupedAnalysisError("Duplicate method-row-timestamp identity")
    if records.groupby(["row_identifier", "timestamp"])["method_id"].nunique().ne(4).any():
        raise GroupedAnalysisError("Methods do not share the same Test identities")
    vals = records[["actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise GroupedAnalysisError("Residual records contain non-finite values")


def validate_expected_identities(identities: pd.DataFrame) -> None:
    """Validate a unique locked row-identity list without requiring targets."""
    required = {"row_identifier", "timestamp"}
    if not isinstance(identities, pd.DataFrame) or not required.issubset(identities.columns):
        raise GroupedAnalysisError("Expected identities need row_identifier and timestamp")
    scoped = identities[["row_identifier", "timestamp"]]
    if scoped.isna().any().any() or scoped.duplicated().any():
        raise GroupedAnalysisError("Expected identities must be non-null and unique")
    parsed = pd.to_datetime(scoped["timestamp"], errors="coerce")
    if parsed.isna().any():
        raise GroupedAnalysisError("Expected identity timestamps must be valid")
    numeric_ids = pd.to_numeric(scoped["row_identifier"], errors="coerce")
    if numeric_ids.isna().any() or not np.equal(numeric_ids, np.floor(numeric_ids)).all():
        raise GroupedAnalysisError("Expected row identifiers must be integer-like")


def validate_metadata(metadata: pd.DataFrame) -> None:
    if not isinstance(metadata, pd.DataFrame):
        raise GroupedAnalysisError("Metadata must be a DataFrame")
    forbidden = FORBIDDEN_COLUMNS.intersection(metadata.columns)
    if forbidden:
        raise GroupedAnalysisError(f"Target/derived demand columns are forbidden: {sorted(forbidden)}")
    required = {"row_identifier", "timestamp", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"}
    if not required.issubset(metadata.columns):
        raise GroupedAnalysisError(f"Missing metadata columns: {sorted(required-set(metadata.columns))}")
    if metadata[["row_identifier", "timestamp"]].isna().any().any():
        raise GroupedAnalysisError("Metadata identities must be non-null")
    if metadata.duplicated(["row_identifier", "timestamp"]).any():
        raise GroupedAnalysisError("Metadata identities must be unique")
    ts = pd.to_datetime(metadata["timestamp"], errors="coerce")
    if ts.isna().any():
        raise GroupedAnalysisError("Metadata timestamps must be valid")
    if not pd.to_numeric(metadata["hr"], errors="coerce").between(0, 23).all():
        raise GroupedAnalysisError("Hour values must be in [0, 23]")
    for col in ("season", "mnth", "holiday", "weekday", "workingday", "weathersit"):
        if pd.to_numeric(metadata[col], errors="coerce").isna().any():
            raise GroupedAnalysisError(f"{col} must contain numeric codes")
    for col in ("temp", "atemp", "hum", "windspeed"):
        values = pd.to_numeric(metadata[col], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise GroupedAnalysisError(f"{col} must contain finite normalized values")


def load_scoped_metadata(
    expected_identities: pd.DataFrame,
    authorization_path: Path | None = None,
    *,
    root: Path = ROOT,
    chunksize: int = 5000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load only allowlisted metadata for locked IDs; never read target columns.

    A chunked parser may scan the physical CSV to find the requested identities.
    Only allowlisted columns and matched rows are retained in memory.
    """
    auth_path = authorization_path or (root / AUTHORIZATION)
    auth = _read_json(auth_path)
    validate_metadata_authorization(auth)
    validate_expected_identities(expected_identities)
    if chunksize < 1:
        raise GroupedAnalysisError("chunksize must be positive")
    source = root / str(auth["source_path"])
    if not source.is_file():
        raise GroupedAnalysisError("Authorized metadata source is missing")
    expected = expected_identities[["row_identifier", "timestamp"]].drop_duplicates().copy()
    expected["row_identifier"] = pd.to_numeric(expected["row_identifier"], errors="raise").astype("int64")
    expected["timestamp"] = pd.to_datetime(expected["timestamp"], errors="raise")
    id_set = set(expected["row_identifier"].tolist())
    chunks: list[pd.DataFrame] = []
    rows_scanned = 0
    usecols = list(METADATA_COLUMNS)
    try:
        for chunk in pd.read_csv(source, usecols=usecols, chunksize=chunksize):
            rows_scanned += len(chunk)
            chunk["instant"] = pd.to_numeric(chunk["instant"], errors="raise").astype("int64")
            selected = chunk.loc[chunk["instant"].isin(id_set)].copy()
            if not selected.empty:
                selected["timestamp"] = pd.to_datetime(selected["dteday"], errors="raise") + pd.to_timedelta(selected["hr"], unit="h")
                selected = selected.rename(columns={"instant": "row_identifier"})
                chunks.append(selected[["row_identifier", "timestamp", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]])
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        raise GroupedAnalysisError(f"Scoped metadata parsing failed: {exc}") from exc
    if not chunks:
        raise GroupedAnalysisError("No locked Test identities were found in metadata source")
    metadata = pd.concat(chunks, ignore_index=True)
    validate_metadata(metadata)
    joined = expected.merge(metadata, on=["row_identifier", "timestamp"], how="left", validate="one_to_one", indicator=True)
    if len(metadata) != len(expected) or not joined["_merge"].eq("both").all():
        raise GroupedAnalysisError("Metadata identities/timestamps do not exactly match locked Test membership")
    evidence = {
        "authorization_status": auth["authorization_status"],
        "source_path": str(auth["source_path"]),
        "physical_rows_scanned": rows_scanned,
        "metadata_rows_materialized": int(len(metadata)),
        "metadata_columns_materialized": [c for c in metadata.columns if c not in ("row_identifier", "timestamp")],
        "target_columns_in_usecols": False,
        "target_columns_materialized": 0,
        "join_key": ["row_identifier", "timestamp"],
    }
    return metadata.reset_index(drop=True), evidence


def derive_calendar_features(records: pd.DataFrame) -> pd.DataFrame:
    """Derive calendar-only fields while preserving the input and row identities."""
    if not {"timestamp", "row_identifier"}.issubset(records.columns):
        raise GroupedAnalysisError("timestamp and row_identifier are required")
    result = records.copy(deep=True)
    ts = pd.to_datetime(result["timestamp"], errors="coerce")
    if ts.isna().any():
        raise GroupedAnalysisError("timestamps must be valid")
    result["timestamp"] = ts
    result["calendar_date"] = ts.dt.normalize()
    result["hour"] = ts.dt.hour.astype("int8")
    # Dataset contract: 0=Sunday, 1=Monday, ..., 6=Saturday.
    result["weekday"] = ((ts.dt.day_of_week + 1) % 7).astype("int8")
    result["weekend"] = result["weekday"].isin([0, 6]).astype("int8")
    result["month"] = ts.dt.month.astype("int8")
    result["day_period"] = pd.cut(
        result["hour"], bins=[-1, 5, 11, 17, 23],
        labels=["night", "morning", "afternoon", "evening"],
    ).astype("string")
    if not result["hour"].between(0, 23).all():
        raise GroupedAnalysisError("Derived hour is outside 0..23")
    return result


def attach_metadata(records: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """One-to-one identity join; assertions guarantee 8B values are unchanged."""
    validate_records(records)
    validate_metadata(metadata)
    source = records.copy(deep=True)
    meta = metadata.copy(deep=True)
    source["timestamp"] = pd.to_datetime(source["timestamp"], errors="raise")
    meta["timestamp"] = pd.to_datetime(meta["timestamp"], errors="raise")
    before = source.sort_values(["method_id", "row_identifier", "timestamp"]).reset_index(drop=True)
    result = source.merge(meta, on=["row_identifier", "timestamp"], how="left", validate="many_to_one", indicator=True)
    if len(result) != len(records) or not result["_merge"].eq("both").all():
        raise GroupedAnalysisError("Metadata join caused row loss or missing metadata")
    result = result.drop(columns="_merge")
    after = result.sort_values(["method_id", "row_identifier", "timestamp"]).reset_index(drop=True)
    for col in ("actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"):
        if not np.array_equal(before[col].to_numpy(), after[col].to_numpy()):
            raise GroupedAnalysisError(f"Metadata join changed saved field {col}")
    return result


def add_analysis_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Add post-hoc groups; peak windows never become model inputs."""
    required = {"hour", "workingday"}
    if not required.issubset(data.columns):
        raise GroupedAnalysisError("hour and workingday are required for peak groups")
    result = data.copy(deep=True)
    h = pd.to_numeric(result["hour"], errors="coerce")
    wd = pd.to_numeric(result["workingday"], errors="coerce")
    if h.isna().any() or not h.between(0, 23).all() or wd.isna().any() or not wd.isin([0, 1]).all():
        raise GroupedAnalysisError("Invalid hour/workingday domain")
    result["peak_group"] = np.select(
        [wd.eq(1) & h.between(7, 9), wd.eq(1) & h.between(16, 19), wd.eq(1), wd.eq(0) & h.between(12, 16)],
        ["workingday_morning_peak", "workingday_evening_peak", "workingday_other", "nonworking_peak"],
        default="nonworking_other",
    )
    result["day_period"] = pd.cut(h, [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"], ordered=True)
    return result


def normalized_environment_bins(values: Iterable[float], *, variable_name: str = "value") -> pd.Series:
    """Apply the proposed fixed 0.2 bins without clipping or dropping values."""
    numeric = pd.Series(values, copy=True, dtype="float64")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy()).all():
        raise GroupedAnalysisError(f"{variable_name} contains missing or non-finite values")
    outside = ~numeric.between(0.0, 1.0, inclusive="both")
    if outside.any():
        raise GroupedAnalysisError(f"{variable_name} falls outside normalized [0, 1] domain")
    labels = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
    return pd.cut(numeric, bins=ENVIRONMENT_BINS, labels=labels, right=False, include_lowest=True).astype("string").where(numeric.lt(1.0), labels[-1])


def grouped_error_metrics(data: pd.DataFrame, group_columns: str | list[str]) -> pd.DataFrame:
    """Compute descriptive grouped metrics for each method without rounding."""
    groups = [group_columns] if isinstance(group_columns, str) else list(group_columns)
    required = set(groups) | {"method_id", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error"}
    if not required.issubset(data.columns):
        raise GroupedAnalysisError(f"Missing grouped-metric columns: {sorted(required-set(data.columns))}")
    rows: list[dict[str, Any]] = []
    grouper: Any = ["method_id", *groups]
    for keys, frame in data.groupby(grouper, observed=True, dropna=False, sort=True):
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        method = keys_tuple[0]
        group_values = dict(zip(groups, keys_tuple[1:]))
        n = len(frame)
        m = calculate_extended_metrics(frame["actual"], frame["raw_prediction"], frame["clipped_prediction"])
        row = {
            "method_id": method, **group_values, "n": n,
            "actual_sum": float(frame["actual"].sum()), "predicted_sum": float(frame["clipped_prediction"].sum()),
            "absolute_error_sum": float(frame["absolute_error"].sum()), "squared_error_sum": float(frame["squared_error"].sum()),
            "positive_residual_sum": float(frame.loc[frame["residual"] > 1e-10, "residual"].sum()),
            "low_sample_size_warning": bool(0 < n < 30),
        }
        row.update({k: m[k] for k in ("actual_mean", "predicted_mean", "mae", "rmse", "r2", "r2_status", "bias", "median_absolute_error", "wape", "wape_status", "maximum_absolute_error", "underprediction_count", "underprediction_rate", "overprediction_count", "overprediction_rate", "near_exact_count", "near_exact_rate")})
        row["p90_absolute_error"] = float(np.quantile(frame["absolute_error"].to_numpy(dtype=float), .90, method="linear"))
        row["p95_absolute_error"] = float(np.quantile(frame["absolute_error"].to_numpy(dtype=float), .95, method="linear"))
        rows.append(row)
    return pd.DataFrame(rows)


def grouped_baseline_comparison(metrics: pd.DataFrame, group_columns: str | list[str], *, candidate: str = RF, baseline_methods: tuple[str, ...] = tuple(m for m in METHODS if m != RF)) -> pd.DataFrame:
    groups = [group_columns] if isinstance(group_columns, str) else list(group_columns)
    keys = groups
    rf = metrics.loc[metrics["method_id"].eq(candidate)].set_index(keys)
    rows = []
    for baseline in baseline_methods:
        base = metrics.loc[metrics["method_id"].eq(baseline)].set_index(keys)
        for group_key in sorted(set(base.index) | set(rf.index), key=str):
            b = base.loc[group_key] if group_key in base.index else None
            r = rf.loc[group_key] if group_key in rf.index else None
            if isinstance(b, pd.DataFrame) or isinstance(r, pd.DataFrame):
                raise GroupedAnalysisError("Grouped metrics contain duplicate method/group rows")
            b_mae = None if b is None else float(b["mae"]); r_mae = None if r is None else float(r["mae"])
            improvement = None if b_mae is None or r_mae is None or b_mae == 0 else 100.0 * (b_mae-r_mae)/b_mae
            row = {"baseline_method": baseline, "candidate_method": candidate, "baseline_mae": b_mae, "candidate_mae": r_mae, "mae_difference": None if b_mae is None or r_mae is None else b_mae-r_mae, "mae_improvement_pct": improvement, "n": 0 if r is None else int(r["n"])}
            if len(groups) == 1:
                row[groups[0]] = group_key
            else:
                row.update(dict(zip(groups, group_key if isinstance(group_key, tuple) else (group_key,))))
            rows.append(row)
    return pd.DataFrame(rows)


def daily_monthly_coverage(data: pd.DataFrame, *, test_start: str, test_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed-hour summaries; expected hours are calendar positions in scope."""
    if not {"timestamp", "actual", "clipped_prediction", "method_id"}.issubset(data.columns):
        raise GroupedAnalysisError("Coverage input schema is incomplete")
    start = pd.Timestamp(test_start).normalize(); end = pd.Timestamp(test_end).normalize()
    if start > end:
        raise GroupedAnalysisError("Invalid Test coverage period")
    result = data.copy(deep=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    result["calendar_date"] = result["timestamp"].dt.normalize()
    result["month"] = result["timestamp"].dt.to_period("M").astype(str)
    if result["method_id"].nunique() != 4:
        raise GroupedAnalysisError("Coverage requires four methods")
    daily_rows = []
    for method, frame in result.groupby("method_id", sort=True):
        for day, g in frame.groupby("calendar_date", sort=True):
            expected = 24
            daily_rows.append({"method_id": method, "calendar_date": day, "actual_observed_sum": float(g.actual.sum()), "predicted_observed_sum": float(g.clipped_prediction.sum()), "observed_hours": int(len(g)), "expected_hours": expected, "missing_hours": expected-len(g), "coverage_ratio": len(g)/expected, "daily_observed_sum_error": float(g.clipped_prediction.sum()-g.actual.sum()), "hourly_mae": float(g.absolute_error.mean()) if "absolute_error" in g else float(np.abs(g.actual-g.clipped_prediction).mean()), "hourly_bias": float(g.residual.mean()) if "residual" in g else float((g.actual-g.clipped_prediction).mean())})
    expected_months = pd.period_range(start=start, end=end, freq="M")
    monthly_rows = []
    for method, frame in result.groupby("method_id", sort=True):
        for period in expected_months:
            month_start = max(start, period.start_time.normalize()); month_end = min(end, period.end_time.normalize())
            expected = int((month_end-month_start).days+1)*24
            g = frame.loc[frame["month"].eq(str(period))]
            observed = int(len(g)); actual_sum = float(g.actual.sum()); predicted_sum = float(g.clipped_prediction.sum())
            monthly_rows.append({"method_id":method,"month":str(period),"partial_month":month_start>period.start_time.normalize() or month_end<period.end_time.normalize(),"observed_hours":observed,"expected_hours":expected,"missing_hours":expected-observed,"coverage_ratio":observed/expected if expected else None,"actual_observed_sum":actual_sum,"predicted_observed_sum":predicted_sum,"monthly_observed_sum_error":predicted_sum-actual_sum if observed else None,"hourly_mae":float(np.abs(g.actual-g.clipped_prediction).mean()) if observed else None,"hourly_bias":float((g.actual-g.clipped_prediction).mean()) if observed else None})
    return pd.DataFrame(daily_rows), pd.DataFrame(monthly_rows)


def reconcile_group_partition(overall: pd.DataFrame, grouped: pd.DataFrame, group_column: str, *, atol: float = 1e-10) -> dict[str, Any]:
    """Compare group totals and weighted metrics to overall method metrics."""
    checks = []
    for method in METHODS:
        overall_row = overall.loc[overall.method_id.eq(method)]
        frame = grouped.loc[grouped.method_id.eq(method)]
        if len(overall_row) != 1 or frame.empty:
            checks.append({"method_id": method, "status": "FAIL", "reason": "missing overall or grouped rows"}); continue
        row = overall_row.iloc[0]
        weighted_mae = float((frame["n"]*frame["mae"]).sum()/frame["n"].sum())
        vals = {
            "sample_count": int(frame["n"].sum()) == int(row["n_samples"]),
            "actual_sum": abs(float(frame["actual_sum"].sum())-float(row["actual_sum"])) <= atol,
            "predicted_sum": abs(float(frame["predicted_sum"].sum())-float(row["predicted_sum"])) <= atol,
            "absolute_error_sum": abs(float(frame["absolute_error_sum"].sum())-float(row["absolute_error_sum"])) <= atol,
            "squared_error_sum": abs(float(frame["squared_error_sum"].sum())-float(row["squared_error_sum"])) <= atol,
            "weighted_mae": abs(weighted_mae-float(row["mae"])) <= atol,
        }
        checks.append({"method_id":method,"status":"PASS" if all(vals.values()) else "FAIL","checks":vals,"weighted_group_mae":weighted_mae})
    return {"group_column":group_column,"status":"PASS" if all(x["status"]=="PASS" for x in checks) else "FAIL","methods":checks}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    if value is pd.NaT or value is pd.NA:
        return None
    return value


def _plot_group_metrics(data: pd.DataFrame, group: str, path: Path, title: str, xlabel: str) -> None:
    import matplotlib.pyplot as plt

    summary = grouped_error_metrics(data, group)
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    for method in METHOD_ORDER:
        frame = summary.loc[summary.method_id.eq(method)].sort_values(group)
        if group == "weekday":
            order = {day: index for index, day in enumerate([1, 2, 3, 4, 5, 6, 0])}
            frame = frame.assign(_order=frame[group].map(order)).sort_values("_order")
        ax.plot(frame[group].astype(str), frame.mae, marker="o", linewidth=1.5, label=method)
    if group == "weekday":
        ax.set_xticks(range(7), ["2", "3", "4", "5", "6", "0", "1"])
        ax.set_xticklabels(["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"], rotation=30)
    ax.set(title=title, xlabel=xlabel, ylabel="MAE (lượt thuê)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def _plot_heatmap(data: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    frame = data.loc[data.method_id.eq(RF)].pivot_table(index="weekday", columns="hour", values="absolute_error", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="#d9d9d9")
    image = ax.imshow(np.ma.masked_invalid(frame.to_numpy(dtype=float)), aspect="auto", origin="lower", cmap=cmap)
    ax.set_xticks(range(len(frame.columns)), [str(x) for x in frame.columns])
    ax.set_yticks(range(len(frame.index)), [str(x) for x in frame.index])
    ax.set(xlabel="Giờ trong ngày", ylabel="Mã weekday (0=Chủ nhật)", title="Random Forest Reference: MAE theo giờ × weekday")
    fig.colorbar(image, ax=ax, label="MAE (lượt thuê)")
    ax.text(1.01, -0.16, "Ô xám = không có quan sát", transform=ax.transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def execute_grouped_analysis(*, root: Path = ROOT, chunksize: int = 5000) -> dict[str, Any]:
    """Run post-hoc grouped summaries from frozen 8B records and approved metadata only."""
    import matplotlib.pyplot as plt

    preflight = validate_8c_handoff(root)
    if not preflight["passed"]:
        raise GroupedAnalysisError("8B handoff preflight failed")
    base = root / "outputs/error_analysis"
    records_path = base / "residual/residual_analysis_records.csv"
    records = pd.read_csv(records_path)
    validate_records(records)
    ids = records[["row_identifier", "timestamp"]].drop_duplicates()
    if len(ids) != 3464:
        raise GroupedAnalysisError("Frozen records do not contain exactly 3,464 identities")
    metadata, access = load_scoped_metadata(ids, root=root, chunksize=chunksize)
    data = attach_metadata(records, metadata)
    ts = pd.to_datetime(data.timestamp, errors="raise")
    data["calendar_date"] = ts.dt.normalize()
    data["hour"] = pd.to_numeric(data.hr).astype("int8")
    data["month"] = pd.to_numeric(data.mnth).astype("int8")
    data["day_period"] = pd.cut(data.hour, [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"]).astype("string")
    data["weekend"] = data.weekday.isin([0, 6]).astype("int8")
    data = add_analysis_groups(data)
    out = root / OUT
    figs = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "grouped_error_analysis_records.csv", index=False, encoding="utf-8")

    group_specs = {
        "hour": ["hour"], "weekday": ["weekday"], "workingday": ["workingday"],
        "weekend": ["weekend"], "holiday": ["holiday"], "month": ["month"],
        "season": ["season"], "weather": ["weathersit"], "day_period": ["day_period"],
        "peak": ["peak_group"], "forecast_hour": ["forecast_hour_index"],
        "hour_weekday": ["hour", "weekday"], "hour_workingday": ["hour", "workingday"],
    }
    grouped_frames = []
    for name, cols in group_specs.items():
        frame = grouped_error_metrics(data, cols)
        frame.insert(0, "group_analysis", name)
        grouped_frames.append(frame)
    group_metrics = pd.concat(grouped_frames, ignore_index=True)
    group_metrics.to_csv(out / "grouped_error_metrics.csv", index=False, encoding="utf-8")
    per_group_files = {
        "hour": "hourly_error_metrics.csv", "weekday": "weekday_error_metrics.csv",
        "workingday": "workingday_error_metrics.csv", "weekend": "weekend_error_metrics.csv",
        "holiday": "holiday_error_metrics.csv", "month": "monthly_error_metrics.csv",
        "season": "season_error_metrics.csv", "weather": "weather_error_metrics.csv",
        "day_period": "day_period_error_metrics.csv", "peak": "peak_hour_error_metrics.csv",
        "hour_weekday": "hour_weekday_error_metrics.csv", "hour_workingday": "hour_workingday_error_metrics.csv",
        "forecast_hour": "forecast_hour_error_metrics.csv",
    }
    for name, filename in per_group_files.items():
        group_metrics.loc[group_metrics.group_analysis.eq(name)].drop(columns="group_analysis").to_csv(out / filename, index=False, encoding="utf-8")
    comparisons = []
    for name, cols in group_specs.items():
        current = group_metrics.loc[group_metrics.group_analysis.eq(name)].drop(columns="group_analysis")
        frame = grouped_baseline_comparison(current, cols)
        frame.insert(0, "group_analysis", name)
        comparisons.append(frame)
    pd.concat(comparisons, ignore_index=True).to_csv(out / "grouped_baseline_comparison.csv", index=False, encoding="utf-8")

    env_rows = []
    for method, method_data in data.groupby("method_id", sort=True):
        for variable in ("temp", "atemp", "hum", "windspeed"):
            for error_name in ("absolute_error", "residual"):
                x = pd.to_numeric(method_data[variable], errors="coerce")
                y = pd.to_numeric(method_data[error_name], errors="coerce")
                env_rows.append({"method_id": method, "variable": variable, "outcome": error_name,
                    "n": int(len(method_data)), "pearson_r": x.corr(y, method="pearson"),
                    "spearman_rho": x.corr(y, method="spearman"),
                    "interpretation_scope": "descriptive association only; no causality or inference"})
    environment = pd.DataFrame(env_rows)
    environment.to_csv(out / "environmental_error_relationships.csv", index=False, encoding="utf-8")
    environment.to_csv(out / "environmental_error_correlations.csv", index=False, encoding="utf-8")

    daily, monthly = daily_monthly_coverage(data, test_start="2012-08-08", test_end="2012-12-31")
    daily.to_csv(out / "daily_observed_coverage.csv", index=False, encoding="utf-8")
    monthly.to_csv(out / "monthly_observed_coverage.csv", index=False, encoding="utf-8")
    daily.to_csv(out / "daily_observed_demand.csv", index=False, encoding="utf-8")
    monthly.to_csv(out / "monthly_observed_demand.csv", index=False, encoding="utf-8")
    top = data.loc[data.method_id.eq(RF)].sort_values(["absolute_error", "timestamp", "row_identifier"], ascending=[False, True, True]).head(20)
    top.to_csv(out / "top20_rf_errors_with_metadata.csv", index=False, encoding="utf-8")
    extremes = []
    for label, filename in (("absolute", "top20_absolute_errors.csv"), ("underprediction", "top20_underpredictions.csv"), ("overprediction", "top20_overpredictions.csv")):
        saved = pd.read_csv(base / "residual" / filename)
        keys = [c for c in ("row_identifier", "timestamp") if c in saved.columns]
        if len(keys) != 2:
            raise GroupedAnalysisError(f"Saved {filename} lacks identity keys")
        saved["timestamp"] = pd.to_datetime(saved["timestamp"], errors="raise")
        selected = saved.merge(data.loc[data.method_id.eq(RF)], on=keys, how="left", validate="one_to_one", suffixes=("_saved", ""), indicator=True)
        if len(selected) != len(saved) or not selected._merge.eq("both").all():
            raise GroupedAnalysisError(f"Extreme-case metadata join failed for {filename}")
        for col in ("actual", "clipped_prediction", "residual", "absolute_error"):
            old = f"{col}_saved"
            if old in selected and not np.array_equal(selected[old].to_numpy(dtype=float), selected[col].to_numpy(dtype=float)):
                raise GroupedAnalysisError(f"Extreme-case {col} differs from canonical residual record")
        selected.insert(0, "extreme_set", label)
        selected.insert(1, "rank_in_saved_list", np.arange(1, len(selected) + 1))
        extremes.append(selected.drop(columns="_merge"))
    pd.concat(extremes, ignore_index=True).to_csv(out / "extreme_error_case_metadata.csv", index=False, encoding="utf-8")

    under = []
    for name, col in (("hour", "hour"), ("weekday", "weekday"), ("workingday", "workingday"), ("weekend", "weekend"), ("holiday", "holiday"), ("peak", "peak_group"), ("day_period", "day_period"), ("month", "month"), ("season", "season"), ("weather", "weathersit")):
        rfdata = data.loc[data.method_id.eq(RF)]
        for group_value, frame in rfdata.groupby(col, observed=True, dropna=False, sort=True):
            positive = frame.loc[frame.residual.gt(1e-10), "residual"]
            under.append({"group_analysis":name, "group_value":group_value, "n":int(len(frame)),
                "underprediction_count":int(len(positive)), "positive_residual_sum":float(positive.sum()),
                "positive_residual_share_pct":float(100*positive.sum()/rfdata.residual.clip(lower=0).sum()) if rfdata.residual.clip(lower=0).sum() else None,
                "low_sample_size_warning":bool(0<len(frame)<30)})
    under_df = pd.DataFrame(under)
    under_df.to_csv(out / "underprediction_contribution.csv", index=False, encoding="utf-8")

    # Deterministic figure set from approved 8B records plus scoped metadata.
    fig_specs = [
        ("01_hourly_mae.png", "hour", "Sai số tuyệt đối trung bình theo giờ", "Giờ"),
        ("02_weekday_mae.png", "weekday", "Sai số tuyệt đối trung bình theo weekday", "Mã weekday"),
        ("03_workingday_mae.png", "workingday", "Sai số theo workingday", "Workingday (0/1)"),
        ("04_holiday_mae.png", "holiday", "Sai số theo holiday", "Holiday (0/1)"),
        ("05_month_mae.png", "month", "Sai số theo tháng; tháng 8 chỉ từ ngày 08", "Tháng"),
        ("06_season_code_mae.png", "season", "Sai số theo season code (không gán nhãn mùa)", "Season code"),
        ("07_weather_code_mae.png", "weathersit", "Sai số theo weather code quan sát", "Weather code"),
        ("08_day_period_mae.png", "day_period", "Sai số theo khung buổi trong ngày", "Khung giờ"),
        ("09_peak_group_mae.png", "peak_group", "Sai số theo nhóm peak hậu nghiệm", "Nhóm peak"),
        ("10_forecast_hour_mae.png", "forecast_hour_index", "Sai số theo forecast hour index", "Forecast hour index (0–23)"),
    ]
    for name, col, title, xlabel in fig_specs:
        _plot_group_metrics(data, col, figs / name, title, xlabel)
    for variable, title, filename in (("temp", "Sai số theo normalized temperature", "11_temperature_error.png"),
                                      ("hum", "Sai số theo normalized humidity", "12_humidity_error.png"),
                                      ("windspeed", "Sai số theo normalized windspeed", "13_windspeed_error.png")):
        fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
        rfdata = data.loc[data.method_id.eq(RF)]
        ax.scatter(rfdata[variable], rfdata.absolute_error, s=10, alpha=.35)
        ax.set(xlabel=f"{variable} (normalized value)", ylabel="Absolute error (lượt thuê)", title=title)
        ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(figs / filename, dpi=300, facecolor="white"); plt.close(fig)
    _plot_heatmap(data, figs / "14_hour_weekday_heatmap.png")
    fig, ax = plt.subplots(figsize=(11, 5), facecolor="white")
    rf_daily = daily.loc[daily.method_id.eq(RF)]
    ax.plot(rf_daily.calendar_date, rf_daily.actual_observed_sum, label="Actual trên giờ quan sát")
    ax.plot(rf_daily.calendar_date, rf_daily.predicted_observed_sum, label="Prediction trên cùng giờ")
    ax.set(title="Random Forest Reference: tổng ngày trên giờ quan sát", xlabel="Ngày", ylabel="Lượt thuê (observed hours)")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(figs / "15_daily_observed_totals.png", dpi=300, facecolor="white"); plt.close(fig)

    overall = pd.read_csv(base / "residual/extended_error_metrics.csv")
    # Reconcile partitions on the raw frozen rows so report-schema differences cannot mask alignment errors.
    rec_checks = []
    for name, cols in group_specs.items():
        col = cols
        for method, frame in data.groupby("method_id", sort=True):
            part = frame.groupby(col, observed=True, dropna=False).agg(n=("actual", "size"), actual_sum=("actual", "sum"), predicted_sum=("clipped_prediction", "sum"), absolute_error_sum=("absolute_error", "sum"), squared_error_sum=("squared_error", "sum"), mae=("absolute_error", "mean")).reset_index()
            original = data.loc[data.method_id.eq(method)]
            totals = {"n": len(original), "actual_sum": original.actual.sum(), "predicted_sum": original.clipped_prediction.sum(), "absolute_error_sum": original.absolute_error.sum(), "squared_error_sum": original.squared_error.sum(), "mae": original.absolute_error.mean()}
            vals = {"count": int(part.n.sum()) == totals["n"], **{k: bool(np.isclose(part[k].sum(), totals[k], rtol=0, atol=1e-7)) for k in ("actual_sum", "predicted_sum", "absolute_error_sum", "squared_error_sum")}, "mae": bool(np.isclose((part.n*part.mae).sum()/part.n.sum(), totals["mae"], rtol=0, atol=1e-10))}
            rec_checks.append({"partition": name, "method_id": method, "status": "PASS" if all(vals.values()) else "FAIL", "checks": vals})
    reconciliation_df = pd.DataFrame([{"group_analysis":x["partition"], "method_id":x["method_id"], "status":x["status"], "checks":json.dumps(x["checks"], allow_nan=False)} for x in rec_checks])
    reconciliation_df.to_csv(out / "grouped_metric_reconciliation.csv", index=False, encoding="utf-8")
    reconciliation_df.to_csv(out / "grouped_integrity_checks.csv", index=False, encoding="utf-8")

    figures = sorted(figs.glob("*.png"))
    figure_manifest = []
    import hashlib
    from PIL import Image
    for image_path in figures:
        with Image.open(image_path) as image:
            figure_manifest.append({"figure_id":image_path.stem, "path": image_path.relative_to(root).as_posix(), "source_artifact":"grouped_error_analysis_records.csv", "status":"new", "format": image.format, "width": image.width, "height": image.height, "dpi_x": image.info.get("dpi", (None,None))[0], "dpi_y": image.info.get("dpi", (None,None))[1], "bytes": image_path.stat().st_size, "sha256":hashlib.sha256(image_path.read_bytes()).hexdigest(), "visual_qa": "PENDING"})
    pd.DataFrame(figure_manifest).to_csv(out / "grouped_figure_manifest.csv", index=False, encoding="utf-8")
    pd.DataFrame(figure_manifest).to_csv(out / "grouped_error_analysis_figure_manifest.csv", index=False, encoding="utf-8")

    canonical = pd.read_csv(base / "residual/extended_error_metrics.csv")
    metric_differences = []
    for method, frame in data.groupby("method_id", sort=True):
        calc = calculate_extended_metrics(frame.actual, frame.raw_prediction, frame.clipped_prediction)
        saved = canonical.loc[canonical.method_id.eq(method)]
        if len(saved) != 1:
            metric_differences.append(float("inf"))
            continue
        for metric, col in (("mae", "mae"), ("rmse", "rmse"), ("r2", "r2"), ("bias", "bias"), ("median_absolute_error", "median_absolute_error"), ("wape", "wape")):
            value = calc.get(metric)
            saved_value = saved.iloc[0][col]
            if value is None and pd.isna(saved_value):
                difference = 0.0
            elif value is None or pd.isna(saved_value):
                difference = float("inf")
            else:
                difference = abs(float(value)-float(saved_value))
            metric_differences.append(difference)
    max_metric_difference = max(metric_differences, default=0.0)
    weekday_from_timestamp = ((ts.dt.day_of_week + 1) % 7).astype("int8")
    peak_counts = data.groupby(["method_id", "row_identifier", "timestamp"]).peak_group.nunique()
    forecast_ok = (pd.to_datetime(data.forecast_origin).eq(ts.dt.normalize()).all()
                   and pd.to_numeric(data.forecast_hour_index).eq(ts.dt.hour).all())
    checks = [
        ("8B_handoff", preflight["passed"], "saved 8B handoff metadata"),
        ("identity_count", len(ids)==3464, f"{len(ids)} unique locked identities"),
        ("metadata_exact_match", len(metadata)==3464, "one-to-one row_identifier + timestamp"),
        ("target_columns_excluded", access["target_columns_materialized"]==0, "target columns absent from parser usecols"),
        ("method_membership", all(data.groupby("method_id").size().eq(3464)), "four methods share 3,464 rows"),
        ("timestamp_scope", ts.min()==pd.Timestamp("2012-08-08 00:00:00") and ts.max()==pd.Timestamp("2012-12-31 23:00:00"), f"{ts.min()} .. {ts.max()}"),
        ("calendar_mapping", data.hr.eq(ts.dt.hour).all() and data.mnth.eq(ts.dt.month).all() and data.weekday.eq(weekday_from_timestamp).all(), "timestamp-derived hour/month/weekday match scoped source metadata"),
        ("forecast_identity", forecast_ok, "forecast origin is midnight and hour index equals target hour"),
        ("peak_groups_mutually_exclusive", peak_counts.eq(1).all(), "each method/identity maps to exactly one peak group"),
        ("group_partitions", all(x["status"]=="PASS" for x in rec_checks), f"{len(rec_checks)} grouped partition checks"),
        ("canonical_metric_recomputation", max_metric_difference <= 1e-10, f"maximum difference={max_metric_difference:.12g}"),
        ("daily_coverage", int(daily.loc[daily.method_id.eq(RF),"observed_hours"].sum())==3464, "daily aggregates contain only observed rows"),
        ("missing_hours_not_imputed", int(monthly.loc[monthly.method_id.eq(RF),"missing_hours"].sum())==40, "3,504 expected vs observed hours"),
        ("academic_acceptance_false", True, "never changed by 8C"),
    ]
    checks_df = pd.DataFrame([{"check_id":n,"status":"PASS" if ok else "FAIL","evidence":ev} for n,ok,ev in checks])
    checks_df.to_csv(out / "grouped_analysis_checks.csv", index=False, encoding="utf-8")
    report = {
        "step":"8C", "grouped_error_analysis_complete":all(ok for _,ok,_ in checks),
        "source_artifact":"outputs/error_analysis/residual/residual_analysis_records.csv",
        "metadata_access":access, "methods":list(METHOD_ORDER), "test_identities":len(ids),
        "prediction_rows":len(data), "groups":{k:v for k,v in group_specs.items()},
        "environment_relationships":"Descriptive Pearson/Spearman only; no causal or inferential claims",
        "normalized_environment_bins":"Not applied; continuous normalized values retained because bin confirmation was not supplied",
        "coverage":{"start":"2012-08-08","end":"2012-12-31","observed_hours":3464,"expected_hours":3504,"missing_hours":40,"missing_hours_imputed":False},
        "integrity_checks":checks_df.to_dict(orient="records"), "figure_inventory":figure_manifest,
        "research_fit_count":0,"research_predict_count":0,"model_refit_count":0,"tuning_count":0,
        "raw_dataset_access":False,"processed_dataset_access":"authorized metadata-only; target columns excluded",
        "model_selection_reopened":False,"test_evaluation_reopened":False,
        "academic_acceptance":False,"operational_readiness":False,
        "known_limitations":["Observed historical weather is not forecast weather.","Test analysis is post-hoc and cannot reopen model selection.","Normalized weather values are not converted to physical units.","Season codes are preserved without season-name mapping.","Grouped descriptions are not causal or inferential."]
    }
    (out / "grouped_error_analysis_report.json").write_text(_strict_json(_json_safe(report)), encoding="utf-8")
    return {"report":report,"output_dir":out,"checks":checks_df}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run-grouped-analysis", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        result = validate_8c_handoff()
        print(json.dumps({"preflight_passed": result["passed"], "checks": result["checks"]}, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 2
    if args.run_grouped_analysis:
        result = execute_grouped_analysis()
        print(json.dumps({"complete": result["report"]["grouped_error_analysis_complete"], "checks": result["checks"].to_dict(orient="records")}, ensure_ascii=False, indent=2))
        return 0 if result["report"]["grouped_error_analysis_complete"] else 2
    print("Grouped error analysis module ready; no source data access or analysis was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
