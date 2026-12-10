"""Metrics for hourly bike-demand regression."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def validate_regression_inputs(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned, finite one-dimensional regression inputs and return copies."""
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            raise ValueError("y_true và y_pred phải có index khớp nhau.")
    try:
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("y_true và y_pred phải chứa các giá trị số.") from exc
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true và y_pred phải là mảng một chiều.")
    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Không chấp nhận đầu vào rỗng.")
    if actual.size != predicted.size:
        raise ValueError("y_true và y_pred phải có cùng số phần tử.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("y_true và y_pred không được chứa NaN hoặc Infinity.")
    return actual.copy(), predicted.copy()


def calculate_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Calculate MAE, RMSE and defined R² without rounding values."""
    actual, predicted = validate_regression_inputs(y_true, y_pred)
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(root_mean_squared_error(actual, predicted))
    if actual.size < 2:
        r2: float | None = None
        r2_status = "undefined: requires at least two observations"
    elif float(np.var(actual, ddof=0)) == 0.0:
        r2 = None
        r2_status = "undefined: target has zero variance"
    else:
        r2 = float(r2_score(actual, predicted, force_finite=False))
        r2_status = "defined"
    return {
        "n_samples": int(actual.size),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "r2_status": r2_status,
    }


def calculate_mae_improvement(reference_mae: float, candidate_mae: float) -> dict[str, Any]:
    """Return relative MAE reduction; positive values mean improvement."""
    values = np.asarray([reference_mae, candidate_mae], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("MAE phải là các số hữu hạn không âm.")
    if reference_mae == 0:
        return {
            "improvement_pct": None,
            "status": "undefined: reference MAE is zero",
        }
    return {
        "improvement_pct": float((reference_mae - candidate_mae) / reference_mae * 100.0),
        "status": "defined",
    }
