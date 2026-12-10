"""Identity-safe evaluation helpers; synthetic scope only in 7G.2."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.final_refit_pipeline import SyntheticExecutionLedger, validate_synthetic_authorization
from src.metrics import calculate_mae_improvement, calculate_regression_metrics


def validate_prediction_bundle(predictions: pd.DataFrame, expected_metadata: pd.DataFrame, method_ids: tuple[str, ...]) -> None:
    required = {"method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "raw_prediction", "clipped_prediction", "clipping_applied"}
    if set(predictions.columns) != required:
        raise ValueError("Prediction bundle has unexpected or missing columns")
    if predictions.duplicated(["method_id", "row_identifier"]).any():
        raise ValueError("Duplicate method/row prediction identity")
    if set(predictions["method_id"]) != set(method_ids):
        raise ValueError("Prediction bundle method coverage mismatch")
    expected = expected_metadata[["row_identifier", "timestamp", "forecast_origin", "forecast_hour_index"]].copy()
    expected["timestamp"] = pd.to_datetime(expected["timestamp"])
    expected["forecast_origin"] = pd.to_datetime(expected["forecast_origin"])
    if expected["row_identifier"].duplicated().any():
        raise ValueError("Expected metadata has duplicate row identities")
    for method in method_ids:
        observed = predictions.loc[predictions.method_id == method].copy()
        if len(observed) != len(expected) or set(observed.row_identifier) != set(expected.row_identifier):
            raise ValueError(f"Incomplete prediction identities for {method}")
        observed["timestamp"] = pd.to_datetime(observed["timestamp"], errors="raise")
        observed["forecast_origin"] = pd.to_datetime(observed["forecast_origin"], errors="raise")
        observed = observed.set_index("row_identifier").sort_index()
        wanted = expected.set_index("row_identifier").sort_index()
        for column in ("timestamp", "forecast_origin", "forecast_hour_index"):
            if not observed[column].equals(wanted[column]):
                raise ValueError(f"Prediction {column} mismatch for {method}")
        raw = observed["raw_prediction"].to_numpy(dtype=float)
        clipped = observed["clipped_prediction"].to_numpy(dtype=float)
        if not np.isfinite(raw).all() or not np.isfinite(clipped).all():
            raise ValueError("Prediction bundle contains non-finite values")
        if not np.array_equal(clipped, np.maximum(raw, 0.0)):
            raise ValueError("Clipping mismatch")
        if not np.array_equal(observed["clipping_applied"].to_numpy(dtype=bool), raw != clipped):
            raise ValueError("Clipping indicator mismatch")


def assess_success_criterion(hourly_mean_mae: float, candidate_mae: float) -> dict[str, Any]:
    """Evaluate the predeclared 20% MAE reduction rule on one shared scope."""
    values = np.asarray([hourly_mean_mae, candidate_mae], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("MAE values must be finite and nonnegative")
    if hourly_mean_mae == 0:
        return {"reference_mae": 0.0, "target_mae": None, "improvement_pct": None, "criterion_met": None, "status": "undefined: hourly mean MAE is zero"}
    improvement = calculate_mae_improvement(hourly_mean_mae, candidate_mae)
    threshold = hourly_mean_mae * 0.8
    return {"reference_mae": float(hourly_mean_mae), "target_mae": float(threshold), "improvement_pct": improvement["improvement_pct"], "criterion_met": bool(candidate_mae <= threshold), "status": "defined"}


def evaluate_synthetic_methods(predictions: pd.DataFrame, expected_metadata: pd.DataFrame, target: pd.Series, *, auth: dict[str, Any], ledger: SyntheticExecutionLedger, method_ids: tuple[str, ...], verified_checkpoint_digests: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate only after prediction identities are complete and aligned."""
    validate_synthetic_authorization(auth, "evaluate")
    if len(verified_checkpoint_digests) != len(method_ids) or len(set(verified_checkpoint_digests)) != len(method_ids) or any(len(item) != 64 for item in verified_checkpoint_digests):
        raise PermissionError("Evaluation requires one distinct, SHA-256 verified prediction checkpoint per method")
    validate_prediction_bundle(predictions, expected_metadata, method_ids)
    if not isinstance(target, pd.Series) or not target.index.equals(expected_metadata.index):
        raise ValueError("Synthetic target must align with feature metadata index")
    values = target.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Synthetic target must be finite and nonnegative")
    actual_by_id = pd.DataFrame({"row_identifier": expected_metadata["row_identifier"].to_numpy(), "actual": values}).set_index("row_identifier")
    metric_rows: list[dict[str, Any]] = []
    assessment: list[dict[str, Any]] = []
    ledger.evaluation_operations = 0
    for method in method_ids:
        ledger.begin("evaluate", method)
        frame = predictions.loc[predictions.method_id == method].set_index("row_identifier").join(actual_by_id, validate="one_to_one")
        for variant in ("raw", "clipped"):
            metrics = calculate_regression_metrics(frame.actual, frame[f"{variant}_prediction"])
            metric_rows.append({"scope": "synthetic", "method_id": method, "prediction_type": variant, **metrics})
        clipped_mae = metric_rows[-1]["mae"]
        assessment.append({"scope": "synthetic", "method_id": method, "hourly_mean_reference_mae": None, "target_mae": None, "improvement_pct": None, "criterion_met": None, "assessment_status": "reference not part of standalone synthetic evaluation"})
    if "hourly_mean" in method_ids:
        hourly = next(r for r in metric_rows if r["method_id"] == "hourly_mean" and r["prediction_type"] == "clipped")
        for row in assessment:
            candidate = next(r for r in metric_rows if r["method_id"] == row["method_id"] and r["prediction_type"] == "clipped")
            assessment_result = assess_success_criterion(hourly["mae"], candidate["mae"])
            row.update({"hourly_mean_reference_mae": assessment_result["reference_mae"], "target_mae": assessment_result["target_mae"], "improvement_pct": assessment_result["improvement_pct"], "criterion_met": assessment_result["criterion_met"], "assessment_status": assessment_result["status"]})
    return pd.DataFrame(metric_rows), pd.DataFrame(assessment)
