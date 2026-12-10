"""Deterministic selection policy helpers for verified outer-validation results.

This module consumes metrics supplied by the caller; it never loads research
data or constructs/fits/predicts estimators.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import argparse


def _metric(value: Any, name: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite" + (" or null" if nullable else "")) from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite" + (" or null" if nullable else ""))
    return result


def _tied(left: float, right: float, *, rtol: float, atol: float) -> bool:
    return bool(np.isclose(left, right, rtol=rtol, atol=atol))


def select_verified_outer_validation_candidate(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_method_ids: Sequence[str],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the confirmed MAE → RMSE → R² ordering to complete eligible rows."""
    ids = [str(row.get("method_id", "")) for row in rows]
    expected = list(map(str, expected_method_ids))
    if len(ids) != len(set(ids)) or len(expected) != len(set(expected)) or set(ids) != set(expected):
        raise ValueError("Selection requires the complete unique eligible method set")
    if policy.get("primary_metric") != "clipped MAE ascending":
        raise ValueError("Unsupported primary selection policy")
    if policy.get("secondary_metric") != "clipped RMSE ascending":
        raise ValueError("Unsupported secondary selection policy")
    if policy.get("tertiary_metric") != "clipped R2 descending when defined":
        raise ValueError("Unsupported tertiary selection policy")
    tol = policy.get("numeric_tolerance", {})
    rtol, atol = float(tol.get("rtol", -1)), float(tol.get("atol", -1))
    if rtol < 0 or atol < 0:
        raise ValueError("Selection tolerances must be nonnegative")
    tied = []
    for row in rows:
        if row.get("eligible") is not True or row.get("complete") is not True:
            raise ValueError("Incomplete or ineligible methods cannot enter selection")
        mae = _metric(row.get("clipped_mae"), "clipped_mae")
        rmse = _metric(row.get("clipped_rmse"), "clipped_rmse")
        r2 = _metric(row.get("clipped_r2"), "clipped_r2", nullable=True)
        if mae is None or rmse is None or mae < 0 or rmse < 0:
            raise ValueError("Clipped MAE/RMSE must be nonnegative")
        tied.append({**row, "method_id": str(row["method_id"]), "clipped_mae": mae,
                     "clipped_rmse": rmse, "clipped_r2": r2})

    stages: list[dict[str, Any]] = []
    best_mae = min(row["clipped_mae"] for row in tied)
    tied = [row for row in tied if _tied(row["clipped_mae"], best_mae, rtol=rtol, atol=atol)]
    stages.append({"metric": "clipped_mae", "direction": "min", "best_value": best_mae,
                   "remaining_method_ids": sorted(row["method_id"] for row in tied)})
    if len(tied) > 1:
        best_rmse = min(row["clipped_rmse"] for row in tied)
        tied = [row for row in tied if _tied(row["clipped_rmse"], best_rmse, rtol=rtol, atol=atol)]
        stages.append({"metric": "clipped_rmse", "direction": "min", "best_value": best_rmse,
                       "remaining_method_ids": sorted(row["method_id"] for row in tied)})
    if len(tied) > 1:
        defined = [row for row in tied if row["clipped_r2"] is not None]
        if defined:
            best_r2 = max(row["clipped_r2"] for row in defined)
            tied = [row for row in defined if _tied(row["clipped_r2"], best_r2, rtol=rtol, atol=atol)]
            stages.append({"metric": "clipped_r2", "direction": "max; defined first",
                           "best_value": best_r2,
                           "remaining_method_ids": sorted(row["method_id"] for row in tied)})
    unresolved = len(tied) != 1
    return {
        "decision_status": "group_review_required" if unresolved else "unique_policy_winner",
        "selected_method_id": None if unresolved else tied[0]["method_id"],
        "remaining_tied_method_ids": sorted(row["method_id"] for row in tied) if unresolved else [],
        "candidate_count": len(rows), "stages": stages,
        "used_cv_sd_runtime_complexity_or_method_id": False,
        "used_weighted_score_or_practical_margin": False,
        "rtol": rtol, "atol": atol,
    }


def main(argv: list[str] | None = None) -> int:
    """Status-only by default; explicit run reads saved artifacts only."""
    parser = argparse.ArgumentParser(description="Step 7F.4 final model selection (artifact-only)")
    parser.add_argument("--run-selection", action="store_true", help="Apply the confirmed policy to saved 7F.3 artifacts")
    args = parser.parse_args(argv)
    from src.final_model_selection_reporting import main as reporting_main
    return reporting_main(["--run-selection"] if args.run_selection else [])


__all__ = ["select_verified_outer_validation_candidate", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
