"""Pure selection helpers, restricted to explicitly synthetic examples here."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

TIE_POLICY = {
    "status": "proposal_only",
    "primary": "clipped_mae ascending",
    "secondary": "clipped_rmse ascending",
    "tertiary": "defined clipped_r2 descending; defined values precede undefined",
    "remaining_tie": "group review of complexity, runtime, and interpretability; no automatic winner",
    "rtol": 1e-10,
    "atol": 1e-10,
    "student_approval": False,
}


def outer_validation_success(hourly_mean_mae: float, candidate_mae: float, *, reduction: float = 0.20) -> dict[str, Any]:
    values = np.asarray([hourly_mean_mae, candidate_mae, reduction], dtype=float)
    if not np.isfinite(values).all() or hourly_mean_mae < 0 or candidate_mae < 0 or not 0 <= reduction < 1:
        raise ValueError("MAE and reduction inputs must be finite and valid")
    if hourly_mean_mae == 0:
        return {"status": "undefined", "improvement_pct": None, "threshold_mae": None, "achieved": None,
                "reason": "Hourly Mean reference MAE is zero"}
    threshold = hourly_mean_mae * (1.0 - reduction)
    improvement = 100.0 * (hourly_mean_mae - candidate_mae) / hourly_mean_mae
    return {"status": "defined", "improvement_pct": improvement, "threshold_mae": threshold,
            "achieved": candidate_mae <= threshold, "reason": None}


def _tied(value: float, optimum: float, *, rtol: float, atol: float) -> bool:
    return bool(np.isclose(value, optimum, rtol=rtol, atol=atol))


def select_synthetic_candidate(
    rows: Sequence[Mapping[str, Any]], *, expected_methods: Sequence[str], policy: Mapping[str, Any] | None = None,
    scope: str = "synthetic",
) -> dict[str, Any]:
    """Exercise deterministic tie breaking without selecting a research model."""
    if scope != "synthetic":
        raise PermissionError("This step permits the selection helper on synthetic fixtures only")
    if not isinstance(policy, Mapping) or policy.get("student_approval") is not False:
        raise PermissionError("Selection proposal must remain unapproved in 7F.2")
    method_ids = [str(row.get("method_id", "")) for row in rows]
    if len(method_ids) != len(set(method_ids)) or set(method_ids) != set(expected_methods):
        raise ValueError("Ranking requires the complete unique method set")
    required = ("clipped_mae", "clipped_rmse", "clipped_r2", "complete", "eligible")
    for row in rows:
        if any(key not in row for key in required) or row["complete"] is not True or row["eligible"] is not True:
            raise ValueError("Incomplete or ineligible synthetic rows cannot be ranked")
        for key in ("clipped_mae", "clipped_rmse"):
            if row[key] is None or not np.isfinite(float(row[key])) or float(row[key]) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        r2 = row["clipped_r2"]
        if r2 is not None and not np.isfinite(float(r2)):
            raise ValueError("R2 must be finite or null")

    rtol, atol = float(policy.get("rtol", 1e-10)), float(policy.get("atol", 1e-10))
    if rtol < 0 or atol < 0:
        raise ValueError("Tie tolerances must be nonnegative")
    tied = list(rows)
    for metric, direction in (("clipped_mae", "min"), ("clipped_rmse", "min")):
        optimum = min(float(row[metric]) for row in tied) if direction == "min" else max(float(row[metric]) for row in tied)
        tied = [row for row in tied if _tied(float(row[metric]), optimum, rtol=rtol, atol=atol)]
        if len(tied) == 1:
            break
    if len(tied) > 1:
        defined = [row for row in tied if row["clipped_r2"] is not None]
        if defined:
            best = max(float(row["clipped_r2"]) for row in defined)
            tied = [row for row in defined if _tied(float(row["clipped_r2"]), best, rtol=rtol, atol=atol)]
    unresolved = len(tied) > 1
    return {"scope": "synthetic_only", "selected_method_id": None if unresolved else str(tied[0]["method_id"]),
            "decision_status": "group_review_required" if unresolved else "synthetic_tie_break_complete",
            "remaining_tied_method_ids": sorted(str(row["method_id"]) for row in tied) if unresolved else [],
            "final_model_selected": False, "academic_acceptance": False,
            "tie_breaking_steps_applied": ["MAE", "RMSE", "R2_defined_first"]}
