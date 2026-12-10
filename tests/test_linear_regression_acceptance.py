"""Synthetic tests for Linear Regression technical-acceptance helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.linear_regression_acceptance import (
    build_acceptance_rows,
    build_artifact_manifest,
    collect_changed_feature_review,
    load_strict_json,
    validate_coefficients,
)


def test_manifest_reads_csv_json_and_png_metadata(tmp_path: Path) -> None:
    output = tmp_path / "outputs" / "models" / "linear_regression"
    (output / "figures").mkdir(parents=True)
    pd.DataFrame({"value": [1, 2]}).to_csv(output / "sample.csv", index=False)
    (output / "sample.json").write_text('{"ok": true}\n', encoding="utf-8")
    Image.new("RGB", (32, 24), "white").save(output / "figures" / "sample.png", dpi=(300, 300))

    manifest = build_artifact_manifest(
        tmp_path,
        [
            ("sample.csv", "CSV", "synthetic csv"),
            ("sample.json", "JSON", "synthetic json"),
            ("figures/sample.png", "PNG", "synthetic image"),
        ],
    )

    assert len(manifest) == 3
    csv_row = manifest.loc[manifest["artifact_type"].eq("CSV")].iloc[0]
    png_row = manifest.loc[manifest["artifact_type"].eq("PNG")].iloc[0]
    assert (csv_row["row_count"], csv_row["column_count"]) == (2, 1)
    assert (png_row["width_px"], png_row["height_px"]) == (32, 24)
    assert png_row["dpi_x"] == pytest.approx(300, abs=1)
    assert manifest["sha256"].str.fullmatch(r"[0-9A-F]{64}").all()


def test_strict_json_rejects_nonstandard_nan(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"metric": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_strict_json(path)


def test_coefficient_validation_accepts_ranked_rows_with_matching_schema() -> None:
    names = [f"feature_{index}" for index in range(116)]
    coefficients = pd.DataFrame(
        {
            "feature_name": names,
            "coefficient": [float(116 - index) for index in range(116)],
            "absolute_coefficient": [float(116 - index) for index in range(116)],
            "sign": ["positive"] * 116,
            "rank": list(range(1, 117)),
        }
    )

    result = validate_coefficients(coefficients, names[::-1], 1.25)

    assert result["coefficient_count"] == 116
    assert result["feature_names_match_schema"] is True
    assert result["intercept"] == 1.25


def test_acceptance_table_keeps_academic_items_pending() -> None:
    audit = {
        "dataset_fingerprint": "a" * 64,
        "split_sizes": {"train": 6, "validation": 2, "test": 2},
        "artifact_validation": {"validation_prediction_rows": 2},
        "coefficient_validation": {"coefficient_count": 116},
        "negative_predictions": {"train": {"count": 0}, "validation": {"count": 0}},
        "notebook": {"executed_cells": 9, "code_cells": 9, "errors": 0},
        "changed_feature_review": ["hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"],
        "pending_observations": 12,
    }
    checks = build_acceptance_rows(
        audit,
        pytest_summary="synthetic test evidence",
        pip_check_result="synthetic dependency evidence",
        protected_hash_status="synthetic hash evidence",
    ).set_index("check_id")

    assert checks.loc["ACADEMIC-01", "status"] == "PENDING"
    assert checks.loc["FEATURE-01", "status"] == "PENDING"
    assert checks.loc["OBS-01", "status"] == "PENDING"
    assert checks.loc["PIPE-01", "status"] == "PASS"


def test_changed_feature_review_reports_missing_history_without_inventing_delta(tmp_path: Path) -> None:
    preprocessing = tmp_path / "outputs" / "preprocessing"
    eda_dir = tmp_path / "outputs" / "eda"
    preprocessing.mkdir(parents=True)
    eda_dir.mkdir(parents=True)
    names = ["hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"]
    pd.DataFrame(
        {
            "candidate_feature": names,
            "review_status": ["pending_student_review_evidence_changed"] * 6,
            "known_limitation": ["candidate only"] * 6,
            "leakage_or_extrapolation_risk": ["low"] * 6,
            "student_decision": [""] * 6,
        }
    ).to_csv(preprocessing / "feature_decision_register.csv", index=False)
    pd.DataFrame(
        {
            "candidate_feature": names[:3],
            "statistical_evidence": ["current evidence"] * 3,
            "feature_type": ["calendar"] * 3,
            "proposed_action": ["consider"] * 3,
        }
    ).to_csv(eda_dir / "feature_evidence.csv", index=False)
    pd.DataFrame(
        {
            "feature_name": names[3:],
            "eda_evidence": ["current derived evidence"] * 3,
            "formula_or_rule": ["deterministic rule"] * 3,
            "feature_type": ["derived"] * 3,
        }
    ).to_csv(preprocessing / "feature_engineering_summary.csv", index=False)

    details = collect_changed_feature_review(tmp_path)

    assert [item["candidate_feature"] for item in details] == names
    assert all(item["previous_evidence_snapshot_available"] is False for item in details)
    assert all(item["previous_evidence"] is None for item in details)
    assert all(item["current_evidence"] for item in details)
    assert all(item["student_decision"] == "" for item in details)
