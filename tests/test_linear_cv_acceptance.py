import ast
import json

import pandas as pd
import pytest
from PIL import Image

from src.linear_cv_acceptance import (
    aggregate_statuses,
    create_manifest,
    regression_metrics,
    strict_json_dump,
    strict_json_load,
    technical_acceptance,
)


def test_strict_json_loader_rejects_nonstandard_constants(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"metric": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        strict_json_load(path)


def test_strict_json_dump_refuses_infinity(tmp_path):
    with pytest.raises(ValueError):
        strict_json_dump(tmp_path / "bad.json", {"value": float("inf")})


def test_regression_metrics_recompute_known_values_and_require_alignment():
    actual = pd.Series([1.0, 2.0, 4.0], index=[3, 4, 5])
    prediction = pd.Series([2.0, 2.0, 3.0], index=[3, 4, 5])
    result = regression_metrics(actual, prediction)
    assert result["mae"] == pytest.approx(2 / 3)
    assert result["rmse"] == pytest.approx((2 / 3) ** 0.5)
    with pytest.raises(ValueError, match="index mismatch"):
        regression_metrics(actual, prediction.set_axis([8, 9, 10]))


def test_technical_acceptance_distinguishes_academic_pending():
    checks = [
        {"status": "PASS", "blocking_scope": "technical"},
        {"status": "PENDING", "blocking_scope": "academic"},
    ]
    assert technical_acceptance(checks)
    checks.append({"status": "PENDING", "blocking_scope": "technical"})
    assert not technical_acceptance(checks)


def test_status_counts_are_explicit():
    assert aggregate_statuses(["PASS", "PASS", "FAIL", "PENDING"]) == {
        "PASS": 2, "FAIL": 1, "PENDING": 1
    }


def test_manifest_records_csv_json_and_png_metadata(tmp_path):
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    json_path = tmp_path / "report.json"
    json_path.write_text('{"ok": true}', encoding="utf-8")
    png_path = tmp_path / "figure.png"
    Image.new("RGB", (32, 24), "white").save(png_path, dpi=(300, 300))
    rows = create_manifest(tmp_path, ["table.csv", "report.json", "figure.png"])
    assert [row["artifact_type"] for row in rows] == ["CSV", "JSON", "PNG"]
    assert rows[0]["row_count"] == 2 and rows[0]["column_count"] == 2
    assert rows[2]["image_width"] == 32 and rows[2]["image_height"] == 24
    assert rows[0]["sha256"] and rows[1]["file_size_bytes"] > 0


def test_acceptance_module_has_no_model_fit_or_predict_calls():
    import src.linear_cv_acceptance as module

    tree = ast.parse(open(module.__file__, encoding="utf-8").read())
    calls = [node.func.attr for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert "fit" not in calls
    assert "predict" not in calls

