"""Synthetic tests for the read-only Gradient Boosting acceptance helpers."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import gradient_boosting_acceptance as acceptance


def test_strict_json_rejects_nonstandard_constants_and_non_object_roots(tmp_path: Path) -> None:
    invalid_constant = tmp_path / "constant.json"
    invalid_constant.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        acceptance.load_strict_json(invalid_constant)

    invalid_root = tmp_path / "root.json"
    invalid_root.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        acceptance.load_strict_json(invalid_root)


def test_validation_metric_recalculation_uses_saved_prediction_values() -> None:
    frame = pd.DataFrame({"actual": [10.0, 20.0, 30.0], "raw_prediction": [9.0, 22.0, 29.0],
                          "clipped_prediction": [9.0, 22.0, 29.0]})
    result = acceptance._metric_recalculation(frame)
    assert result["raw"] == result["clipped"]
    assert result["raw"]["mae"] == pytest.approx(4.0 / 3.0)
    assert result["raw"]["rmse"] == pytest.approx(np.sqrt(2.0))


def test_manifest_reads_expected_27_artifact_shapes_without_changing_sources(tmp_path: Path) -> None:
    output = tmp_path / "outputs/models/gradient_boosting"
    for relative in acceptance.ARTIFACT_NAMES:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".csv":
            path.write_text("column\nsynthetic\n", encoding="utf-8")
        elif path.suffix == ".json":
            path.write_text('{"synthetic": true}\n', encoding="utf-8")
        else:
            Image.new("RGB", (16, 12), "white").save(path, dpi=(300, 300))
    hashes_before = {name: acceptance.sha256_file(output / name) for name in acceptance.ARTIFACT_NAMES}

    manifest = acceptance.build_artifact_manifest(output, tmp_path)

    assert len(manifest) == 27
    assert manifest.artifact_type.value_counts().to_dict() == {"PNG": 11, "CSV": 14, "JSON": 2}
    assert manifest.sha256.notna().all()
    png_rows = manifest.loc[manifest.artifact_type == "PNG"]
    assert (png_rows.image_width > 0).all() and (png_rows.image_height > 0).all()
    assert np.allclose(png_rows.image_dpi_x, 300.0, atol=1.0)
    assert all(acceptance.sha256_file(output / name) == digest for name, digest in hashes_before.items())


def test_manifest_rejects_missing_or_empty_artifact(tmp_path: Path) -> None:
    output = tmp_path / "outputs/models/gradient_boosting"
    (output / "gradient_boosting_metrics.csv").parent.mkdir(parents=True, exist_ok=True)
    (output / "gradient_boosting_metrics.csv").write_text("", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError)):
        acceptance.build_artifact_manifest(output, tmp_path)


def test_acceptance_module_has_no_fit_or_predict_calls() -> None:
    source = Path(acceptance.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [node.func.attr for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr in {"fit", "predict", "fit_predict"}]
    assert calls == []
