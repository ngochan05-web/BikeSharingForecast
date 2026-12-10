"""Unit tests for Random Forest acceptance helpers using synthetic artifacts."""

import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.random_forest_acceptance import (
    CSV_ROWS,
    FIGURES,
    JSON_FILES,
    _prior_protected_paths,
    build_artifact_manifest,
    load_strict_json,
)


def _write_synthetic_inventory(root: Path) -> Path:
    output = root / "outputs" / "models" / "random_forest"
    (output / "figures").mkdir(parents=True)
    for name, count in CSV_ROWS.items():
        pd.DataFrame({"value": range(count)}).to_csv(output / name, index=False)
    for name in JSON_FILES:
        (output / name).write_text(json.dumps({"status": "synthetic fixture"}), encoding="utf-8")
    for name in FIGURES:
        Image.new("RGB", (100, 80), "white").save(output / "figures" / name, format="PNG", dpi=(300, 300))
    return output


def test_manifest_validates_23_nonempty_csv_json_and_png_artifacts(tmp_path):
    output = _write_synthetic_inventory(tmp_path)
    manifest = build_artifact_manifest(output, tmp_path)
    assert len(manifest) == 23
    assert manifest.relative_path.is_unique
    assert manifest.artifact_type.value_counts().to_dict() == {"CSV": 11, "PNG": 10, "JSON": 2}
    assert (manifest.validation_status == "PASS").all()
    png_dpi = manifest.loc[manifest.artifact_type == "PNG", "image_dpi_x"]
    assert png_dpi.between(299, 301).all()


def test_manifest_rejects_missing_or_wrong_sized_artifact(tmp_path):
    output = _write_synthetic_inventory(tmp_path)
    (output / "random_forest_tree_statistics.csv").unlink()
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        build_artifact_manifest(output, tmp_path)


def test_strict_json_rejects_nan_and_non_object_roots(tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON"):
        load_strict_json(path)
    path.write_text('[1, 2]', encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a JSON object"):
        load_strict_json(path)


def test_prior_protected_inventory_matches_documented_101_scope(tmp_path):
    inventory = {
        "data/raw": 3,
        "data/processed": 1,
        "outputs/eda": 35,
        "outputs/preprocessing": 28,
        "outputs/baselines": 12,
        "outputs/models/linear_regression": 18,
    }
    for folder, count in inventory.items():
        target = tmp_path / folder
        target.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (target / f"file_{index:02d}.txt").write_text("fixture", encoding="utf-8")
    for rel in (
        "src/linear_regression_model.py",
        "src/linear_regression_reporting.py",
        "tests/test_linear_regression_model.py",
        "tests/test_linear_regression_reporting.py",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    paths = _prior_protected_paths(tmp_path)
    assert len(paths) == 101
    assert len(set(paths)) == 101
