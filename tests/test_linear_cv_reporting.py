import json

import numpy as np
import pandas as pd
import pytest

from src.linear_cv_reporting import _metric, _strict_json, validate_saved_predictions


def sample_oof() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2011-01-01", periods=3, freq="h"),
        "fold_id": ["fold_1"] * 3,
        "actual": [0.0, 2.0, 4.0],
        "raw_prediction": [-1.0, 2.5, 3.0],
        "clipped_prediction": [0.0, 2.5, 3.0],
    })


def test_saved_prediction_validation_accepts_clipping_contract():
    validate_saved_predictions(sample_oof())


def test_saved_prediction_validation_rejects_wrong_clipping():
    frame = sample_oof()
    frame.loc[0, "clipped_prediction"] = 0.1
    with pytest.raises(ValueError, match=r"max\(0, raw\)"):
        validate_saved_predictions(frame)


def test_saved_prediction_validation_rejects_duplicate_timestamp():
    frame = sample_oof()
    frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="unique"):
        validate_saved_predictions(frame)


def test_saved_prediction_validation_rejects_nonfinite_values():
    frame = sample_oof()
    frame.loc[1, "actual"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        validate_saved_predictions(frame)


def test_metrics_use_full_precision_and_return_expected_values():
    result = _metric(pd.Series([0.0, 2.0, 4.0]), pd.Series([0.0, 2.5, 3.0]))
    assert result["n_samples"] == 3
    assert result["mae"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(np.sqrt(5.0 / 12.0))
    assert result["r2"] == pytest.approx(0.84375)


def test_strict_json_rejects_nonstandard_nan(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON"):
        _strict_json(path)
