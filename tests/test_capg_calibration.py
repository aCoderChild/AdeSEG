import numpy as np
import pytest
import torch

from modeling.modules.CAPG import calibrate_score, fit_point_calibration, validate_calibration
from modeling.modules.CAPG.calibrate_capg import _source_arrays


def test_point_calibration_is_monotonic_and_bounded():
    document = fit_point_calibration(
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], bins=4,
    )
    validate_calibration(document)
    values = [calibrate_score(score, document["positive"])
              for score in np.linspace(0, 1, 21)]
    assert all(0 <= value <= 1 for value in values)
    assert values == sorted(values)
    assert 0 <= document["metrics"]["positive"]["ece"] <= 1
    assert 0 <= document["metrics"]["negative"]["brier"] <= 1
    validate_calibration(document)


def test_calibration_rejects_missing_point_class():
    with pytest.raises(ValueError, match="positive and negative"):
        fit_point_calibration([0.8], [1], [], [], bins=4)


def test_calibration_rejects_invalid_document():
    try:
        validate_calibration({"format": "wrong"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid calibration format was accepted")


def test_calibration_rejects_non_monotonic_or_inconsistent_tables():
    document = fit_point_calibration(
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], bins=4,
    )
    document["positive"]["calibrated_values"][2] = 0.1
    with pytest.raises(ValueError, match="monotonic"):
        validate_calibration(document)
    document = fit_point_calibration(
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], bins=4,
    )
    document["bins"] = 3
    with pytest.raises(ValueError, match="bin metadata"):
        validate_calibration(document)


def test_calibration_requires_expected_point_budget():
    document = fit_point_calibration(
        [0.1, 0.8], [0, 1], [0.1, 0.8], [0, 1], bins=4,
    )
    with pytest.raises(ValueError, match="point budget"):
        validate_calibration(
            document, expected_point_budget={"positive": 5, "negative": 5}
        )


def test_calibration_requires_source_resolution_mask(tmp_path):
    sample = tmp_path / "sample.pt"
    torch.save({"mask": torch.zeros(4, 4)}, sample)
    with pytest.raises(ValueError, match="source_mask/source_visible"):
        _source_arrays(sample)


def test_calibration_reads_source_resolution_mask(tmp_path):
    sample = tmp_path / "sample.pt"
    source = torch.zeros(8, 10)
    source[2:5, 3:7] = 1
    visible = torch.ones(8, 10, dtype=torch.bool)
    torch.save({"source_mask": source, "source_visible": visible}, sample)
    loaded, loaded_visible = _source_arrays(sample)
    assert loaded.shape == (8, 10)
    assert loaded.dtype == bool
    assert loaded[3, 4]
    assert loaded_visible.shape == (8, 10)
