"""Public FGPI configuration contract."""
from dataclasses import FrozenInstanceError

import pytest

from modeling.modules import FGPIConfig


def test_fgpi_configuration_is_immutable():
    config = FGPIConfig(positive_points=1, negative_points=1)
    with pytest.raises(FrozenInstanceError):
        config.positive_points = 2
