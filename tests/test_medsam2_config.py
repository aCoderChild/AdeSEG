import pytest

from modeling.backbones.medsam2_adapter import _resolve_model_config


def test_short_medsam2_config_is_resolved_from_vendored_configs_package():
    assert _resolve_model_config("sam2.1_hiera_t512.yaml") == (
        "configs/sam2.1_hiera_t512.yaml"
    )


def test_qualified_medsam2_config_is_preserved():
    config = "configs/sam2.1_hiera_t512.yaml"
    assert _resolve_model_config(config) == config


@pytest.mark.parametrize("value", ["", " ", None, 3])
def test_invalid_medsam2_config_is_rejected(value):
    with pytest.raises(ValueError, match="model config"):
        _resolve_model_config(value)
