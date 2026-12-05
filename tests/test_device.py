import pytest
import torch

from modeling.device import resolve_device


def test_cpu_device_is_always_valid():
    assert resolve_device("cpu") == "cpu"


def test_auto_selects_this_runtime_device():
    mps = getattr(torch.backends, "mps", None)
    mps_available = bool(mps is not None and mps.is_available())
    expected = (
        "cuda" if torch.cuda.is_available()
        else "mps" if mps_available
        else "cpu"
    )
    assert resolve_device("auto") == expected


def test_unavailable_explicit_accelerator_fails_early():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        with pytest.raises(RuntimeError, match="MPS"):
            resolve_device("mps")
