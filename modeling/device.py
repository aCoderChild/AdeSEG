"""Shared runtime-device selection for AdeSEG entrypoints."""

from __future__ import annotations

import torch


SUPPORTED_DEVICES = ("auto", "cpu", "mps", "cuda")


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def resolve_device(device: str = "auto") -> str:
    """Return a usable device name, preferring CUDA, then Apple MPS.

    Explicit accelerator requests fail before model construction when that
    backend is unavailable. This avoids obscure failures deep inside a
    vendored model and keeps experiment receipts tied to the actual device.
    """
    if not isinstance(device, str):
        raise TypeError("device must be a string")
    requested = device.strip().lower()
    if requested not in SUPPORTED_DEVICES:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of {SUPPORTED_DEVICES}"
        )
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _mps_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available")
    if requested == "mps" and not _mps_available():
        raise RuntimeError("MPS was requested, but PyTorch reports MPS unavailable")
    return requested


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]
