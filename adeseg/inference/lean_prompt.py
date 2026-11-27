"""Validated prompt replay shared by batch and interactive Lean inference."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_prompt_mask(prompt, state):
    """Read a binary prompt mask at the predictor's original video geometry."""
    with Image.open(prompt["resolved_mask"]) as image:
        pixels = np.asarray(image.convert("L"))
    height = int(state["video_height"])
    width = int(state["video_width"])
    if pixels.shape != (height, width) or not np.isin(pixels, (0, 255)).all():
        raise ValueError("Frozen initial mask must be binary 0/255 at original resolution")
    mask = pixels > 0
    if not bool(mask.any()):
        raise ValueError("Frozen initial mask is empty")
    return torch.from_numpy(mask)


def initialize_frozen_lean_prompt(
    predictor, state, prompt, *, initialization_mode="mask_reprompt", frame_idx=0
):
    """Initialize Lean-SAM2 from one frozen mask or its frozen FGPI points."""
    if initialization_mode not in ("mask_reprompt", "direct_prompt"):
        raise ValueError("Unknown Lean initialization mode")
    mask = load_frozen_prompt_mask(prompt, state)
    if initialization_mode == "direct_prompt":
        if "direct_prompt" not in prompt:
            raise ValueError("Direct mode requires exported FGPI point metadata")
        from adeseg.modules.fgpi.prompts import apply_fgpi_prompt

        _, object_ids, logits = apply_fgpi_prompt(
            predictor, state, frame_idx, 1, prompt["direct_prompt"]
        )
        if (
            list(object_ids) != [1]
            or not isinstance(logits, torch.Tensor)
            or tuple(logits.shape) != (1, 1, *mask.shape)
            or not bool(torch.isfinite(logits).all().item())
        ):
            raise RuntimeError("Native direct-prompt initialization geometry changed")
        if not np.array_equal((logits[0, 0].detach().float().cpu().numpy() > 0), mask.numpy()):
            raise RuntimeError("Direct Lean prompt no longer reproduces the frozen exported initial mask")
    else:
        predictor.add_new_mask(state, frame_idx=frame_idx, obj_id=1, mask=mask)
    return initialization_mode


__all__ = ["file_sha256", "load_frozen_prompt_mask", "initialize_frozen_lean_prompt"]
