"""Expose an automatic prompt mask to Lean's native anchor initializer."""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType

import torch


def validate_automatic_anchor_prompt(initialization_mode, prompt):
    if (initialization_mode != "direct_prompt" or not isinstance(prompt, dict)
            or prompt.get("prompt_origin") != "automatic_mask"
            or "resolved_mask" not in prompt):
        raise ValueError("Automatic TAMP anchors require direct FGPI points and a frozen mask")


def anchor_status(predictor, state):
    """Read native initialization telemetry before the predictor resets state."""
    obj_idx = state["obj_id_to_idx"][1]
    anchor_mgr = state["output_dict_per_obj"][obj_idx].get("anchor_mgr")
    return {
        "initialized": bool(anchor_mgr and anchor_mgr.get("initialized")),
        "token_count": predictor._anchor_token_count(anchor_mgr),
        "reason": predictor._anchor_debug_reason(anchor_mgr),
    }


@contextmanager
def route_prompt_mask_anchor(predictor, *, state, prompt_frame, prompt_mask):
    """Seed native TAMP anchors from a frozen automatic mask when using points.

    The mask was produced by the point-prompted decoder. Replay uses the
    original FGPI points and uses the frozen mask to seed TAMP anchors.
    """
    if type(prompt_frame) is not int or prompt_frame < 0:
        raise ValueError("Prompt frame must be a nonnegative integer")
    if (not isinstance(prompt_mask, torch.Tensor) or prompt_mask.ndim != 2
            or prompt_mask.dtype != torch.bool):
        raise ValueError("Prompt mask must be a two-dimensional boolean tensor")
    if len(state["obj_id_to_idx"]) != 1 or 1 not in state["obj_id_to_idx"]:
        raise ValueError("Expected a single prompted Lean object with ID 1")
    object_index = state["obj_id_to_idx"][1]
    mask = prompt_mask.detach().clone()
    area = int(mask.sum().item())
    if area == 0:
        raise ValueError("Automatic prompt mask must contain target pixels")
    name = "_find_anchor_init_prompt_frame"
    if name in vars(predictor):
        raise RuntimeError("Lean prompt-anchor hook is already installed")
    original = getattr(predictor, name)

    def find(_predictor, inference_state, obj_idx):
        result = original(inference_state, obj_idx)
        if (inference_state is state and obj_idx == object_index
                and result[-1] == "no_mask_prompt_for_object"):
            return prompt_frame, mask, True, area, None
        return result

    setattr(predictor, name, MethodType(find, predictor))
    try:
        yield
    finally:
        delattr(predictor, name)


__all__ = [
    "anchor_status",
    "route_prompt_mask_anchor",
    "validate_automatic_anchor_prompt",
]
