"""Validate and replay frozen point prompts.

This module is shared by prompt producers and inference. It has no dependency
on a particular point-selection model.
"""
from __future__ import annotations

import math


def validate_point_prompt(prompt, image_hw=None):
    """Validate a frozen point prompt with an optional complementary box."""
    if (not isinstance(prompt, dict)
            or prompt.get("mode") not in ("box_free", "combined", "box_only")
            or prompt.get("decision") != "augmented"
            or prompt.get("point_residual_weight") is not None):
        raise ValueError("Expected a point, box, or combined prompt")
    coords = prompt.get("point_coords")
    labels = prompt.get("point_labels")
    if (not isinstance(coords, (list, tuple)) or not isinstance(labels, (list, tuple))
            or len(coords) != len(labels)):
        raise ValueError("Point coordinates and labels are misaligned")
    mode = prompt["mode"]
    if mode == "box_only":
        if coords or labels:
            raise ValueError("Box-only prompts cannot contain points")
    elif (any(type(label) is not int or label not in (0, 1) for label in labels)
          or 1 not in labels):
        raise ValueError("Point prompts require at least one foreground label")
    if any(not isinstance(point, (list, tuple)) or len(point) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value)
                  or value < 0 for value in point)
           for point in coords):
        raise ValueError("Point coordinates must be finite nonnegative pixels")
    box = prompt.get("box_xyxy")
    if mode == "box_free" and box is not None:
        raise ValueError("Box-free prompts cannot contain a box")
    if mode in ("combined", "box_only") and box is None:
        raise ValueError("Combined and box-only prompts require a box")
    if box is not None:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in box)):
            raise ValueError("Box coordinates must be finite x0,y0,x1,y1 values")
        x0, y0, x1, y1 = box
        if not (x0 >= 0 and y0 >= 0 and x1 > x0 and y1 > y0):
            raise ValueError("Box coordinates must define a positive region")
    if image_hw is not None:
        height, width = image_hw
        if (type(height) is not int or type(width) is not int
                or height < 1 or width < 1
                or any(x >= width or y >= height for x, y in coords)):
            raise ValueError("Point coordinates are outside the source image")
        if box is not None and (box[2] > width or box[3] > height):
            raise ValueError("Box coordinates are outside the source image")
    return (None, None) if mode == "box_only" else (coords, labels)


def apply_point_prompt(predictor, state, frame_index, obj_id, prompt):
    """Replay validated points and an optional box through native SAM2."""
    image_hw = None
    if isinstance(state, dict) and {"video_height", "video_width"} <= state.keys():
        image_hw = (state["video_height"], state["video_width"])
    coords, labels = validate_point_prompt(prompt, image_hw)
    box = prompt.get("box_xyxy")
    return predictor.add_new_points_or_box(
        state, frame_idx=frame_index, obj_id=obj_id, box=box,
        points=coords, labels=labels, clear_old_points=True, normalize_coords=True,
    )


__all__ = ["apply_point_prompt", "validate_point_prompt"]
