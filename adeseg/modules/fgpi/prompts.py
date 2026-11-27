"""Validate and replay box-free FGPI points through the SAM2 prompt encoder."""
from __future__ import annotations

import math


def validate_box_free_prompt(prompt, image_hw=None):
    if (not isinstance(prompt, dict) or prompt.get("mode") != "box_free"
            or prompt.get("decision") != "augmented"
            or prompt.get("box_xyxy") is not None
            or prompt.get("point_residual_weight") is not None):
        raise ValueError("Expected a box-free FGPI point prompt")
    coords = prompt.get("point_coords")
    labels = prompt.get("point_labels")
    if (not isinstance(coords, (list, tuple)) or not isinstance(labels, (list, tuple))
            or len(coords) != len(labels)):
        raise ValueError("FGPI points and labels are misaligned")
    if (any(type(label) is not int or label not in (0, 1) for label in labels)
            or 0 not in labels or 1 not in labels):
        raise ValueError("FGPI requires integer foreground and background point labels")
    if any(not isinstance(point, (list, tuple)) or len(point) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value)
                  or value < 0 for value in point)
           for point in coords):
        raise ValueError("FGPI points must contain finite nonnegative pixel coordinates")
    if image_hw is not None:
        height, width = image_hw
        if (type(height) is not int or type(width) is not int
                or height < 1 or width < 1
                or any(x >= width or y >= height for x, y in coords)):
            raise ValueError("FGPI points are outside the source image")
    return coords, labels


def apply_fgpi_prompt(predictor, state, frame_index, obj_id, prompt):
    image_hw = None
    if isinstance(state, dict) and {"video_height", "video_width"} <= state.keys():
        image_hw = (state["video_height"], state["video_width"])
    coords, labels = validate_box_free_prompt(prompt, image_hw)
    return predictor.add_new_points_or_box(
        state, frame_idx=frame_index, obj_id=obj_id, box=None,
        points=coords, labels=labels, clear_old_points=True, normalize_coords=True,
    )
