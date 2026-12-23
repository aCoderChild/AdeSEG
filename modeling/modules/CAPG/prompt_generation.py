"""Validate and replay CAPG point prompts through the native SAM2 API."""
from __future__ import annotations

import math

MAX_POINTS_PER_LABEL = 8


def validate_capg_prompt(prompt, image_hw=None):
    """Validate CAPG points with an optional detector box.

    ``box_only`` is reserved for the explicit YOLO-only control. It contains
    no CAPG points by design. CAPG and YOLO are evaluated in separate states.
    """
    if (not isinstance(prompt, dict)
            or prompt.get("mode") not in ("box_free", "box_only")):
        raise ValueError("Expected a CAPG or box-only prompt")
    coords = prompt.get("point_coords")
    labels = prompt.get("point_labels")
    if (not isinstance(coords, (list, tuple))
            or not isinstance(labels, (list, tuple))
            or len(coords) != len(labels)):
        raise ValueError("CAPG point coordinates and labels are misaligned")
    for confidence_name in (
        "point_confidences", "point_calibrated_confidences",
        "point_heatmap_confidences",
    ):
        confidences = prompt.get(confidence_name)
        if confidences is not None:
            if (not isinstance(confidences, (list, tuple))
                    or len(confidences) != len(coords)
                    or any(type(value) not in (int, float)
                           or not math.isfinite(value)
                           or not 0.0 <= value <= 1.0
                           for value in confidences)):
                raise ValueError(f"CAPG {confidence_name} are invalid")
    if (any(type(label) is not int or label not in (0, 1) for label in labels)
          or (1 not in labels and prompt["mode"] != "box_only")):
        raise ValueError("CAPG prompts require at least one foreground point")
    counts = {label: labels.count(label) for label in (0, 1)}
    if any(count > MAX_POINTS_PER_LABEL for count in counts.values()):
        raise ValueError("CAPG prompt exceeds the per-label point budget")
    if any(not isinstance(point, (list, tuple)) or len(point) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value)
                  or value < 0 for value in point) for point in coords):
        raise ValueError("CAPG point coordinates must be finite nonnegative pixels")
    if len({(float(point[0]), float(point[1])) for point in coords}) != len(coords):
        raise ValueError("CAPG prompt contains duplicate point coordinates")
    box = prompt.get("box_xyxy")
    if prompt["mode"] == "box_free" and box is not None:
        raise ValueError("Box-free CAPG prompts cannot contain a box")
    if prompt["mode"] == "box_only" and box is None:
        raise ValueError("Box-only prompts require a box")
    if prompt["mode"] == "box_only" and (coords or labels):
        raise ValueError("Box-only prompts cannot contain CAPG points")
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
        if (type(height) is not int or type(width) is not int or height < 1
                or width < 1 or any(x >= width or y >= height for x, y in coords)):
            raise ValueError("CAPG point coordinates are outside the source image")
        if box is not None and (box[2] > width or box[3] > height):
            raise ValueError("CAPG box coordinates are outside the source image")
    return coords, labels


def apply_capg_prompt(predictor, state, frame_index, object_id, prompt):
    image_hw = None
    if isinstance(state, dict) and {"video_height", "video_width"} <= state.keys():
        image_hw = (state["video_height"], state["video_width"])
    coords, labels = validate_capg_prompt(prompt, image_hw)
    return predictor.add_new_points_or_box(
        state, frame_idx=frame_index, obj_id=object_id,
        box=prompt.get("box_xyxy"), points=coords or None,
        labels=labels or None, clear_old_points=True, normalize_coords=True,
    )

__all__ = [
    "apply_capg_prompt", "validate_capg_prompt",
    "MAX_POINTS_PER_LABEL",
]
