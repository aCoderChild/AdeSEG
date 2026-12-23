"""Deterministic heatmap-peak selection for automatic CAPG prompts.

CAPG is an automatic initializer, so it does not use the error masks that
interactive click methods require. Points are ranked by the learned map and
separated with spatial non-maximum suppression.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter


def select_clicks(score, region, count, *, suppression_radius=None,
                  coordinates=None):
    """Return up to ``count`` high-scoring, spatially separated pixels."""
    scores = np.asarray(score, dtype=np.float32)
    available = np.asarray(region, dtype=bool)
    if scores.ndim != 2 or available.shape != scores.shape:
        raise ValueError("score and region must be matching two-dimensional arrays")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if not available.any():
        return []
    if not np.isfinite(scores).all():
        raise ValueError("score must contain only finite values")
    if suppression_radius is None:
        suppression_radius = max(1, round(min(scores.shape) * 0.025))
    if type(suppression_radius) is not int or suppression_radius < 1:
        raise ValueError("suppression_radius must be a positive integer")
    if coordinates is not None:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.shape != scores.shape + (2,) or not np.isfinite(coordinates).all():
            raise ValueError("coordinates must have shape [H,W,2] and be finite")

    local_max = scores >= maximum_filter(scores, size=3, mode="nearest")
    candidates = np.argwhere(available & local_max)
    if len(candidates) < count:
        candidates = np.argwhere(available)
    order = sorted(candidates.tolist(), key=lambda p: (-float(scores[tuple(p)]), p[0], p[1]))
    selected = []
    radius_sq = suppression_radius * suppression_radius
    for y, x in order:
        if coordinates is None:
            too_close = any(
                (y - sy) ** 2 + (x - sx) ** 2 < radius_sq
                for sy, sx in selected
            )
        else:
            current = coordinates[y, x]
            too_close = any(
                float(np.sum((current - coordinates[sy, sx]) ** 2)) < radius_sq
                for sy, sx in selected
            )
        if too_close:
            continue
        selected.append((int(y), int(x)))
        if len(selected) == count:
            break
    return selected

