"""Estimate the Dice of an admissible automatic initialization mask."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


FEATURES = (
    "decoder_iou", "mask_fraction", "detector_confidence", "detector_mask_containment",
    "detector_box_fraction", "positive_support", "background_support",
    "has_points", "uses_box", "uses_points",
)


def detector_mask_containment(mask, box):
    """Fraction of foreground pixels whose centers fall inside the detector box."""
    height, width = mask.shape
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("YOLO box does not fit the candidate mask geometry")
    y, x = np.nonzero(mask)
    return float(((x0 <= x + 0.5) & (x + 0.5 < x1)
                  & (y0 <= y + 0.5) & (y + 0.5 < y1)).mean()) if x.size else 0.0


def seed_features(mask, decoder_iou, detection, point_coords, point_labels, mode):
    """Measure how the independently generated box and points support a mask."""
    coords = np.asarray(point_coords, dtype=int).reshape(-1, 2)
    labels = np.asarray(point_labels, dtype=int)
    support = mask[coords[:, 1], coords[:, 0]]
    positive = support[labels == 1]
    background = ~support[labels == 0]
    confidence = containment = box_fraction = 0.0
    if detection is not None:
        box = detection["box_xyxy"]
        x0, y0, x1, y1 = box
        confidence = detection["confidence"]
        containment = detector_mask_containment(mask, box)
        box_fraction = (x1 - x0) * (y1 - y0) / mask.size
    return np.array([
        decoder_iou, mask.mean(), confidence, containment, box_fraction,
        positive.mean() if positive.size else 0.0,
        background.mean() if background.size else 0.0,
        bool(positive.size), mode != "box_free", mode != "box_only",
    ], dtype=float)


@dataclass(frozen=True)
class SeedRanker:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def score(self, mask, decoder_iou, detection, point_prompt, mode):
        points = point_prompt or {}
        values = seed_features(mask, decoder_iou, detection,
                               points.get("point_coords", ()), points.get("point_labels", ()),
                               mode)
        return float((values - self.mean) / self.scale @ self.coefficients + self.intercept)

    @classmethod
    def load(cls, path, *, acquisition_sha256, backbone_sha256, detector_sha256):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = {"checkpoint": acquisition_sha256, "backbone": backbone_sha256,
                    "detector": detector_sha256}
        if (tuple(payload["features"]) != FEATURES
                or any(payload[split].get(key) != value for split in
                       ("train_inputs", "development_inputs") for key, value in expected.items())):
            raise ValueError("Seed ranker feature schema or checkpoint provenance mismatch")
        model = payload["model"]
        arrays = [np.asarray(model[key], dtype=float)
                  for key in ("mean", "scale", "coefficients")]
        intercept = float(model["intercept"])
        if (any(value.shape != (len(FEATURES),) or not np.isfinite(value).all()
                for value in arrays) or np.any(arrays[1] <= 0) or not np.isfinite(intercept)):
            raise ValueError("Invalid seed ranker parameters")
        return cls(*arrays, intercept)
