"""Fit and apply held-out calibration for CAPG point heatmap scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from datasets.splits import read_manifest_rows
from modeling.device import resolve_device
from modeling.modules.CAPG.acquisition_head import (
    CAPG_SOURCE_COORDINATE_MAPPING, CAPG_TARGET_PROTOCOL, CAPG_TARGET_RESOLUTION,
    CAPG_SELECTION_PROTOCOL,
    learned_candidate, load_acquisition_checkpoint,
)

CALIBRATION_FORMAT = "adeseg_capg_point_calibration_v1"


def _validate_table(table: dict, name: str) -> None:
    if not isinstance(table, dict):
        raise ValueError(f"{name} calibration must be a mapping")
    edges = table.get("bin_edges")
    values = table.get("calibrated_values")
    if (not isinstance(edges, list) or not isinstance(values, list)
            or len(edges) != len(values) + 1 or not values):
        raise ValueError(f"{name} calibration bins are invalid")
    if any(not isinstance(value, (int, float)) or not np.isfinite(value)
           for value in edges + values):
        raise ValueError(f"{name} calibration bins must be finite")
    if any(right <= left for left, right in zip(edges, edges[1:])):
        raise ValueError(f"{name} calibration edges must be increasing")
    if not np.isclose(edges[0], 0.0) or not np.isclose(edges[-1], 1.0):
        raise ValueError(f"{name} calibration edges must cover [0, 1]")
    if any(value < 0 or value > 1 for value in values):
        raise ValueError(f"{name} calibrated values must lie in [0, 1]")
    if any(right < left for left, right in zip(values, values[1:])):
        raise ValueError(f"{name} calibrated values must be monotonic")
    counts = table.get("counts")
    correct = table.get("correct")
    if (not isinstance(counts, list) or not isinstance(correct, list)
            or len(counts) != len(values) or len(correct) != len(values)):
        raise ValueError(f"{name} calibration counts are invalid")
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError(f"{name} calibration counts must be non-negative integers")
    if any(not isinstance(value, (int, float)) or not np.isfinite(value)
           or value < 0 or value > count
           for value, count in zip(correct, counts)):
        raise ValueError(f"{name} calibration correct counts are invalid")
    if not any(counts):
        raise ValueError(f"{name} calibration must contain observations")


def _fit_table(scores, correct, *, bins: int) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if scores.ndim != 1 or correct.shape != scores.shape or not len(scores):
        raise ValueError("Calibration scores and labels must be non-empty vectors")
    if not np.isfinite(scores).all() or not np.isfinite(correct).all():
        raise ValueError("Calibration scores and labels must be finite")
    if np.any((scores < 0) | (scores > 1)) or np.any((correct < 0) | (correct > 1)):
        raise ValueError("Calibration scores and labels must lie in [0, 1]")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indexes = np.minimum(np.searchsorted(edges, scores, side="right") - 1, bins - 1)
    counts = np.bincount(indexes, minlength=bins).astype(np.int64)
    positives = np.bincount(indexes, weights=correct, minlength=bins)
    values = (positives + 1.0) / (counts + 2.0)
    # Pool adjacent violations so a larger heatmap score never calibrates to
    # a lower correctness probability than a smaller score.
    blocks = []
    for index, value in enumerate(values):
        weight = float(counts[index] + 2)
        blocks.append([index, index, weight, float(value)])
        while len(blocks) >= 2 and blocks[-2][3] > blocks[-1][3]:
            left, right = blocks[-2], blocks[-1]
            weight = left[2] + right[2]
            merged = [left[0], right[1], weight,
                      (left[2] * left[3] + right[2] * right[3]) / weight]
            blocks[-2:] = [merged]
    for start, end, _, value in blocks:
        values[int(start):int(end) + 1] = value
    return {"bin_edges": edges.tolist(), "calibrated_values": values.tolist(),
            "counts": counts.tolist(), "correct": positives.tolist()}


def _calibration_metrics(scores, correct, table) -> dict:
    """Report held-out reliability metrics for one calibrated point channel."""
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    calibrated = np.asarray(
        [calibrate_score(score, table) for score in scores], dtype=np.float64
    )
    edges = np.asarray(table["bin_edges"], dtype=np.float64)
    indexes = np.minimum(
        np.searchsorted(edges, scores, side="right") - 1,
        len(table["calibrated_values"]) - 1,
    )
    ece = 0.0
    for index in np.unique(indexes):
        selected = indexes == index
        ece += float(selected.mean()) * abs(
            float(calibrated[selected].mean()) - float(correct[selected].mean())
        )
    return {
        "brier": float(np.mean((calibrated - correct) ** 2)),
        "ece": float(ece),
        "accuracy": float(np.mean(correct)),
        "samples": int(correct.size),
    }


def fit_point_calibration(positive_scores, positive_correct,
                          negative_scores, negative_correct, *, bins=20) -> dict:
    """Fit empirical held-out correctness tables for both heatmap channels."""
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be an integer of at least 2")
    if not len(positive_scores) or not len(negative_scores):
        raise ValueError(
            "Calibration requires at least one usable positive and negative point"
        )
    positive = _fit_table(positive_scores, positive_correct, bins=bins)
    negative = _fit_table(negative_scores, negative_correct, bins=bins)
    return {
        "format": CALIBRATION_FORMAT,
        "bins": bins,
        **CAPG_TARGET_PROTOCOL,
        "selection_protocol": dict(CAPG_SELECTION_PROTOCOL),
        "positive": positive,
        "negative": negative,
        "metrics": {
            "positive": _calibration_metrics(
                positive_scores, positive_correct, positive
            ),
            "negative": _calibration_metrics(
                negative_scores, negative_correct, negative
            ),
        },
        "samples": int(len(np.asarray(positive_scores)) + len(np.asarray(negative_scores))),
        "positive_samples": int(len(np.asarray(positive_scores))),
        "negative_samples": int(len(np.asarray(negative_scores))),
    }


def calibrate_score(score: float, table: dict) -> float:
    """Map one sigmoid heatmap score to held-out empirical correctness."""
    _validate_table(table, "point")
    score = float(score)
    if not np.isfinite(score):
        raise ValueError("score must be finite")
    edges = np.asarray(table["bin_edges"], dtype=np.float64)
    values = np.asarray(table["calibrated_values"], dtype=np.float64)
    index = int(np.clip(np.searchsorted(edges, np.clip(score, 0, 1), side="right") - 1,
                        0, len(values) - 1))
    return float(values[index])


def validate_calibration(document: dict, *, expected_point_budget=None) -> dict:
    if not isinstance(document, dict) or document.get("format") != CALIBRATION_FORMAT:
        raise ValueError("Invalid CAPG calibration format")
    _validate_table(document.get("positive"), "positive")
    _validate_table(document.get("negative"), "negative")
    bins = document.get("bins")
    if (type(bins) is not int or bins < 2
            or len(document["positive"]["calibrated_values"]) != bins
            or len(document["negative"]["calibrated_values"]) != bins):
        raise ValueError("CAPG calibration bin metadata is inconsistent")
    protocol = {key: document.get(key) for key in CAPG_TARGET_PROTOCOL}
    if protocol != CAPG_TARGET_PROTOCOL:
        raise ValueError(
            "CAPG calibration must declare the canonical target-resolution protocol"
        )
    if document.get("selection_protocol") != CAPG_SELECTION_PROTOCOL:
        raise ValueError(
            "CAPG calibration must declare the canonical point-selection protocol"
        )
    samples = document.get("samples")
    positive_samples = document.get("positive_samples")
    negative_samples = document.get("negative_samples")
    if (type(samples) is not int or samples < 1
            or type(positive_samples) is not int or positive_samples < 1
            or type(negative_samples) is not int or negative_samples < 1
            or samples != positive_samples + negative_samples):
        raise ValueError("CAPG calibration sample counts are inconsistent")
    metrics = document.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("CAPG calibration metrics are missing")
    for channel in ("positive", "negative"):
        values = metrics.get(channel)
        if not isinstance(values, dict):
            raise ValueError(f"CAPG {channel} calibration metrics are missing")
        for name in ("brier", "ece", "accuracy"):
            value = values.get(name)
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"CAPG {channel} calibration metric {name} is invalid")
            if name != "accuracy" and not 0 <= value <= 1:
                raise ValueError(f"CAPG {channel} calibration metric {name} is out of range")
        metric_samples = values.get("samples")
        expected_samples = positive_samples if channel == "positive" else negative_samples
        if type(metric_samples) is not int or metric_samples != expected_samples:
            raise ValueError(f"CAPG {channel} calibration metric sample count is invalid")
    budget = document.get("point_budget")
    if expected_point_budget is not None and budget != expected_point_budget:
        raise ValueError("CAPG calibration point budget does not match inference")
    return document


__all__ = ["CALIBRATION_FORMAT", "calibrate_capg",
           "calibrate_score", "fit_point_calibration", "validate_calibration"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_arrays(sample_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return source-resolution truth and visibility for calibration.

    Feature-grid masks are sufficient for training the heatmap, but they are
    too coarse for a correctness label at an image-space point. New feature
    tensors carry the original mask and visibility explicitly. Older tensors fail loudly so
    an outdated calibration cannot be mistaken for a source-resolution one.
    """
    sample = torch.load(sample_path, map_location="cpu", weights_only=True)
    if not isinstance(sample, dict):
        raise ValueError(f"{sample_path} must contain source-resolution supervision")
    source = sample.get("source_mask")
    visible = sample.get("source_visible")
    if source is None or visible is None:
        raise ValueError(
            f"{sample_path} lacks source_mask/source_visible; re-extract CAPG features before calibration"
        )
    source = torch.as_tensor(source)
    visible = torch.as_tensor(visible)
    if visible.dtype != torch.bool:
        if visible.is_floating_point() and not torch.isfinite(visible).all():
            raise ValueError(f"{sample_path} has non-finite source_visible values")
        if not torch.all((visible == 0) | (visible == 1)):
            raise ValueError(f"{sample_path} source_visible must contain only 0/1 values")
        visible = visible.to(dtype=torch.bool)
    if (source.ndim != 2 or not torch.isfinite(source.float()).all()
            or visible.shape != source.shape):
        raise ValueError(f"{sample_path} has invalid source-resolution supervision")
    return source.numpy() > 0.5, visible.numpy()


def calibrate_capg(checkpoint, validation_manifest, output, *, device="auto",
                   bins=20, positives=5, negatives=5):
    # Keep calibration importable while the CAPG training module is loading.
    # The trainer depends on the acquisition head, whose package also exposes
    # this calibration entry point.
    from modeling.training.capg_trainer import (
        _load_sample, _manifest_metadata, _tensor_manifest_digest,
    )

    checkpoint = Path(checkpoint).resolve(strict=True)
    manifest = Path(validation_manifest).resolve(strict=True)
    rows = read_manifest_rows(manifest)
    tensor_digest = _tensor_manifest_digest(manifest, rows)
    metadata = _manifest_metadata(manifest)
    device_name = resolve_device(device)
    head, provenance = load_acquisition_checkpoint(
        checkpoint, backbone_sha256=metadata["backbone_sha256"],
        lean_source_revision=metadata["lean_source_revision"], device=device_name,
    )
    if provenance.get("image_preprocessing") != metadata["image_preprocessing"]:
        raise ValueError("Calibration features and CAPG checkpoint use different preprocessing")
    positive_scores, positive_correct = [], []
    negative_scores, negative_correct = [], []
    for row in rows:
        sample_path = (manifest.parent / row["tensor_file"]).resolve(strict=True)
        features, mask, visible = _load_sample(sample_path)
        if features.shape[1] != head.in_channels:
            raise ValueError("Validation feature channels do not match CAPG checkpoint")
        truth, source_visible = _source_arrays(sample_path)
        if not source_visible.any():
            continue
        image_hw = tuple(int(value) for value in truth.shape)
        prompt, _ = learned_candidate(
            head, features.to(device_name), image_hw,
            positives=positives, negatives=negatives,
            eligible_mask=source_visible,
        )
        if prompt is None:
            raise ValueError(f"CAPG produced no points for {sample_path}")
        confidences = prompt["point_confidences"]
        labels = prompt["point_labels"]
        for (x, y), label, score in zip(
                prompt["point_coords"], labels, confidences):
            column = min(image_hw[1] - 1, max(0, int(float(x))))
            row_index = min(image_hw[0] - 1, max(0, int(float(y))))
            if not source_visible[row_index, column]:
                continue
            correct = bool(truth[row_index, column]) if label == 1 else not bool(
                truth[row_index, column])
            if label == 1:
                positive_scores.append(float(score))
                positive_correct.append(float(correct))
            else:
                negative_scores.append(float(score))
                negative_correct.append(float(correct))
    if not positive_scores or not negative_scores:
        raise ValueError(
            "Validation manifest produced no usable positive or negative points "
            "after visibility filtering"
        )
    document = fit_point_calibration(
        positive_scores, positive_correct, negative_scores, negative_correct,
        bins=bins,
    )
    document.update({
        "checkpoint_sha256": _sha256(checkpoint),
        "validation_manifest_sha256": _sha256(manifest),
        "validation_tensor_sha256": tensor_digest,
        "validation_samples": len(rows),
        "point_budget": {"positive": positives, "negative": negatives},
        "target_resolution": CAPG_TARGET_RESOLUTION,
        "calibration_resolution": "source_image",
        "source_coordinate_mapping": CAPG_SOURCE_COORDINATE_MAPPING,
        "positive_point_accuracy": float(np.mean(positive_correct)),
        "negative_point_accuracy": float(np.mean(negative_correct)),
        "provenance": provenance,
    })
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf8")
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bins", type=int, default=20)
    args = parser.parse_args(argv)
    result = calibrate_capg(**vars(args))
    print(json.dumps({
        "output": str(args.output.resolve()),
        "validation_samples": result["validation_samples"],
        "positive_point_accuracy": result["positive_point_accuracy"],
        "negative_point_accuracy": result["negative_point_accuracy"],
    }, indent=2))


if __name__ == "__main__":
    main()
