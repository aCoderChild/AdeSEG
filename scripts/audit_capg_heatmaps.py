"""Audit CAPG heatmaps and point selectors on cached frozen features.

This is diagnostic only. It never uses PolypGen masks for fitting and never
changes the production selector or checkpoint.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from modeling.backbones.lean_sam2_adapter import LEAN_AUTHOR_REVISION
from modeling.modules.CAPG.acquisition_head import (
    _point_grid,
    load_acquisition_checkpoint,
)
from modeling.modules.CAPG.click_selection import select_clicks


def _rows(manifest: Path) -> list[dict]:
    payload = json.loads(manifest.read_text(encoding="utf8"))
    rows = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{manifest} has no samples")
    return rows


def select_diverse_clicks(
    score: np.ndarray,
    region: np.ndarray,
    count: int,
    *,
    coordinates: np.ndarray,
    suppression_radius: int,
    relative_threshold: float = 0.8,
) -> list[tuple[int, int]]:
    """Select spaced points while retaining only high-scoring candidates.

    The first point is the highest-scoring eligible peak. Later points are
    chosen by maximum distance from the selected set, with score as the tie
    breaker. A relative score floor prevents diversity from admitting weak
    heatmap responses. This selector is for validation comparison only.
    """
    if not 0.0 < relative_threshold <= 1.0:
        raise ValueError("relative_threshold must be in (0, 1]")
    available = np.asarray(region, dtype=bool)
    values = np.asarray(score, dtype=np.float32)
    coords = np.asarray(coordinates, dtype=np.float64)
    candidates = np.argwhere(available)
    if not len(candidates):
        return []
    peak = float(values[available].max())
    candidates = [tuple(map(int, point)) for point in candidates
                  if float(values[tuple(point)]) >= relative_threshold * peak]
    if not candidates:
        return []
    candidates.sort(key=lambda point: (-float(values[point]), point))
    selected = [candidates[0]]
    radius_sq = float(suppression_radius * suppression_radius)
    while len(selected) < count:
        remaining = [point for point in candidates if point not in selected]
        if not remaining:
            break
        ranked = []
        for point in remaining:
            distance = min(
                float(np.sum((coords[point] - coords[chosen]) ** 2))
                for chosen in selected
            )
            if distance < radius_sq:
                continue
            ranked.append((distance, float(values[point]), point))
        if not ranked:
            break
        _, _, point = max(ranked, key=lambda item: (item[0], item[1], tuple(-v for v in item[2])))
        selected.append(point)
    return selected


def _selector_stats(points, foreground, coordinates):
    correct = [bool(foreground[point]) for point in points]
    return {
        "count": len(points),
        "correct": int(sum(correct)),
        "accuracy": float(np.mean(correct)) if correct else 0.0,
        "all_wrong": bool(points) and not any(correct),
        "diameter": float(max(
            np.linalg.norm(coordinates[a] - coordinates[b])
            for index, a in enumerate(points) for b in points[index + 1:]
        )) if len(points) > 1 else 0.0,
    }


def audit_sample(head, sample_path: Path, *, point_budget: int = 5, sample=None) -> dict:
    if sample is None:
        sample = torch.load(sample_path, map_location="cpu", weights_only=True)
    features = sample["features"].float()
    truth = sample["source_mask"].numpy().astype(bool)
    visible = sample["source_visible"].numpy().astype(bool)
    with torch.inference_mode():
        positive, negative = head(features)["point_logits"][0].sigmoid().numpy()
    agreement = positive * (1.0 - negative)
    xs, ys, eligible = _point_grid(agreement, truth.shape, visible)
    coordinates = np.stack((ys, xs), axis=-1)
    foreground = np.zeros_like(eligible, dtype=bool)
    foreground[eligible] = truth[ys[eligible].astype(int), xs[eligible].astype(int)]
    values = agreement[eligible]
    labels = foreground[eligible]
    radius = max(1, round(min(truth.shape) * 0.025))
    current = select_clicks(
        agreement, eligible, point_budget,
        coordinates=coordinates, suppression_radius=radius,
    )
    diverse = select_diverse_clicks(
        agreement, eligible, point_budget,
        coordinates=coordinates, suppression_radius=radius,
    )
    order = np.argsort(-values)
    top = order[:point_budget]
    background_only = bool(sample.get("background_only", not truth.any()))
    return {
        "dataset": sample.get("dataset"),
        "image_id": sample.get("image_id"),
        "background_only": background_only,
        "eligible_cells": int(eligible.sum()),
        "foreground_cells": int(foreground.sum()),
        "foreground_cell_fraction": float(labels.mean()) if len(labels) else 0.0,
        "positive_heatmap": {
            "foreground_peak": float(values[labels].max()) if labels.any() else 0.0,
            "background_peak": float(values[~labels].max()) if (~labels).any() else 0.0,
            "foreground_mean": float(values[labels].mean()) if labels.any() else 0.0,
            "background_mean": float(values[~labels].mean()) if (~labels).any() else 0.0,
            "argmax_inside": bool(labels[order[0]]) if len(order) else False,
            "top5_inside_fraction": float(labels[top].mean()) if len(top) else 0.0,
        },
        "current_nms": _selector_stats(current, foreground, coordinates),
        "confidence_diverse": _selector_stats(diverse, foreground, coordinates),
    }


def summarize(records: list[dict], selector: str) -> dict:
    foreground = [record for record in records if not record["background_only"]]
    selected = [record[selector] for record in foreground]
    heatmaps = [record["positive_heatmap"] for record in foreground]
    return {
        "samples": len(foreground),
        "mean_positive_accuracy": float(np.mean([row["accuracy"] for row in selected])),
        "all_five_wrong": int(sum(row["all_wrong"] for row in selected)),
        "at_least_one_correct": int(sum(row["correct"] > 0 for row in selected)),
        "mean_diameter": float(np.mean([row["diameter"] for row in selected])),
        "heatmap_argmax_inside": float(np.mean([row["argmax_inside"] for row in heatmaps])),
        "heatmap_top5_inside_fraction": float(np.mean([row["top5_inside_fraction"] for row in heatmaps])),
    }


def audit(manifest_paths: dict[str, Path], checkpoint: Path, *, workers: int = 4) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head, _ = load_acquisition_checkpoint(
        checkpoint,
        backbone_sha256=payload["provenance"]["backbone_sha256"],
        lean_source_revision=LEAN_AUTHOR_REVISION,
        device=torch.device("cpu"),
    )
    head.eval()
    result = {
        "format": "adeseg_capg_heatmap_audit_v1",
        "checkpoint": str(checkpoint),
        "feature_channels": int(payload["provenance"]["feature_channels"]),
        "selectors": {
            "current_nms": "production local-peak NMS at 2.5% source-image radius",
            "confidence_diverse": "high-confidence candidates at 0.8 of peak, max-min spacing",
        },
        "splits": {},
    }
    for split, manifest in manifest_paths.items():
        rows = _rows(manifest)
        paths = [manifest.parent / row["tensor_file"] for row in rows]
        records = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for start in range(0, len(paths), max(1, workers) * 4):
                batch_paths = paths[start:start + max(1, workers) * 4]
                samples = list(pool.map(
                    lambda path: torch.load(path, map_location="cpu", weights_only=True),
                    batch_paths,
                ))
                records.extend(
                    audit_sample(head, path, sample=sample)
                    for path, sample in zip(batch_paths, samples)
                )
        result["splits"][split] = {
            "manifest": str(manifest),
            "samples": len(records),
            "current_nms": summarize(records, "current_nms"),
            "confidence_diverse": summarize(records, "confidence_diverse"),
            "records": records,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    result = audit({"train": args.train_manifest, "val": args.val_manifest}, args.checkpoint,
                   workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({split: value["current_nms"] for split, value in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
