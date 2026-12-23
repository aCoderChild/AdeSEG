"""Build a post-hoc CAPG evaluation audit from a saved PolypGen rollout.

Ground-truth masks are used only for this offline audit. They never determine
the runtime initialization frame or prompt source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [centre - spread, centre + spread]


def box_iou(box: list[float], truth: np.ndarray) -> float:
    ys, xs = np.where(truth)
    if len(xs) == 0:
        return 0.0
    target = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    left = max(float(box[0]), target[0])
    top = max(float(box[1]), target[1])
    right = min(float(box[2]), target[2])
    bottom = min(float(box[3]), target[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_box = max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
    area_truth = (target[2] - target[0]) * (target[3] - target[1])
    union = area_box + area_truth - intersection
    return intersection / union if union else 0.0


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def audit(*, data_root: Path, detections_path: Path, rollout_path: Path,
          init_confidence: float, box_iou_threshold: float) -> dict:
    detections = {
        (row["video_id"], int(row["frame_index"])): row
        for row in (json.loads(line) for line in detections_path.read_text().splitlines() if line.strip())
    }
    rollout = json.loads(rollout_path.read_text())
    sequences = [row["sequence"] for row in rollout]
    frame_rows = []
    for sequence in sequences:
        image_dir = data_root / sequence / "images"
        mask_dir = data_root / sequence / "masks"
        for image_path in sorted(image_dir.glob("*.jpg"), key=lambda path: int(path.stem)):
            frame = int(image_path.stem)
            truth = load_mask(mask_dir / f"{frame}.jpg")
            detection = detections.get((sequence, frame))
            box = None if detection is None else detection.get("box_xyxy")
            confidence = None if detection is None else detection.get("confidence")
            present = bool(truth.any())
            iou = box_iou(box, truth) if box is not None and present else None
            frame_rows.append({
                "sequence": sequence, "frame": frame, "ground_truth_foreground": present,
                "yolo_detection": box is not None, "yolo_confidence": confidence,
                "box_iou": iou,
                "detector_status": (
                    "foreground_miss" if present and box is None else
                    "foreground_mislocalized" if present and iou < box_iou_threshold else
                    "foreground_localized" if present else
                    "empty_false_positive" if box is not None else "empty_correct"
                ),
            })

    foreground = [row for row in frame_rows if row["ground_truth_foreground"]]
    misses = [row for row in foreground if row["detector_status"] == "foreground_miss"]
    mislocalized = [row for row in foreground if row["detector_status"] == "foreground_mislocalized"]
    empty = [row for row in frame_rows if not row["ground_truth_foreground"]]
    false_positive = [row for row in empty if row["detector_status"] == "empty_false_positive"]
    failures = misses + mislocalized

    yolo_initializations = [row for row in rollout if row.get("initialization_source") == "yolo"]
    capg_initializations = [row for row in rollout if row.get("initialization_source") == "capg"]
    recovery_attempts = [row for row in rollout if not any(
        value is not None and float(value.get("confidence", 0.0)) >= init_confidence
        for value in row.get("yolo_detections", {}).values()
    )]
    capg_calls = len(yolo_initializations) + sum(
        len(row.get("capg_initialization_candidates", [])) or 1
        for row in recovery_attempts
    )

    def rate(successes: int, total: int) -> dict:
        return {"successes": successes, "total": total,
                "rate": successes / total if total else None,
                "wilson_95_ci": wilson(successes, total)}

    localization_sensitivity = {}
    for threshold in (0.30, 0.50, 0.70):
        threshold_mislocalized = [
            row for row in foreground
            if row["yolo_detection"] and row["box_iou"] < threshold
        ]
        threshold_failures = misses + threshold_mislocalized
        localization_sensitivity[f"{threshold:.2f}"] = {
            "mislocalized_boxes": rate(len(threshold_mislocalized), len(foreground)),
            "miss_or_mislocalized": rate(len(threshold_failures), len(foreground)),
        }

    per_sequence = {}
    for sequence in sequences:
        rows = [row for row in frame_rows if row["sequence"] == sequence]
        seq_rollout = next(row for row in rollout if row["sequence"] == sequence)
        per_sequence[sequence] = {
            "frames": len(rows),
            "foreground_frames": sum(row["ground_truth_foreground"] for row in rows),
            "detector_misses": sum(row["detector_status"] == "foreground_miss" for row in rows),
            "mislocalized_boxes": sum(row["detector_status"] == "foreground_mislocalized" for row in rows),
            "empty_false_positives": sum(row["detector_status"] == "empty_false_positive" for row in rows),
            "initialization_source": seq_rollout.get("initialization_source"),
            "initialization_frame": seq_rollout.get("initialization_frame"),
        }

    return {
        "format": "adeseg_capg_evaluation_audit_v1",
        "scope": "21 PolypGen sequences, excluding sequences 1 and 7",
        "runtime_policy": {
            "mode": "yolo_first_capg_recovery",
            "accepted_initialization": f"first YOLO target-class detection with confidence >= {init_confidence:.2f}",
            "ground_truth_used_at_runtime": False,
            "decoder_quality_used_for_staged_acceptance": False,
            "yolo_prompt": "box only",
            "capg_prompt": "points only, used only when no accepted YOLO detection exists",
        },
        "detector_audit": {
            "definition": f"foreground box localized when box IoU with the reference bounding box >= {box_iou_threshold:.2f}; retrospective only",
            "frames": len(frame_rows),
            "foreground_frames": len(foreground),
            "empty_reference_frames": len(empty),
            "detections": sum(row["yolo_detection"] for row in frame_rows),
            "localized_foreground": rate(len(foreground) - len(failures), len(foreground)),
            "misses": rate(len(misses), len(foreground)),
            "mislocalized_boxes": rate(len(mislocalized), len(foreground)),
            "miss_or_mislocalized": rate(len(failures), len(foreground)),
            "empty_frame_false_positives": rate(len(false_positive), len(empty)),
            "localization_threshold_sensitivity": localization_sensitivity,
            "affected_sequences": {
                "misses": sorted({row["sequence"] for row in misses}, key=lambda value: int(value[3:])),
                "mislocalized": sorted({row["sequence"] for row in mislocalized}, key=lambda value: int(value[3:])),
                "either_failure": sorted({row["sequence"] for row in failures}, key=lambda value: int(value[3:])),
            },
        },
        "capg_runtime_audit": {
            "sequences_with_capg_generated": len(rollout),
            "capg_generation_calls_reconstructed": capg_calls,
            "yolo_initializations": rate(len(yolo_initializations), len(rollout)),
            "capg_initializations": rate(len(capg_initializations), len(rollout)),
            "detector_recovery_attempts": len(recovery_attempts),
            "capg_recovery_success": rate(len(capg_initializations), len(recovery_attempts)),
            "note": "The recovery denominator is one sequence. This is operational evidence, not a systematic estimate over all detector failures.",
        },
        "controlled_comparisons": {
            "box_only_vs_point_only_vs_combined_same_frame": "not available in the saved records",
            "all_initialization_frames": "not available in the saved records",
            "reason": "The rollout stores one selected initialization and one propagated result per sequence. Existing point-only and staged runs use different selected frames.",
        },
        "per_sequence": per_sequence,
        "sources": {
            "detections": str(detections_path), "detections_sha256": sha256(detections_path),
            "rollout": str(rollout_path), "rollout_sha256": sha256(rollout_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-confidence", type=float, default=0.70)
    parser.add_argument("--box-iou", type=float, default=0.50)
    args = parser.parse_args()
    document = audit(data_root=args.data_root, detections_path=args.detections,
                     rollout_path=args.rollout, init_confidence=args.init_confidence,
                     box_iou_threshold=args.box_iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"detector": document["detector_audit"], "capg": document["capg_runtime_audit"]}, indent=2))


if __name__ == "__main__":
    main()
