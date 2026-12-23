"""Audit frozen CAPG points against source-resolution PolypGen masks.

The audit is diagnostic only. It never changes prompt construction or inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from datasets.io import load_binary_mask, resolve_mask_path


SEQUENCES = ("seq8", "seq12", "seq13", "seq14", "seq18")


def _mask(path: Path) -> np.ndarray:
    return load_binary_mask(path).astype(bool)


def _frame_mask(data_root: Path, sequence: str, frame: int) -> np.ndarray:
    mask_dir = data_root / sequence / "masks"
    path = resolve_mask_path(mask_dir, str(frame))
    if path is None:
        matches = sorted(mask_dir.glob(f"*{frame}*.jpg")) + sorted(
            mask_dir.glob(f"*{frame}*.jpeg")
        ) + sorted(mask_dir.glob(f"*{frame}*.png"))
        if len(matches) == 1:
            path = matches[0]
    if path is None:
        raise FileNotFoundError(
            f"No mask for {sequence} frame {frame} under {mask_dir}"
        )
    return _mask(path)


def _row_points(row: dict) -> list[dict]:
    prompt = row.get("direct_prompt") or row.get("prompt") or row
    points = prompt.get("point_coords") or []
    labels = prompt.get("point_labels") or []
    scores = prompt.get("point_confidences")
    if len(points) != len(labels):
        raise ValueError(f"{row.get('video_id')} has misaligned point arrays")
    if scores is not None and len(scores) != len(points):
        raise ValueError(f"{row.get('video_id')} has misaligned point scores")
    return [
        {"x": float(point[0]), "y": float(point[1]), "label": int(label),
         "score": None if scores is None else float(scores[index])}
        for index, (point, label) in enumerate(zip(points, labels))
    ]


def _read_rows(path: Path) -> list[dict]:
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(value, list):
            raise ValueError(f"{path} must contain a JSON list")
        rows = []
        for value_row in value:
            if "direct_prompt" in value_row:
                rows.append(value_row)
            else:
                rows.append({
                    "video_id": value_row["sequence"],
                    "frame_index": value_row["initialization_frame"],
                    "direct_prompt": value_row.get("capg_prompt_before_detector"),
                    "yolo_box": value_row.get("yolo_box"),
                })
        return rows
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
            if line.strip()]


def _load_rows(path: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    for row in _read_rows(path):
        key = (str(row["video_id"]), int(row["frame_index"]))
        rows[key] = row
    return rows


def audit(prompts: Path, data_root: Path, yolo_prompts: Path | None = None) -> dict:
    yolo = _load_rows(yolo_prompts) if yolo_prompts else {}
    records = []
    for row in _read_rows(prompts):
        sequence = str(row["video_id"])
        if sequence not in SEQUENCES:
            continue
        frame = int(row["frame_index"])
        mask = _frame_mask(data_root, sequence, frame)
        foreground_distance = distance_transform_edt(~mask)
        background_distance = distance_transform_edt(mask)
        points = []
        for point in _row_points(row):
            x = int(np.clip(point["x"], 0, mask.shape[1] - 1))
            y = int(np.clip(point["y"], 0, mask.shape[0] - 1))
            is_foreground = bool(mask[y, x])
            correct = is_foreground if point["label"] == 1 else not is_foreground
            points.append({
                **point, "pixel": [x, y], "correct": correct,
                "distance_to_expected_region": float(
                    foreground_distance[y, x] if point["label"] == 1
                    else background_distance[y, x]
                ),
            })
        detector_row = yolo.get((sequence, frame))
        detector_box = row.get("yolo_box")
        if detector_row:
            detector_box = (detector_row.get("direct_prompt") or {}).get("box_xyxy")
        for point in points:
            if detector_box is None:
                point["inside_same_frame_yolo_box"] = None
            else:
                x, y = point["x"], point["y"]
                point["inside_same_frame_yolo_box"] = bool(
                    detector_box[0] <= x <= detector_box[2]
                    and detector_box[1] <= y <= detector_box[3]
                )
        records.append({
            "sequence": sequence, "frame": frame,
            "image_shape": [int(mask.shape[0]), int(mask.shape[1])],
            "detector_box_same_frame": detector_box,
            "points": points,
        })
    if not records:
        raise ValueError("No audit rows matched the requested sequences")

    def stats(rows, label):
        values = [p for r in rows for p in r["points"] if p["label"] == label]
        correct = [p["correct"] for p in values]
        distances = [p["distance_to_expected_region"] for p in values if not p["correct"]]
        inside = [p["inside_same_frame_yolo_box"] for p in values
                  if p["inside_same_frame_yolo_box"] is not None]
        return {
            "points": len(values),
            "correct": int(sum(correct)),
            "accuracy": float(np.mean(correct)) if correct else None,
            "incorrect_distance_mean": float(np.mean(distances)) if distances else None,
            "inside_same_frame_yolo_box": int(sum(inside)) if inside else None,
            "same_frame_yolo_points": len(inside) if inside else 0,
            "score_available": sum(p["score"] is not None for p in values),
        }

    per_sequence = {}
    for sequence in SEQUENCES:
        rows = [r for r in records if r["sequence"] == sequence]
        if rows:
            per_sequence[sequence] = {
                "frames": len(rows),
                "positive": stats(rows, 1),
                "negative": stats(rows, 0),
            }
    return {
        "format": "adeseg_capg_prompt_audit_v1",
        "diagnostic_only": True,
        "sequences": list(SEQUENCES),
        "records": records,
        "per_sequence": per_sequence,
        "overall": {"positive": stats(records, 1), "negative": stats(records, 0)},
    }


def _markdown(document: dict) -> str:
    lines = [
        "# CAPG point audit", "",
        "This audit compares frozen CAPG points with source-resolution masks. "
        "It is diagnostic only and does not alter inference.", "",
        "| Sequence | Positive accuracy | Negative accuracy | Incorrect positive distance |",
        "| --- | ---: | ---: | ---: |",
    ]
    for sequence, values in document["per_sequence"].items():
        positive, negative = values["positive"], values["negative"]
        lines.append(
            f"| {sequence} | {positive['accuracy']:.3f} | "
            f"{negative['accuracy']:.3f} | "
            f"{positive['incorrect_distance_mean'] or 0.0:.1f} px |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--yolo-prompts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    document = audit(args.prompts, args.data_root, args.yolo_prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf8")
    args.output.with_suffix(".md").write_text(_markdown(document), encoding="utf8")
    print(json.dumps(document["overall"], indent=2))


if __name__ == "__main__":
    main()
