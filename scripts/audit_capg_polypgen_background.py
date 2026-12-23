"""Audit CAPG initialization and background handling in a saved PolypGen run."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

# Keep ``python scripts/...`` consistent with ``python -m scripts...``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.io import load_binary_mask, resolve_mask_path


def _mask(data_root: Path, sequence: str, frame: int) -> np.ndarray:
    directory = data_root / sequence / "masks"
    path = resolve_mask_path(directory, str(frame))
    if path is None:
        raise FileNotFoundError(f"No mask for {sequence} frame {frame}")
    return load_binary_mask(path).astype(bool)


def _read_json(path: Path):
    """Read a local or Drive-backed JSON file, requesting cloud content when needed."""
    last_error = None
    requested_download = False
    for attempt in range(7):
        try:
            raw = path.read_bytes()
            if (not raw.strip() and not requested_download
                    and sys.platform == "darwin"
                    and "Library/CloudStorage/" in str(path)):
                # Google Drive File Provider can expose a nonzero, dataless file.
                # Opening it requests its content without copying the experiment.
                subprocess.run(
                    ["open", "-g", str(path)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                requested_download = True
            text = raw.decode("utf8")
            if not text.strip():
                raise ValueError("empty JSON file")
            return json.loads(text)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            last_error = error
            if attempt < 6:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Could not read synced JSON report {path}") from last_error


def _load_sequence(root: Path, sequence: str) -> dict:
    frames = _read_json(root / sequence / "frames.json")
    background = [row for row in frames if not row["ground_truth_foreground"]]
    false_object = [row for row in background if row["prediction_foreground"]]
    dice = [float(row["scores"]["dice"]) for row in frames]
    present = [
        float(row["scores"]["dice"])
        for row in frames if row["ground_truth_foreground"]
    ]
    return {
        "sequence": sequence,
        "frames": len(frames),
        "foreground_frames": len(frames) - len(background),
        "background_frames": len(background),
        "background_correct": len(background) - len(false_object),
        "false_object_frames": len(false_object),
        "false_object_rate": (len(false_object) / len(background) if background else 0.0),
        "mean_dice": float(np.mean(dice)) if dice else None,
        "present_dice": float(np.mean(present)) if present else None,
        "false_object_indices": [row["frame_index"] for row in false_object],
        "_frames": frames,
    }


def _bounded_load(root: Path, sequences: tuple[str, ...], workers: int) -> list[dict]:
    """Load sequence reports with at most ``2 * workers`` tasks in flight."""
    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(_load_sequence, root, sequence)
            for sequence in sequences[: 2 * workers]
        }
        next_index = len(pending)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            reports.extend(future.result() for future in done)
            while next_index < len(sequences) and len(pending) < 2 * workers:
                pending.add(pool.submit(_load_sequence, root, sequences[next_index]))
                next_index += 1
    return sorted(reports, key=lambda row: int(row["sequence"][3:]))


def audit(receipt_path: Path, data_root: Path, *, workers: int = 4, exclude: set[str] | None = None) -> dict:
    receipt = _read_json(receipt_path)
    root = receipt_path.parent
    sequences = tuple(receipt["sequences"])
    excluded = exclude or set()
    sequences = tuple(sequence for sequence in sequences if sequence not in excluded)
    if not sequences:
        raise ValueError("No sequences remain after exclusion")
    if workers < 1:
        raise ValueError("workers must be positive")

    reports = _bounded_load(root, sequences, workers)
    sequence_results = {
        row["sequence"]: row
        for row in _read_json(root / "sequence_results.json")
    }
    for report in reports:
        result = sequence_results[report["sequence"]]
        init_value = result.get("initialization_frame")
        if init_value is None:
            report.update({
                "initialization_frame": None,
                "initialization_source": result.get("initialization_source", "none"),
                "initialization_ground_truth_foreground": None,
                "yolo_box_present": result.get("yolo_box") is not None,
                "capg_points": 0,
                "capg_point_correct": None,
                "capg_point_accuracy": None,
            })
            report.pop("_frames")
            continue
        init = int(init_value)
        mask = _mask(data_root, report["sequence"], init)
        prompt = result.get("capg_prompt_before_detector") or {}
        points = prompt.get("point_coords") or []
        labels = prompt.get("point_labels") or []
        correct = []
        for point, label in zip(points, labels):
            x = int(np.clip(round(float(point[0])), 0, mask.shape[1] - 1))
            y = int(np.clip(round(float(point[1])), 0, mask.shape[0] - 1))
            correct.append(bool(mask[y, x]) == bool(label))
        report.update({
            "initialization_frame": init,
            "initialization_source": result["initialization_source"],
            "initialization_ground_truth_foreground": bool(mask.any()),
            "yolo_box_present": result["yolo_box"] is not None,
            "capg_points": len(correct),
            "capg_point_correct": int(sum(correct)),
            "capg_point_accuracy": float(np.mean(correct)) if correct else None,
        })
        report.pop("_frames")

    background_frames = sum(row["background_frames"] for row in reports)
    false_objects = sum(row["false_object_frames"] for row in reports)
    mean_dice = [row["mean_dice"] for row in reports if row["mean_dice"] is not None]
    present_dice = [row["present_dice"] for row in reports if row["present_dice"] is not None]
    return {
        "format": "adeseg_capg_polypgen_background_audit_v1",
        "diagnostic_only": True,
        "source_receipt": str(receipt_path),
        "sequences": [row["sequence"] for row in reports],
        "excluded_sequences": sorted(excluded, key=lambda value: int(value[3:])),
        "workers": workers,
        "max_in_flight": 2 * workers,
        "background_summary": {
            "frames": background_frames,
            "correct_background": background_frames - false_objects,
            "false_object_frames": false_objects,
            "false_object_rate": false_objects / background_frames if background_frames else 0.0,
        },
        "dice_summary": {
            "mean_sequence_dice": float(np.mean(mean_dice)) if mean_dice else None,
            "mean_present_sequence_dice": float(np.mean(present_dice)) if present_dice else None,
        },
        "sequences_detail": reports,
    }


def _markdown(document: dict) -> str:
    summary = document["background_summary"]
    lines = [
        "# CAPG PolypGen background audit", "",
        "This post-hoc audit uses the saved CAPG+YOLO+Lean-SAM2 run. "
        "It does not rerun inference or use ground truth for initialization.", "",
        f"Cohort: {', '.join(document['sequences'])}", "",
        f"Background frames: {summary['frames']}; correct background predictions: "
        f"{summary['correct_background']}; false-object frames: "
        f"{summary['false_object_frames']} ({summary['false_object_rate']:.3f})", "",
        "| Sequence | Mean Dice | Present Dice | Background | False object | Init source | Init foreground | CAPG point accuracy |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in document["sequences_detail"]:
        accuracy = "n/a" if row["capg_point_accuracy"] is None else f"{row['capg_point_accuracy']:.3f}"
        lines.append(
            f"| {row['sequence']} | {row['mean_dice']:.3f} | "
            f"{row['present_dice'] if row['present_dice'] is not None else 0.0:.3f} | "
            f"{row['background_frames']} | {row['false_object_frames']} | "
            f"{row['initialization_source']} | {row['initialization_ground_truth_foreground']} | {accuracy} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--exclude", nargs="*", default=[],
        help="Optional sequences to omit from this post-hoc audit.",
    )
    args = parser.parse_args(argv)
    document = audit(args.receipt, args.data_root, workers=args.workers, exclude=set(args.exclude))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(_markdown(document))
    print(json.dumps(document["background_summary"], indent=2))


if __name__ == "__main__":
    main()
