#!/usr/bin/env python3
# ruff: noqa: E402 -- direct CLI bootstraps the repository import path
"""Evaluate MedSAM2 mask outputs on PolypGen sequences.

MedSAM2 inference scripts write one indexed mask per frame to
``<output_mask_dir>/seqN/<frame>.png``. This evaluator compares those masks
with PolypGen masks and writes score tables plus visual overlays only.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.io import make_overlay, save_overlay
from modeling.evaluation.segmentation_metrics import calculate_scores
from modeling.evaluation.temporal_consistency import NAMES as TEMPORAL_NAMES, adjacent_mask_metrics, undefined_temporal_metrics

DEFAULT_DATA_ROOT = (
    PROJECT_ROOT / "data" / "PolypGen2021_MultiCenterData_v3" / "sequenceData" / "positive"
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
METRIC_NAMES = (
    "dice", "iou", "f_measure", "f2", "precision", "recall", "sensitivity",
    "specificity", "accuracy", "mae",
)


def natural_sort_key(path: Path) -> list[object]:
    """Sort frame names numerically when their stems contain frame numbers."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def discover_sequences(data_root: Path) -> list[str]:
    """Return PolypGen sequence directory names, such as ``seq1``."""
    return sorted(
        (path.name for path in data_root.iterdir() if path.is_dir() and re.fullmatch(r"seq\d+", path.name)),
        key=lambda name: natural_sort_key(Path(name)),
    )


def sequence_directories(data_root: Path, sequence_name: str) -> tuple[Path, Path]:
    """Resolve the actual PolypGen image and mask directories for one sequence."""
    sequence_dir = data_root / sequence_name
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"Sequence directory does not exist: {sequence_dir}")
    sequence_number = sequence_name.removeprefix("seq")
    image_dir = sequence_dir / f"images_seq{sequence_number}"
    mask_dir = sequence_dir / f"masks_seq{sequence_number}"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"{sequence_name} must contain {image_dir.name} and {mask_dir.name}.")
    return image_dir, mask_dir


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_sort_key,
    )


def load_label_mask(path: Path) -> np.ndarray:
    """Load a single-channel indexed mask without changing object labels."""
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        # This is only a grayscale-RGB fallback, not a colour-map conversion.
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got {mask.shape} from {path}")
    return mask


def load_polypgen_ground_truth_mask(path: Path) -> np.ndarray:
    """Load PolypGen GT, restoring binary JPEG masks after lossy compression."""
    mask = load_label_mask(path)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return (mask >= 128).astype(np.uint8)
    return mask


def frame_stem(mask_path: Path) -> str:
    """Map a common ``*_mask`` GT name to its endoscopy-frame stem."""
    stem = mask_path.stem
    return stem[:-5] if stem.endswith("_mask") else stem


def find_frame(directory: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def load_prediction_mask(prediction_dir: Path, stem: str, shape: tuple[int, int]) -> np.ndarray | None:
    """Load a direct MedSAM2 mask, or combine optional per-object mask folders."""
    direct_path = find_frame(prediction_dir, stem)
    if direct_path is not None:
        prediction = load_label_mask(direct_path)
    else:
        object_masks: list[tuple[int, np.ndarray]] = []
        for object_dir in sorted((path for path in prediction_dir.iterdir() if path.is_dir()), key=natural_sort_key):
            object_path = find_frame(object_dir, stem)
            if object_path is None:
                continue
            try:
                object_label = int(object_dir.name)
            except ValueError:
                object_label = len(object_masks) + 1
            object_masks.append((object_label, load_label_mask(object_path)))
        if not object_masks:
            return None
        prediction = np.zeros_like(object_masks[0][1], dtype=np.int32)
        for object_label, object_mask in object_masks:
            prediction[object_mask > 0] = object_label
    if prediction.shape != shape:
        prediction = cv2.resize(prediction, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return prediction


def segmentation_scores(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    """Delegate binary or indexed-mask scoring to the shared metric module."""
    return calculate_scores(prediction, ground_truth)


def create_overlay(frame_bgr: np.ndarray, prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Create the shared RGB prediction/ground-truth overlay."""
    if frame_bgr.shape[:2] != ground_truth.shape:
        frame_bgr = cv2.resize(frame_bgr, (ground_truth.shape[1], ground_truth.shape[0]))
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return make_overlay(frame_rgb, ground_truth, prediction)


def mean_metric(rows: list[dict[str, object]], metric: str) -> float:
    values = np.asarray([row[metric] for row in rows], dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if values.size else float("nan")


def evaluate_sequence(
    data_root: Path,
    output_mask_dir: Path,
    evaluation_dir: Path,
    sequence_name: str,
    write_overlays: bool = True,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate one sequence, optionally saving a GT/prediction overlay per frame."""
    image_dir, ground_truth_dir = sequence_directories(data_root, sequence_name)
    prediction_dir = output_mask_dir / sequence_name
    ground_truth_files = image_files(ground_truth_dir)
    if not ground_truth_files:
        raise FileNotFoundError(f"No ground-truth masks found in {ground_truth_dir}")

    overlay_dir = evaluation_dir / "overlays" / sequence_name
    if write_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_rows = load_diagnostic_rows(output_mask_dir, sequence_name)
    diagnostics_by_stem = {
        Path(str(row.get("frame", ""))).stem: row for row in diagnostic_rows
    }
    prompt_indices = [
        int(row["frame_idx"])
        for row in diagnostic_rows
        if row.get("status") == "prompt" and row.get("frame_idx", "").isdigit()
    ]
    prompt_index = prompt_indices[0] if prompt_indices else None
    rows: list[dict[str, object]] = []
    missing_predictions = 0
    previous_prediction = None

    for ground_truth_path in ground_truth_files:
        stem = frame_stem(ground_truth_path)
        ground_truth = load_polypgen_ground_truth_mask(ground_truth_path)
        prediction = load_prediction_mask(prediction_dir, stem, ground_truth.shape) if prediction_dir.is_dir() else None
        prediction_missing = prediction is None
        if prediction_missing:
            prediction = np.zeros_like(ground_truth)
            missing_predictions += 1

        if write_overlays:
            image_path = find_frame(image_dir, stem)
            if image_path is None:
                raise FileNotFoundError(f"No endoscopy image for {ground_truth_path.name} in {image_dir}")
            frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise ValueError(f"Could not read endoscopy image: {image_path}")
            save_overlay(create_overlay(frame_bgr, prediction, ground_truth), overlay_dir / f"{stem}.png")

        scores = segmentation_scores(prediction, ground_truth)
        temporal_scores = (
            adjacent_mask_metrics(previous_prediction, prediction)
            if previous_prediction is not None and not prediction_missing
            else undefined_temporal_metrics()
        )
        previous_prediction = None if prediction_missing else prediction.copy()
        diagnostic = diagnostics_by_stem.get(stem, {})
        frame_index = diagnostic.get("frame_idx")
        try:
            frames_after_prompt = int(frame_index) - prompt_index
        except (TypeError, ValueError):
            frames_after_prompt = None
        rows.append(
            {
                "sequence": sequence_name,
                "frame": stem,
                "prediction_missing": prediction_missing,
                "frames_after_prompt": frames_after_prompt,
                "gt_present": bool(ground_truth.any()),
                "predicted_present": bool(prediction.any()),
                **scores,
                **temporal_scores,
            }
        )

    annotate_reappearance(rows)
    sequence_row: dict[str, object] = {
        "sequence": sequence_name,
        "frames": len(rows),
        "missing_predictions": missing_predictions,
    }
    sequence_row.update({metric: mean_metric(rows, metric) for metric in METRIC_NAMES})
    sequence_row.update({metric: mean_metric(rows, metric) for metric in TEMPORAL_NAMES})
    return sequence_row, rows


def annotate_reappearance(rows: list[dict[str, object]]) -> None:
    """Mark, for present frames, how many frames ago an absent run ended and its length."""
    absent_run = 0
    since_reappearance = None
    previous_absent_run = 0
    for row in rows:
        if not row["gt_present"]:
            absent_run += 1
            since_reappearance = None
            row["frames_since_reappearance"] = None
            row["preceding_absence"] = None
            continue
        if absent_run:
            previous_absent_run, since_reappearance, absent_run = absent_run, 0, 0
        elif since_reappearance is not None:
            since_reappearance += 1
        row["frames_since_reappearance"] = since_reappearance
        row["preceding_absence"] = previous_absent_run if since_reappearance is not None else None


def write_presence_statistics(evaluation_dir: Path, frame_rows: list[dict[str, object]]) -> None:
    """Stratify propagated frames by ground-truth presence and by time since reappearance.

    Dice is 1 for an empty prediction on an empty frame and 0 for any false
    positive there, so pooled Dice mixes segmentation quality with absence
    detection. These groups report the two separately.
    """
    propagated = [
        row for row in frame_rows
        if isinstance(row.get("frames_after_prompt"), int) and row["frames_after_prompt"] >= 1
    ]
    present = [row for row in propagated if row["gt_present"]]
    absent = [row for row in propagated if not row["gt_present"]]

    def summarize(group, rows):
        return {
            "group": group,
            "frames": len(rows),
            "dice": mean_metric(rows, "dice") if rows else float("nan"),
            "iou": mean_metric(rows, "iou") if rows else float("nan"),
            "predicted_present_rate": (
                float(np.mean([row["predicted_present"] for row in rows])) if rows else float("nan")
            ),
        }

    groups = [
        summarize("propagated_all", propagated),
        summarize("gt_present", present),
        summarize("gt_absent", absent),
    ]
    for low, high, label in ((0, 0, "0"), (1, 4, "1-4"), (5, 9, "5-9"), (10, None, ">=10")):
        for min_absence, absence_label in ((1, "absence>=1"), (7, "absence>=7")):
            rows = [
                row for row in present
                if row.get("frames_since_reappearance") is not None
                and row["frames_since_reappearance"] >= low
                and (high is None or row["frames_since_reappearance"] <= high)
                and row["preceding_absence"] >= min_absence
            ]
            groups.append(summarize(f"reappeared_{label}_after_{absence_label}", rows))
    write_csv(
        evaluation_dir / "presence_stratified.csv",
        ["group", "frames", "dice", "iou", "predicted_present_rate"],
        groups,
    )


def load_diagnostic_rows(output_mask_dir: Path, sequence_name: str) -> list[dict[str, str]]:
    """Load optional inference diagnostics for one sequence."""
    path = output_mask_dir / "diagnostics" / f"{sequence_name}.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def drift_window(frames_after_prompt: int | None) -> str | None:
    """Group propagated frames by their distance from the initial prompt."""
    if frames_after_prompt is None or frames_after_prompt < 1:
        return None
    if frames_after_prompt <= 5:
        return "1-5"
    if frames_after_prompt <= 10:
        return "6-10"
    if frames_after_prompt <= 20:
        return "11-20"
    return ">20"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_memory_confidence_statistics(
    output_mask_dir: Path,
    evaluation_dir: Path,
    sequence_names: list[str],
) -> None:
    """Summarize MedSAM2 predicted-IoU confidence records when inference saved them."""
    confidence_path = output_mask_dir / "memory_confidence_per_frame.csv"
    if not confidence_path.is_file():
        return

    with confidence_path.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    non_conditioning = [
        record
        for record in records
        if record.get("output_type") == "non_cond_frame_outputs"
    ]
    scores_by_sequence: dict[str, list[float]] = {name: [] for name in sequence_names}
    for record in non_conditioning:
        try:
            scores_by_sequence.setdefault(record["sequence"], []).append(
                float(record["iou_prediction"])
            )
        except (KeyError, TypeError, ValueError):
            continue

    per_sequence_rows = []
    for sequence_name in sequence_names:
        values = np.asarray(scores_by_sequence.get(sequence_name, []), dtype=float)
        per_sequence_rows.append({
            "sequence": sequence_name,
            "non_conditioning_frames": int(values.size),
            "mean_iou_prediction": float(values.mean()) if values.size else float("nan"),
            "std_iou_prediction": float(values.std()) if values.size else float("nan"),
            "min_iou_prediction": float(values.min()) if values.size else float("nan"),
            "max_iou_prediction": float(values.max()) if values.size else float("nan"),
        })
    write_csv(
        evaluation_dir / "memory_confidence_per_sequence.csv",
        [
            "sequence", "non_conditioning_frames", "mean_iou_prediction",
            "std_iou_prediction", "min_iou_prediction", "max_iou_prediction",
        ],
        per_sequence_rows,
    )

    pooled_scores = np.asarray(
        [score for values in scores_by_sequence.values() for score in values], dtype=float
    )
    sequence_means = np.asarray(
        [row["mean_iou_prediction"] for row in per_sequence_rows], dtype=float
    )
    sequence_means = sequence_means[~np.isnan(sequence_means)]
    stats_rows = []
    for aggregation, values in (("frame", pooled_scores), ("sequence", sequence_means)):
        stats_rows.append({
            "aggregation": aggregation,
            "records": int(values.size),
            "mean_iou_prediction": float(values.mean()) if values.size else float("nan"),
            "std_iou_prediction": float(values.std()) if values.size else float("nan"),
            "min_iou_prediction": float(values.min()) if values.size else float("nan"),
            "max_iou_prediction": float(values.max()) if values.size else float("nan"),
        })
    write_csv(
        evaluation_dir / "memory_confidence_stats.csv",
        [
            "aggregation", "records", "mean_iou_prediction", "std_iou_prediction",
            "min_iou_prediction", "max_iou_prediction",
        ],
        stats_rows,
    )

def write_drift_statistics(evaluation_dir: Path, frame_rows: list[dict[str, object]]) -> None:
    """Write Dice and IoU grouped by frames elapsed after the prompt."""
    propagated_rows = [
        row for row in frame_rows if isinstance(row.get("frames_after_prompt"), int)
        and row["frames_after_prompt"] >= 1
    ]
    by_offset: dict[int, list[dict[str, object]]] = {}
    by_window: dict[str, list[dict[str, object]]] = {}
    for row in propagated_rows:
        offset = row["frames_after_prompt"]
        by_offset.setdefault(offset, []).append(row)
        window = drift_window(offset)
        if window is not None:
            by_window.setdefault(window, []).append(row)

    def summarize(label, rows):
        return {
            "frames_after_prompt": label,
            "frames": len(rows),
            "dice": mean_metric(rows, "dice"),
            "iou": mean_metric(rows, "iou"),
        }

    write_csv(
        evaluation_dir / "drift_by_offset.csv",
        ["frames_after_prompt", "frames", "dice", "iou"],
        [summarize(offset, rows) for offset, rows in sorted(by_offset.items())],
    )
    window_order = ("1-5", "6-10", "11-20", ">20")
    write_csv(
        evaluation_dir / "drift_by_window.csv",
        ["frames_after_prompt", "frames", "dice", "iou"],
        [summarize(window, by_window[window]) for window in window_order if window in by_window],
    )


def evaluate_masks(
    output_mask_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    evaluation_dir: Path | None = None,
    sequences: list[str] | None = None,
    write_overlays: bool = True,
) -> dict[str, object]:
    """Evaluate MedSAM2 outputs and return aggregate frame-level scores."""
    output_mask_dir = output_mask_dir.resolve()
    data_root = data_root.resolve()
    if not output_mask_dir.is_dir():
        raise FileNotFoundError(f"MedSAM2 output-mask directory does not exist: {output_mask_dir}")
    if not data_root.is_dir():
        raise FileNotFoundError(f"PolypGen sequence root does not exist: {data_root}")

    evaluation_dir = (evaluation_dir or output_mask_dir.parent / "evaluation").resolve()
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    sequence_names = sequences or discover_sequences(data_root)
    if not sequence_names:
        raise ValueError(f"No seqN directories found in {data_root}")

    sequence_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    for sequence_name in sequence_names:
        sequence_row, rows = evaluate_sequence(
            data_root, output_mask_dir, evaluation_dir, sequence_name, write_overlays)
        sequence_rows.append(sequence_row)
        frame_rows.extend(rows)

    summary: dict[str, object] = {metric: mean_metric(frame_rows, metric) for metric in METRIC_NAMES}
    summary.update({metric: mean_metric(frame_rows, metric) for metric in TEMPORAL_NAMES})
    # Backward-compatible top-level frame means; explicit equal-sequence means.
    summary["sequence_macro"] = {
        metric: mean_metric(sequence_rows, metric)
        for metric in (*METRIC_NAMES, *TEMPORAL_NAMES)
    }
    summary["sequences"] = len(sequence_rows)
    summary["frames"] = len(frame_rows)
    summary["missing_predictions"] = int(sum(row["missing_predictions"] for row in sequence_rows))

    write_csv(
        evaluation_dir / "metrics_per_sequence.csv",
        ["sequence", "frames", "missing_predictions", *METRIC_NAMES, *TEMPORAL_NAMES],
        sequence_rows,
    )
    write_csv(
        evaluation_dir / "metrics_per_frame.csv",
        [
            "sequence", "frame", "prediction_missing", "frames_after_prompt", "gt_present",
            "predicted_present", "frames_since_reappearance", "preceding_absence", *METRIC_NAMES, *TEMPORAL_NAMES,
        ],
        frame_rows,
    )
    stats_rows = []
    for aggregation, rows in (("frame", frame_rows), ("sequence", sequence_rows)):
        for metric in (*METRIC_NAMES, *TEMPORAL_NAMES):
            values = np.asarray([row[metric] for row in rows], dtype=float)
            values = values[~np.isnan(values)]
            stats_rows.append({
                "aggregation": aggregation,
                "metric": metric,
                "mean": float(values.mean()) if values.size else float("nan"),
                "std": float(values.std()) if values.size else float("nan"),
                "min": float(values.min()) if values.size else float("nan"),
                "max": float(values.max()) if values.size else float("nan"),
            })
    write_csv(evaluation_dir / "metrics_stats.csv", ["aggregation", "metric", "mean", "std", "min", "max"], stats_rows)
    write_memory_confidence_statistics(output_mask_dir, evaluation_dir, sequence_names)
    write_drift_statistics(evaluation_dir, frame_rows)
    write_presence_statistics(evaluation_dir, frame_rows)
    for obsolete_path in (evaluation_dir / "metrics_avg.csv", evaluation_dir / "metrics_coverage.json"):
        obsolete_path.unlink(missing_ok=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MedSAM2 masks on PolypGen positive sequences.")
    parser.add_argument(
        "--output_mask_dir", "--pred_root", dest="output_mask_dir", required=True, type=Path,
        help="Directory passed as MedSAM2 --output_mask_dir (contains seqN mask folders).",
    )
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT, help="PolypGen positive sequenceData root.")
    parser.add_argument(
        "--output_eval_dir", type=Path, default=None,
        help="Evaluation directory (default: sibling 'evaluation' next to output masks).",
    )
    parser.add_argument(
        "--sequences", nargs="*", default=None,
        help="Optional names, e.g. --sequences seq1 seq2. Defaults to every seqN directory.",
    )
    parser.add_argument(
        "--no_overlays", action="store_true",
        help="Skip writing per-frame overlay images; compute metrics only (faster, tidier output).",
    )
    args = parser.parse_args()
    summary = evaluate_masks(
        args.output_mask_dir, args.data_root, args.output_eval_dir, args.sequences,
        write_overlays=not args.no_overlays,
    )
    print(
        "Evaluated {frames} frames from {sequences} sequences: "
        "Dice={dice:.4f}, IoU={iou:.4f}, F1={f_measure:.4f}, F2={f2:.4f}, "
        "missing predictions={missing_predictions}".format(
            **summary
        )
    )


if __name__ == "__main__":
    main()
