"""Evaluate YOLO-box-only Lean-SAM2, with an optional CAFE ablation.

CAPG is never constructed. When YOLO cannot produce an accepted box, the
sequence is recorded as an initialization failure and scored with
all-background predictions. No ground-truth mask is used for initialization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.io import load_binary_mask
from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
)
from modeling.device import resolve_device
from modeling.evaluation.eval import calculate_scores
from modeling.inference.infer import SAM2VideoPredictorModified
from modeling.modules.CAFE import LeanCMSAReader


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEQUENCES = tuple(f"seq{i}" for i in range(2, 24) if i != 7)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frames(sequence_dir: Path) -> list[tuple[int, Path, Path]]:
    images = {int(path.stem): path for path in (sequence_dir / "images").glob("*.jpg")}
    masks = {int(path.stem): path for path in (sequence_dir / "masks").glob("*.jpg")}
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Image/mask frame mismatch in {sequence_dir}")
    return [(index, images[index], masks[index]) for index in sorted(images)]


def _yolo_box(model, image: Path, *, device: str, confidence: float,
              image_size: int, iou: float):
    results = model.predict(
        source=str(image), imgsz=image_size, conf=confidence, iou=iou,
        device=device, max_det=100, verbose=False,
    )
    if len(results) != 1:
        raise RuntimeError("YOLO returned an unexpected number of results")
    boxes = results[0].boxes
    if boxes is None:
        return None
    with Image.open(image) as source:
        width, height = source.size
    candidates = []
    for box, score, cls in zip(boxes.xyxy.detach().float().cpu(),
                               boxes.conf.detach().float().cpu(),
                               boxes.cls.detach().float().cpu()):
        if int(float(cls)) != 0:
            continue
        values = [float(value) for value in box]
        score = float(score)
        x0, y0, x1, y1 = values
        if (not np.isfinite(values + [score]).all()
                or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
            raise ValueError("YOLO returned an invalid box")
        candidates.append((score, values))
    return min(candidates, key=lambda item: (-item[0], tuple(item[1]))) if candidates else None


def _stage(frames: list[tuple[int, Path, Path]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for offset, (_, image, _) in enumerate(frames):
        (directory / f"{offset:06d}.jpg").symlink_to(image.resolve())


def _scalar(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _quality(state, frame_index: int, object_id: int = 1) -> dict:
    obj_index = state.get("obj_id_to_idx", {}).get(object_id)
    if obj_index is None:
        return {}
    for outputs_name in ("temp_output_dict_per_obj", "output_dict_per_obj"):
        outputs = state.get(outputs_name)
        if outputs is None or obj_index >= len(outputs):
            continue
        per_object = outputs[obj_index]
        for frames_name in ("cond_frame_outputs", "non_cond_frame_outputs"):
            current = per_object.get(frames_name, {}).get(frame_index)
            if current is not None:
                return {
                    "predicted_iou": _scalar(current.get("predicted_iou")),
                    "object_presence": _scalar(current.get("object_presence")),
                }
    return {}


def _find_initialization(frames, yolo, *, device, yolo_conf, image_size, iou,
                         minimum_confidence, search_frames):
    candidates = frames if search_frames == 0 else frames[:search_frames]
    for offset, (_, image, _) in enumerate(candidates):
        detection = _yolo_box(
            yolo, image, device=device, confidence=yolo_conf,
            image_size=image_size, iou=iou,
        )
        if detection is not None and detection[0] >= minimum_confidence:
            return {
                "frame_index": offset,
                "detection": detection,
                "frames_tested": offset + 1,
            }
    return {"frame_index": None, "detection": None, "frames_tested": len(candidates)}


def _score_full_sequence(frames, propagated, quality_by_frame, sequence_output):
    """Score every frame, using background for frames without a prediction."""
    rows = []
    for frame_index, (source_index, _, mask_path) in enumerate(frames):
        truth = load_binary_mask(mask_path).astype(bool)
        predicted = propagated.get(frame_index)
        has_prediction = predicted is not None
        prediction_source = "lean_sam2" if has_prediction else "uninitialized"
        if predicted is None:
            predicted = np.zeros_like(truth, dtype=bool)
        scores = calculate_scores(predicted, truth)
        Image.fromarray(predicted.astype(np.uint8) * 255).save(
            sequence_output / f"{source_index:06d}.png"
        )
        rows.append({
            "frame_index": source_index,
            "prediction_frame_index": frame_index if has_prediction else None,
            "prediction_source": prediction_source,
            "scores": scores,
            "ground_truth_foreground": bool(truth.any()),
            "prediction_foreground": bool(predicted.any()),
            "decoder_quality": quality_by_frame.get(frame_index, {}),
        })
    return rows


def run_sequence(predictor, yolo, frames, output_dir: Path, *, device,
                 yolo_conf, yolo_image_size, yolo_iou, init_yolo_conf,
                 forward_only=False, init_search_frames=1):
    sequence = frames[0][1].parents[1].name
    sequence_output = output_dir / sequence
    sequence_output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix=f"{sequence}_", dir=output_dir) as staged:
        _stage(frames, Path(staged))
        state = predictor.init_state(
            video_path=staged, offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        started = time.monotonic()
        try:
            initialization = _find_initialization(
                frames, yolo, device=device, yolo_conf=yolo_conf,
                image_size=yolo_image_size, iou=yolo_iou,
                minimum_confidence=init_yolo_conf,
                search_frames=init_search_frames,
            )
            init_frame = initialization["frame_index"]
            detection = initialization["detection"]
            if detection is None:
                rows = _score_full_sequence(
                    frames, {}, {}, sequence_output
                )
                present = [row["scores"]["dice"] for row in rows
                           if row["ground_truth_foreground"]]
                return {
                    "sequence": sequence,
                    "status": "initialization_failed",
                    "failure_reason": "no_yolo_box_reached_initialization_threshold",
                    "frames": len(rows),
                    "seconds": time.monotonic() - started,
                    "initialization_frame": None,
                    "initialization_source": None,
                    "detector_frames_tested": initialization["frames_tested"],
                    "yolo_box": None,
                    "yolo_confidence": None,
                    "mean_dice": float(np.mean([row["scores"]["dice"] for row in rows])),
                    "present_dice": float(np.mean(present)) if present else None,
                    "scored_from_frame": 0,
                    "scored_frames": len(rows),
                    "frames_detail": rows,
                }
            predictor.add_new_points_or_box(
                state, frame_idx=init_frame, obj_id=1,
                box=detection[1], points=None, labels=None,
                clear_old_points=True, normalize_coords=True,
            )
            initial_quality = _quality(state, init_frame)
            propagated = {}
            quality_by_frame = {}
            calls = ((init_frame, False),) if forward_only else (
                ((init_frame, True), (init_frame, False))
                if init_frame else ((0, False),)
            )
            for start_frame, reverse in calls:
                for frame_index, object_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=start_frame, reverse=reverse
                ):
                    if object_ids != [1] or logits.ndim != 4 or logits.shape[:2] != (1, 1):
                        raise RuntimeError("Unexpected Lean-SAM2 propagation output")
                    propagated[int(frame_index)] = logits[0, 0].detach().cpu().numpy() > 0
                    quality_by_frame[int(frame_index)] = _quality(state, int(frame_index))
            rows = _score_full_sequence(
                frames, propagated, quality_by_frame, sequence_output
            )
            present = [row["scores"]["dice"] for row in rows
                       if row["ground_truth_foreground"]]
            return {
                "sequence": sequence,
                "status": "completed",
                "frames": len(rows),
                "seconds": time.monotonic() - started,
                "initialization_frame": init_frame,
                "initialization_source": "yolo",
                "detector_frames_tested": initialization["frames_tested"],
                "yolo_box": detection[1],
                "yolo_confidence": detection[0],
                "initialization_quality": initial_quality,
                "mean_dice": float(np.mean([row["scores"]["dice"] for row in rows])),
                "present_dice": float(np.mean(present)) if present else None,
                "scored_from_frame": 0,
                "scored_frames": len(rows),
                "frames_detail": rows,
            }
        finally:
            predictor.reset_state(state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/positive_cropped")
    parser.add_argument("--lean-checkpoint", type=Path,
                        default=ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--yolo-checkpoint", type=Path,
                        default=ROOT / "checkpoints/polypgen_yolov8n.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-image-size", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--init-yolo-conf", type=float, default=0.7)
    parser.add_argument(
        "--init-search-frames", type=int, default=1,
        help="Number of initial frames searched for a YOLO box. 0 searches all frames.",
    )
    parser.add_argument(
        "--cafe-checkpoint", type=Path, default=None,
        help="Optional CAFE adapter checkpoint. YOLO remains the only prompt source.",
    )
    parser.add_argument("--native-memory-slots", type=int, default=7)
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--sequences", nargs="*", default=list(EXPECTED_SEQUENCES))
    args = parser.parse_args(argv)
    sequences = tuple(args.sequences)
    if not sequences or len(sequences) != len(set(sequences)) \
            or not set(sequences) <= set(EXPECTED_SEQUENCES):
        raise ValueError("Sequences must be a non-empty subset of PolypGen seq2-6 and seq8-23")
    device = resolve_device(args.device)
    lean_checkpoint = args.lean_checkpoint.resolve(strict=True)
    yolo_checkpoint = args.yolo_checkpoint.resolve(strict=True)
    cafe_checkpoint = (
        args.cafe_checkpoint.resolve(strict=True)
        if args.cafe_checkpoint is not None else None
    )
    if args.native_memory_slots < 0:
        raise ValueError("--native-memory-slots must be non-negative")
    if args.init_search_frames < 0:
        raise ValueError("--init-search-frames must be non-negative")
    data_root = args.data_root.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    from types import SimpleNamespace
    native_predictor = build_lean_sam2_predictor(SimpleNamespace(
        method="lean", checkpoint=str(lean_checkpoint), device=device,
    ))
    cafe_payload = None
    if cafe_checkpoint is not None:
        cafe_payload = torch.load(cafe_checkpoint, map_location="cpu", weights_only=True)
        cafe = LeanCMSAReader().to(device)
        cafe.load_checkpoint(cafe_checkpoint)
        cafe.freeze_attention().eval()
        predictor = SAM2VideoPredictorModified(
            native_predictor,
            cafe=cafe,
            native_memory_slots=args.native_memory_slots,
            telemetry=[] if args.telemetry else None,
        )
    else:
        predictor = native_predictor
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is required for the enabled YOLO detector") from exc
    yolo = YOLO(str(yolo_checkpoint))
    # CAFE routing is causal by contract. Native Lean-SAM2 keeps its historical
    # bidirectional default unless --forward-only is requested explicitly.
    forward_only = bool(args.forward_only or cafe_checkpoint is not None)
    telemetry = predictor.telemetry if isinstance(predictor, SAM2VideoPredictorModified) else None
    results = []
    for sequence in sequences:
        frames = _frames(data_root / sequence)
        label = "CAFE + Lean-SAM2" if cafe_checkpoint is not None else "Lean-SAM2"
        print(f"[{label} + YOLO] {sequence}: {len(frames)} frames", flush=True)
        if telemetry is not None:
            telemetry.clear()
        result = run_sequence(
            predictor, yolo, frames, output, device=device,
            yolo_conf=args.yolo_conf, yolo_image_size=args.yolo_image_size,
            yolo_iou=args.yolo_iou, init_yolo_conf=args.init_yolo_conf,
            forward_only=forward_only, init_search_frames=args.init_search_frames,
        )
        (output / sequence / "frames.json").write_text(
            json.dumps(result["frames_detail"], indent=2) + "\n"
        )
        if telemetry is not None:
            (output / sequence / "telemetry.json").write_text(
                json.dumps(telemetry, indent=2) + "\n"
            )
        result.pop("frames_detail")
        results.append(result)
        (output / "sequence_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in (
            "sequence", "status", "initialization_frame", "mean_dice"
        )}, indent=2), flush=True)
    completed = [row for row in results if row["status"] == "completed"]
    failed = [row["sequence"] for row in results if row["status"] != "completed"]
    receipt = {
        "format": (
            "adeseg_cafe_lean_sam2_yolo_polypgen_ablation_v1"
            if cafe_checkpoint is not None
            else "adeseg_original_lean_sam2_yolo_polypgen_baseline_v1"
        ),
        "sequences": list(sequences),
        "device": device,
        "lean_source_revision": LEAN_AUTHOR_REVISION,
        "lean_checkpoint_sha256": sha256(lean_checkpoint),
        "yolo_checkpoint_sha256": sha256(yolo_checkpoint),
        "capg": {"enabled": False, "checkpoint": None, "generated": False},
        "cafe": {
            "enabled": cafe_checkpoint is not None,
            "checkpoint": str(cafe_checkpoint) if cafe_checkpoint is not None else None,
            "checkpoint_sha256": sha256(cafe_checkpoint) if cafe_checkpoint is not None else None,
            "native_memory_slots": args.native_memory_slots if cafe_checkpoint is not None else None,
            "history_representation": "enriched_fpn" if cafe_checkpoint is not None else None,
            "update_enabled": True if cafe_checkpoint is not None else None,
            "update_scale": cafe.update_scale if cafe_checkpoint is not None else None,
            "attention_frozen": True if cafe_checkpoint is not None else None,
            "adapter_format": cafe_payload.get("format") if cafe_payload is not None else None,
        },
        "yolo": {
            "enabled": True, "class": 0, "confidence": args.yolo_conf,
            "image_size": args.yolo_image_size, "iou": args.yolo_iou,
            "initialization_confidence": args.init_yolo_conf,
            "initialization_search_frames": (
                "all" if args.init_search_frames == 0 else args.init_search_frames
            ),
        },
        "protocol": {
            "initialization": (
                "first YOLO box at or above threshold in the searched frames"
            ),
            "propagation": (
                "CAFE forward-causal Lean-SAM2 from the selected initialization frame"
                if cafe_checkpoint is not None
                else "native Lean-SAM2 forward-only from the selected initialization frame"
                if forward_only
                else "native Lean-SAM2 bidirectional from the initialization frame"
            ),
            "ground_truth_used_for_initialization": False,
            "ground_truth_used_for_scoring": True,
            "scoring": (
                "full sequence from frame zero; frames before YOLO initialization "
                "use all-background predictions"
            ),
            "uninitialized_frames_are_scored_as_background": True,
        },
        "failed_sequences": failed,
        "results": results,
        "mean_sequence_dice": float(np.mean([
            row["mean_dice"] if row["mean_dice"] is not None else 0.0
            for row in results
        ])),
        "mean_sequence_dice_completed_only": (
            float(np.mean([row["mean_dice"] for row in completed]))
            if completed else None
        ),
        "mean_present_sequence_dice": (
            float(np.mean([row["present_dice"] for row in results
                           if row["present_dice"] is not None]))
            if any(row["present_dice"] is not None for row in results) else None
        ),
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({
        "output": str(output), "sequences": len(results),
        "completed": len(completed), "failed": failed,
        "mean_sequence_dice": receipt["mean_sequence_dice"],
    }, indent=2))


if __name__ == "__main__":
    main()
