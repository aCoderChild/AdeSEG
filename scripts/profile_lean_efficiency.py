"""Profile Lean-SAM2 token retention and propagation latency on PolypGen.

This utility is deliberately separate from the segmentation evaluation runner.
It records native Lean-SAM2 telemetry without changing prediction outputs or
the result tables used by the thesis.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modeling.backbones.lean_sam2_adapter import build_lean_sam2_predictor
from modeling.device import resolve_device
from modeling.inference.infer import SAM2VideoPredictorModified
from scripts.run_capg_lean_polypgen import _frames, run_sequence


def _target_objects(predictor):
    """Yield the native predictor and wrapped model once each."""
    seen = set()
    stack = [predictor]
    while stack:
        target = stack.pop()
        if id(target) in seen:
            continue
        seen.add(id(target))
        yield target
        for name in ("model", "sam2_model", "predictor"):
            child = getattr(target, name, None)
            if child is not None:
                stack.append(child)


def _reset_timing(predictor):
    for target in _target_objects(predictor):
        reset = getattr(target, "reset_module_timing_stats", None)
        if callable(reset):
            reset()


def _collect_timing(predictor):
    totals = {}
    max_keys = {
        "memory_bank_tokens_before_max",
        "memory_bank_tokens_after_max",
        "memory_attention_input_tokens_max",
        "memory_attention_input_bytes_max",
        "cuda_peak_allocated_mb",
        "cuda_peak_reserved_mb",
    }
    for target in _target_objects(predictor):
        getter = getattr(target, "get_module_timing_stats", None)
        if not callable(getter):
            continue
        for key, value in getter().items():
            value = float(value or 0.0)
            if key in max_keys or key.endswith("_max"):
                totals[key] = max(totals.get(key, 0.0), value)
            else:
                totals[key] = totals.get(key, 0.0) + value
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/positive_cropped")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--yolo-checkpoint", type=Path, default=ROOT / "checkpoints/polypgen_yolov8n.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "thesis_report/data/lean_efficiency_profile")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sequences", nargs="*", default=["seq2", "seq8", "seq11", "seq20"])
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    native = build_lean_sam2_predictor(
        SimpleNamespace(method="lean", checkpoint=str(args.checkpoint.resolve()), device=device)
    )
    # Native telemetry is read-only bookkeeping. It does not affect model state.
    native.enable_module_timing = True
    adapter = SAM2VideoPredictorModified(native)
    yolo = YOLO(str(args.yolo_checkpoint.resolve()))
    rows = []
    for sequence in args.sequences:
        frames = _frames((args.data_root / sequence).resolve(strict=True))
        _reset_timing(native)
        started = time.perf_counter()
        result = run_sequence(
            adapter, yolo, frames, args.output_dir,
            device=device, yolo_conf=0.25, yolo_image_size=640, yolo_iou=0.7,
            init_yolo_conf=0.7, capg_frame_window=16, forward_only=True,
            prompt_mode="yolo", minimum_predicted_iou=0.0,
            minimum_object_presence=0.0, minimum_mask_box_iou=0.0,
            minimum_mask_box_coverage=0.0, detector_continuation_confidence=0.25,
            minimum_detector_transition_iou=0.0, minimum_detector_episode_hits=1,
            unreliable_frame_termination=10_000,
            alignment_failure_termination=0, resume=False,
        )
        elapsed = time.perf_counter() - started
        timing = _collect_timing(native)
        propagated_frames = sum(
            1 for item in result.get("frames_detail", [])
            if item.get("prediction_source") == "leansam2"
        )
        input_tokens = float(timing.get("memory_attention_input_tokens", 0.0))
        tokens_before = float(timing.get("memory_bank_tokens_before", 0.0))
        tokens_after = float(timing.get("memory_bank_tokens_after", 0.0))
        rows.append({
            "sequence": sequence,
            "frames": len(frames),
            "propagated_frames": propagated_frames,
            "wall_latency_ms_per_propagated_frame": (
                1000.0 * elapsed / max(1, propagated_frames)
            ),
            "memory_attention_input_tokens_sum": input_tokens,
            "memory_attention_input_tokens_mean": input_tokens / max(1, propagated_frames),
            "memory_attention_input_tokens_max": float(
                timing.get("memory_attention_input_tokens_max", 0.0)
            ),
            "memory_bank_tokens_before_sum": tokens_before,
            "memory_bank_tokens_after_sum": tokens_after,
            "memory_bank_tokens_before_mean": tokens_before / max(1, propagated_frames),
            "memory_bank_tokens_after_mean": tokens_after / max(1, propagated_frames),
            "memory_attention_time_sec": float(timing.get("memory_attention_time_sec", 0.0)),
            "image_encoder_time_sec": float(timing.get("image_encoder_time_sec", 0.0)),
            "elapsed_sec": elapsed,
        })
        adapter.reset_state()

    total_propagated_frames = sum(row["propagated_frames"] for row in rows)

    def pooled_per_frame(key):
        """Pool a per-sequence sum over all propagated frames."""
        return sum(float(row[key]) for row in rows) / max(1, total_propagated_frames)

    total_tokens_before = sum(float(row["memory_bank_tokens_before_sum"]) for row in rows)
    total_tokens_after = sum(float(row["memory_bank_tokens_after_sum"]) for row in rows)

    aggregate = {
        "protocol": "Lean-SAM2 native token-retention telemetry",
        "checkpoint": str(args.checkpoint.resolve()),
        "device": device,
        "sequences": list(args.sequences),
        "token_grid_note": "Counts are memory-attention input tokens after Lean-SAM2 retention and historical-memory assembly.",
        "total_propagated_frames": total_propagated_frames,
        "mean_memory_attention_input_tokens": pooled_per_frame("memory_attention_input_tokens_sum"),
        "mean_memory_bank_tokens_before": pooled_per_frame("memory_bank_tokens_before_sum"),
        "mean_memory_bank_tokens_after": pooled_per_frame("memory_bank_tokens_after_sum"),
        "mean_memory_bank_reduction_percent": 100.0 * (
            1.0 - total_tokens_after / max(1e-9, total_tokens_before)
        ),
        "mean_wall_latency_ms_per_propagated_frame": 1000.0 * sum(float(row["elapsed_sec"]) for row in rows) / max(1, total_propagated_frames),
        "mean_memory_attention_time_ms_per_propagated_frame": 1000.0 * sum(float(row["memory_attention_time_sec"]) for row in rows) / max(1, total_propagated_frames),
        "rows": rows,
    }
    (args.output_dir / "efficiency_profile.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
