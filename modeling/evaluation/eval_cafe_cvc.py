"""Evaluate native Lean-SAM2 and CAFE on CVC-ClinicDB sequences.

The selected prompt mode supplies YOLO boxes, CAPG points, or both. Native
Lean-SAM2 and CAFE use the same prompt stream, forward-only propagation, and
CVC masks for scoring. Ground-truth masks are never used to initialize a
prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.public_polyp import collect_cvc_rows
from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
)
from modeling.device import resolve_device
from modeling.inference.infer import SAM2VideoPredictorModified
from modeling.modules.CAPG import CAPG, CAPGConfig, load_acquisition_checkpoint
from modeling.modules.CAFE import LeanCMSAReader
from scripts.run_capg_lean_polypgen import _aggregate_results, run_sequence


DEFAULT_SEQUENCES = (
    "cvc_sequence_08",
    "cvc_sequence_10",
    "cvc_sequence_11",
    "cvc_sequence_14",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group_rows(data_root: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in collect_cvc_rows(data_root):
        grouped.setdefault(row["source_group"], []).append(row)
    return grouped


def _stage_cvc_sequences(grouped, sequences, root: Path):
    """Create extension-compatible links for the shared PolypGen runner."""
    staged = {}
    for sequence in sequences:
        rows = grouped[sequence]
        sequence_root = root / sequence
        image_dir = sequence_root / "images"
        mask_dir = sequence_root / "masks"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir()
        frames = []
        for index, row in enumerate(rows):
            image = image_dir / f"{index:06d}.jpg"
            mask = mask_dir / f"{index:06d}.jpg"
            image.symlink_to(Path(row["image"]).resolve())
            mask.symlink_to(Path(row["mask"]).resolve())
            frames.append((int(row["source_frame_id"]), image, mask))
        staged[sequence] = frames
    return staged


def _build_adapter(args, device: str, *, cafe_checkpoint: Path | None):
    lean_checkpoint = args.lean_checkpoint.resolve(strict=True)
    lean_sha = _sha256(lean_checkpoint)
    capg_enabled = args.prompt_mode in ("native", "yolo_capg", "capg")
    yolo_enabled = args.prompt_mode in ("native", "yolo_capg", "yolo")
    capg_head = None
    if capg_enabled:
        capg_checkpoint = args.capg_checkpoint.resolve(strict=True)
        capg_payload = torch.load(capg_checkpoint, map_location="cpu", weights_only=True)
        provenance = capg_payload.get("provenance", {})
        if provenance.get("backbone_sha256") != lean_sha:
            raise ValueError("CAPG checkpoint does not match the Lean-SAM2 checkpoint")
        if provenance.get("lean_source_revision") != LEAN_AUTHOR_REVISION:
            raise ValueError("CAPG checkpoint does not match the pinned Lean-SAM2 revision")
        capg_head, _ = load_acquisition_checkpoint(
            capg_checkpoint,
            backbone_sha256=lean_sha,
            lean_source_revision=LEAN_AUTHOR_REVISION,
            device=device,
        )
    predictor = build_lean_sam2_predictor(
        SimpleNamespace(method="lean", checkpoint=str(lean_checkpoint), device=device)
    )
    if yolo_enabled:
        from ultralytics import YOLO

        yolo = YOLO(str(args.yolo_checkpoint.resolve(strict=True)))
    else:
        yolo = None
    telemetry = [] if cafe_checkpoint is not None else None
    adapter = SAM2VideoPredictorModified(
        predictor,
        capg=CAPG(CAPGConfig()) if capg_enabled else None,
        capg_head=capg_head,
        telemetry=telemetry,
    )
    if cafe_checkpoint is not None:
        cafe = LeanCMSAReader().to(device)
        cafe.load_checkpoint(cafe_checkpoint)
        cafe.freeze_attention().eval()
        adapter.cafe = cafe
        adapter.native_memory_slots = args.native_memory_slots
    return adapter, yolo, telemetry, lean_sha


def _run_condition(args, grouped, sequences, output: Path, device: str, cafe_checkpoint):
    output.mkdir(parents=True)
    adapter, yolo, telemetry, lean_sha = _build_adapter(
        args, device, cafe_checkpoint=cafe_checkpoint
    )
    condition = "cafe" if cafe_checkpoint is not None else "native"
    results = []
    with tempfile.TemporaryDirectory(prefix="cvc_eval_") as stage_dir:
        staged = _stage_cvc_sequences(grouped, sequences, Path(stage_dir))
        for sequence in sequences:
            if telemetry is not None:
                telemetry.clear()
            result = run_sequence(
                adapter,
                yolo,
                staged[sequence],
                output,
                device=device,
                yolo_conf=args.yolo_conf,
                yolo_image_size=args.yolo_image_size,
                yolo_iou=args.yolo_iou,
                init_yolo_conf=args.init_yolo_conf,
                capg_frame_window=1,
                forward_only=True,
                prompt_mode=args.prompt_mode,
            )
            (output / sequence / "frames.json").write_text(
                json.dumps(result.pop("frames_detail"), indent=2) + "\n",
                encoding="utf8",
            )
            if telemetry is not None:
                (output / sequence / "telemetry.json").write_text(
                    json.dumps(telemetry, indent=2) + "\n", encoding="utf8"
                )
            results.append(result)
            print(json.dumps({"condition": condition, **result}, indent=2), flush=True)
    aggregate = _aggregate_results(results)
    receipt = {
        "format": "adeseg_cvc_cafe_comparison_v1",
        "condition": condition,
        "sequences": list(sequences),
        "device": device,
        "data": "CVC-ClinicDB",
        "lean_source_revision": LEAN_AUTHOR_REVISION,
        "lean_checkpoint_sha256": lean_sha,
        "prompt_mode": args.prompt_mode,
        "forward_only": True,
        "ground_truth_used_for_initialization": False,
        "ground_truth_used_for_scoring": True,
        "native_memory_slots": args.native_memory_slots if cafe_checkpoint else None,
        "cafe_memory_management": False if cafe_checkpoint else None,
        "results": results,
        **aggregate,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/cvc")
    parser.add_argument("--capg-checkpoint", type=Path, default=ROOT / "checkpoints/capg_heatmaps_multiscale_352_v1.pt")
    parser.add_argument("--lean-checkpoint", type=Path, default=ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--yolo-checkpoint", type=Path, default=ROOT / "checkpoints/polypgen_yolov8n.pt")
    parser.add_argument("--cafe-checkpoint", type=Path, default=ROOT / "checkpoints/cafe_adapter_mps_native_retrained.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--prompt-mode",
        choices=("native", "yolo_capg", "capg", "yolo"),
        default="native",
        help="Use YOLO boxes, CAPG points, or both as independent prompt inputs.",
    )
    parser.add_argument("--native-memory-slots", type=int, default=7)
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-image-size", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--init-yolo-conf", type=float, default=0.7)
    parser.add_argument("--sequences", nargs="*", default=list(DEFAULT_SEQUENCES))
    args = parser.parse_args(argv)
    if args.native_memory_slots < 0:
        raise ValueError("--native-memory-slots must be non-negative")
    device = resolve_device(args.device)
    data_root = args.data_root.resolve(strict=True)
    grouped = _group_rows(data_root)
    sequences = tuple(args.sequences)
    missing = [sequence for sequence in sequences if sequence not in grouped]
    if not sequences or missing:
        raise ValueError(f"Unknown CVC sequence groups: {missing}")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    native_receipt = _run_condition(args, grouped, sequences, output / "native", device, None)
    cafe_path = args.cafe_checkpoint.resolve(strict=True)
    cafe_receipt = _run_condition(args, grouped, sequences, output / "cafe", device, cafe_path)
    comparison = {
        "format": "adeseg_cvc_native_vs_cafe_v1",
        "data": "CVC-ClinicDB",
        "sequences": list(sequences),
        "native": native_receipt,
        "cafe": cafe_receipt,
        "delta_mean_sequence_dice": cafe_receipt["mean_sequence_dice"] - native_receipt["mean_sequence_dice"],
        "delta_mean_present_sequence_dice": cafe_receipt["mean_present_sequence_dice"] - native_receipt["mean_present_sequence_dice"],
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
