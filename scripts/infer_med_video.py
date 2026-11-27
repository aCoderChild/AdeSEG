"""Native MedSAM2 video inference with one ground-truth mask prompt per video.

The first annotated frame containing the target initializes the predictor.
Evaluate the propagated masks on later frames with scripts.evaluate_med_video.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from adeseg.device import resolve_device
from adeseg.backbones.medsam2 import (
    build_verified_medsam2_latest, MEDSAM2_LATEST_SHA256
)
from datasets.io import load_label_mask
from datasets.video import stage_frames
from adeseg.research.med_video_contract import load_med_video_contract

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def oracle_first_present(frames, label_id):
    """Select first annotated present mask; never use GT to re-prompt later."""
    for index, frame in enumerate(frames):
        mask = load_label_mask(frame.mask_path, [label_id]) == label_id
        if mask.any():
            return index, mask
    return None, None

def infer_sequence(predictor, frames, output, *, label_id=1, record_logits=False):
    prompt, initial = oracle_first_present(frames, label_id)
    if prompt is None:
        return {"status": "unpromptable", "frames": len(frames), "predicted": 0}
    destination = output / "predictions" / frames[0].video_id
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory(prefix="adeseg_medsam2_") as tmp:
        stage_frames(frames, Path(tmp))
        state = predictor.init_state(
            video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=False
        )
        with torch.inference_mode():
            predictor.add_new_mask(
                state, frame_idx=prompt, obj_id=label_id,
                mask=torch.from_numpy(initial)
            )
            for index, object_ids, logits in predictor.propagate_in_video(
                state, start_frame_idx=prompt, reverse=False
            ):
                if object_ids != [label_id]:
                    raise RuntimeError("Unexpected object IDs in MedSAM2 propagation")
                if index == prompt:
                    continue  # Oracle prompt must not be counted as prediction
                if index != prompt + len(rows) + 1:
                    raise RuntimeError("Nonconsecutive or duplicate prediction index")
                if tuple(logits.shape) != (1, 1, *initial.shape):
                    raise RuntimeError("Video output shape differs from original annotation")
                mask = logits[0, 0].detach().float().cpu().numpy()
                if not np.isfinite(mask).all():
                    raise FloatingPointError("Nonfinite MedSAM2 logits")
                path = destination / (frames[index].image_path.stem + ".png")
                if path.exists():
                    raise FileExistsError(path)
                Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)
                extra = {}
                if record_logits:
                    logit_dir = output / "logits" / frames[0].video_id
                    logit_dir.mkdir(parents=True, exist_ok=True)
                    logit_path = logit_dir / (frames[index].image_path.stem + ".npy")
                    if logit_path.exists():
                        raise FileExistsError(logit_path)
                    np.save(logit_path, np.ascontiguousarray(mask, dtype=np.float32), allow_pickle=False)
                    extra = {
                        "logit_file": str(logit_path.relative_to(output)),
                        "logit_file_sha256": sha256(logit_path),
                    }
                rows.append({
                    "frame_index": frames[index].frame_index,
                    "source_image": str(frames[index].image_path),
                    "source_image_sha256": sha256(frames[index].image_path),
                    "source_gt_sha256": sha256(frames[index].mask_path),
                    "prediction_file": str(path.relative_to(output)),
                    "prediction_sha256": sha256(path),
                    "logit_sha256": hashlib.sha256(
                        np.ascontiguousarray(mask.astype(np.float32)).tobytes()
                    ).hexdigest(),
                    **extra,
                })
        if len(rows) != len(frames) - prompt - 1:
            raise RuntimeError("Prediction coverage incomplete")
    return {
        "status": "completed", "frames": len(frames), "predicted": len(rows),
        "prompt_source_index": frames[prompt].frame_index,
        "prompt_position": prompt, "prompt_source": "oracle_gt_mask",
        "prompt_mask_sha256": sha256(frames[prompt].mask_path),
        "prompt_image_sha256": sha256(frames[prompt].image_path),
        "predictions": rows,
    }

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True,
                        help="Sealed MedSAM2 evaluation protocol with authenticated prompt manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--record-logits", action="store_true",
                        help="Save per-frame raw logits as float32 .npy files")
    args = parser.parse_args(argv)
    args.device = resolve_device(args.device)
    if args.output.exists():
        parser.error("Refusing to overwrite existing output")
    contract = load_med_video_contract(args.protocol)
    videos = contract["videos"]
    # Do not build a video predictor from an unverified or silently changed backbone.
    predictor = build_verified_medsam2_latest(
        contract["checkpoint"], model_cfg=contract["model_config"],
        device=args.device, apply_postprocessing=False
    ).eval().requires_grad_(False)
    predictor.fill_hole_area = 0
    args.output.mkdir(parents=True)
    results = {}
    for video_id, frames in sorted(videos.items()):
        results[video_id] = infer_sequence(
            predictor, frames, args.output,
            label_id=contract["label_id"],
            record_logits=args.record_logits
        )
    record = {
        "protocol": "oracle_first_present_mask_post_prompt_v1",
        "split": contract["spec"]["split"],
        "manifest_sha256": contract["spec"]["dataset"]["manifest"]["sha256"],
        "research_protocol_sha256": contract["protocol_sha256"],
        "prompt_manifest_sha256": contract["prompt_manifest_sha256"],
        "evaluation_contract": contract["spec"]["evaluation"],
        "backbone_sha256": MEDSAM2_LATEST_SHA256,
        "model_config": contract["model_config"],
        "label_id": contract["label_id"], "device": args.device,
        "raw_logits_recorded": bool(args.record_logits),
        "postprocessing": "no_hole_filling",
        "results": results,
    }
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output), "videos": len(results),
        "completed": sum(x["status"] == "completed" for x in results.values()),
        "initialization": "oracle_first_present_mask (NOT automatic)",
    }, indent=2))

if __name__ == "__main__":
    main()
