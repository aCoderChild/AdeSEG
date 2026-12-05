"""Explicit oracle-initial-mask external evaluation on historical PolypGen cohort.

Preparation reads annotations. Inference receives image-only frames and frozen
initial masks. This is external evaluation, not a retrospectively untouched test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from modeling.device import SUPPORTED_DEVICES, resolve_device
from datasets.io import load_label_mask
from datasets.video import load_manifest
from modeling.memory.memory_feature_fusion import implementation_sha256
from scripts.kvasir_memory_experiment import write_json, image_signature
from scripts.run_lean_memory_fusion_ablation import (
    FORMAT, file_sha256, get_fusion, infer_sequence,
    verify_learned_causal_effectiveness,
)


def prepare(output, data):
    historical = output.parent / "pointer_conditioned_tome_polypgen_v1/full_attempt01/summary.json"
    reference = json.loads(historical.read_text())
    protocol = output / "protocol"
    require_prepare_targets_absent(protocol)
    image_rows, label_rows, prompts, audit = [], [], {}, {}
    for video in reference["sequences"]:
        old = reference["per_sequence"][video]["native"]["reference_receipt"]
        receipt = json.loads(Path(old["receipt_path"]).read_text())
        scores = json.loads(Path(old["frames_path"]).read_text())
        source_inputs = output.parent / "lean_polypgen_full_v1/attempt03/full" / video / "inputs.json"
        original = json.loads(source_inputs.read_text())
        images, masks = [], []
        for index, source in enumerate(original):
            if source["frame"] != index:
                raise ValueError("Historical source input order mismatch")
            image = data / "sequenceData/positive" / video / ("images_"+video) / Path(source["image"]).name
            mask = data / "sequenceData/positive" / video / ("masks_"+video) / Path(source["mask"]).name
            if (file_sha256(image) != source["image_sha256"]
                    or file_sha256(mask) != source["mask_sha256"]):
                raise ValueError(f"Original source bytes differ: {video}:{index}")
            images.append(image)
            masks.append(mask)
        if len(images) != receipt["num_frames"]:
            raise ValueError(f"Historical frame count mismatch: {video}")
        targets = list(range(receipt["prompt"]+1, len(images)))
        if targets != [r["frame"] for r in receipt["predictions"]] or targets != [r["frame"] for r in scores]:
            raise ValueError(f"Historical target IDs mismatch: {video}")
        for index, image in enumerate(images):
            mask = masks[index]
            row = {"split": "dev", "video_id": video, "frame_index": index,
                   "image": str(image.resolve()),
                   "image_sha256": original[index]["image_sha256"]}
            image_rows.append(row)
            label_rows.append({**row, "mask": str(mask.resolve())})
        for score in scores:
            mask = masks[score["frame"]]
            if bool(load_label_mask(mask, [1]).any()) != score["present"]:
                raise ValueError(f"Historical label presence mismatch: {video}")
        index = receipt["prompt"]
        prompt_path = protocol / "oracle_prompts" / f"{video}.png"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        truth = load_label_mask(masks[index], [1])
        if not truth.any():
            raise ValueError("Empty historical prompt")
        Image.fromarray((truth > 0).astype(np.uint8)*255).save(prompt_path)
        prompts[video] = {"frame_index": index, "resolved_mask": str(prompt_path),
                          "mask_sha256": file_sha256(prompt_path),
                          "image_sha256": file_sha256(images[index]),
                          "prompt_origin": "oracle_gt_initial_mask"}
        audit[video] = {"prompt": index, "targets": len(targets),
                        "historical_receipt_sha256": file_sha256(old["receipt_path"]),
                        "historical_inputs_sha256": file_sha256(source_inputs),
                        "present_targets": sum(s["present"] for s in scores)}
    for filename, rows in (("polypgen_images.jsonl", image_rows), ("polypgen_labels.jsonl", label_rows)):
        (protocol / filename).write_text("".join(json.dumps(r)+"\n" for r in rows))
    kvasir = json.loads((protocol / "kvasir_images.json").read_text())
    signatures = [(r, image_signature(r["image"])) for r in kvasir]
    overlaps = []
    for row in image_rows:
        digest, dhash = image_signature(row["image"])
        for source, signature in signatures:
            if digest == signature[0] or (dhash ^ signature[1]).bit_count() <= 2:
                overlaps.append({"polypgen": row["image"], "kvasir": source["image"]})
    write_json(protocol / "original_image_overlap_audit.json", {
        "polypgen_images": len(image_rows), "kvasir_images": len(kvasir),
        "matches": overlaps, "policy": "decoded SHA256 or 64-bit dHash distance <= 2",
        "limitations": "Not proof of patient independence or absence of all near duplicates."})
    if overlaps:
        raise ValueError("Original PolypGen image overlap found; exclude and retrain before evaluation")
    write_json(protocol / "oracle_prompts.json", prompts)
    write_json(protocol / "external_evaluation.json", {
        "sequences": audit, "target_count": sum(a["targets"] for a in audit.values()),
        "historical_tiny_macro_dice": reference["equal_sequence_mean_present_dice"]["native"],
        "historical_summary_sha256": file_sha256(historical),
        "warning": "Same source bytes, frame IDs, original timeline and initial GT masks. B+ versus historical Tiny is a system comparison. Previously inspected PolypGen is external evaluation, not untouched TEST.",
    })
    print("COHORT_VERIFIED", len(audit), sum(a["targets"] for a in audit.values()), flush=True)


def require_prepare_targets_absent(protocol):
    targets = [
        protocol / "oracle_prompts",
        protocol / "polypgen_images.jsonl",
        protocol / "polypgen_labels.jsonl",
        protocol / "original_image_overlap_audit.json",
        protocol / "oracle_prompts.json",
        protocol / "external_evaluation.json",
    ]
    existing = [str(path) for path in targets if path.exists() or path.is_symlink()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite prepared PolypGen protocol outputs: "
            + ", ".join(existing)
        )


def frozen_source_head(root):
    """Require a committed source tree, including untracked files."""
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    ).strip()
    if status:
        raise RuntimeError("Experiment source must be frozen, including untracked files")
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def verify_frozen_source_unchanged(root, head):
    current = frozen_source_head(root)
    if current != head:
        raise RuntimeError("Frozen source changed during evaluation")


def evaluate(output, checkpoint, arm, device, smoke):
    from scripts.run_author_baseline import source_identity, build_author_predictor
    device = resolve_device(device)
    root = Path(__file__).resolve().parents[1]
    head = frozen_source_head(root)
    staging = output / "staging"
    staging.mkdir(exist_ok=True)
    tempfile.tempdir = str(staging)
    folder = output / ("smoke_"+arm if smoke else "external_"+arm)
    folder.mkdir(exist_ok=False)
    manifest = output / "protocol/polypgen_images.jsonl"
    prompt_manifest = output / "protocol/oracle_prompts.json"
    videos = load_manifest(manifest, "dev", require_contiguous=True, require_jpeg=True,
                           safe_output_ids=True, require_masks=False)
    prompts = json.loads(prompt_manifest.read_text())
    if set(prompts) != set(videos):
        raise ValueError("Prompt cohort mismatch")
    cohort = json.loads((output / "protocol/external_evaluation.json").read_text())
    overlap = json.loads((output / "protocol/original_image_overlap_audit.json").read_text())
    if len(videos) != 21 or cohort["target_count"] != 2012 or overlap["matches"]:
        raise ValueError("External cohort or cross-dataset independence gate failed")
    for line in manifest.read_text().splitlines():
        source = json.loads(line)
        if file_sha256(source["image"]) != source["image_sha256"]:
            raise ValueError("Frozen evaluation image changed")
    selected = output / "checkpoints/fusion_kvasir_selected.pt"
    train_manifest = output / "captures/train/train_memory_captures.json"
    backbone_sha = file_sha256(checkpoint)
    payload = torch.load(selected, map_location="cpu", weights_only=True) if arm == "fusion" else {}
    if arm == "fusion":
        validation = json.loads((output / "validation.json").read_text())
        if (validation["checkpoint_sha256"] != file_sha256(selected)
                or not validation["beats_native_validation_loss"]):
            raise ValueError("Frozen Kvasir validation gate failed")
    def make_fusion():
        return get_fusion(arm, selected if arm == "fusion" else None,
                          file_sha256(selected) if arm == "fusion" else None,
                          backbone_sha, file_sha256(train_manifest) if arm == "fusion" else None,
                          device)
    preview, digest = make_fusion()
    del preview
    repo, revision = source_identity("lean")
    signature = {
        "adeseg_head": head, "runner_sha256": file_sha256(__file__),
        "fusion_source_sha256": implementation_sha256(),
        "torch_version": str(torch.__version__), "python_version": platform.python_version(),
        "device": device, "precision": "native build force_fp32; no autocast",
        "lean_config_sha256": file_sha256(repo / "configs/lean_sam2/lean_sam2.yaml"),
        "lvos_config_sha256": file_sha256(repo / "configs/runtime/lvos.yaml"),
        "sam_config_sha256": file_sha256(repo / "sam2/configs/sam2.1/sam2.1_hiera_b+.yaml"),
        "bypass_sha256": file_sha256(repo / "checkpoints/bypass_bottleneck_base.pth"),
    }
    receipt = {"format": FORMAT, "runtime_signature": signature,
        "track": "lean_sam2_hiera_bplus", "arm": arm, "split": "dev", "label_id": 1,
        "evaluation_role": "external_cross_dataset", "initialization_mode": "mask_reprompt",
        "fusion_input_mode": "full", "manifest_sha256": file_sha256(manifest),
        "prompt_manifest_sha256": file_sha256(prompt_manifest), "backbone_sha256": backbone_sha,
        "lean_source_revision": revision, "fusion_checkpoint_sha256": digest,
        "fusion_train_manifest_sha256": payload.get("train_manifest_sha256"),
        "fusion_implementation_sha256": implementation_sha256() if arm != "native" else None,
        "fusion_preserve_native_no_object": payload.get("config", {}).get("preserve_native_no_object"),
        "fusion_post_training_calibration": payload.get("post_training_calibration"),
        "warning": "Oracle GT initial mask only. Image-only propagation. External evaluation; not untouched TEST.",
        "sequences": {}}
    for key in ("training_protocol", "teacher_target_policy", "teacher_presence_mode",
                "capture_initialization_mode", "split_file_sha256", "capture_source_sha256"):
        receipt["fusion_"+key] = payload.get(key)
    if smoke:
        videos = {"seq2": videos["seq2"]}
    for video, frames in sorted(videos.items(), key=lambda item: int(item[0][3:])):
        prompt = prompts[video]
        if file_sha256(prompt["resolved_mask"]) != prompt["mask_sha256"]:
            raise ValueError("Frozen oracle prompt changed")
        image = next(f.image_path for f in frames if f.frame_index == prompt["frame_index"])
        if file_sha256(image) != prompt["image_sha256"]:
            raise ValueError("Frozen prompt image changed")
        model = build_author_predictor(SimpleNamespace(method="lean", checkpoint=checkpoint, device=device), repo)
        fusion, current_digest = make_fusion()
        if current_digest != digest:
            raise ValueError("Fusion checkpoint changed")
        prediction_dir = folder / "predictions" / video
        prediction_dir.mkdir(parents=True)
        receipt["sequences"][video] = infer_sequence(model, frames, prompt, prediction_dir,
                                                     fusion, arm, device, preserve_source_timeline=True)
        write_json(folder / "progress_receipt.json", receipt)
        print("COMPLETED", arm, video, len(receipt["sequences"][video]["predictions"]), flush=True)
        del model, fusion
        if device == "mps":
            torch.mps.empty_cache()
    if arm == "fusion":
        verify_learned_causal_effectiveness(receipt["sequences"])
    verify_frozen_source_unchanged(root, head)
    write_json(folder / "receipt.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "evaluate"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--arm", choices=("native", "identity", "fusion"), default="fusion")
    p.add_argument("--device", choices=SUPPORTED_DEVICES, default="mps")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.output, a.data)
    else:
        evaluate(a.output, a.checkpoint, a.arm, a.device, a.smoke)


if __name__ == "__main__":
    main()
