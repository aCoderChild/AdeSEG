"""Fresh Kvasir-only static memory distillation and validation.

No PolypGen labels or performance enter training or calibration. Dataset
cross-checks use image pixels only. Patient identities are unavailable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig,
)
from scripts.capture_lean_memory_train import capture_still_image
from scripts.run_lean_memory_fusion_ablation import file_sha256
from modeling.training.memory_fusion_trainer import (
    read_capture, feasible_teacher_memory, train, training_source_sha256,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def image_signature(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        decoded = hashlib.sha256(
            str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        small = np.asarray(rgb.convert("L").resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    return decoded, int.from_bytes(np.packbits(bits).tobytes(), "big")


def duplicate_components(signatures, max_distance=2):
    """Keep exact and close dHash matches in one image-level split component."""
    parents = list(range(len(signatures)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, (digest, dhash) in enumerate(signatures):
        for j in range(i):
            other_digest, other_hash = signatures[j]
            if digest == other_digest or (dhash ^ other_hash).bit_count() <= max_distance:
                parents[find(i)] = find(j)
    return [find(i) for i in range(len(signatures))]


def validate_dev_capture_manifest(rows, partition, receipt):
    """Require validation captures to cover the frozen DEV groups exactly."""
    if not isinstance(rows, list) or not rows or not isinstance(partition, dict):
        raise ValueError("Validation partition mismatch")
    dev_groups = partition.get("dev")
    train_groups = partition.get("train")
    if (not isinstance(dev_groups, list) or not isinstance(train_groups, list)
            or len(dev_groups) != len(set(dev_groups))
            or len(train_groups) != len(set(train_groups))
            or set(train_groups) & set(dev_groups)):
        raise ValueError("Validation partition mismatch")
    row_groups = {r.get("source_group") for r in rows if isinstance(r, dict)}
    row_ids = [r.get("image_id") for r in rows if isinstance(r, dict)]
    if (len(row_ids) != len(rows) or receipt.get("capture_count") != len(rows)
            or row_groups != set(dev_groups) or len(row_ids) != len(set(row_ids))
            or any(r.get("split") != "dev" or r.get("source_group") not in dev_groups
                   or r.get("teacher_presence_mode") != "gt_mask"
                   or r.get("initialization_mode") != "single_image_box"
                   for r in rows)):
        raise ValueError("Validation partition mismatch")


def prepare(output, polypgen=None):
    archive = output / "data/kvasir-seg.zip"
    destination = output / "data"
    protocol_files = [output / "protocol" / name for name in (
        "kvasir_images.json", "split_file.json", "data_audit.json")]
    existing = [str(path) for path in protocol_files if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite prepared protocol files: {existing}")
    with zipfile.ZipFile(archive) as source:
        archive_targets = set()
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe dataset archive path")
            if target in archive_targets:
                raise ValueError(f"Duplicate dataset archive path: {member.filename}")
            archive_targets.add(target)
            if target == archive.resolve() or target.exists():
                raise FileExistsError(f"Refusing to overwrite extracted dataset path: {target}")
        source.extractall(destination)
    image_dir = next(destination.glob("*/images"))
    mask_dir = image_dir.parent / "masks"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if len(images) != 1000:
        raise ValueError(f"Expected official 1000-image Kvasir-SEG, found {len(images)}")
    polyp_images = []
    if polypgen is not None:
        polyp_images = sorted(polypgen.glob("*/images/*.jpg"))
        if not polyp_images:
            raise ValueError("PolypGen image-only overlap audit has no inputs")
    reference = [image_signature(p) for p in polyp_images]
    signatures = [image_signature(p) for p in images]
    components = duplicate_components(signatures)
    rows, excluded = [], []
    for image, signature, group in zip(images, signatures, components):
        matches = [str(p) for p, other in zip(polyp_images, reference)
                   if signature[0] == other[0] or (signature[1] ^ other[1]).bit_count() <= 2]
        if matches:
            excluded.append({"image": str(image), "polypgen_matches": matches})
            continue
        mask = mask_dir / image.name
        if not mask.is_file():
            raise FileNotFoundError(mask)
        # Deterministic component split, independent of any model outcomes.
        key = hashlib.sha256(f"kvasir-memory-20261123:{images[group].stem}".encode()).digest()
        split = "dev" if int.from_bytes(key[:4], "big") % 5 == 0 else "train"
        rows.append({"image": str(image), "mask": str(mask),
                     "image_id": image.stem, "source_group": f"kvasir_{images[group].stem}",
                     "split": split, "image_sha256": file_sha256(image),
                     "annotation_sha256": file_sha256(mask)})
    split = {part: sorted({r["source_group"] for r in rows if r["split"] == part})
             for part in ("train", "dev")}
    # PolypGen is an overlap-audit input only. It is never a training,
    # validation, calibration, or test partition in this clean protocol.
    split["test"] = []
    write_json(output / "protocol/kvasir_images.json", rows)
    write_json(output / "protocol/split_file.json", split)
    write_json(output / "protocol/data_audit.json", {
        "archive_sha256": file_sha256(archive),
        "source": "https://datasets.simula.no/downloads/kvasir-seg.zip",
        "train_images": sum(r["split"] == "train" for r in rows),
        "dev_images": sum(r["split"] == "dev" for r in rows),
        "excluded_cross_dataset_matches": excluded,
        "polypgen_images_checked": len(reference),
        "duplicate_policy": "decoded SHA256 or 64-bit dHash Hamming distance <= 2",
        "limitations": "Image similarity audit is not proof of patient independence or absence of all near duplicates.",
        "evaluation_scope": "Kvasir-SEG public split only; PolypGen excluded from train/dev/test",
        "overlap_audit": ("decoded SHA-256 or 64-bit dHash Hamming distance <= 2"
                           if polyp_images else "not run; no PolypGen data supplied"),
    })
    print("PREPARED", len(rows), "images; excluded", len(excluded), flush=True)


def capture(output, checkpoint, device):
    from scripts.run_author_baseline import (
        source_identity, build_author_predictor, parameter_fingerprints,
    )
    checkpoint = Path(checkpoint).resolve(strict=True)
    checkpoint_sha = file_sha256(checkpoint)
    driver_path = Path(__file__).resolve()
    driver_sha = file_sha256(driver_path)
    producer_path = driver_path.with_name("capture_lean_memory_train.py")
    producer = file_sha256(producer_path)
    repo, revision = source_identity("lean")
    rows = json.loads((output / "protocol/kvasir_images.json").read_text())
    declared_outputs = [output / "capture_progress.json"]
    for part in ("train", "dev"):
        folder = output / "captures" / part
        declared_outputs.extend((folder / "train_memory_captures.json", folder / "receipt.json"))
        declared_outputs.extend(folder / "tensors" / (row["image_id"] + ".pt")
                                for row in rows if row["split"] == part)
    existing = [str(path) for path in declared_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite capture outputs: {existing[:5]}")
    model = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=checkpoint, device=device), repo)
    model_fingerprint = hashlib.sha256(json.dumps(
        parameter_fingerprints(model), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    collected = {"train": [], "dev": []}
    start = time.monotonic()
    for index, row in enumerate(rows):
        if (file_sha256(row["image"]) != row["image_sha256"] or
                file_sha256(row["mask"]) != row["annotation_sha256"]):
            raise ValueError("Dataset changed after split freeze")
        folder = output / "captures" / row["split"]
        path = folder / "tensors" / (row["image_id"] + ".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        data = capture_still_image(model, row["image"], row["mask"],
                                   row["image_id"], device=device)
        if (file_sha256(row["image"]) != row["image_sha256"] or
                file_sha256(row["mask"]) != row["annotation_sha256"]):
            raise ValueError("Dataset changed while capture was running")
        torch.save(data, path)
        read_capture(path, MemoryFeatureFusionConfig())
        collected[row["split"]].append({
            **row, "video_id": row["image_id"], "frame_index": 0,
            "tensor_file": str(path.relative_to(folder)),
            "capture_sha256": file_sha256(path), "capture_source_sha256": producer,
            "teacher_presence_mode": "gt_mask", "initialization_mode": "single_image_box",
        })
        if (index+1) % 20 == 0:
            print(f"CAPTURE {index+1}/{len(rows)} {time.monotonic()-start:.1f}s", flush=True)
            write_json(output / "capture_progress.json", {"completed": index+1,
                        "total": len(rows), "elapsed_seconds": time.monotonic()-start})
    if any(file_sha256(row[field]) != row[digest] for row in rows
           for field, digest in (("image", "image_sha256"),
                                 ("mask", "annotation_sha256"))):
        raise ValueError("Dataset changed during capture")
    if (file_sha256(checkpoint) != checkpoint_sha
            or file_sha256(producer_path) != producer
            or file_sha256(driver_path) != driver_sha):
        raise RuntimeError("Capture inputs or source changed during capture")
    final_fingerprint = hashlib.sha256(json.dumps(
        parameter_fingerprints(model), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    if final_fingerprint != model_fingerprint:
        raise RuntimeError("Author model parameters changed during capture")
    for part, records in collected.items():
        folder = output / "captures" / part
        manifest = folder / "train_memory_captures.json"
        write_json(manifest, records)
        write_json(folder / "receipt.json", {
            "format": "adeseg_oracle_memory_train_capture_v1",
            "capture_kind": "independent_still_images",
            "partition": part, "lean_source_revision": revision,
            "backbone_sha256": checkpoint_sha,
            "model_parameter_fingerprint_sha256": model_fingerprint,
            "capture_manifest_sha256": file_sha256(manifest),
            "capture_count": len(records), "initialization_mode": "single_image_box",
            "teacher_presence_mode": "gt_mask", "capture_source_sha256": producer,
            "driver_source_sha256": driver_sha,
            "warning": "Static memory distillation; not temporal training. GT boxes are supervised prompts.",
        })


def fit(output, checkpoint, device, epochs):
    driver_path = Path(__file__).resolve()
    driver_sha = file_sha256(driver_path)
    training_sha = training_source_sha256()
    adapter_sha = implementation_sha256()
    checkpoint_sha = file_sha256(checkpoint)
    receipt = train(SimpleNamespace(
        manifest=output / "captures/train/train_memory_captures.json",
        split_file=output / "protocol/split_file.json",
        output=output / "checkpoints/fusion_kvasir.pt", device=device,
        backbone_sha256=checkpoint_sha, epochs=epochs,
        input_mode="full", teacher_target_policy="feasible_clipped",
        lr=1e-4, preservation_weight=0.1, seed=20261123))
    if (receipt["training_source_sha256"] != training_sha
            or receipt["implementation_sha256"] != adapter_sha
            or file_sha256(driver_path) != driver_sha
            or file_sha256(checkpoint) != checkpoint_sha):
        raise RuntimeError("Training source or backbone changed during training")
    print("TRAINED", receipt["training_steps"], flush=True)


def validate(output, device):
    path = output / "checkpoints/fusion_kvasir.pt"
    selected_path = output / "checkpoints/fusion_kvasir_selected.pt"
    validation_path = output / "validation.json"
    if selected_path.exists() or validation_path.exists():
        raise FileExistsError("Refusing to overwrite validation outputs")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = MemoryFeatureFusionConfig(**payload["config"])
    model = EarlyFeatureMemoryFusion(config).to(device).eval()
    rows = json.loads((output / "captures/dev/train_memory_captures.json").read_text())
    split_path = output / "protocol/split_file.json"
    partition = json.loads(split_path.read_text())
    manifest = output / "captures/dev/train_memory_captures.json"
    receipt = json.loads((manifest.parent / "receipt.json").read_text())
    if (payload["split_file_sha256"] != file_sha256(split_path)
            or payload["train_manifest_sha256"] != file_sha256(output / "captures/train/train_memory_captures.json")
            or receipt["capture_manifest_sha256"] != file_sha256(manifest)
            or receipt["backbone_sha256"] != payload["backbone_sha256"]
            or receipt["capture_source_sha256"] != payload["capture_source_sha256"]):
        raise ValueError("Validation provenance mismatch")
    validate_dev_capture_manifest(rows, partition, receipt)
    scores = {}
    with torch.inference_mode():
        for scale in (0.0, 0.25, 0.5, 1.0):
            state = {k: v.clone() for k, v in payload["model_state_dict"].items()}
            for key in ("output_projection.weight", "output_projection.bias"):
                state[key].mul_(scale)
            model.load_state_dict(state)
            errors = []
            for row in rows:
                p = output / "captures/dev" / row["tensor_file"]
                if file_sha256(p) != row["capture_sha256"]:
                    raise ValueError("Validation capture changed")
                c = read_capture(p, config)
                native, teacher, mask, presence = [c[k].to(device) for k in (
                    "native_memory", "teacher_memory", "predicted_mask_logits", "object_score_logits")]
                predicted = model([x.to(device) for x in c["early"]], native, mask, presence)
                target = feasible_teacher_memory(native, teacher, presence, config)
                loss = F.smooth_l1_loss(predicted, target) + 0.1*F.smooth_l1_loss(predicted, native)
                errors.append(float(loss.cpu()))
            scores[str(scale)] = float(np.mean(errors))
    selected = min((0.25, 0.5, 1.0), key=lambda scale: scores[str(scale)])
    # Native remains an explicit diagnostic control; report a failed validation
    # gate if every trained candidate is worse than the zero-residual control.
    payload["post_training_calibration"] = {
        "type": "output_projection_scale", "scale": selected,
        "source_checkpoint_sha256": file_sha256(path),
        "selection_dataset": "Kvasir-SEG validation only",
        "selection_metric": "projected teacher smooth-L1 plus 0.1 preservation",
        "validation_manifest_sha256": file_sha256(output / "captures/dev/train_memory_captures.json"),
        "validation_losses": scores,
        "beats_native_validation_loss": scores[str(selected)] < scores["0.0"],
    }
    for key in ("output_projection.weight", "output_projection.bias"):
        payload["model_state_dict"][key].mul_(selected)
    if selected_path.exists():
        raise FileExistsError(selected_path)
    torch.save(payload, selected_path)
    write_json(validation_path, {**payload["post_training_calibration"],
               "checkpoint_sha256": file_sha256(selected_path),
               "warning": "Memory reconstruction validation, not segmentation Dice or temporal validation."})
    print("VALIDATED", json.dumps(payload["post_training_calibration"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "capture", "fit", "validate"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--polypgen", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=5)
    a = p.parse_args()
    if a.stage == "prepare": prepare(a.output, a.polypgen)
    elif a.stage == "capture": capture(a.output, a.checkpoint, a.device)
    elif a.stage == "fit": fit(a.output, a.checkpoint, a.device, a.epochs)
    else: validate(a.output, a.device)


if __name__ == "__main__":
    main()
