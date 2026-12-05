"""Train and validate a fixed, ungated Kvasir memory-fusion candidate.

Reuses authenticated Kvasir captures from an existing experiment. This is
static memory reconstruction, not temporal student-logit preservation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from modeling.device import SUPPORTED_DEVICES, resolve_device
from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion,
    MemoryFeatureFusionConfig,
    implementation_sha256,
)
from scripts.kvasir_memory_experiment import (
    file_sha256,
    validate_dev_capture_manifest,
    write_json,
)
from modeling.training.memory_fusion_trainer import (
    feasible_teacher_memory,
    read_capture,
    training_source_sha256,
)


EPOCHS = 5
LEARNING_RATE = 1e-4
PRESERVATION_WEIGHT = 0.5
VALIDATION_PRESERVATION_WEIGHT = 0.1
SEED = 20261123
OUTPUT_SCALE = 1.0
FORMAT = "adeseg_kvasir_ungated_memory_preservation_v1"

def memory_reconstruction_loss(predicted, native, teacher, presence, config):
    """Match baseline DEV metric: feasible teacher reconstruction + 0.1 native preservation."""
    target = feasible_teacher_memory(native, teacher, presence, config)
    return F.smooth_l1_loss(predicted, target) + (
        VALIDATION_PRESERVATION_WEIGHT * F.smooth_l1_loss(predicted, native)
    )


def score_dev_state(state_dict, rows, captures_root, config, device):
    model = EarlyFeatureMemoryFusion(config).to(device).eval()
    model.load_state_dict(state_dict, strict=True)
    errors = []
    with torch.inference_mode():
        for row in rows:
            capture_path = captures_root / row["tensor_file"]
            if file_sha256(capture_path) != row["capture_sha256"]:
                raise ValueError(f"Validation capture changed: {capture_path}")
            capture = read_capture(capture_path, config)
            early = [value.to(device) for value in capture["early"]]
            native = capture["native_memory"].to(device)
            teacher = capture["teacher_memory"].to(device)
            mask = capture["predicted_mask_logits"].to(device)
            presence = capture["object_score_logits"].to(device)
            predicted = model(early, native, mask, presence)
            errors.append(float(memory_reconstruction_loss(
                predicted, native, teacher, presence, config).cpu()))
    if not errors:
        raise ValueError("Kvasir DEV contains no validation captures")
    return sum(errors) / len(errors)


def validate_existing(output, checkpoint, device="mps"):
    """Validate an already-trained ungated checkpoint at fixed scale 1.0."""
    output = Path(output).expanduser().resolve(strict=True)
    device = resolve_device(device)
    trained_path = output / "checkpoints/fusion_kvasir.pt"
    selected_path = output / "checkpoints/fusion_kvasir_selected.pt"
    validation_path = output / "validation.json"
    if selected_path.exists() or validation_path.exists():
        raise FileExistsError("Refusing to overwrite fixed-scale validation outputs")
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    payload = torch.load(trained_path, map_location="cpu", weights_only=True)
    backbone_sha = file_sha256(checkpoint)
    config = MemoryFeatureFusionConfig(**payload["config"])
    if (config.preserve_native_no_object
            or payload.get("preservation_weight") != PRESERVATION_WEIGHT
            or payload.get("epochs") != EPOCHS
            or payload.get("seed") != SEED
            or payload.get("lr") != LEARNING_RATE
            or payload.get("training_source_sha256") != training_source_sha256()
            or payload.get("implementation_sha256") != implementation_sha256()
            or payload.get("training_steps") != EPOCHS * payload.get("capture_count", 0)
            or payload.get("fusion_input_mode") != "full"
            or payload.get("teacher_target_policy") != "feasible_clipped"
            or payload.get("backbone_sha256") != backbone_sha):
        raise ValueError("Trained checkpoint does not match fixed ungated protocol")
    receipt_path = Path(str(trained_path) + ".receipt.json")
    receipt = json.loads(receipt_path.read_text("utf8"))
    if (receipt.get("checkpoint_sha256") != file_sha256(trained_path)
            or receipt.get("no_object_fusion_ablation") is not True
            or payload.get("no_object_fusion_ablation") is not True):
        raise ValueError("Training receipt does not authenticate ungated checkpoint")

    dev_manifest = output / "captures/dev/train_memory_captures.json"
    dev_receipt_path = output / "captures/dev/receipt.json"
    train_manifest = output / "captures/train/train_memory_captures.json"
    split_path = output / "protocol/split_file.json"
    dev_rows = json.loads(dev_manifest.read_text("utf8"))
    partition = json.loads(split_path.read_text("utf8"))
    dev_receipt = json.loads(dev_receipt_path.read_text("utf8"))
    validate_dev_capture_manifest(dev_rows, partition, dev_receipt)
    if (file_sha256(train_manifest) != payload["train_manifest_sha256"]
            or file_sha256(split_path) != payload["split_file_sha256"]
            or dev_receipt.get("capture_manifest_sha256") != file_sha256(dev_manifest)
            or dev_receipt.get("backbone_sha256") != backbone_sha
            or dev_receipt.get("capture_source_sha256") != payload.get("capture_source_sha256")):
        raise ValueError("Frozen Kvasir capture provenance mismatch")

    trained_state = payload["model_state_dict"]
    candidate_loss = score_dev_state(
        trained_state, dev_rows, dev_manifest.parent, config, device)
    native_state = {key: value.clone() for key, value in trained_state.items()}
    native_state["output_projection.weight"].zero_()
    native_state["output_projection.bias"].zero_()
    native_loss = score_dev_state(
        native_state, dev_rows, dev_manifest.parent, config, device)
    payload["post_training_calibration"] = {
        "type": "fixed_output_projection_scale",
        "scale": OUTPUT_SCALE,
        "source_checkpoint_sha256": file_sha256(trained_path),
        "selection_dataset": None,
        "selection_metric": None,
        "validation_manifest_sha256": file_sha256(dev_manifest),
        "validation_losses": {"0.0": native_loss, "1.0": candidate_loss},
        "beats_native_validation_loss": candidate_loss < native_loss,
    }
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, selected_path)
    validation = {
        **payload["post_training_calibration"],
        "format": FORMAT,
        "checkpoint_sha256": file_sha256(selected_path),
        "checkpoint_config": payload["config"],
        "training_receipt_sha256": file_sha256(receipt_path),
        "kvasir_dev_captures": len(dev_rows),
        "warning": "Memory reconstruction validation only; not segmentation Dice or temporal validation.",
    }
    write_json(validation_path, validation)
    return validation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Experiment directory or new Drive experiment directory")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Pinned SAM2.1 Hiera-B+ checkpoint")
    parser.add_argument("--device", choices=SUPPORTED_DEVICES, default="mps")
    args = parser.parse_args(argv)
    result = validate_existing(args.output, args.checkpoint, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
