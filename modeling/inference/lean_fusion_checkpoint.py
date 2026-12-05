"""Authenticate and load Lean-SAM2 memory-fusion checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch

from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig,
)
from modeling.prompts.manifest import require_digest
from modeling.prompts.replay import file_sha256


def get_fusion(arm, checkpoint, checkpoint_sha256, backbone_sha256,
               train_manifest_sha256, device, input_mode="full",
               initialization_mode="mask_reprompt", *,
               lean_source_revision=None, indexed_spatial_rope=False):
    if input_mode not in EarlyFeatureMemoryFusion.INPUT_MODES:
        raise ValueError("Invalid fusion input mode")
    if arm != "fusion" and input_mode != "full":
        raise ValueError("Input ablations require a separately trained fusion checkpoint")
    if arm == "native":
        if any(x is not None for x in (checkpoint, checkpoint_sha256, train_manifest_sha256)):
            raise ValueError("Native arm must not receive a fusion checkpoint")
        return None, None
    if arm == "identity":
        if any(x is not None for x in (checkpoint, checkpoint_sha256, train_manifest_sha256)):
            raise ValueError("Identity arm must use a fresh zero-initialized module")
        return EarlyFeatureMemoryFusion().to(device).eval(), None
    if arm != "fusion" or checkpoint is None or checkpoint_sha256 is None or train_manifest_sha256 is None:
        raise ValueError("Trained fusion requires checkpoint and provenance SHA256")
    checkpoint = Path(checkpoint).resolve(strict=True)
    if file_sha256(checkpoint) != require_digest(checkpoint_sha256):
        raise ValueError("Trained fusion checkpoint file SHA256 mismatch")
    require_digest(train_manifest_sha256)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("Malformed memory-fusion checkpoint")
    from modeling.training.memory_fusion_trainer import (
        TRAINING_PROTOCOL, TEACHER_TARGET_POLICIES, training_source_sha256,
    )
    from modeling.training import causal_rollout_trainer
    from modeling.training.split_guard import sha256 as training_sha256
    source_capture_sha = training_sha256(
        Path(__file__).resolve().parents[2] / "scripts/capture_lean_memory_train.py")
    protocol = payload.get("training_protocol")
    if protocol == TRAINING_PROTOCOL:
        valid = (
            payload.get("teacher_target_policy") in TEACHER_TARGET_POLICIES
            and payload.get("teacher_presence_mode") in ("gt_mask", "predicted")
            and payload.get("capture_initialization_mode") in (
                initialization_mode, "single_image_box")
            and payload.get("training_source_sha256") == training_source_sha256()
            and payload.get("capture_source_sha256") == source_capture_sha
            and type(payload.get("capture_count")) is int
            and payload["capture_count"] >= 1
        )
    elif protocol == causal_rollout_trainer.TRAINING_PROTOCOL:
        if (not indexed_spatial_rope
                or lean_source_revision is None
                or payload.get("lean_source_revision") != lean_source_revision):
            raise ValueError("Causal fusion requires the training Lean revision "
                             "with indexed spatial RoPE")
        valid = (
            payload.get("training_initialization_mode") == initialization_mode
            and payload.get("objectness_source") == "native_lean_sam2"
            and payload.get("config") == asdict(causal_rollout_trainer.FUSION_CONFIG)
            and payload.get("training_source_sha256")
            == training_sha256(Path(causal_rollout_trainer.__file__))
            and payload.get("indexed_spatial_rope") is True
            and type(payload.get("training_steps")) is int
            and payload["training_steps"] > 0
        )
    else:
        valid = False
    if (not valid or payload.get("fusion_input_mode") != input_mode
            or not isinstance(payload.get("split_file_sha256"), str)
            or len(payload["split_file_sha256"]) != 64):
        raise ValueError("Unverified memory-fusion training protocol or split receipt")
    config = MemoryFeatureFusionConfig(**payload["config"])
    if payload.get("objectness_conditioning") != "sigmoid_broadcast_v1":
        raise ValueError("Trained checkpoint lacks continuous objectness conditioning")
    fusion = EarlyFeatureMemoryFusion(config)
    fusion.load_trained_state(
        payload,
        backbone_sha256=backbone_sha256,
        train_manifest_sha256=train_manifest_sha256,
    )
    if fusion.is_identity_initialized():
        raise ValueError("Trained-fusion arm has no learned memory residual")
    return fusion.to(device).eval(), file_sha256(checkpoint)
