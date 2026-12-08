"""Authenticate and load Lean-SAM2 memory-fusion checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch

from modeling.memory.meganet import (
    MEGANet, MEGANetConfig, MEGANET_REVISION,
    implementation_sha256 as meganet_sha256,
)
from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig,
)
from modeling.memory.temporal_edge_memory import (
    TemporalEdgeMemory, implementation_sha256 as temporal_edge_sha256,
)
from modeling.prompts.manifest import require_digest
from modeling.prompts.replay import file_sha256


LEGACY_CAUSAL_TRAINING_SOURCES = {
    "interactive_causal_rollout_native_memory_v8":
        "c3cb84b3903b14f099c8fb49376e470bbfc933ddbe6355e3c18203348282a700",
    "interactive_causal_rollout_mask_presence_v9":
        "eeab158c453a92e1ad5e7b4c3a0d20d91cdda6389f65c64eeca0c23fa4ca6594",
    "interactive_causal_rollout_empty_mask_v10":
        "19c7049135b151287d313ad0e3998aab6b3a179d1d7d53b5f7416db3f0e353fb",
    "interactive_causal_rollout_context_v11":
        "9974d29a3621910b522f364b5a184dd500cc89a570b76ce43c97b366f13b9f07",
    "interactive_causal_rollout_context_v12":
        "229ea3bafbabe179f0e267502be5dc45fd47ca6c5197c0b3ce1991143b742d1e",
}
LEGACY_V13_TRAINING_SOURCE = "ef96257b98aeee30cd9dafdb3d7ef8800f9e0372c369408224770e3f8bd183f3"
PRE_MEGANET_TRAINING_SOURCE = "c5ad691930c834fcf754e3694f9a36a8e349be1c7e7074fe24e5cc0bc963bfcb"
PRE_MEGANET_RENAME_TRAINING_SOURCE = "c7f8139275b4127e9931d6287fe5bc90291fd08163106a7a27d29e1b0cc6c8e3"


def get_fusion(arm, checkpoint, checkpoint_sha256, backbone_sha256,
               train_manifest_sha256, device, input_mode="full",
               initialization_mode="mask_reprompt", *,
               lean_source_revision=None, indexed_spatial_rope=False,
               propagation_image_encoder=None, causal_pointer_prefix=False):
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
    meganet = protocol == causal_rollout_trainer.MEGANET_PROTOCOL
    temporal_edge = protocol == causal_rollout_trainer.TEMPORAL_EDGE_PROTOCOL
    native_causal_adapter = meganet or temporal_edge
    spatial_mask_gate = protocol not in (
        causal_rollout_trainer.TRAINING_PROTOCOL, "interactive_causal_rollout_context_v11",
        "interactive_causal_rollout_context_v12") and not temporal_edge
    early_patch_sizes = payload.get("early_patch_sizes")
    if early_patch_sizes is not None and (
            protocol != causal_rollout_trainer.TRAINING_PROTOCOL
            or early_patch_sizes != causal_rollout_trainer.FUSION_PATCH_SIZES):
        raise ValueError("Unverified memory-fusion patch projection")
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
    elif protocol in (causal_rollout_trainer.TRAINING_PROTOCOL,
                      causal_rollout_trainer.TEMPORAL_EDGE_PROTOCOL,
                      causal_rollout_trainer.MEGANET_PROTOCOL,
                      *LEGACY_CAUSAL_TRAINING_SOURCES):
        if (not indexed_spatial_rope
                or lean_source_revision is None
                or payload.get("lean_source_revision") != lean_source_revision):
            raise ValueError("Causal fusion requires the training Lean revision "
                             "with indexed spatial RoPE")
        training_encoder = payload.get("training_propagation_image_encoder")
        if native_causal_adapter and (
                not causal_pointer_prefix or propagation_image_encoder is None
                or training_encoder != propagation_image_encoder):
            raise ValueError(
                "Causal fusion requires causal pointer positions and the training encoder")
        if native_causal_adapter and training_encoder == "dense_hiera":
            from modeling.inference import lean_encoder

            encoder_source = Path(lean_encoder.__file__)
            if payload.get("propagation_encoder_source_sha256") != training_sha256(encoder_source):
                raise ValueError("Dense propagation encoder source disagrees with causal training")
        if (training_encoder is not None and propagation_image_encoder is not None
                and training_encoder != propagation_image_encoder):
            raise ValueError("Propagation encoder disagrees with the causal training receipt")
        source_sha256 = LEGACY_CAUSAL_TRAINING_SOURCES.get(protocol)
        training_sources = {source_sha256} if source_sha256 is not None else {
            training_sha256(Path(causal_rollout_trainer.__file__))}
        if protocol == causal_rollout_trainer.TRAINING_PROTOCOL:
            training_sources.add(LEGACY_V13_TRAINING_SOURCE)
        if protocol in (causal_rollout_trainer.TRAINING_PROTOCOL,
                        causal_rollout_trainer.TEMPORAL_EDGE_PROTOCOL):
            training_sources.update((PRE_MEGANET_TRAINING_SOURCE,
                                     PRE_MEGANET_RENAME_TRAINING_SOURCE))
        if meganet:
            from modeling.inference import interactive_video

            if (payload.get("interactive_session_sha256")
                    != training_sha256(Path(interactive_video.__file__))
                    or payload.get("gradient_scope") != "current_frame"
                    or payload.get("objectness_conditioning") != "none"):
                raise ValueError("MEGANet checkpoint disagrees with the trained rollout protocol")
        valid = (
            payload.get("training_initialization_mode") == initialization_mode
            and payload.get("objectness_source") == "native_lean_sam2"
            and payload.get("config") == (
                asdict(MEGANetConfig()) if meganet else
                {} if temporal_edge else asdict(causal_rollout_trainer.FUSION_CONFIG))
            and payload.get("training_source_sha256") in training_sources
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
    if meganet or temporal_edge:
        adapter_type = MEGANet if meganet else TemporalEdgeMemory
        source_digest = meganet_sha256 if meganet else temporal_edge_sha256
        if (input_mode != "full"
                or payload.get("format") != adapter_type.CHECKPOINT_FORMAT
                or payload.get("backbone_sha256") != backbone_sha256
                or payload.get("train_manifest_sha256") != train_manifest_sha256
                or (meganet and payload.get("meganet_source_revision") != MEGANET_REVISION)
                or payload.get("implementation_sha256") != source_digest()):
            raise ValueError("Temporal edge memory checkpoint provenance mismatch")
        adapter = adapter_type()
        provided = payload.get("model_state_dict")
        expected = adapter.state_dict()
        if (not isinstance(provided, dict) or provided.keys() != expected.keys()
                or any(not isinstance(value, torch.Tensor)
                       or value.shape != expected[name].shape
                       or value.dtype != expected[name].dtype
                       or not torch.isfinite(value).all()
                       for name, value in provided.items())):
            raise ValueError("Invalid temporal edge memory checkpoint tensors")
        adapter.load_state_dict(provided, strict=True)
        if adapter.is_identity_initialized():
            raise ValueError("Temporal edge memory checkpoint has no learned residual")
        adapter._trained_checkpoint_loaded = True
        return adapter.to(device).eval(), checkpoint_sha256
    config = MemoryFeatureFusionConfig(**payload["config"])
    if payload.get("objectness_conditioning") != "sigmoid_broadcast_v1":
        raise ValueError("Trained checkpoint lacks continuous objectness conditioning")
    fusion = EarlyFeatureMemoryFusion(
        config, spatial_mask_gate=spatial_mask_gate, early_patch_sizes=early_patch_sizes)
    fusion.load_trained_state(
        payload,
        backbone_sha256=backbone_sha256,
        train_manifest_sha256=train_manifest_sha256,
    )
    if fusion.is_identity_initialized():
        raise ValueError("Trained-fusion arm has no learned memory residual")
    return fusion.to(device).eval(), file_sha256(checkpoint)
