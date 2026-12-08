"""Run and score frozen-prompt video propagation with SAM 2.1 or Lean-SAM2.

Inference consumes image-only video JSONL and externally frozen prompts.
Scoring is a separate command and requires an annotation-bearing manifest.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
from itertools import chain, repeat
import json
import platform
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from modeling.device import resolve_device
from modeling.inference.lean_encoder import use_dense_propagation_encoder
from modeling.inference.lean_fusion_checkpoint import get_fusion
from modeling.inference.memory_fusion_runtime import route_memory_feature_fusion
from modeling.inference.temporal_edge_runtime import route_temporal_edge_memory
from modeling.memory.meganet import (
    MEGANet, MEGANET_REVISION, implementation_sha256 as meganet_sha256,
)
from modeling.memory.temporal_edge_memory import (
    TemporalEdgeMemory, implementation_sha256 as temporal_edge_sha256,
)
from modeling.inference import prompt_anchor_runtime
from datasets.video import load_manifest, stage_frames
from modeling.memory import spatial_rope_mps
from modeling.memory.memory_feature_fusion import (
    implementation_sha256 as fusion_implementation_sha256,
)
from modeling.prompts.manifest import load_frozen_prompts
from modeling.prompts.replay import (
    file_sha256,
    initialize_frozen_lean_prompt,
    load_frozen_prompt_mask,
)


RUN_FORMAT = "adeseg_lean_video_v2"
LEGACY_LEAN_RUN_FORMAT = "adeseg_lean_video_v1"
SCORE_FORMAT = "adeseg_lean_video_scores_v1"

# Saved native-only inference receipts predate the standalone runner.
LEGACY_NATIVE_RUN_FORMAT = "adeseg_raw_rmfa_video_v1"
DRIVE_ANCHOR = ("My Drive", "AdeSEG", "outputs", "experiment")

def _digest(value, label):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"Invalid {label} SHA256")
    return value


def _json(path):
    value = json.loads(Path(path).read_text("utf8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _source_timeline_sha256(frames):
    rows = [(frame.frame_index, file_sha256(frame.image_path)) for frame in frames]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf8")).hexdigest()


def _require_drive_output(path):
    path = Path(path).expanduser().resolve()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite output: {path}")
    if not path.parent.is_dir() or not any(
            tuple(path.parts[i:i + len(DRIVE_ANCHOR)]) == DRIVE_ANCHOR
            for i in range(max(0, len(path.parts) - len(DRIVE_ANCHOR) + 1))):
        raise ValueError("Output must be a new directory under Drive experiment outputs")
    return path


@contextmanager
def _use_unsuppressed_decoder_masks(predictor, *, encoding_only=False):
    """Test raw masks in memory with optional raw predictions."""
    if not predictor.pred_obj_scores or "_forward_sam_heads" in vars(predictor):
        raise RuntimeError("Expected unmodified Lean SAM2 object-presence heads")
    native_forward = predictor._forward_sam_heads
    native_encode = predictor._encode_memory_in_output if encoding_only else None
    native_mask = raw_mask = None

    def forward(*args, **kwargs):
        nonlocal native_mask, raw_mask
        raw_masks = None

        def observe(_decoder, _inputs, output):
            nonlocal raw_masks
            raw_masks = output[0]

        hook = predictor.sam_mask_decoder.register_forward_hook(observe)
        try:
            outputs = native_forward(*args, **kwargs)
        finally:
            hook.remove()
        if raw_masks is None or raw_masks.shape != outputs[0].shape:
            raise RuntimeError("Raw decoder masks do not align with native masks")
        low = raw_masks.float()
        high = F.interpolate(low, size=outputs[1].shape[-2:], mode="bilinear",
                             align_corners=False)
        batch = torch.arange(low.shape[0], device=low.device)
        best = outputs[2].argmax(dim=1)
        if encoding_only:
            # Keep the native decoder output for scoring, and substitute only the
            # corresponding raw mask at the memory-encoding boundary.
            native_mask = outputs[4]
            raw_mask = high[batch, best, None]
            return outputs
        return (low, high, outputs[2], low[batch, best, None],
                high[batch, best, None], *outputs[5:])

    def encode(features, sizes, points, run_encoder, mask, object_logits, output):
        nonlocal native_mask, raw_mask
        if mask is native_mask:
            mask = raw_mask
        native_mask = raw_mask = None
        return native_encode(features, sizes, points, run_encoder, mask,
                             object_logits, output)

    if encoding_only:
        if "_encode_memory_in_output" in vars(predictor):
            raise RuntimeError("Expected an unmodified Lean SAM2 memory write")
        predictor._encode_memory_in_output = encode
    predictor._forward_sam_heads = forward
    try:
        yield
    finally:
        del predictor._forward_sam_heads
        if encoding_only:
            del predictor._encode_memory_in_output


@contextmanager
def _gate_memory_area_jumps(predictor, *, skip_empty, max_ratio=None):
    """Apply the enabled memory-write checks to propagated masks."""
    name = "_encode_memory_in_output"
    if name in vars(predictor):
        raise RuntimeError("A pre-memory writer is already installed")
    native = predictor._encode_memory_in_output
    skipped = []
    previous_area = None

    def encode(features, sizes, points, run_encoder, mask, object_logits, output):
        nonlocal previous_area
        if run_encoder and points is None:
            area = float((mask > 0).float().mean().item())
            jump = (area > 0 and max_ratio is not None and previous_area is not None
                    and area < previous_area
                    and area < max_ratio * previous_area)
            if (skip_empty and area == 0) or jump:
                run_encoder = False
                skipped.append({
                    "reason": "area_drop" if jump else "empty_mask",
                    "area": area,
                    "previous_area": previous_area,
                })
            # Keep the last accepted non-empty write as the reference. A
            # rejected abrupt drop must not lower the baseline for the next
            # frame and allow a cascade of corrupted memory writes.
            if area > 0 and run_encoder:
                previous_area = area
        return native(features, sizes, points, run_encoder, mask, object_logits, output)

    setattr(predictor, name, encode)
    try:
        yield skipped
    finally:
        delattr(predictor, name)


@contextmanager
def _use_causal_pointer_prefix(predictor):
    name = "_prepare_memory_conditioned_features"
    prepare = getattr(predictor, name, None)
    if name in vars(predictor) or not callable(prepare):
        raise RuntimeError("Causal pointer positions require the pinned SAM2 memory API")

    def prepare_prefix(*, frame_idx, num_frames, track_in_reverse, **kwargs):
        if track_in_reverse or not 0 <= frame_idx < num_frames:
            raise RuntimeError("Expected forward memory attention on the staged timeline")
        # SAM2 uses num_frames to scale pointer positions. Match the prefix
        # seen at this step in streaming inference and rollout training.
        return prepare(frame_idx=frame_idx, num_frames=frame_idx + 1,
                       track_in_reverse=track_in_reverse, **kwargs)

    setattr(predictor, name, prepare_prefix)
    try:
        yield
    finally:
        delattr(predictor, name)


def infer_sequence(predictor, frames, prompt, folder, fusion, *,
                   memory_context_factory=None, preserve_source_timeline=False,
                   initialization_mode="mask_reprompt", unsuppressed_memory_masks=False,
                   raw_memory_encoding_only=False,
                   indexed_spatial_rope=False,
                   dense_propagation_encoder=False,
                   causal_pointer_prefix=False,
                   gate_empty_memory_writes=False,
                   gate_memory_area_jumps=False,
                   viewport=None):
    """Apply one frozen prompt and write masks from a single forward trajectory."""
    if raw_memory_encoding_only and unsuppressed_memory_masks:
        raise ValueError("Choose one raw decoder mask mode")
    if memory_context_factory is None and fusion is not None:
        memory_context_factory = (route_temporal_edge_memory
                                  if isinstance(fusion, TemporalEdgeMemory)
                                  else route_memory_feature_fusion)
    automatic_tamp_anchors = initialization_mode == "direct_prompt"
    if automatic_tamp_anchors:
        prompt_anchor_runtime.validate_automatic_anchor_prompt(initialization_mode, prompt)
    frame_positions = {frame.frame_index: i for i, frame in enumerate(frames)}
    start = frame_positions[prompt["frame_index"]]
    available_source = prompt.get("available_frame_index", prompt["frame_index"])
    if (type(available_source) is not int or available_source not in frame_positions
            or available_source < prompt["frame_index"]):
        raise ValueError("Frozen prompt availability is outside the source timeline")
    staged_frames = frames if preserve_source_timeline else frames[start:]
    local_prompt = start if preserve_source_timeline else 0
    source_prompt = frames[start].frame_index
    expected_index = local_prompt
    (folder / "native").mkdir(parents=True, exist_ok=False)
    rows = []
    initialization_prediction = None
    rotary_reads = []
    with tempfile.TemporaryDirectory(prefix="adeseg_lean_video_") as temp_dir:
        initialization_prompt = prompt
        frame_dir = Path(temp_dir)
        if viewport is None:
            stage_frames(staged_frames, frame_dir)
        else:
            if initialization_mode != "mask_reprompt":
                raise ValueError("A viewport requires a frozen mask prompt")
            x0, y0, x1, y1 = viewport
            with Image.open(frames[start].image_path) as image:
                full_width, full_height = image.size
            if not (0 <= x0 < x1 <= full_width and 0 <= y0 < y1 <= full_height):
                raise ValueError("Viewport is outside the source image")
            frame_dir = Path(temp_dir) / "frames"
            frame_dir.mkdir()
            for i, frame in enumerate(staged_frames):
                with Image.open(frame.image_path) as image:
                    if image.size != (full_width, full_height):
                        raise ValueError("Source dimensions changed within the viewport sequence")
                    image.convert("RGB").crop(viewport).save(
                        frame_dir / f"{i:06d}.jpg", format="PNG")
            mask = load_frozen_prompt_mask(
                prompt, {"video_height": full_height, "video_width": full_width})
            cropped_mask = mask[y0:y1, x0:x1]
            if mask.sum().item() != cropped_mask.sum().item():
                raise ValueError("Frozen prompt has foreground outside the viewport")
            cropped_path = Path(temp_dir) / "prompt.png"
            Image.fromarray(cropped_mask.numpy().astype(np.uint8) * 255).save(cropped_path)
            initialization_prompt = dict(prompt, resolved_mask=str(cropped_path))
        state = predictor.init_state(
            video_path=str(frame_dir),
            offload_video_to_cpu=True, offload_state_to_cpu=False)
        try:
            initialize_frozen_lean_prompt(
                predictor, state, initialization_prompt, frame_idx=local_prompt,
                initialization_mode=initialization_mode)
            with torch.inference_mode(), ExitStack() as stack:
                if causal_pointer_prefix:
                    stack.enter_context(_use_causal_pointer_prefix(predictor))
                if dense_propagation_encoder:
                    dense_encoder_calls = stack.enter_context(
                        use_dense_propagation_encoder(predictor))
                if automatic_tamp_anchors:
                    automatic_mask = load_frozen_prompt_mask(initialization_prompt, state)
                    stack.enter_context(prompt_anchor_runtime.route_prompt_mask_anchor(
                        predictor, state=state, prompt_frame=local_prompt,
                        prompt_mask=automatic_mask))
                if unsuppressed_memory_masks or raw_memory_encoding_only:
                    stack.enter_context(_use_unsuppressed_decoder_masks(
                        predictor, encoding_only=raw_memory_encoding_only))
                if indexed_spatial_rope:
                    stack.enter_context(spatial_rope_mps.indexed_spatial_rope_mps(
                        predictor, rotary_reads))
                if memory_context_factory is not None:
                    stack.enter_context(memory_context_factory(predictor, fusion))
                if gate_empty_memory_writes or gate_memory_area_jumps:
                    skipped_writes = stack.enter_context(_gate_memory_area_jumps(
                        predictor, skip_empty=gate_empty_memory_writes,
                        max_ratio=0.5 if gate_memory_area_jumps else None))
                for index, object_ids, logits in predictor.propagate_in_video(
                        state, start_frame_idx=local_prompt, reverse=False):
                    if (type(index) is not int or not 0 <= index < len(staged_frames)
                            or list(object_ids) != [1]):
                        raise RuntimeError("Unexpected object ID or frame index")
                    hw = (int(state["video_height"]), int(state["video_width"]))
                    if tuple(logits.shape) != (1, 1, *hw):
                        raise RuntimeError("Invalid native video output logits")
                    source_frame = staged_frames[index]
                    source_index = source_frame.frame_index
                    if index != expected_index:
                        raise RuntimeError("Missing, duplicate, or reordered video frame")
                    expected_index += 1
                    array = logits[0, 0].detach().float().cpu().numpy()
                    if not np.isfinite(array).all():
                        raise FloatingPointError("Nonfinite native output")
                    if source_index < available_source:
                        continue
                    path = folder / "native" / f"{source_index:06d}.png"
                    mask = (array > 0).astype(np.uint8) * 255
                    if viewport is not None:
                        full_mask = np.zeros((full_height, full_width), dtype=np.uint8)
                        full_mask[y0:y1, x0:x1] = mask
                        mask = full_mask
                    with path.open("xb") as stream:
                        Image.fromarray(mask).save(stream, format="PNG")
                    row = {
                        "frame_index": source_index,
                        "image_sha256": file_sha256(source_frame.image_path),
                        "native_file": path.name,
                        "native_sha256": file_sha256(path),
                        # Keep the first-collapse signal in the receipt so a
                        # failed trajectory can be diagnosed without replay.
                        "logit_min": float(array.min()),
                        "logit_max": float(array.max()),
                        "logit_mean": float(array.mean()),
                        "predicted_present": bool(mask.any()),
                        "predicted_pixels": int((mask > 0).sum()),
                    }
                    if index == local_prompt:
                        initialization_prediction = row
                    else:
                        rows.append(row)
            anchor_status = (prompt_anchor_runtime.anchor_status(predictor, state)
                             if automatic_tamp_anchors else None)
        finally:
            predictor.reset_state(state)
    if expected_index != len(staged_frames):
        raise RuntimeError("Incomplete initialization or propagation trajectory")
    if indexed_spatial_rope and len(rotary_reads) != len(staged_frames) - local_prompt - 1:
        raise RuntimeError("Incomplete indexed spatial RoPE coverage")
    return {
        "status": "completed",
        "total_source_frames": len(frames),
        "prompt_frame_index": source_prompt,
        "available_frame_index": available_source,
        "prompt_mask_sha256": prompt["mask_sha256"],
        "prompt_image_sha256": prompt["image_sha256"],
        "prompt_origin": prompt["prompt_origin"],
        "initialization_prediction": initialization_prediction,
        "predicted_frame_count": len(rows),
        "predictions": rows,
        **({"viewport_xyxy": list(viewport)} if viewport is not None else {}),
        **({"dense_propagation_encoder_calls": len(dense_encoder_calls)}
           if dense_propagation_encoder else {}),
        **({"skipped_memory_writes": skipped_writes}
           if gate_empty_memory_writes or gate_memory_area_jumps else {}),
        **({"automatic_tamp_anchor_status": anchor_status} if automatic_tamp_anchors else {}),
        **({"indexed_spatial_rope_reads": rotary_reads} if indexed_spatial_rope else {}),
    }


def load_oracle_prompts(path, videos):
    """Authenticate the separate frozen oracle prompts used by these studies."""
    prompts = _json(path)
    if set(prompts) != set(videos):
        raise ValueError("Oracle prompt population differs from the inference cohort")
    for name, frames in videos.items():
        prompt = prompts[name]
        if (not isinstance(prompt, dict) or type(prompt.get("frame_index")) is not int
                or prompt.get("prompt_origin") != "oracle_gt_initial_mask"):
            raise ValueError(f"Invalid frozen oracle prompt: {name}")
        frame = next((f for f in frames if f.frame_index == prompt["frame_index"]), None)
        if not isinstance(prompt.get("resolved_mask"), str):
            raise ValueError(f"Missing frozen oracle prompt path: {name}")
        mask_path = Path(prompt["resolved_mask"])
        image_digest = _digest(prompt.get("image_sha256"), "image")
        mask_digest = _digest(prompt.get("mask_sha256"), "mask")
        if frame is None or not mask_path.is_absolute():
            raise ValueError(f"Invalid frozen oracle prompt frame or path: {name}")
        if (file_sha256(frame.image_path) != image_digest
                or file_sha256(mask_path) != mask_digest):
            raise ValueError(f"Frozen oracle prompt checksum mismatch: {name}")
    return prompts


def run_inference(*, image_manifest, split, prompt_manifest, backbone,
                  backbone_sha256, fusion_checkpoint, fusion_sha256,
                  fusion_train_manifest_sha256, output, device="auto",
                  oracle_prompts=False, direct_prompts=False,
                  automatic_mask_reprompt=False,
                  unsuppressed_memory_masks=False,
                  raw_memory_encoding_only=False,
                  indexed_spatial_rope=False,
                  dense_propagation_encoder=False,
                  causal_pointer_prefix=True,
                  gate_empty_memory_writes=False,
                  gate_memory_area_jumps=False,
                  sequence_viewports=None,
                  allow_missing_prompts=False,
                  lean_checkout=None,
                  backend="lean",
                  allow_temporary_output=False,
                  _predictor_factory=None, _fusion_context_factory=None):
    """Inference stage; never accepts or opens target labels."""
    image_manifest = Path(image_manifest).resolve(strict=True)
    prompt_manifest = Path(prompt_manifest).resolve(strict=True)
    backbone = Path(backbone).resolve(strict=True)
    native_only = fusion_checkpoint is None
    if backend not in ("lean", "sam2"):
        raise ValueError("Expected the Lean-SAM2 or original SAM 2.1 backend")
    if backend == "sam2" and (
            not native_only or direct_prompts or indexed_spatial_rope
            or dense_propagation_encoder or lean_checkout is not None
            or unsuppressed_memory_masks or raw_memory_encoding_only
            or gate_empty_memory_writes or gate_memory_area_jumps
            or _predictor_factory is not None or _fusion_context_factory is not None):
        raise ValueError("Original SAM 2.1 requires native frozen-mask propagation")
    if native_only:
        if fusion_sha256 is not None or fusion_train_manifest_sha256 is not None:
            raise ValueError("Native propagation must not receive fusion provenance")
    else:
        fusion_checkpoint = Path(fusion_checkpoint).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if not allow_temporary_output:
        output = _require_drive_output(output)
    elif output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if split not in ("dev", "test"):
        raise ValueError("Video evaluation requires the DEV or TEST split")
    if raw_memory_encoding_only and unsuppressed_memory_masks:
        raise ValueError("Choose one raw decoder mask mode")
    if sum((oracle_prompts, direct_prompts, automatic_mask_reprompt)) > 1:
        raise ValueError("Choose one prompt mode")
    preserve_source_timeline = (
        backend == "sam2" or causal_pointer_prefix
        or oracle_prompts or direct_prompts or automatic_mask_reprompt)
    backbone_sha256 = _digest(backbone_sha256, "backbone")
    if file_sha256(backbone) != backbone_sha256:
        raise ValueError("Backbone checkpoint SHA256 mismatch")
    if _predictor_factory is None:
        from scripts.run_author_baseline import build_author_predictor, source_identity
        repo, revision = source_identity(backend, lean_checkout)

        def predictor_factory():
            args = SimpleNamespace(method=backend, checkpoint=backbone, device=device)
            if backend == "sam2":
                from modeling.backbones._external_sam2 import external_sam2

                with external_sam2(repo):
                    return build_author_predictor(args, repo)
            return build_author_predictor(args, repo)
    else:
        revision = "cpu_fake_test"
        predictor_factory = _predictor_factory
    initialization_mode = "direct_prompt" if direct_prompts else "mask_reprompt"
    sequence_viewports = sequence_viewports or {}
    device = resolve_device(device)
    if indexed_spatial_rope and device != "mps":
        raise ValueError("This indexed spatial RoPE replay requires an MPS device")
    fusion, verified_fusion_sha = get_fusion(
        "native" if native_only else "fusion", fusion_checkpoint, fusion_sha256,
        backbone_sha256, fusion_train_manifest_sha256, device,
        initialization_mode=initialization_mode,
        lean_source_revision=revision,
        indexed_spatial_rope=indexed_spatial_rope,
        propagation_image_encoder="dense_hiera" if dense_propagation_encoder else "native_lean",
        causal_pointer_prefix=causal_pointer_prefix)
    if verified_fusion_sha != fusion_sha256:
        raise RuntimeError("Memory-fusion checkpoint identity changed")
    if isinstance(fusion, MEGANet):
        if (oracle_prompts or unsuppressed_memory_masks or raw_memory_encoding_only
                or gate_empty_memory_writes or gate_memory_area_jumps
                or sequence_viewports or _fusion_context_factory is not None):
            raise ValueError("MEGANet requires automatic initialization and native memory writes")
        fusion_metadata = {
            "fusion_method": "meganet",
            "fusion_implementation_sha256": meganet_sha256(),
            "meganet_source_revision": MEGANET_REVISION,
        }
    elif isinstance(fusion, TemporalEdgeMemory):
        fusion_metadata = {"fusion_method": "temporal_edge_memory",
                           "fusion_implementation_sha256": temporal_edge_sha256()}
    else:
        fusion_metadata = {"fusion_implementation_sha256": (
            None if native_only else fusion_implementation_sha256())}
    videos = load_manifest(
        image_manifest, split, require_contiguous=True, require_jpeg=True,
        safe_output_ids=True, require_masks=False)
    prompts = (load_oracle_prompts(prompt_manifest, videos)
               if oracle_prompts else load_frozen_prompts(
                   prompt_manifest, videos, allow_empty=allow_missing_prompts,
                   validate_direct_metadata=not automatic_mask_reprompt))
    if sequence_viewports and (not automatic_mask_reprompt
                               or set(sequence_viewports) - prompts.keys()):
        raise ValueError("Viewports require automatic mask replay for existing prompt sequences")
    if direct_prompts and any("direct_prompt" not in p for p in prompts.values()):
        raise ValueError("Direct prompt modes require frozen box-free point metadata")
    output.mkdir(parents=True, exist_ok=False)
    sequences = {}
    for video_id, frames in sorted(videos.items()):
        timeline_sha256 = _source_timeline_sha256(frames)
        if video_id not in prompts:
            sequences[video_id] = {
                "status": "no_initialization", "predictions": [],
                "source_timeline_sha256": timeline_sha256,
            }
            continue
        predictor = predictor_factory().eval().requires_grad_(False)
        folder = output / "predictions" / video_id
        folder.mkdir(parents=True, exist_ok=False)
        try:
            # Keep one propagation trajectory for each sequence.
            print(f"START {split} {video_id} {len(frames)}", flush=True)
            sequences[video_id] = infer_sequence(
                predictor, frames, prompts[video_id], folder, fusion,
                memory_context_factory=_fusion_context_factory,
                preserve_source_timeline=preserve_source_timeline,
                initialization_mode=initialization_mode,
                unsuppressed_memory_masks=unsuppressed_memory_masks,
                raw_memory_encoding_only=raw_memory_encoding_only,
                indexed_spatial_rope=indexed_spatial_rope,
                dense_propagation_encoder=dense_propagation_encoder,
                causal_pointer_prefix=causal_pointer_prefix,
                gate_empty_memory_writes=gate_empty_memory_writes,
                gate_memory_area_jumps=gate_memory_area_jumps,
                viewport=sequence_viewports.get(video_id))
            sequences[video_id]["source_timeline_sha256"] = timeline_sha256
            print(f"SAVED {split} {video_id} {sequences[video_id]['predicted_frame_count']}",
                  flush=True)
        finally:
            del predictor
            if device == "mps":
                torch.mps.empty_cache()
    record = {
        "format": RUN_FORMAT,
        "protocol": "one_frozen_mask_then_forward_propagation_v1",
        "split": split,
        "evaluation_role": "frozen_checkpoint_video_evaluation",
        "label_id": 1,
        "image_manifest_sha256": file_sha256(image_manifest),
        "prompt_manifest_sha256": file_sha256(prompt_manifest),
        "backbone_sha256": backbone_sha256,
        "propagation_backend": backend,
        **({"sam2_source_revision": revision} if backend == "sam2"
           else {"lean_source_revision": revision}),
        "fusion_checkpoint_sha256": fusion_sha256,
        "fusion_train_manifest_sha256": fusion_train_manifest_sha256,
        **fusion_metadata,
        "runner_sha256": file_sha256(Path(__file__).resolve()),
        "device": device,
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "trajectory": (("single_native_tamp_run" if direct_prompts else "single_native_run")
                       if native_only else "single_tamp_memory_fusion_run" if direct_prompts
                       else "single_native_memory_fusion_run"),
        "preserve_source_timeline": preserve_source_timeline,
        "initialization_mode": initialization_mode,
        "automatic_tamp_anchor_source": (
            "frozen_automatic_mask" if direct_prompts else None),
        "propagation_mask_source": (
            "unsuppressed_decoder" if unsuppressed_memory_masks else "native_sam2"),
        "propagation_memory_mask_source": (
            "unsuppressed_decoder" if unsuppressed_memory_masks or raw_memory_encoding_only
            else "native_sam2"),
        "prediction_arms": ["native" if native_only else "fusion"],
        "mask_rule": "logits > 0",
        "prompt_schedule": "initialization_only",
        "fgpi_propagation_prompt_schedule": "off",
        "propagation_image_encoder": (
            "dense_hiera" if backend == "sam2" or dense_propagation_encoder else "native_lean"),
        "object_pointer_timeline": "observed_prefix" if causal_pointer_prefix else "full_clip",
        **({"gate_empty_memory_writes": True} if gate_empty_memory_writes else {}),
        **({"gate_memory_area_jumps": 0.5} if gate_memory_area_jumps else {}),
        "labels_read_during_inference": False,
        "sequences": sequences,
    }
    if direct_prompts:
        record["automatic_tamp_anchor_sha256"] = file_sha256(Path(prompt_anchor_runtime.__file__))
    if indexed_spatial_rope:
        record["indexed_spatial_rope"] = {
            "implementation_sha256": file_sha256(Path(spatial_rope_mps.__file__)),
            "read_count": sum(len(seq.get("indexed_spatial_rope_reads", ()))
                              for seq in sequences.values()),
        }
    (output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n", "utf8")
    return record


def score_run(run_root, labeled_manifest, output, *, davis_indexed=False,
              include_unprompted=False,
              allow_temporary_output=False):
    """Scoring stage; only this command opens ground-truth masks."""
    run_root = Path(run_root).resolve(strict=True)
    labeled_manifest = Path(labeled_manifest).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if not allow_temporary_output:
        output = _require_drive_output(output)
    elif output.exists() or output.is_symlink():
        raise FileExistsError(output)
    receipt = _json(run_root / "receipt.json")
    if (receipt.get("format") not in (RUN_FORMAT, LEGACY_LEAN_RUN_FORMAT, LEGACY_NATIVE_RUN_FORMAT)
            or receipt.get("labels_read_during_inference") is not False
            or receipt.get("mask_rule") != "logits > 0"):
        raise ValueError("Unsupported or label-contaminated inference receipt")
    if receipt.get("prediction_arms") not in (["native"], ["fusion"]):
        raise ValueError("Unexpected prediction arms")
    videos = load_manifest(
        labeled_manifest, receipt["split"], require_contiguous=True,
        require_jpeg=True, safe_output_ids=True, require_masks=True)
    if set(videos) != set(receipt.get("sequences", {})):
        raise ValueError("Labeled manifest video population differs from inference")
    from datasets.io import load_label_mask, load_semantic_mask
    from modeling.evaluation.segmentation_metrics import calculate_scores

    per_sequence = {}
    frame_scores = []
    all_present = []
    all_present_iou = []
    all_empty_alarms = 0
    total_empty = total_present = total_frames = skipped_void_frames = 0
    for name, frames in sorted(videos.items()):
        timeline_start = len(frame_scores)
        sequence = receipt["sequences"][name]
        if ("source_timeline_sha256" in sequence
                and sequence["source_timeline_sha256"] != _source_timeline_sha256(frames)):
            raise ValueError(f"Labeled video timeline differs from inference source: {name}")
        available_index = None
        initial = None
        if sequence["status"] == "no_initialization":
            if sequence.get("predictions"):
                raise ValueError("Sequence without frozen prompt contains predictions")
            if not include_unprompted:
                per_sequence[name] = {"status": "no_initialization", "frames": 0}
                continue
            expected_frames, rows = frames, repeat(None, len(frames))
        else:
            if sequence.get("status") != "completed":
                raise ValueError(f"Invalid inference status: {name}")
            if len(frames) != sequence.get("total_source_frames"):
                raise ValueError(f"Labeled sequence frame count differs from inference: {name}")
            prompt_ids = [f.frame_index for f in frames]
            prompt_index = sequence.get("prompt_frame_index")
            if prompt_index not in prompt_ids:
                raise ValueError(f"Prompt frame is absent from labeled manifest: {name}")
            prompt_pos = prompt_ids.index(prompt_index)
            available_index = sequence.get("available_frame_index", prompt_index)
            if (type(available_index) is not int or available_index not in prompt_ids
                    or available_index < prompt_index):
                raise ValueError(f"Prompt availability is absent or precedes the prompt: {name}")
            if file_sha256(frames[prompt_pos].image_path) != sequence.get("prompt_image_sha256"):
                raise ValueError(f"Prompt image differs from inference source: {name}")
            causal_output = receipt["format"] == RUN_FORMAT
            first_output = (max(prompt_pos + 1, prompt_ids.index(available_index))
                            if causal_output else prompt_pos + 1)
            expected_frames = frames[first_output:]
            rows = sequence.get("predictions")
            if (not isinstance(rows, list) or len(rows) != len(expected_frames)
                    or sequence.get("predicted_frame_count") != len(expected_frames)
                    or not all(isinstance(row, dict) for row in rows)):
                raise ValueError(f"Prediction coverage mismatch: {name}")
            initial = sequence.get("initialization_prediction")
            if (initial is not None and (not isinstance(initial, dict)
                    or (causal_output and prompt_index < available_index))):
                raise ValueError(f"Invalid initialization prediction: {name}")
            if include_unprompted:
                expected_frames, rows = frames, chain(
                    repeat(None, prompt_pos), (initial,),
                    repeat(None, first_output - prompt_pos - 1), rows)
        present = []
        present_iou = []
        empty_alarms = 0
        empty_count = 0
        for frame, row in zip(expected_frames, rows):
            if row is not None and row.get("frame_index") != frame.frame_index:
                raise ValueError(f"Prediction source-frame order mismatch: {name}")
            if row is not None and file_sha256(frame.image_path) != row.get("image_sha256"):
                raise ValueError(f"Labeled image differs from inference source: {name}:{frame.frame_index}")
            prediction = None
            if row is not None:
                if not isinstance(row.get("native_file"), str):
                    raise ValueError("Prediction path must be a relative filename")
                relative = Path(row["native_file"])
                if (len(relative.parts) != 1
                        or relative.name != f"{frame.frame_index:06d}.png"
                        or relative.is_absolute() or ".." in relative.parts):
                    raise ValueError("Unsafe or misaligned prediction path")
                expected_parent = (run_root / "predictions" / name / "native").resolve()
                path = expected_parent / relative
                if (path.parent != expected_parent or path.is_symlink() or not path.is_file()
                        or file_sha256(path) != row.get("native_sha256")):
                    raise ValueError(f"Prediction file hash/path mismatch: {path}")
                with Image.open(path) as image:
                    prediction = np.asarray(image.convert("L"))
                if prediction.ndim != 2 or not np.isin(prediction, (0, 255)).all():
                    raise ValueError("Prediction mask must be binary 0/255 PNG")
                prediction = prediction > 0
            if davis_indexed:
                labels = load_semantic_mask(frame.mask_path)
                target = labels == receipt["label_id"]
            else:
                target = load_label_mask(frame.mask_path, [receipt["label_id"]]) == receipt["label_id"]
            if prediction is None:
                prediction = np.zeros_like(target, dtype=bool)
            elif prediction.shape != target.shape:
                raise ValueError(f"Prediction/target geometry mismatch: {name}:{frame.frame_index}")
            if davis_indexed:
                valid = labels != 255
                if not valid.any():
                    skipped_void_frames += 1
                    continue
                target = target[valid]
                prediction = prediction[valid]
            gt_present = bool(target.any())
            row_result = {
                "sequence": name, "frame_index": frame.frame_index,
                "gt_present": gt_present,
            }
            if include_unprompted:
                hidden = available_index is not None and frame.frame_index < available_index
                row_result["has_prediction"] = row is not None and not hidden
                if hidden and row is not None and row is initial:
                    anchor_scores = calculate_scores(prediction, target)
                    row_result["anchor_dice"] = float(anchor_scores["dice"])
                    row_result["anchor_iou"] = float(anchor_scores["iou"])
                if hidden:
                    prediction = np.zeros_like(target, dtype=bool)
            scores = calculate_scores(prediction, target)
            dice, iou = float(scores["dice"]), float(scores["iou"])
            foreground = bool(prediction.any())
            row_result["native_dice"] = dice
            row_result["native_iou"] = iou
            row_result["native_predicted_present"] = foreground
            if gt_present:
                present.append(dice)
                all_present.append(dice)
                present_iou.append(iou)
                all_present_iou.append(iou)
            else:
                empty_alarms += foreground
                all_empty_alarms += foreground
            frame_scores.append(row_result)
            total_frames += 1
            total_present += gt_present
            total_empty += not gt_present
            empty_count += not gt_present
        per_sequence[name] = {
            "status": "scored", "frames": len(present) + empty_count,
            "present_frames": len(present), "empty_frames": empty_count,
            "native_full_timeline_dice": float(np.mean(
                [row["native_dice"] for row in frame_scores[timeline_start:]]))
            if len(frame_scores) > timeline_start else None,
            "native_present_dice": float(np.mean(present)) if present else None,
            "native_present_iou": float(np.mean(present_iou)) if present_iou else None,
            "native_empty_false_alarms": empty_alarms,
        }
    scored = {name: row for name, row in per_sequence.items()
              if row.get("native_present_dice") is not None}
    result = {
        "format": SCORE_FORMAT,
        "run_receipt_sha256": file_sha256(run_root / "receipt.json"),
        "labeled_manifest_sha256": file_sha256(labeled_manifest),
        "split": receipt["split"],
        "target_policy": "davis_indexed_ignore_void" if davis_indexed else "strict_label_id",
        **({"all_timeline_frames": total_frames + skipped_void_frames,
            "scored_timeline_frames": total_frames} if include_unprompted else
           {"all_post_prompt_frames": total_frames + skipped_void_frames,
            "scored_post_prompt_frames": total_frames}),
        "skipped_all_void_frames": skipped_void_frames,
        "present_frames": total_present,
        "empty_frames": total_empty,
        "per_sequence": per_sequence,
        "per_frame": frame_scores,
    }
    result["native_present_frame_weighted_dice"] = (
        float(np.mean(all_present)) if all_present else None)
    result["native_equal_sequence_present_dice"] = (
        float(np.mean([row["native_present_dice"] for row in scored.values()]))
        if scored else None)
    result["native_present_frame_weighted_iou"] = (
        float(np.mean(all_present_iou)) if all_present_iou else None)
    result["native_equal_sequence_present_iou"] = (
        float(np.mean([row["native_present_iou"] for row in scored.values()]))
        if scored else None)
    result["native_empty_false_alarms"] = all_empty_alarms
    if include_unprompted:
        result["native_full_timeline_dice"] = (
            float(np.mean([row["native_dice"] for row in frame_scores]))
            if frame_scores else None)
        full_sequence_dice = [row["native_full_timeline_dice"] for row in per_sequence.values()
                              if row.get("native_full_timeline_dice") is not None]
        result["native_equal_sequence_full_timeline_dice"] = (
            float(np.mean(full_sequence_dice)) if full_sequence_dice else None)
    output.mkdir(parents=True, exist_ok=False)
    (output / "scores.json").write_text(json.dumps(result, indent=2) + "\n", "utf8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("infer", help="Image-only inference; no labels")
    for name in ("image-manifest", "prompt-manifest", "backbone", "output"):
        infer.add_argument("--" + name, type=Path, required=True)
    infer.add_argument("--backbone-sha256", required=True)
    infer.add_argument("--fusion-checkpoint", type=Path)
    infer.add_argument("--fusion-sha256")
    infer.add_argument("--fusion-train-manifest-sha256")
    infer.add_argument("--backend", choices=("lean", "sam2"), default="lean",
                       help="Use Lean-SAM2 or the original Meta SAM 2.1 video predictor")
    infer.add_argument("--lean-checkout", type=Path,
                       help="Use an alternate clean checkout of the pinned Lean revision")
    infer.add_argument("--split", choices=("dev", "test"), required=True)
    infer.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    prompting = infer.add_mutually_exclusive_group()
    prompting.add_argument("--oracle-prompts", action="store_true",
                       help="Use the frozen oracle-mask JSON and the original source timeline")
    prompting.add_argument("--direct-prompts", action="store_true",
                       help="Replay frozen box-free points on the original source timeline")
    prompting.add_argument("--automatic-mask-reprompt", action="store_true",
                            help="Use the frozen detector-produced mask on the original source timeline")
    infer.add_argument("--allow-missing-prompts", action="store_true",
                       help="Record sequences without an admitted prompt as uninitialized")
    raw_masks = infer.add_mutually_exclusive_group()
    raw_masks.add_argument("--unsuppressed-memory-masks", action="store_true",
                       help="Use raw masks for propagation output and memory encoding")
    raw_masks.add_argument("--raw-memory-encoding-only", action="store_true",
                           help="Write raw decoder masks while emitting native predictions")
    infer.add_argument("--indexed-spatial-rope", action="store_true",
                       help="Use retained spatial grid coordinates in Lean's MPS cross-attention")
    infer.add_argument("--dense-propagation-encoder", action="store_true",
                       help="Encode all image windows with full Hiera during propagation")
    pointer_timeline = infer.add_mutually_exclusive_group()
    pointer_timeline.add_argument("--causal-pointer-prefix", action="store_true", default=True,
                                  help="Use observed-prefix pointer positions (default)")
    pointer_timeline.add_argument("--full-clip-pointer-timeline", action="store_false",
                                  dest="causal_pointer_prefix",
                                  help="Reproduce historical full-clip pointer normalization")
    score = sub.add_parser("score", help="Independent scoring; reads labels")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--labeled-manifest", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--davis-indexed", action="store_true",
                       help="Score the selected DAVIS object ID and ignore void pixels (255)")
    score.add_argument("--include-unprompted", action="store_true",
                       help="Score the full source timeline")
    args = parser.parse_args(argv)
    if args.command == "infer":
        result = run_inference(
            image_manifest=args.image_manifest, split=args.split,
            prompt_manifest=args.prompt_manifest, backbone=args.backbone,
            backbone_sha256=args.backbone_sha256,
            fusion_checkpoint=args.fusion_checkpoint, fusion_sha256=args.fusion_sha256,
            fusion_train_manifest_sha256=args.fusion_train_manifest_sha256,
            output=args.output, device=args.device, oracle_prompts=args.oracle_prompts,
            direct_prompts=args.direct_prompts,
            automatic_mask_reprompt=args.automatic_mask_reprompt,
            allow_missing_prompts=args.allow_missing_prompts,
            unsuppressed_memory_masks=args.unsuppressed_memory_masks,
            raw_memory_encoding_only=args.raw_memory_encoding_only,
            indexed_spatial_rope=args.indexed_spatial_rope,
            dense_propagation_encoder=args.dense_propagation_encoder,
            causal_pointer_prefix=args.causal_pointer_prefix,
            lean_checkout=args.lean_checkout, backend=args.backend)
        print(json.dumps({"output": str(args.output), "sequences": len(result["sequences"])}, indent=2))
    else:
        result = score_run(args.run, args.labeled_manifest, args.output,
                           davis_indexed=args.davis_indexed,
                           include_unprompted=args.include_unprompted)
        print(json.dumps({
            "output": str(args.output),
            **({"native_equal_sequence_full_timeline_dice":
                result["native_equal_sequence_full_timeline_dice"]}
               if args.include_unprompted else {}),
            "native_equal_sequence_present_dice": result["native_equal_sequence_present_dice"],
            "native_empty_false_alarms": result["native_empty_false_alarms"],
        }, indent=2))


if __name__ == "__main__":
    main()
