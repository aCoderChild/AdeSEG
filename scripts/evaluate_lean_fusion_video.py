"""Run and score Lean-SAM2 video propagation with trained memory fusion.

Inference consumes image-only video JSONL and externally frozen prompts.
Scoring is a separate command and requires an annotation-bearing manifest.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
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

from adeseg.device import resolve_device
from adeseg.inference.lean_memory_feature_fusion import route_memory_feature_fusion
from adeseg.inference import lean_prompt_anchor
from adeseg.inference import fgpi_recovery
from adeseg.inference import interactive_video
from adeseg.modules.fgpi import acquisition
from datasets.video import load_manifest, stage_frames
from modeling import lean_indexed_spatial_rope_mps
from modeling.lean_memory_feature_fusion import implementation_sha256 as fusion_implementation_sha256
from scripts.run_lean_memory_fusion_ablation import (
    file_sha256,
    get_fusion,
    initialize_frozen_lean_prompt,
    load_frozen_prompt_mask,
    load_frozen_prompts,
)


RUN_FORMAT = "adeseg_lean_video_v1"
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
def _use_dense_propagation_encoder(predictor):
    """Force Lean's exact full encoder for every propagation image."""
    name = "_select_windows_effsam2_aligned"
    encoder = getattr(predictor, "image_encoder", None)
    if (name in vars(predictor) or not callable(getattr(predictor, name, None))
            or not callable(getattr(encoder, "bypass_train_forward", None))):
        raise RuntimeError("Dense propagation requires the pinned Lean-SAM2 window encoder")
    encoded = []

    def select_all_windows(feat_hw_stage2, device):
        total = predictor._swr_total_windows(feat_hw_stage2)
        selected = torch.arange(total, device=device, dtype=torch.long)
        predictor.mem_info.update(mask_region=[], obj_scores=[], pt_sen_region=[],
                                  sel_win_id=selected)
        # Lean forwards sel_win_ids=None to Hiera when force_full_encoder is set.
        predictor.swr_selector.last_stats = {
            "total_windows": total, "num_selected": total, "force_full_encoder": True,
        }
        encoded.append(total)
        return selected

    setattr(predictor, name, select_all_windows)
    try:
        yield encoded
    finally:
        delattr(predictor, name)


def infer_interactive_sequence(predictor, frames, prompt, folder, fusion, *,
                               memory_context_factory, initialization_mode,
                               indexed_spatial_rope, fgpi_memory_head):
    """Replay one frame arrival at a time using the standard scoring receipt."""
    rotary_reads = []
    fgpi_writes = None

    @contextmanager
    def propagation_context(model, state):
        nonlocal fgpi_writes
        with ExitStack() as stack:
            if indexed_spatial_rope:
                stack.enter_context(lean_indexed_spatial_rope_mps.indexed_spatial_rope_mps(
                    model, rotary_reads))
            if memory_context_factory is not None:
                stack.enter_context(memory_context_factory(model, fusion))
            if fgpi_memory_head is not None:
                fgpi_writes = stack.enter_context(
                    fgpi_recovery.route_fgpi_memory(model, state, fgpi_memory_head))
            yield

    arrivals = interactive_video.run_interactive_sequence(
        frames, prompt, lambda: predictor, output_dir=folder,
        initialization_mode=initialization_mode, propagation_context=propagation_context)
    initial, *rows = [row for row in arrivals if row["status"] == "predicted"]
    if indexed_spatial_rope and len(rotary_reads) != len(rows):
        raise RuntimeError("Incomplete streaming indexed spatial RoPE coverage")
    if fgpi_writes is not None and fgpi_writes != list(range(
            initial["prefix_length"], len(arrivals))):
        raise RuntimeError("FGPI memory writes did not cover the streaming trajectory")
    return {
        "status": "completed",
        "total_source_frames": len(arrivals),
        "prompt_frame_index": prompt["frame_index"],
        "prompt_mask_sha256": prompt["mask_sha256"],
        "prompt_image_sha256": prompt["image_sha256"],
        "prompt_origin": prompt["prompt_origin"],
        "initialization_prediction": initial,
        "predicted_frame_count": len(rows),
        "predictions": rows,
        **({"indexed_spatial_rope_reads": rotary_reads} if indexed_spatial_rope else {}),
        **({"fgpi_memory_writes": len(fgpi_writes)} if fgpi_writes is not None else {}),
    }


def infer_sequence(predictor, frames, prompt, folder, fusion, *,
                   memory_context_factory=None, preserve_source_timeline=False,
                   initialization_mode="mask_reprompt", unsuppressed_memory_masks=False,
                   raw_memory_encoding_only=False,
                   indexed_spatial_rope=False,
                   dense_propagation_encoder=False,
                   viewport=None, recovery=None, fgpi_memory_head=None, interactive=False):
    """Write the propagated Lean-SAM2 masks."""
    if raw_memory_encoding_only and unsuppressed_memory_masks:
        raise ValueError("Choose one raw decoder mask mode")
    if memory_context_factory is None and fusion is not None:
        memory_context_factory = route_memory_feature_fusion
    if interactive:
        if (viewport is not None or recovery is not None or dense_propagation_encoder
                or raw_memory_encoding_only or unsuppressed_memory_masks):
            raise ValueError("Interactive replay supports native masks and the native encoder")
        return infer_interactive_sequence(
            predictor, frames, prompt, folder, fusion,
            memory_context_factory=memory_context_factory, initialization_mode=initialization_mode,
            indexed_spatial_rope=indexed_spatial_rope, fgpi_memory_head=fgpi_memory_head)
    automatic_tamp_anchors = initialization_mode == "direct_prompt"
    if automatic_tamp_anchors:
        lean_prompt_anchor.validate_automatic_anchor_prompt(initialization_mode, prompt)
    frame_positions = {frame.frame_index: i for i, frame in enumerate(frames)}
    start = frame_positions[prompt["frame_index"]]
    staged_frames = frames if preserve_source_timeline else frames[start:]
    local_prompt = start if preserve_source_timeline else 0
    source_prompt = frames[start].frame_index
    expected_source_frames = [frame.frame_index for frame in frames[start + 1:]]
    (folder / "native").mkdir(parents=True, exist_ok=False)
    rows = []
    initialization_prediction = None
    rotary_reads = []
    mask_recovery = None
    fgpi_writes = None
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
                if dense_propagation_encoder:
                    dense_encoder_calls = stack.enter_context(
                        _use_dense_propagation_encoder(predictor))
                if automatic_tamp_anchors:
                    automatic_mask = load_frozen_prompt_mask(initialization_prompt, state)
                    stack.enter_context(lean_prompt_anchor.route_prompt_mask_anchor(
                        predictor, state=state, prompt_frame=local_prompt,
                        prompt_mask=automatic_mask))
                if unsuppressed_memory_masks or raw_memory_encoding_only:
                    stack.enter_context(_use_unsuppressed_decoder_masks(
                        predictor, encoding_only=raw_memory_encoding_only))
                if indexed_spatial_rope:
                    stack.enter_context(lean_indexed_spatial_rope_mps.indexed_spatial_rope_mps(
                        predictor, rotary_reads))
                if recovery is not None:
                    mask_recovery = fgpi_recovery.FGPIRecovery(
                        predictor, *recovery, viewport=viewport)
                memory_context = (nullcontext() if memory_context_factory is None
                                  else memory_context_factory(predictor, fusion))
                with memory_context:
                    if mask_recovery is not None:
                        stack.enter_context(mask_recovery.before_memory_write(state, staged_frames))
                    if fgpi_memory_head is not None:
                        fgpi_writes = stack.enter_context(
                            fgpi_recovery.route_fgpi_memory(predictor, state, fgpi_memory_head))
                    for index, object_ids, logits in predictor.propagate_in_video(
                            state, start_frame_idx=local_prompt, reverse=False):
                        if (type(index) is not int or not 0 <= index < len(staged_frames)
                                or list(object_ids) != [1]):
                            raise RuntimeError("Unexpected Lean object ID or mask geometry")
                        hw = (int(state["video_height"]), int(state["video_width"]))
                        if (tuple(logits.shape) != (1, 1, *hw)
                                or not bool(torch.isfinite(logits).all().item())):
                            raise RuntimeError("Invalid native Lean output logits")
                        source_frame = staged_frames[index]
                        source_index = source_frame.frame_index
                        expected_index = local_prompt + len(rows) + (initialization_prediction is not None)
                        if index != expected_index:
                            raise RuntimeError("Missing, duplicate, or reordered video frame")
                        array = logits[0, 0].detach().float().cpu().numpy()
                        if not np.isfinite(array).all():
                            raise FloatingPointError("Nonfinite native output")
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
            anchor_status = (lean_prompt_anchor.anchor_status(predictor, state)
                             if automatic_tamp_anchors else None)
        finally:
            predictor.reset_state(state)
    if initialization_prediction is None or len(rows) != len(expected_source_frames):
        raise RuntimeError("Incomplete initialization or propagation trajectory")
    if indexed_spatial_rope and len(rotary_reads) != len(rows):
        raise RuntimeError("Incomplete indexed spatial RoPE coverage")
    if fgpi_writes is not None and fgpi_writes != list(range(local_prompt + 1, len(staged_frames))):
        raise RuntimeError("FGPI memory writes did not cover the propagation trajectory")
    return {
        "status": "completed",
        "total_source_frames": len(frames),
        "prompt_frame_index": source_prompt,
        "prompt_mask_sha256": prompt["mask_sha256"],
        "prompt_image_sha256": prompt["image_sha256"],
        "prompt_origin": prompt["prompt_origin"],
        "initialization_prediction": initialization_prediction,
        "predicted_frame_count": len(rows),
        "predictions": rows,
        **({"viewport_xyxy": list(viewport)} if viewport is not None else {}),
        **({"dense_propagation_encoder_calls": len(dense_encoder_calls)}
           if dense_propagation_encoder else {}),
        **({"automatic_tamp_anchor_status": anchor_status} if automatic_tamp_anchors else {}),
        **({"indexed_spatial_rope_reads": rotary_reads} if indexed_spatial_rope else {}),
        **({"fgpi_recovery_events": mask_recovery.events} if mask_recovery is not None else {}),
        **({"fgpi_memory_writes": len(fgpi_writes)} if fgpi_writes is not None else {}),
    }


def load_oracle_prompts(path, videos, *, defer_asset_checks=False):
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
        if not defer_asset_checks and (
                file_sha256(frame.image_path) != image_digest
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
                  sequence_viewports=None,
                  allow_missing_prompts=False,
                  fgpi_recovery_checkpoint=None,
                  fgpi_memory_checkpoint=None, lean_checkout=None, interactive=False,
                  _allow_non_drive_output_for_tests=False,
                  _predictor_factory=None, _fusion_context_factory=None):
    """Inference stage; never accepts or opens target labels."""
    image_manifest = Path(image_manifest).resolve(strict=True)
    prompt_manifest = Path(prompt_manifest).resolve(strict=True)
    backbone = Path(backbone).resolve(strict=True)
    native_only = fusion_checkpoint is None
    if native_only:
        if fusion_sha256 is not None or fusion_train_manifest_sha256 is not None:
            raise ValueError("Native propagation must not receive fusion provenance")
    else:
        fusion_checkpoint = Path(fusion_checkpoint).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if not _allow_non_drive_output_for_tests:
        output = _require_drive_output(output)
    elif output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if split not in ("dev", "test"):
        raise ValueError("Only DEV/TEST evaluation is permitted")
    if raw_memory_encoding_only and unsuppressed_memory_masks:
        raise ValueError("Choose one raw decoder mask mode")
    if fgpi_memory_checkpoint is not None and (
            fgpi_recovery_checkpoint is not None or not native_only
            or unsuppressed_memory_masks or raw_memory_encoding_only):
        raise ValueError("FGPI memory requires a single memory-write intervention")
    if sum((oracle_prompts, direct_prompts, automatic_mask_reprompt)) > 1:
        raise ValueError("Choose one prompt mode")
    preserve_source_timeline = interactive or oracle_prompts or direct_prompts or automatic_mask_reprompt
    backbone_sha256 = _digest(backbone_sha256, "backbone")
    if file_sha256(backbone) != backbone_sha256:
        raise ValueError("Backbone checkpoint SHA256 mismatch")
    if _predictor_factory is None:
        from scripts.run_author_baseline import build_author_predictor, source_identity
        repo, revision = (source_identity("lean") if lean_checkout is None
                          else source_identity("lean", lean_checkout))
        predictor_factory = lambda: build_author_predictor(
            SimpleNamespace(method="lean", checkpoint=backbone, device=device), repo)
    else:
        revision = "cpu_fake_test"
        predictor_factory = _predictor_factory
    videos = load_manifest(
        image_manifest, split, require_contiguous=True, require_jpeg=True,
        safe_output_ids=True, require_masks=False)
    prompts = (load_oracle_prompts(prompt_manifest, videos, defer_asset_checks=interactive)
               if oracle_prompts else load_frozen_prompts(
                   prompt_manifest, videos, allow_empty=allow_missing_prompts,
                   defer_asset_checks=interactive))
    initialization_mode = "direct_prompt" if direct_prompts else "mask_reprompt"
    sequence_viewports = sequence_viewports or {}
    if sequence_viewports and (not automatic_mask_reprompt
                               or set(sequence_viewports) - prompts.keys()):
        raise ValueError("Viewports require automatic mask replay for existing prompt sequences")
    if (direct_prompts or automatic_mask_reprompt) and any(
            "direct_prompt" not in p for p in prompts.values()):
        raise ValueError("Direct prompt modes require frozen box-free FGPI metadata")
    device = resolve_device(device)
    if indexed_spatial_rope and device != "mps":
        raise ValueError("This indexed spatial RoPE replay requires an MPS device")
    fusion, verified_fusion_sha = get_fusion(
        "native" if native_only else "fusion", fusion_checkpoint, fusion_sha256, backbone_sha256,
        fusion_train_manifest_sha256, device, initialization_mode=initialization_mode)
    if verified_fusion_sha != fusion_sha256:
        raise RuntimeError("Memory-fusion checkpoint identity changed")
    recovery = recovery_metadata = None
    fgpi_memory_head = fgpi_memory_sha = None
    if fgpi_memory_checkpoint is not None:
        fgpi_memory_sha = file_sha256(fgpi_memory_checkpoint)
        fgpi_memory_head, _, _ = acquisition.load_acquisition_checkpoint(
            fgpi_memory_checkpoint, backbone_sha256=backbone_sha256,
            lean_source_revision=revision, device=device)
        if file_sha256(fgpi_memory_checkpoint) != fgpi_memory_sha:
            raise RuntimeError("FGPI memory checkpoint changed during load")
    if fgpi_recovery_checkpoint is not None:
        recovery_sha = file_sha256(fgpi_recovery_checkpoint)
        head, gate, _ = acquisition.load_acquisition_checkpoint(
            fgpi_recovery_checkpoint, backbone_sha256=backbone_sha256,
            lean_source_revision=revision, device=device)
        recovery = (head, gate)
        recovery_metadata = {
            "mode": "before_spatial_memory_write",
            "checkpoint_sha256": recovery_sha,
            "implementation_sha256": file_sha256(Path(fgpi_recovery.__file__)),
            "acquisition_sha256": file_sha256(Path(acquisition.__file__)),
            "presence_threshold": gate.objectness,
            "visible_field_area_limits": [gate.min_area, gate.max_area],
        }
    output.mkdir(parents=True, exist_ok=False)
    sequences = {}
    for video_id, frames in sorted(videos.items()):
        if video_id not in prompts:
            sequences[video_id] = {"status": "no_initialization", "predictions": []}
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
                viewport=sequence_viewports.get(video_id), recovery=recovery,
                fgpi_memory_head=fgpi_memory_head, interactive=interactive)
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
        "lean_source_revision": revision,
        "fusion_checkpoint_sha256": fusion_sha256,
        "fusion_train_manifest_sha256": fusion_train_manifest_sha256,
        "fusion_implementation_sha256": None if native_only else fusion_implementation_sha256(),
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
        "propagation_mask_source": ("unsuppressed_decoder" if unsuppressed_memory_masks
                                    else "native_sam2"),
        "propagation_memory_mask_source": (
            "unsuppressed_decoder" if unsuppressed_memory_masks or raw_memory_encoding_only
            else "native_sam2"),
        "prediction_arms": ["native"],
        "mask_rule": "logits > 0",
        "propagation_image_encoder": "dense_hiera" if dense_propagation_encoder else "native_lean",
        "labels_read_during_inference": False,
        "sequences": sequences,
    }
    if direct_prompts:
        record["automatic_tamp_anchor_sha256"] = file_sha256(Path(lean_prompt_anchor.__file__))
    if recovery_metadata is not None:
        record["fgpi_recovery"] = recovery_metadata
    if fgpi_memory_head is not None:
        record["trajectory"] = "single_lean_fgpi_foreground_memory_run"
        record["propagation_memory_mask_source"] = "fgpi_foreground_logits"
        record["fgpi_memory"] = {
            "checkpoint_sha256": fgpi_memory_sha,
            "implementation_sha256": file_sha256(Path(fgpi_recovery.__file__)),
            "acquisition_sha256": file_sha256(Path(acquisition.__file__)),
        }
    if indexed_spatial_rope:
        record["indexed_spatial_rope"] = {
            "implementation_sha256": file_sha256(Path(lean_indexed_spatial_rope_mps.__file__)),
            "read_count": sum(len(seq.get("indexed_spatial_rope_reads", ()))
                              for seq in sequences.values()),
        }
    if interactive:
        record.update(
            protocol="interactive_frame_arrival_v1",
            interactive_session_sha256=file_sha256(Path(interactive_video.__file__)),
        )
    (output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n", "utf8")
    return record


def score_run(run_root, labeled_manifest, output, *, davis_indexed=False,
              include_unprompted=False,
              _allow_non_drive_output_for_tests=False):
    """Scoring stage; only this command opens ground-truth masks."""
    run_root = Path(run_root).resolve(strict=True)
    labeled_manifest = Path(labeled_manifest).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if not _allow_non_drive_output_for_tests:
        output = _require_drive_output(output)
    elif output.exists() or output.is_symlink():
        raise FileExistsError(output)
    receipt = _json(run_root / "receipt.json")
    if (receipt.get("format") not in (RUN_FORMAT, LEGACY_NATIVE_RUN_FORMAT)
            or receipt.get("labels_read_during_inference") is not False
            or receipt.get("mask_rule") != "logits > 0"):
        raise ValueError("Unsupported or label-contaminated inference receipt")
    if receipt.get("prediction_arms") != ["native"]:
        raise ValueError("Unexpected prediction arms")
    videos = load_manifest(
        labeled_manifest, receipt["split"], require_contiguous=True,
        require_jpeg=True, safe_output_ids=True, require_masks=True)
    if set(videos) != set(receipt.get("sequences", {})):
        raise ValueError("Labeled manifest video population differs from inference")
    from datasets.io import load_label_mask, load_semantic_mask
    from evaluation.segmentation import calculate_scores

    per_sequence = {}
    frame_scores = []
    all_present = []
    all_present_iou = []
    all_empty_alarms = 0
    total_empty = total_present = total_frames = skipped_void_frames = 0
    for name, frames in sorted(videos.items()):
        timeline_start = len(frame_scores)
        sequence = receipt["sequences"][name]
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
            if file_sha256(frames[prompt_pos].image_path) != sequence.get("prompt_image_sha256"):
                raise ValueError(f"Prompt image differs from inference source: {name}")
            expected_frames = frames[prompt_pos + 1:]
            rows = sequence.get("predictions")
            if (not isinstance(rows, list) or len(rows) != len(expected_frames)
                    or sequence.get("predicted_frame_count") != len(expected_frames)
                    or not all(isinstance(row, dict) for row in rows)):
                raise ValueError(f"Prediction coverage mismatch: {name}")
            if include_unprompted:
                initial = sequence.get("initialization_prediction")
                if initial is not None and not isinstance(initial, dict):
                    raise ValueError(f"Invalid initialization prediction: {name}")
                expected_frames, rows = frames, chain(repeat(None, prompt_pos), (initial,), rows)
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
                row_result["has_prediction"] = row is not None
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
    infer.add_argument("--fgpi-recovery-checkpoint", type=Path)
    infer.add_argument("--fgpi-memory-checkpoint", type=Path,
                       help="Use learned FGPI foreground logits for propagated memory writes")
    infer.add_argument("--lean-checkout", type=Path,
                       help="Use an alternate clean checkout of the pinned Lean revision")
    infer.add_argument("--interactive", action="store_true",
                       help="Replay one arriving frame at a time with past-only memory")
    infer.add_argument("--split", choices=("dev", "test"), required=True)
    infer.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    prompting = infer.add_mutually_exclusive_group()
    prompting.add_argument("--oracle-prompts", action="store_true",
                       help="Use the frozen oracle-mask JSON and the original source timeline")
    prompting.add_argument("--direct-prompts", action="store_true",
                       help="Replay frozen box-free FGPI points on the original source timeline")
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
            fgpi_recovery_checkpoint=args.fgpi_recovery_checkpoint,
            fgpi_memory_checkpoint=args.fgpi_memory_checkpoint,
            lean_checkout=args.lean_checkout, interactive=args.interactive)
        print(json.dumps({"output": str(args.output), "sequences": len(result["sequences"])}, indent=2))
    else:
        result = score_run(args.run, args.labeled_manifest, args.output,
                           davis_indexed=args.davis_indexed,
                           include_unprompted=args.include_unprompted)
        print(json.dumps({
            "output": str(args.output),
            "native_equal_sequence_present_dice": result["native_equal_sequence_present_dice"],
            "native_empty_false_alarms": result["native_empty_false_alarms"],
        }, indent=2))


if __name__ == "__main__":
    main()
