"""Learned admission of an image-only FGPI mask before a confirmed seed."""

import json
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from datasets.video import stage_frames
from modeling.modules.fgpi.acquisition_head import (
    CandidateQualityGate, early_image_feature, learned_candidate, visible_field_mask,
)
from modeling.prompts.manifest import load_frozen_prompts
from modeling.prompts.replay import file_sha256


FEATURES = (
    "fgpi_quality", "positive_point_count", "decoder_iou", "log_mask_fraction",
    "foreground_point_support", "background_point_support",
    "foreground_heatmap_inside", "foreground_heatmap_contrast",
    "background_heatmap_inside", "background_heatmap_contrast",
)


def load_admission_score(path, checkpoint_digest):
    artifact = json.loads(Path(path).read_text())
    config = artifact["config"]
    if (tuple(artifact["features"]) != FEATURES
            or config["checkpoint_sha256"] != checkpoint_digest
            or config["labels_read_during_capture"] is not False):
        raise ValueError("Point admission score does not match the FGPI candidate protocol")
    model = artifact["model"]
    mean, scale, weights = (np.asarray(model[key], dtype=np.float64)
                            for key in ("mean", "scale", "coefficients"))
    if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape
            or weights.shape != (len(FEATURES) + 1,)
            or not all(np.isfinite(x).all() for x in (mean, scale, weights))
            or (scale <= 0).any()):
        raise ValueError("Invalid point admission score parameters")
    return mean, scale, weights


def _point_support(mask, coords, labels):
    """Measure prompt support while keeping malformed points out of indexing."""
    mask = np.asarray(mask, dtype=bool)
    coords = np.asarray(coords, dtype=np.float32)
    labels = np.asarray(labels)
    if coords.ndim != 2 or coords.shape[1] != 2 or labels.shape != (coords.shape[0],):
        raise ValueError("Point coordinates and labels must have matching [N, 2] shapes")
    height, width = mask.shape[-2:]
    if (not np.isfinite(coords).all() or not np.isin(labels, (0, 1)).all()
            or (coords < 0).any() or (coords >= [width, height]).any()):
        raise ValueError("Point prompts must have finite in-bounds coordinates and binary labels")
    x, y = coords.astype(np.int64).T
    foreground = mask[y, x]
    positive = foreground[labels == 1]
    background = foreground[labels == 0]
    if positive.size == 0:
        raise ValueError("Point prompts require at least one positive point")
    return float(positive.mean()), float((~background).mean()) if background.size else None


def _decoder_iou(ious):
    """Return the best finite decoder IoU, or None when the decoder abstains."""
    if ious is None:
        return None
    values = torch.as_tensor(ious).detach().float().reshape(-1)
    if not values.numel():
        return None
    # SAM selects the mask at argmax(ious). An invalid score can change that choice.
    score = float(values.max().item())
    return score if np.isfinite(score) else None


def candidate_features(mask, coords, labels, decoder_iou, quality, heatmaps):
    positive, negative = _point_support(mask, coords, labels)
    inside = F.interpolate(torch.from_numpy(mask).float()[None, None],
                           size=heatmaps.shape[-2:], mode="area").to(heatmaps.device)
    ring = F.max_pool2d(inside, 5, stride=1, padding=2) - inside
    inside_values = (heatmaps * inside).sum(dim=(-2, -1)) / inside.sum().clamp_min(1e-6)
    ring_values = (heatmaps * ring).sum(dim=(-2, -1)) / ring.sum().clamp_min(1e-6)
    local = [value for inside_value, ring_value in zip(
        inside_values.flatten().tolist(), ring_values.flatten().tolist(), strict=True
    ) for value in (inside_value, inside_value - ring_value)]
    return np.array([quality, sum(labels), decoder_iou, np.log1p(mask.mean() * 100),
                     positive, 0.0 if negative is None else negative, *local])


def decode_point_mask(predictor, staged_image, head, gate):
    from sam2.modeling.sam2_base import SAM2Base

    state = predictor.init_state(video_path=str(staged_image.parent), offload_video_to_cpu=True)
    try:
        with Image.open(staged_image.resolve(strict=True)) as image:
            visible = visible_field_mask(np.asarray(image.convert("RGB")))
        _, backbone = state["cached_features"][0]
        early = early_image_feature(backbone, head.in_channels, feature_grid=head.feature_grid)
        proposal, _, descriptor = learned_candidate(
            head, early, visible.shape, gate=gate, positives=gate.positives,
            negatives=gate.negatives, eligible_mask=visible)
        if proposal is None:
            return None
        coords, labels = proposal["point_coords"], proposal["point_labels"]
        height, width = visible.shape
        points = torch.as_tensor(coords, device=predictor.device, dtype=torch.float32)
        scale = points.new_tensor([predictor.image_size / width, predictor.image_size / height])
        inputs = dict(point_coords=(points * scale)[None], point_labels=torch.as_tensor(
            labels, device=points.device, dtype=torch.int32)[None])
        levels = backbone["backbone_fpn"]
        image_features = levels[-1] + predictor.no_mem_embed.reshape(1, -1, 1, 1)
        _, _, ious, logits, _, _, presence = SAM2Base._forward_sam_heads(
            predictor, image_features, point_inputs=inputs, high_res_features=levels[:-1],
            multimask_output=predictor._use_multimask(True, inputs))
        _, source = predictor._get_orig_video_res_output(state, logits)
        mask = source[0, 0].cpu().numpy() > 0
        iou = _decoder_iou(ious)
        if not mask.any() or iou is None or not torch.isfinite(presence).all():
            return None
        quality = float(head.quality_logit(descriptor).sigmoid())
        heatmaps = head(early)["point_logits"][0].sigmoid()
        return mask, candidate_features(mask, coords, labels, iou, quality, heatmaps)
    finally:
        predictor.reset_state(state)


@torch.inference_mode()
def admit_point_seeds(videos, baseline_path, output, predictor, head, gate, model):
    """Keep the first available seed from the baseline or learned point branch."""
    if not isinstance(gate, CandidateQualityGate):
        raise ValueError("Point seed admission requires FGPI heatmaps")
    if any(frame.mask_path is not None for frames in videos.values() for frame in frames):
        raise ValueError("Point seed admission requires an image-only manifest")
    baseline = load_frozen_prompts(baseline_path, videos, allow_empty=True,
                                  validate_direct_metadata=False)
    gate = replace(gate, variable_point_counts=True)
    mean, scale, weights = model
    prompts, changes = [], {}
    with tempfile.TemporaryDirectory(prefix="adeseg_point_seed_") as temp:
        directory = Path(temp)
        staged_image = directory / "000000.jpg"
        for video, frames in videos.items():
            seed = baseline.get(video)
            for frame in frames:
                if seed is not None and frame.frame_index >= seed["available_frame_index"]:
                    break
                stage_frames([frame], directory)
                try:
                    candidate = decode_point_mask(predictor, staged_image, head, gate)
                finally:
                    staged_image.unlink()
                if candidate is None:
                    continue
                mask, features = candidate
                gain = float(((features - mean) / scale) @ weights[:-1] + weights[-1])
                if not np.isfinite(gain) or gain <= 0:
                    continue
                mask_path = (output / "automatic_masks" / video / f"{frame.frame_index:06d}.png").resolve()
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(mask_path)
                changes[video] = dict(frame_index=frame.frame_index, expected_gain=gain,
                                      previous_availability=seed["available_frame_index"] if seed else None)
                seed = dict(video_id=video, frame_index=frame.frame_index,
                            available_frame_index=frame.frame_index, resolved_mask=str(mask_path),
                            image_sha256=file_sha256(frame.image_path), mask_sha256=file_sha256(mask_path),
                            prompt_origin="automatic_mask")
                break
            if seed is not None:
                seed = dict(seed)
                seed["mask_path"] = seed.pop("resolved_mask")
                prompts.append(seed)
            print(video, changes.get(video, "kept baseline seed" if seed else "no seed"), flush=True)
    path = output / "frozen_prompts.jsonl"
    with path.open("x") as stream:
        for seed in prompts:
            stream.write(json.dumps(seed, allow_nan=False) + "\n")
    return path, changes
