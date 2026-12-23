"""Two-channel heatmap acquisition for automatic CAPG point prompts.

Lean-SAM2 features stay frozen. CAPG predicts positive and negative point
heatmaps, which are converted into sparse peak prompts. Prompt quality is
represented by the heatmaps themselves and is not learned by a second head.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (binary_erosion, binary_fill_holes, binary_opening,
                           distance_transform_edt, label)

import torch
from torch import nn
import torch.nn.functional as F

from .click_selection import select_clicks

CAPG_STAGE_CHANNELS = (32, 64, 256)
CAPG_FEATURE_CHANNELS = sum(CAPG_STAGE_CHANNELS)
CAPG_TARGET_MODE = "safe_center_v3"
CAPG_TARGET_RESOLUTION = "feature_grid"
CAPG_SOURCE_COORDINATE_MAPPING = "feature_cell_visible_representatives_to_source_pixels"
CAPG_TARGET_PROTOCOL = {
    "target_mode": CAPG_TARGET_MODE,
    "target_resolution": CAPG_TARGET_RESOLUTION,
    "feature_target_projection": "positive_max_pool_negative_area",
    "calibration_resolution": "source_image",
    "source_coordinate_mapping": CAPG_SOURCE_COORDINATE_MAPPING,
    "negative_target": "visible_boundary_safe_hard_background",
}
CAPG_SELECTION_PROTOCOL = {
    "point_score": "positive_negative_agreement_v1",
    "positive_score": "sigmoid_positive_times_one_minus_sigmoid_negative",
    "negative_score": "sigmoid_negative_times_one_minus_sigmoid_positive",
}
CAPG_IMAGE_MEAN = (0.485, 0.456, 0.406)
CAPG_IMAGE_STD = (0.229, 0.224, 0.225)
CAPG_IMAGE_PREPROCESSING = "lean_sam2_rgb_pil_bicubic_imagenet"


def _validate_image_hw(image_hw):
    if (not isinstance(image_hw, (tuple, list)) or len(image_hw) != 2
            or any(type(value) is not int or value < 1 for value in image_hw)):
        raise ValueError("image_hw must contain two positive integer dimensions")


class MultiScaleForegroundAcquisitionHead(nn.Module):
    """Fuse all frozen Lean-SAM2 FPN stages into two point heatmaps."""

    stage_channels = CAPG_STAGE_CHANNELS

    def __init__(self, hidden_channels: int = 64, stage_width: int = 32):
        super().__init__()
        if type(hidden_channels) is not int or hidden_channels < 1:
            raise ValueError("hidden_channels must be a positive integer")
        if type(stage_width) is not int or stage_width < 1:
            raise ValueError("stage_width must be a positive integer")
        self.in_channels = sum(self.stage_channels)
        self.hidden_channels = hidden_channels
        self.stage_width = stage_width
        self.spatial = nn.Sequential(
            nn.Conv2d(stage_width * len(self.stage_channels), hidden_channels, 3,
                      padding=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 2, 1),
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(channels, stage_width, 1, bias=False)
            for channels in self.stage_channels
        )

    def forward(self, features: torch.Tensor, image_hw=None):
        if not isinstance(features, torch.Tensor) or not torch.is_floating_point(features):
            raise ValueError("features must be a floating-point tensor")
        if features.ndim == 3:
            features = features.unsqueeze(0)
        if (features.ndim != 4 or features.shape[0] < 1
                or features.shape[1] != self.in_channels
                or features.shape[2] < 1 or features.shape[3] < 1
                or not torch.isfinite(features).all()):
            raise ValueError("features must be finite [B,352,H,W] tensors")
        pieces = torch.split(features, self.stage_channels, dim=1)
        target_size = pieces[0].shape[-2:]
        projected = []
        for feature, projection in zip(pieces, self.projections):
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="area")
            projected.append(projection(feature))
        point_logits = self.spatial(torch.cat(projected, dim=1))
        if image_hw is not None:
            _validate_image_hw(image_hw)
            point_logits = F.interpolate(
                point_logits, size=image_hw, mode="bilinear", align_corners=False)
        return {"point_logits": point_logits}


def point_heatmap_targets(truth, visible, *, mode=CAPG_TARGET_MODE):
    """Build point-selection targets from a binary object mask.

    Positive values increase toward the object interior. Negative values are
    highest in visible background just outside the object, after a one-pixel
    safety margin. This gives the selector hard background clicks without
    placing them on the object boundary.
    """
    truth = np.asarray(truth)
    visible = np.asarray(visible)
    if truth.ndim != 2 or visible.shape != truth.shape:
        raise ValueError("truth and visible must be matching two-dimensional arrays")
    if (truth.dtype != bool
            and (not np.issubdtype(truth.dtype, np.number)
                 or not np.isfinite(truth).all())):
        raise ValueError("truth must contain only finite numeric values")
    if visible.dtype != bool:
        if (not np.issubdtype(visible.dtype, np.number)
                or not np.isfinite(visible).all()
                or not np.isin(visible, (0, 1)).all()):
            raise ValueError("visible must contain only boolean or 0/1 values")
        visible = visible.astype(bool)
    if mode != CAPG_TARGET_MODE:
        raise ValueError(f"CAPG uses target mode {CAPG_TARGET_MODE}")
    foreground = truth.astype(bool) & visible
    negative_region = visible & ~foreground
    # Keep dynamic range on small feature images so points remain localized.
    scale = max(2.0, 0.04 * min(truth.shape))
    if foreground.any():
        foreground_distance = distance_transform_edt(foreground)
        positive = foreground * np.clip(foreground_distance / scale, 0.0, 1.0)
        background_distance = distance_transform_edt(~foreground)
        margin = max(1.0, 0.02 * min(truth.shape))
        negative_scale = max(1.0, 0.06 * min(truth.shape))
        # The margin avoids ambiguous boundary pixels. The exponential decay
        # concentrates negatives in the first safe background band rather than
        # rewarding points far from the object.
        safe_distance = np.maximum(background_distance - margin, 0.0)
        negative = negative_region * (background_distance >= margin) * np.exp(
            -safe_distance / negative_scale
        )
    else:
        positive = np.zeros_like(foreground, dtype=np.float32)
        negative = negative_region.astype(np.float32)
    return np.stack((positive, negative)).astype(np.float32)

# Training
def _masked_topk_mean(logits, support, k):
    flat = logits.flatten(1)
    masked = flat.masked_fill(~support.flatten(1), -torch.inf)
    values = masked.topk(min(k, flat.shape[1]), dim=1).values
    finite = torch.isfinite(values)
    return (values.masked_fill(~finite, 0.0).sum(dim=1)
            / finite.sum(dim=1).clamp_min(1))


def point_heatmap_loss(logits, target, *, objective="point_rank_v3", point_budget=5,
                       valid_mask=None):
    """Train CAPG heatmaps for correct top-k point selection."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("logits must have shape [B,2,H,W]")
    target = torch.as_tensor(target, device=logits.device)
    if target.ndim != 4 or target.shape != logits.shape:
        raise ValueError("target must match logits with shape [B,2,H,W]")
    if not torch.isfinite(logits).all() or not torch.isfinite(target.float()).all():
        raise ValueError("logits and target must be finite")
    if objective != "point_rank_v3":
        raise ValueError("CAPG uses loss objective point_rank_v3")
    if type(point_budget) is not int or point_budget < 1:
        raise ValueError("point_budget must be a positive integer")
    target = target.to(dtype=logits.dtype).clamp(0, 1)
    if valid_mask is None:
        valid = torch.ones_like(target[:, 0], dtype=torch.bool)
    else:
        valid = torch.as_tensor(valid_mask, device=logits.device, dtype=torch.bool)
        if valid.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError("valid_mask must have shape [B,H,W]")
    probability = logits.sigmoid()
    valid_channels = valid.unsqueeze(1)
    intersection = (probability * target * valid_channels).sum(dim=(2, 3))
    mass = ((probability + target) * valid_channels).sum(dim=(2, 3))
    present = target.sum(dim=(2, 3)) > 0
    dice = 1 - 2 * intersection / mass.clamp_min(1e-6)
    dice_loss = (dice * present).sum() / present.sum().clamp_min(1)
    pixel_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    # Give soft target support more influence than the large zero background,
    # then directly rank the points that the inference selector will choose.
    pixel_weight = 1.0 + 3.0 * target
    weighted_loss = pixel_loss * pixel_weight * valid_channels
    dense_loss = weighted_loss.sum() / valid_channels.expand_as(weighted_loss).sum().clamp_min(1)
    # The selector uses mutually exclusive positive/negative agreement scores.
    # Penalizing co-activation keeps that inference score meaningful.
    conflict_loss = (
        probability[:, 0] * probability[:, 1] * valid
    ).sum() / valid.sum().clamp_min(1)
    positive_support = (target[:, 0] > 0) & valid
    negative_support = (target[:, 1] > 0) & valid
    positive_peak = _masked_topk_mean(logits[:, 0], positive_support, point_budget)
    negative_peak = _masked_topk_mean(logits[:, 1], negative_support, point_budget)
    has_positive = positive_support.flatten(1).any(dim=1)
    has_negative = negative_support.flatten(1).any(dim=1)
    # Rank the support that the selector is allowed to choose above the rest
    # of the visible image.  This is the objective used by the v3 checkpoint.
    # A margin keeps the logits separated without forcing both maps to
    # saturate at one.
    positive_background = valid & ~positive_support
    negative_background = valid & ~negative_support
    positive_background_peak = _masked_topk_mean(
        logits[:, 0], positive_background, point_budget
    )
    negative_background_peak = _masked_topk_mean(
        logits[:, 1], negative_background, point_budget
    )
    margin = 0.5
    ranking = F.softplus(
        margin + positive_background_peak - positive_peak
    ).masked_fill(~has_positive, 0.0)
    ranking = ranking + F.softplus(
        margin + negative_background_peak - negative_peak
    ).masked_fill(~has_negative, 0.0)
    return dense_loss + 0.5 * dice_loss + ranking.mean() + 0.1 * conflict_loss


def early_image_feature(backbone):
    """Get the canonical 352-channel Lean-SAM2 feature used by CAPG."""
    levels = backbone["backbone_fpn"]
    if [v.shape[1] for v in levels] != list(CAPG_STAGE_CHANNELS):
        raise RuntimeError("Pinned Lean early-FPN 32/64/256 contract changed")
    fine, coarse, deep = levels
    target = coarse.shape[-2:]
    return torch.cat((
        F.interpolate(fine, size=target, mode="area"),
        coarse,
        F.interpolate(deep, size=target, mode="area"),
    ), dim=1)


def visible_field_mask(rgb):
    """Find the visible endoscope field without changing the source image."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 1:
        raise ValueError("rgb must have shape [H,W,C]")
    bright = rgb.max(axis=2) > 16
    regions, count = label(
        binary_opening(bright, structure=np.ones((5, 5), dtype=bool)),
    )
    if count == 0:
        # A uniformly dark frame does not establish an invisible border.
        # Keep the full source field eligible instead of suppressing every
        # possible CAPG point.
        return np.ones_like(bright, dtype=bool)
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    visible = binary_fill_holes(regions == int(sizes.argmax()))
    if visible.all():
        return visible
    interior = binary_erosion(visible, iterations=5, border_value=1)
    return interior if interior.any() else visible


def visible_field_mask_from_normalized_frame(image, image_hw):
    """Map Lean-SAM2's normalized square frame to a source-size visibility mask."""
    _validate_image_hw(image_hw)
    if not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must be a normalized [3,H,W] tensor")
    if not torch.isfinite(image).all():
        raise ValueError("image must contain finite values")
    mean = torch.as_tensor(CAPG_IMAGE_MEAN, dtype=image.dtype, device=image.device)[:, None, None]
    std = torch.as_tensor(CAPG_IMAGE_STD, dtype=image.dtype, device=image.device)[:, None, None]
    rgb = ((image.detach().float() * std.float() + mean.float()) * 255.0)
    rgb = rgb.clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    mask = visible_field_mask(rgb)
    height, width = image_hw
    rows = np.minimum(mask.shape[0] - 1, (np.arange(height) * mask.shape[0] // height))
    cols = np.minimum(mask.shape[1] - 1, (np.arange(width) * mask.shape[1] // width))
    return mask[np.ix_(rows, cols)]


POINT_SELECTOR = "agreement_peak_nms_v1"
CHECKPOINT_FORMAT = "adeseg_capg_heatmaps_v1"

def _select_negative_region(eligible, positive, coordinates=None, radius=None):
    region = eligible.copy()
    if positive:
        positive_mask = np.zeros_like(eligible)
        positive_mask[tuple(zip(*positive))] = True
        if coordinates is None:
            radius = max(1, round(min(eligible.shape) * 0.025))
            region &= distance_transform_edt(~positive_mask) >= radius
        else:
            radius = max(1.0, float(radius or 1.0))
            for y, x in positive:
                distance = np.hypot(
                    coordinates[..., 0] - coordinates[y, x, 0],
                    coordinates[..., 1] - coordinates[y, x, 1],
                )
                region &= distance >= radius
    return region


@torch.no_grad()
def learned_candidate(head, features, image_hw, *, positives, negatives,
                      eligible_mask=None):
    """Return a sparse point prompt generated directly from two heatmaps."""
    if not isinstance(features, torch.Tensor) or not torch.is_floating_point(features):
        raise ValueError("features must be a floating-point tensor")
    if features.ndim == 4 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 3:
        raise ValueError("CAPG requires one frame of encoder features")
    if not torch.isfinite(features).all():
        raise ValueError("features must be finite")
    if (type(positives) is not int or positives < 1
            or type(negatives) is not int or negatives < 1):
        raise ValueError("positive and negative point budgets must be positive integers")
    output = head(features)
    point_logits = output.get("point_logits") if isinstance(output, dict) else None
    if (not isinstance(point_logits, torch.Tensor) or point_logits.ndim != 4
            or point_logits.shape[0] != 1 or point_logits.shape[1] != 2):
        raise ValueError("CAPG head must return point_logits with shape [1,2,H,W]")
    maps = point_logits[0].sigmoid().float().cpu()
    if not torch.isfinite(maps).all():
        raise FloatingPointError("Non-finite CAPG point heatmaps")
    positive_heatmap, negative_heatmap = maps.numpy()
    # A point is useful only when its own channel is high and the opposing
    # channel is low. This keeps the two native prompt branches independent
    # while avoiding ambiguous locations where both channels fire.
    positive_map = positive_heatmap * (1.0 - negative_heatmap)
    negative_map = negative_heatmap * (1.0 - positive_heatmap)
    xs, ys, eligible = _point_grid(positive_map, image_hw, eligible_mask)
    details = {
        "visible_eligible_fraction": float(eligible.mean()),
        "positive_prompt_required": True,
        "positive_fallback_policy": "strongest_positive_negative_agreement",
        "object_presence_known": False,
    }
    if not eligible.any():
        # There is no valid source coordinate to emit. Returning a prompt here
        # would place it on an invisible pixel and make calibration incorrect.
        details.update(
            global_heatmap_fallback=False,
            positive_fallback_reason="empty_visibility_mask",
            positive_selection_mode="no_visible_source_pixels",
            reason="no_visible_source_pixels",
        )
        return None, details
    details["global_heatmap_fallback"] = False
    details["positive_fallback_reason"] = None
    details["positive_selection_mode"] = "eligible_heatmap_peaks"
    source_coordinates = np.stack((ys, xs), axis=-1)
    source_radius = max(1, round(min(image_hw) * 0.025))
    positive = select_clicks(
        positive_map, eligible, positives, coordinates=source_coordinates,
        suppression_radius=source_radius,
    )
    negative = select_clicks(
        negative_map,
        _select_negative_region(eligible, positive, source_coordinates, source_radius),
        negatives, coordinates=source_coordinates, suppression_radius=source_radius,
    )
    details.update(positive_point_count=len(positive), negative_point_count=len(negative))
    if not positive:
        return None, dict(details, reason="insufficient_spatial_tokens")
    prompt = {
        "box_xyxy": None,
        "point_coords": [[float(xs[y, x]), float(ys[y, x])]
                         for y, x in positive + negative],
        "point_labels": [1] * len(positive) + [0] * len(negative),
        "point_confidences": [
            float(positive_map[y, x]) for y, x in positive
        ] + [
            float(negative_map[y, x]) for y, x in negative
        ],
        "point_heatmap_confidences": [
            float(positive_heatmap[y, x]) for y, x in positive
        ] + [
            float(negative_heatmap[y, x]) for y, x in negative
        ],
        "mode": "box_free",
        "selection_strategy": POINT_SELECTOR,
    }
    details.update(
        reason="learned_point_heatmaps",
        positive_peak=float(np.max(positive_map)),
        positive_heatmap_peak=float(np.max(positive_heatmap)),
        positive_confidence=float(np.mean([positive_map[y, x] for y, x in positive])),
        negative_confidence=float(np.mean([negative_map[y, x] for y, x in negative]))
        if negative else 0.0,
    )
    return prompt, details


def _point_grid(probability, image_hw, eligible_mask):
    _validate_image_hw(image_hw)
    height, width = image_hw
    probability = np.asarray(probability)
    if probability.ndim != 2 or min(probability.shape) < 1:
        raise ValueError("probability must be a non-empty two-dimensional grid")
    h, w = probability.shape
    center_x = np.minimum(width - 1.0, (np.arange(w) + 0.5) * width / w)
    center_y = np.minimum(height - 1.0, (np.arange(h) + 0.5) * height / h)
    xs = np.broadcast_to(center_x[None, :], (h, w)).copy()
    ys = np.broadcast_to(center_y[:, None], (h, w)).copy()
    eligible = np.ones((h, w), dtype=bool) if eligible_mask is None else np.zeros(
        (h, w), dtype=bool
    )
    if eligible_mask is not None:
        raw_mask = np.asarray(eligible_mask)
        if raw_mask.shape != (height, width):
            raise ValueError("eligible_mask must match the source image shape")
        if raw_mask.dtype != bool and not np.isin(raw_mask, (0, 1)).all():
            raise ValueError("eligible_mask must contain only boolean or 0/1 values")
        eligible_mask = raw_mask.astype(bool, copy=False)
        if eligible_mask.shape != (height, width):
            raise ValueError("eligible_mask must match the source image shape")
        row_edges = np.floor(np.arange(h + 1) * height / h).astype(int)
        col_edges = np.floor(np.arange(w + 1) * width / w).astype(int)
        for row in range(h):
            y0 = row_edges[row]
            y1 = max(y0 + 1, row_edges[row + 1])
            for col in range(w):
                x0 = col_edges[col]
                x1 = max(x0 + 1, col_edges[col + 1])
                region = eligible_mask[y0:y1, x0:x1]
                visible_pixels = np.argwhere(region)
                if visible_pixels.size:
                    center = np.asarray([(y1 - y0 - 1) / 2, (x1 - x0 - 1) / 2])
                    local_y, local_x = visible_pixels[
                        np.argmin(((visible_pixels - center) ** 2).sum(axis=1))
                    ]
                    ys[row, col] = float(y0 + local_y)
                    xs[row, col] = float(x0 + local_x)
                    eligible[row, col] = True
    return xs, ys, eligible


def acquisition_checkpoint(head, provenance=None):
    """Serialize a heatmap-only CAPG head and its feature provenance."""
    if not isinstance(head, MultiScaleForegroundAcquisitionHead):
        raise TypeError("head must be a CAPG heatmap head")
    return {
        "format": CHECKPOINT_FORMAT,
        "in_channels": head.in_channels,
        "feature_channels": head.in_channels,
        "state_dict": head.state_dict(),
        "hidden_channels": head.hidden_channels,
        "stage_width": getattr(head, "stage_width", None),
        "provenance": dict(provenance or {}),
        "target_protocol": {
            **CAPG_TARGET_PROTOCOL,
        },
        "selection_protocol": {
            **CAPG_SELECTION_PROTOCOL,
        },
    }


def load_acquisition_checkpoint(path, *, backbone_sha256, lean_source_revision, device):
    """Load a current heatmap-only CAPG checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("CAPG checkpoint must be a mapping")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("CAPG checkpoint is not a current heatmap-only checkpoint")
    channels_value = payload.get("in_channels")
    hidden_value = payload.get("hidden_channels")
    stage_width_value = payload.get("stage_width")
    if (type(channels_value) is not int or type(hidden_value) is not int
            or type(stage_width_value) is not int):
        raise ValueError(
            "CAPG checkpoint must declare integer in_channels, hidden_channels, and stage_width"
        )
    channels = channels_value
    if hidden_value < 1 or stage_width_value < 1:
        raise ValueError("CAPG checkpoint channel widths must be positive")
    declared_feature_channels = payload.get("feature_channels")
    if (declared_feature_channels is not None
            and (type(declared_feature_channels) is not int
                 or declared_feature_channels != channels)):
        raise ValueError(
            "CAPG checkpoint feature_channels does not match in_channels"
        )
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("CAPG checkpoint lacks a state dictionary")
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
           for value in state_dict.values()):
        raise ValueError("CAPG checkpoint contains non-finite weights")
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("CAPG checkpoint lacks provenance")
    if provenance.get("feature_channels") != channels:
        raise ValueError(
            "CAPG checkpoint provenance does not match its declared feature channels"
        )
    if (provenance.get("backbone_sha256") != backbone_sha256
            or provenance.get("lean_source_revision") != lean_source_revision):
        raise ValueError("CAPG head was trained with different Lean-SAM2 features")
    if channels != CAPG_FEATURE_CHANNELS:
        raise ValueError("CAPG checkpoints must use the 352-channel multiscale contract")
    target_protocol = payload.get("target_protocol")
    if target_protocol != CAPG_TARGET_PROTOCOL:
        raise ValueError(
            "CAPG checkpoint must declare the canonical target-resolution protocol"
        )
    if payload.get("selection_protocol") != CAPG_SELECTION_PROTOCOL:
        raise ValueError(
            "CAPG checkpoint must declare the canonical point-selection protocol"
        )
    head = MultiScaleForegroundAcquisitionHead(hidden_value, stage_width_value)
    try:
        head.load_state_dict(state_dict)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("CAPG checkpoint weights do not match the head configuration") from exc
    return head.to(device).eval().requires_grad_(False), provenance


__all__ = [
    "CAPG_STAGE_CHANNELS", "CAPG_FEATURE_CHANNELS",
    "CAPG_TARGET_MODE", "CAPG_TARGET_RESOLUTION", "CAPG_SOURCE_COORDINATE_MAPPING",
    "CAPG_IMAGE_MEAN", "CAPG_IMAGE_STD", "CAPG_IMAGE_PREPROCESSING",
    "CAPG_TARGET_PROTOCOL",
    "CAPG_SELECTION_PROTOCOL",
    "MultiScaleForegroundAcquisitionHead", "POINT_SELECTOR",
    "CHECKPOINT_FORMAT",
    "acquisition_checkpoint", "early_image_feature", "learned_candidate",
    "load_acquisition_checkpoint", "point_heatmap_loss", "point_heatmap_targets",
    "visible_field_mask", "visible_field_mask_from_normalized_frame",
]

