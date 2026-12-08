"""Learned foreground acquisition for box-free initialization.

Lean-SAM2 features stay frozen. The trainable head predicts positive and
negative point heatmaps and estimates point-prompt quality from those maps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import (binary_erosion, binary_fill_holes, binary_opening,
                           distance_transform_edt, label)

import torch
from torch import nn
import torch.nn.functional as F


class ForegroundAcquisitionHead(nn.Module):
    """Predict a dense foreground logit map and a frame-level objectness logit."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, *,
                 spatial_context: bool = False, joint_presence: bool = False):
        super().__init__()
        if type(in_channels) is not int or in_channels < 1:
            raise ValueError("in_channels must be a positive integer")
        if type(hidden_channels) is not int or hidden_channels < 1:
            raise ValueError("hidden_channels must be a positive integer")
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.spatial_context = spatial_context
        self.joint_presence = joint_presence
        kernel = 3 if spatial_context else 1
        self.spatial = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel, padding=kernel // 2, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        self.objectness = nn.Sequential(
            nn.Linear(2 * (hidden_channels if joint_presence else in_channels),
                      in_channels if joint_presence else hidden_channels),
            nn.GELU(),
            nn.Linear(in_channels if joint_presence else hidden_channels, 1),
        )

    def forward(self, features: torch.Tensor, image_hw=None):
        if features.ndim == 3:
            features = features.unsqueeze(0)
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError("features must have shape [B,C,H,W] with the configured C")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        spatial_features = features
        if self.spatial_context:
            spatial_features = F.avg_pool2d(features, kernel_size=4)
        if self.joint_presence:
            hidden = self.spatial[:3](spatial_features)
            foreground_logits = self.spatial[3](hidden)
            weights = (foreground_logits.flatten(2) * 2).softmax(dim=2)
            local = (hidden.flatten(2) * weights).sum(dim=2)
            pooled = torch.cat((hidden.mean(dim=(2, 3)), local), dim=1)
        else:
            foreground_logits = self.spatial(spatial_features)
            pooled = torch.cat((features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1)
        if self.spatial_context:
            foreground_logits = F.interpolate(
                foreground_logits, size=features.shape[-2:], mode="bilinear", align_corners=False)
        objectness_logits = self.objectness(pooled).squeeze(1)
        if image_hw is not None:
            if len(image_hw) != 2 or any(type(x) is not int or x < 2 for x in image_hw):
                raise ValueError("image_hw must contain two positive integer dimensions")
            foreground_logits = F.interpolate(
                foreground_logits, size=image_hw, mode="bilinear", align_corners=False)
        return {"foreground_logits": foreground_logits, "objectness_logits": objectness_logits}


class MultiScaleForegroundAcquisitionHead(nn.Module):
    """Fuse all frozen Lean-SAM2 FPN stages into positive/negative maps."""

    stage_channels = (32, 64, 256)

    def __init__(self, hidden_channels: int = 64, stage_width: int = 32, *,
                 learned_points: bool = False, feature_grid: str = "middle"):
        super().__init__()
        if type(hidden_channels) is not int or hidden_channels < 1:
            raise ValueError("hidden_channels must be a positive integer")
        if type(stage_width) is not int or stage_width < 1:
            raise ValueError("stage_width must be a positive integer")
        self.in_channels = sum(self.stage_channels)
        self.hidden_channels = hidden_channels
        self.stage_width = stage_width
        self.learned_points = learned_points
        if feature_grid not in ("middle", "fine"):
            raise ValueError("Unsupported multiscale FGPI feature grid")
        self.feature_grid = feature_grid
        self.spatial = nn.Sequential(
            nn.Conv2d(stage_width * len(self.stage_channels), hidden_channels, 3, padding=1,
                      bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 2 if learned_points else 1, 1),
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(channels, stage_width, 1, bias=False)
            for channels in self.stage_channels
        )
        if learned_points:
            self.quality = nn.Sequential(
                nn.Linear(2 * hidden_channels + 4, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, 1),
            )
        else:
            self.objectness = nn.Sequential(
                nn.Linear(2 * hidden_channels, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, 1),
            )

    def forward(self, features: torch.Tensor, image_hw=None):
        if features.ndim == 3:
            features = features.unsqueeze(0)
        if (features.ndim != 4 or features.shape[1] != self.in_channels
                or not torch.isfinite(features).all()):
            raise ValueError("features must be finite [B,352,H,W] tensors")
        pieces = torch.split(features, self.stage_channels, dim=1)
        target_size = pieces[0].shape[-2:]
        projected = []
        for feature, projection in zip(pieces, self.projections):
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="area")
            projected.append(projection(feature))
        fused = torch.cat(projected, dim=1)
        hidden = self.spatial[:3](fused)
        foreground_logits = self.spatial[3](hidden)
        if image_hw is not None:
            if len(image_hw) != 2 or any(type(x) is not int or x < 2 for x in image_hw):
                raise ValueError("image_hw must contain two positive integer dimensions")
            foreground_logits = F.interpolate(
                foreground_logits, size=image_hw, mode="bilinear", align_corners=False)
        if self.learned_points:
            return {"point_logits": foreground_logits, "quality_features": hidden}
        pooled = torch.cat((hidden.mean(dim=(2, 3)), hidden.amax(dim=(2, 3))), dim=1)
        objectness_logits = self.objectness(pooled).squeeze(1)
        return {"foreground_logits": foreground_logits, "objectness_logits": objectness_logits}

    @staticmethod
    def quality_descriptor(hidden, point_logits, eligible=None):
        """Summarize features and confidence under both point heatmaps."""
        if point_logits.shape != (hidden.shape[0], 2, *hidden.shape[-2:]):
            raise ValueError("Point heatmaps must have two channels on the feature grid")
        weights = point_logits.float().sigmoid()
        if eligible is not None:
            visible = torch.as_tensor(eligible, device=hidden.device, dtype=torch.bool)
            if visible.shape != hidden.shape[-2:]:
                raise ValueError("Visible field must align with the feature grid")
            weights = weights * visible
            visible_count = visible.sum().clamp_min(1)
        else:
            visible_count = hidden.shape[-2] * hidden.shape[-1]
        flat = weights.flatten(2)
        mass = flat.sum(dim=-1)
        normalized = flat / mass.clamp_min(1e-6).unsqueeze(-1)
        pooled = torch.bmm(normalized, hidden.float().flatten(2).transpose(1, 2))
        return torch.cat((pooled.flatten(1), mass / visible_count, flat.amax(dim=-1)), dim=1)

    def quality_logit(self, descriptor):
        """Predict the expected quality of prompts derived from the heatmaps."""
        if not self.learned_points:
            raise RuntimeError("Candidate quality is only available for learned points")
        return self.quality(descriptor).squeeze(-1)


def point_heatmap_targets(truth, visible):
    """Supervise positive polyp points and nearby visible background tissue."""
    foreground = truth.astype(bool)
    positive = foreground & visible
    negative = visible & ~foreground
    if positive.any():
        distance = distance_transform_edt(~positive)
        negative = negative * np.exp(-distance / max(1.0, 0.05 * min(truth.shape)))
    return np.stack((positive, negative)).astype(np.float32)


def foreground_peak_loss(logits, inside, outside):
    """Return the foreground peak loss for each image with annotated support."""
    has_inside = inside.flatten(1).any(dim=1)
    has_outside = outside.flatten(1).any(dim=1)
    inside_peak = logits.masked_fill(~inside, -torch.inf).amax(dim=(1, 2))
    outside_peak = logits.masked_fill(~outside, -torch.inf).amax(dim=(1, 2))
    inside_peak = torch.where(has_inside, inside_peak, 0.0)
    positive_loss = F.softplus(-inside_peak).masked_fill(~has_inside, 0.0)
    rank_loss = F.softplus(outside_peak - inside_peak)
    return positive_loss + rank_loss.masked_fill(~(has_inside & has_outside), 0.0)


def point_heatmap_loss(logits, target, *, objectness=None):
    probability = logits.sigmoid()
    intersection = (probability * target).sum(dim=(2, 3))
    mass = (probability + target).sum(dim=(2, 3))
    present = target.sum(dim=(2, 3)) > 0
    dice_loss = ((1 - 2 * intersection / mass.clamp_min(1e-6)) * present).sum()
    pixel_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    mean_loss = pixel_loss.mean(dim=(2, 3))
    # A single visible foreground peak can emit a prompt on an empty frame.
    visible = target[:, 1] > 0
    empty = ~present[:, 0] if objectness is None else ~objectness.bool()
    visible_peak = pixel_loss[:, 0].masked_fill(~visible, 0).amax(dim=(1, 2))
    foreground_loss = torch.where(
        empty & visible.any(dim=(1, 2)), visible_peak, mean_loss[:, 0])
    inside = target[:, 0] > 0
    peak_loss = foreground_peak_loss(logits[:, 0], inside, visible)
    return (torch.stack((foreground_loss, mean_loss[:, 1]), dim=1).mean()
            + dice_loss / present.sum().clamp_min(1) + peak_loss.mean())


def decoded_mask_dice(decoded_mask, truth_mask):
    """Return image-resolution Dice for one decoded initialization candidate."""
    if decoded_mask.ndim != 2 or decoded_mask.shape != truth_mask.shape:
        raise ValueError("decoded_mask and truth_mask must have matching shapes")
    intersection = np.count_nonzero(decoded_mask & truth_mask)
    area = np.count_nonzero(decoded_mask) + np.count_nonzero(truth_mask)
    return 2.0 * intersection / max(area, 1)


def acquisition_loss(output, mask, *, objectness=None, dice_weight=1.0, objectness_weight=0.25):
    """Train a legacy foreground and objectness head."""
    logits = output["foreground_logits"]
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    target = mask.to(device=logits.device, dtype=logits.dtype)
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest-exact")
    target = target.clamp(0, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).sum(dim=(1, 2, 3))
    union = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    has_foreground = target.amax(dim=(1, 2, 3)) > 0
    dice = ((1 - (2 * intersection + 1e-6) / (union + 1e-6))
            * has_foreground).sum() / has_foreground.sum().clamp_min(1)
    loss = bce + dice_weight * dice
    if objectness is not None:
        presence = torch.as_tensor(objectness).to(output["objectness_logits"])
        loss = loss + objectness_weight * F.binary_cross_entropy_with_logits(
            output["objectness_logits"], presence)
    return loss


def early_image_feature(backbone, channels=32, *, feature_grid="middle"):
    """Get the native projected Lean-SAM2 feature used by FGPI."""
    levels = backbone["backbone_fpn"]
    if [v.shape[1] for v in levels] != [32, 64, 256]:
        raise RuntimeError("Pinned Lean early-FPN 32/64/256 contract changed")
    fine, coarse, deep = levels
    if feature_grid == "fine" and channels == 352:
        target = fine.shape[-2:]
        return torch.cat((fine, *(
            F.interpolate(level, size=target, mode="bilinear", align_corners=False)
            for level in (coarse, deep)
        )), dim=1)
    if feature_grid != "middle":
        raise ValueError("Unsupported FGPI feature grid for the configured channels")
    if channels == 32:
        return fine
    if channels != 96:
        if channels != 352:
            raise ValueError("Unsupported FGPI early feature channels")
        target = coarse.shape[-2:]
        return torch.cat((
            F.interpolate(fine, size=target, mode="area"),
            coarse,
            F.interpolate(deep, size=target, mode="area"),
        ), dim=1)
    fine = F.interpolate(fine, size=coarse.shape[-2:], mode="area")
    return torch.cat((fine, coarse), dim=1)


def visible_field_mask(rgb):
    """Find the visible endoscope field without changing the source image."""
    bright = np.asarray(rgb).max(axis=2) > 16
    regions, count = label(
        binary_opening(bright, structure=np.ones((5, 5), dtype=bool)),
    )
    if count == 0:
        return bright
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    visible = binary_fill_holes(regions == int(sizes.argmax()))
    if visible.all():
        return visible
    interior = binary_erosion(visible, iterations=5, border_value=1)
    return interior if interior.any() else visible


@dataclass(frozen=True)
class AcquisitionGate:
    objectness: float = 0.7
    foreground: float = 0.6
    background: float = 0.2
    min_area: float = 0.001
    max_area: float = 0.8

    def __post_init__(self):
        if not (0 < self.objectness < 1 and 0 < self.background < 0.5
                < self.foreground < 1 and 0 < self.min_area < self.max_area < 1):
            raise ValueError("Invalid FGPI acquisition gate")


@dataclass(frozen=True)
class CandidateQualityGate:
    threshold: float
    positives: int = 5
    negatives: int = 5
    positive_heatmap_threshold: float = 0.5
    negative_heatmap_threshold: float = 0.5
    variable_point_counts: bool = False

    def __post_init__(self):
        if not (0 < self.threshold <= 1
                and type(self.positives) is int and 1 <= self.positives <= 8
                and type(self.negatives) is int and 1 <= self.negatives <= 8
                and 0 < self.positive_heatmap_threshold < 1
                and 0 < self.negative_heatmap_threshold < 1
                and type(self.variable_point_counts) is bool):
            raise ValueError("Invalid FGPI candidate quality gate")


DECODED_DICE_TARGET = "native_decoder_image_resolution_dice"
HEATMAP_QUALITY_INPUT = "visible_positive_negative_heatmaps_v1"
PROPAGATION_DICE_TARGET = "native_decoder_plus_short_horizon_dice_v1"
MASK_REPROMPT_DICE_TARGET = "native_mask_reprompt_plus_short_horizon_dice_v2"
BALANCED_ROLLOUT_TARGET = "native_mask_reprompt_balanced_rollout_v3"
TRANSITION_ROLLOUT_TARGET = "native_mask_reprompt_transition_rollout_v5"
# v4 checkpoints remain loadable so prior experiments can still be reproduced.
LEGACY_TRANSITION_ROLLOUT_TARGET = "native_mask_reprompt_transition_rollout_v4"
PROPAGATION_DICE_TARGETS = (
    PROPAGATION_DICE_TARGET, MASK_REPROMPT_DICE_TARGET, BALANCED_ROLLOUT_TARGET,
    LEGACY_TRANSITION_ROLLOUT_TARGET, TRANSITION_ROLLOUT_TARGET,
)


def validate_quality_initialization(provenance, initialization_mode):
    """Keep propagation-supervised scorers tied to their training prompt path."""
    target = provenance.get("quality_target")
    mode = provenance.get("training_initialization_mode")
    if target == PROPAGATION_DICE_TARGET:
        mode = "direct_prompt"
    elif target in PROPAGATION_DICE_TARGETS and mode != "mask_reprompt":
        raise ValueError("FGPI rollout supervision lacks mask-reprompt provenance")
    if target in PROPAGATION_DICE_TARGETS and mode != initialization_mode:
        raise ValueError(f"FGPI quality scorer was trained with {mode}, got {initialization_mode}")


def _select_tokens(features, probability, eligible, count, *, proximity=None):
    """Diversify among confident tokens with spatial spacing and cosine distance."""
    height, width = probability.shape
    yx = torch.as_tensor(np.argwhere(eligible), device=features.device)
    if len(yx) == 0:
        return []
    y, x = yx.T
    confidence = probability[y, x]
    weights = torch.ones_like(confidence) if proximity is None else proximity[y, x]
    tokens = F.normalize(features[:, y, x].T, dim=1)
    positions = yx.float() / yx.new_tensor([height, width])
    available = torch.ones_like(confidence, dtype=torch.bool)
    separation = max(2.0 / min(height, width), 0.025)
    chosen = []
    diversity = torch.ones_like(confidence)
    for _ in range(count):
        if not available.any():
            break
        score = (confidence if not chosen else confidence + 0.25 * diversity) * weights
        index = int(score.masked_fill(~available, -torch.inf).argmax())
        chosen.append(tuple(yx[index].tolist()))
        diversity = torch.minimum(diversity, (1 - tokens @ tokens[index]) / 2)
        available &= (positions - positions[index]).square().sum(1) >= separation ** 2
    return chosen


@torch.no_grad()
def learned_candidate(head, features, image_hw, *, gate, positives, negatives,
                      eligible_mask=None, return_positive_support=False):
    """Return box-free points and a heatmap quality descriptor for one frame."""
    if features.ndim == 4 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 3:
        raise ValueError("Acquisition requires one frame of encoder features")
    output = head(features)
    if "point_logits" in output:
        maps = output["point_logits"][0].sigmoid().float().cpu()
        if not torch.isfinite(maps).all():
            raise FloatingPointError("Non-finite FGPI point heatmaps")
        positive_map, negative_map = maps
        xs, ys, eligible = _point_grid(positive_map, image_hw, eligible_mask)
        tokens = features.float().cpu()
        details = {"visible_eligible_fraction": float(eligible.mean())}
        if not isinstance(gate, CandidateQualityGate):
            raise ValueError("Learned point maps require CandidateQualityGate")
        descriptor = head.quality_descriptor(
            output["quality_features"], output["point_logits"], eligible)
        positive_eligible = eligible & (
            positive_map.numpy() >= gate.positive_heatmap_threshold)
        if return_positive_support:
            details["positive_support_grid"] = (positive_eligible, eligible, xs, ys)
        positive = _select_tokens(tokens, positive_map, positive_eligible, positives)
        background = (eligible
                      & (negative_map.numpy() >= gate.negative_heatmap_threshold)
                      & (negative_map.numpy() > positive_map.numpy()))
        for y, x in positive:
            background[y, x] = False
        negative = _select_tokens(tokens, negative_map, background, negatives)
        details.update(positive_point_count=len(positive), negative_point_count=len(negative))
        if not positive or (not gate.variable_point_counts and (
                len(positive) != positives or len(negative) != negatives)):
            return None, dict(details, reason="insufficient_spatial_tokens"), descriptor
        prompt = {
            "box_xyxy": None,
            "point_coords": [[float(xs[x]), float(ys[y])] for y, x in positive + negative],
            # Variable-count mode treats the configured budgets as maxima.
            # The prompt must describe the points that were actually selected.
            "point_labels": [1] * len(positive) + [0] * len(negative),
            "mode": "box_free",
            "decision": "augmented",
            "selection_strategy": "learned_positive_negative_heatmaps",
        }
        return prompt, details, descriptor
    probability = output["foreground_logits"][0, 0].sigmoid().float().cpu()
    presence = float(output["objectness_logits"][0].sigmoid())
    if not (0 <= presence <= 1 and torch.isfinite(probability).all()):
        raise FloatingPointError("Non-finite FGPI acquisition output")
    probability_np = probability.numpy()
    xs, ys, eligible = _point_grid(probability, image_hw, eligible_mask)
    support = probability_np >= gate.foreground
    area = float(support.mean())
    details = {"objectness": presence, "foreground_fraction": area,
               "largest_component_fraction": 0.0,
               "visible_eligible_fraction": float(eligible.mean())}
    if presence < gate.objectness:
        return None, dict(details, reason="objectness_below_gate"), probability

    # Only visible confident support can define the object. This prevents a
    # dark border or another ineligible region from becoming the dominant
    # component that supplies positive prompts.
    components, _ = label(support & eligible, structure=np.ones((3, 3)))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    component = int(sizes.argmax()) if len(sizes) > 1 else 0
    compact_area = float(sizes[component] / support.size) if component else 0.0
    details["largest_component_fraction"] = compact_area
    if compact_area < gate.min_area or area > gate.max_area:
        return None, dict(details, reason="foreground_component_area_out_of_range"), probability
    # Points must come from the dominant confident component. Falling back to
    # arbitrary visible-field pixels turns uncertainty into false positives.
    positive_region = components == component
    tokens = features.float().cpu()
    positive = _select_tokens(tokens, probability, positive_region, positives)
    # Negative points should be informative boundary/background evidence. Do
    # not replace a missing background region with arbitrary visible pixels.
    # Prefer nearby tissue while allowing for a wide band of uncertain pixels
    # between the confident foreground and background.
    background_region = eligible & (probability_np <= gate.background)
    distance = distance_transform_edt(~positive_region)
    proximity = torch.from_numpy(1.0 / (1.0 + distance)).float()
    negative = _select_tokens(tokens, 1 - probability,
                              background_region, negatives,
                              proximity=proximity)
    if len(positive) != positives or len(negative) != negatives:
        return None, dict(details, reason="insufficient_spatial_tokens"), probability
    coords = [[float(xs[x]), float(ys[y])] for y, x in positive + negative]
    details["reason"] = "learned_current_frame_foreground"
    details["positive_confidence"] = float(probability[tuple(zip(*positive))].mean()) if positive else 0.0
    details["negative_confidence"] = float((1 - probability[tuple(zip(*negative))]).mean()) if negative else 0.0
    return {
        "box_xyxy": None,
        "point_coords": coords,
        "point_labels": [1] * positives + [0] * negatives,
        "mode": "box_free", "decision": "augmented",
        "selection_strategy": "dominant_component_proximity_spatial_cosine_v2",
        **details,
    }, details, probability


def _point_grid(probability, image_hw, eligible_mask):
    height, width = image_hw
    h, w = probability.shape
    xs = np.minimum(width - 1.0, (np.arange(w) + 0.5) * width / w)
    ys = np.minimum(height - 1.0, (np.arange(h) + 0.5) * height / h)
    eligible = np.ones((h, w), dtype=bool)
    if eligible_mask is not None:
        eligible_mask = np.asarray(eligible_mask, dtype=bool)
        if eligible_mask.shape != (height, width):
            raise ValueError("eligible_mask must match the source image shape")
        eligible = eligible_mask[np.ix_(ys.astype(int), xs.astype(int))]
    return xs, ys, eligible


def acquisition_checkpoint(head, gate, provenance):
    if isinstance(head, MultiScaleForegroundAcquisitionHead):
        format_name = ("adeseg_fgpi_acquisition_v5" if head.learned_points
                       else "adeseg_fgpi_acquisition_v3")
        if head.learned_points and not isinstance(gate, CandidateQualityGate):
            raise ValueError("Learned points require a calibrated candidate quality gate")
        if head.learned_points and provenance.get("quality_target") not in (
                DECODED_DICE_TARGET, *PROPAGATION_DICE_TARGETS):
            raise ValueError("Learned points require decoded Dice supervision")
        if head.learned_points:
            provenance = dict(provenance, quality_input=HEATMAP_QUALITY_INPUT)
    else:
        format_name = ("adeseg_fgpi_acquisition_v1" if head.in_channels == 32
                       else "adeseg_fgpi_acquisition_v2")
    return {"format": format_name,
            "in_channels": head.in_channels,
            "state_dict": head.state_dict(),
            "hidden_channels": head.hidden_channels,
            "spatial_context": getattr(head, "spatial_context", False),
            "joint_presence": getattr(head, "joint_presence", False),
            "stage_width": getattr(head, "stage_width", None),
            "feature_grid": getattr(head, "feature_grid", "middle"),
            "gate": None if gate is None else asdict(gate), "provenance": provenance}


def load_acquisition_checkpoint(path, *, backbone_sha256, lean_source_revision, device,
                                initialize_training=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    formats = {"adeseg_fgpi_acquisition_v1": 32, "adeseg_fgpi_acquisition_v2": 96,
               "adeseg_fgpi_acquisition_v3": 352, "adeseg_fgpi_acquisition_v4": 352,
               "adeseg_fgpi_acquisition_v5": 352}
    channels = formats.get(payload["format"])
    if channels is None or payload.get("in_channels", 32) != channels:
        raise ValueError("Unsupported FGPI acquisition checkpoint")
    provenance = payload["provenance"]
    if (provenance["backbone_sha256"] != backbone_sha256
            or provenance["lean_source_revision"] != lean_source_revision):
        raise ValueError("FGPI head was trained with different Lean-SAM2 features")
    legacy_quality = payload["format"] == "adeseg_fgpi_acquisition_v4"
    learned_points = legacy_quality or payload["format"] == "adeseg_fgpi_acquisition_v5"
    if legacy_quality and not initialize_training:
        raise ValueError("Decoded-mask FGPI quality requires retraining for heatmap inference")
    if learned_points and not legacy_quality and provenance.get("quality_input") != HEATMAP_QUALITY_INPUT:
        raise ValueError("FGPI checkpoint lacks heatmap quality input provenance")
    if channels == 352:
        head = MultiScaleForegroundAcquisitionHead(
            payload["hidden_channels"], payload.get("stage_width") or 32,
            learned_points=learned_points, feature_grid=payload.get("feature_grid", "middle"))
    else:
        head = ForegroundAcquisitionHead(
            channels, payload["hidden_channels"], spatial_context=payload.get("spatial_context", False),
            joint_presence=payload.get("joint_presence", False))
    state = payload["state_dict"]
    if legacy_quality:
        point_state = {key: value for key, value in state.items() if not key.startswith("quality.")}
        missing, unexpected = head.load_state_dict(point_state, strict=False)
        if set(missing) != {f"quality.{key}" for key in head.quality.state_dict()} or unexpected:
            raise ValueError("Invalid legacy FGPI point weights")
    else:
        head.load_state_dict(state)
    gate = None
    if learned_points:
        if provenance.get("quality_target") not in (
                DECODED_DICE_TARGET, *PROPAGATION_DICE_TARGETS):
            raise ValueError("FGPI checkpoint lacks decoded Dice supervision")
        if payload["gate"] is None:
            raise ValueError("Missing calibrated candidate quality gate")
        # v4 checkpoints created before heatmap thresholds were persisted only
        # contain the quality threshold and point budgets. Keep those artifacts
        # loadable while using the current calibrated heatmap defaults.
        gate_values = dict(payload["gate"])
        gate_values.setdefault("positive_heatmap_threshold", 0.5)
        gate_values.setdefault("negative_heatmap_threshold", 0.5)
        gate = CandidateQualityGate(**gate_values)
    elif payload["gate"] is not None:
        gate_values = dict(payload["gate"])
        # Older acquisition checkpoints also stored recovery settings.
        gate_values.pop("min_appearance_similarity", None)
        gate_values.pop("max_centroid_jump", None)
        gate = AcquisitionGate(**gate_values)
    return head.to(device).eval().requires_grad_(False), gate, provenance
