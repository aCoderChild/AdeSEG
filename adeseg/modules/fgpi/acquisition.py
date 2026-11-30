"""Learned foreground acquisition for box-free FGPI recovery.

The acquisition head is intentionally small.  LeanSAM2 features stay frozen
and only this head is trained on segmentation masks. The head predicts spatial
foreground support and frame-level objectness.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, binary_opening, distance_transform_edt, label

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PromptRetention:
    """Small deterministic hysteresis gate for frame-to-frame prompt clusters."""

    keep_threshold: float = 0.5
    replace_threshold: float = 0.7

    def __post_init__(self):
        if not (0 <= self.keep_threshold < self.replace_threshold <= 1):
            raise ValueError("Prompt retention thresholds must satisfy 0<=keep<replace<=1")

    def select(self, previous, candidate, *, previous_score, candidate_score):
        if previous is None:
            return candidate if candidate_score >= self.keep_threshold else None
        if previous_score >= self.keep_threshold:
            return candidate if candidate_score >= self.replace_threshold else previous
        return candidate if candidate_score >= self.keep_threshold else None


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
    """Fuse the frozen fine, mid, and deep Lean-SAM2 FPN stages."""

    stage_channels = (32, 64, 256)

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
            nn.Conv2d(stage_width * len(self.stage_channels), hidden_channels, 3, padding=1,
                      bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(channels, stage_width, 1, bias=False)
            for channels in self.stage_channels
        )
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
        pooled = torch.cat((hidden.mean(dim=(2, 3)), hidden.amax(dim=(2, 3))), dim=1)
        objectness_logits = self.objectness(pooled).squeeze(1)
        if image_hw is not None:
            if len(image_hw) != 2 or any(type(x) is not int or x < 2 for x in image_hw):
                raise ValueError("image_hw must contain two positive integer dimensions")
            foreground_logits = F.interpolate(
                foreground_logits, size=image_hw, mode="bilinear", align_corners=False)
        return {"foreground_logits": foreground_logits, "objectness_logits": objectness_logits}


def acquisition_loss(output, mask, *, objectness=None, dice_weight=1.0,
                     objectness_weight=0.25):
    """Compute dense BCE plus Dice loss and optional frame objectness loss."""
    if not isinstance(output, dict) or "foreground_logits" not in output:
        raise ValueError("output must come from ForegroundAcquisitionHead")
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


def early_image_feature(backbone, channels=32):
    """Get the native projected Lean-SAM2 feature used by FGPI."""
    levels = backbone["backbone_fpn"]
    if [v.shape[1] for v in levels] != [32, 64, 256]:
        raise RuntimeError("Pinned Lean early-FPN 32/64/256 contract changed")
    fine, coarse, deep = levels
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
    min_appearance_similarity: float = 0.35
    max_centroid_jump: float = 0.45

    def __post_init__(self):
        if not (0 < self.objectness < 1 and 0 < self.background < 0.5
                < self.foreground < 1 and 0 < self.min_area < self.max_area < 1
                and 0 <= self.min_appearance_similarity < 1
                and 0 < self.max_centroid_jump <= 1):
            raise ValueError("Invalid FGPI acquisition gate")


def _select_tokens(features, probability, eligible, count, *, selected=()):
    """Diversify among confident tokens with spatial spacing and cosine distance."""
    height, width = probability.shape
    yx = torch.as_tensor(np.argwhere(eligible), device=features.device)
    if len(yx) == 0:
        return []
    y, x = yx.T
    confidence = probability[y, x]
    # Limit diversity search to confident candidates. Preserve enough sites
    # for the requested point budget even in small components.
    cutoff = confidence.max() - 0.10
    keep = confidence >= cutoff
    if int(keep.sum()) < count:
        keep = torch.ones_like(keep)
    yx, confidence = yx[keep], confidence[keep]
    y, x = yx.T
    tokens = F.normalize(features[:, y, x].T, dim=1)
    positions = yx.float() / yx.new_tensor([height, width])
    available = torch.ones_like(confidence, dtype=torch.bool)
    separation = max(2.0 / min(height, width), 0.025)
    if selected:
        other = positions.new_tensor(selected) / yx.new_tensor([height, width])
        available &= ((positions[:, None] - other).square().sum(-1)
                      >= separation ** 2).all(1)
    chosen = []
    diversity = torch.ones_like(confidence)
    for _ in range(count):
        if not available.any():
            break
        score = confidence if not chosen else confidence + 0.25 * diversity
        index = int(score.masked_fill(~available, -torch.inf).argmax())
        chosen.append(tuple(yx[index].tolist()))
        diversity = torch.minimum(diversity, (1 - tokens @ tokens[index]) / 2)
        available &= (positions - positions[index]).square().sum(1) >= separation ** 2
    return chosen


@torch.no_grad()
def learned_candidate(head, features, image_hw, *, gate, positives, negatives,
                      eligible_mask=None):
    """Return box-free points, scalar diagnostics and the dense foreground map."""
    return _point_candidates(head, features, image_hw, gate, positives, negatives,
                             eligible_mask, clustered=False)


@torch.no_grad()
def clustered_candidates(head, features, image_hw, *, gate, eligible_mask,
                         positives=5, negatives=5, output=None):
    """Return prompts with a shared foreground cluster and two background choices."""
    candidates, _, _ = _point_candidates(
        head, features, image_hw, gate, positives, negatives, eligible_mask,
        clustered=True, output=output)
    return candidates


def _point_candidates(head, features, image_hw, gate, positives, negatives,
                      eligible_mask, *, clustered, output=None):
    if features.ndim == 4 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 3:
        raise ValueError("Acquisition requires one frame of encoder features")
    if output is None:
        output = head(features)
    probability = output["foreground_logits"][0, 0].sigmoid().float().cpu()
    presence = float(output["objectness_logits"][0].sigmoid())
    if not (0 <= presence <= 1 and torch.isfinite(probability).all()):
        raise FloatingPointError("Non-finite FGPI acquisition output")
    probability_np = probability.numpy()
    height, width = image_hw
    h, w = probability.shape
    xs = np.minimum(width - 1.0, (np.arange(w) + 0.5) * width / w)
    ys = np.minimum(height - 1.0, (np.arange(h) + 0.5) * height / h)
    eligible = np.ones_like(probability_np, dtype=bool)
    if eligible_mask is not None:
        eligible_mask = np.asarray(eligible_mask, dtype=bool)
        if eligible_mask.shape != (height, width):
            raise ValueError("eligible_mask must match the source image shape")
        eligible = eligible_mask[np.ix_(ys.astype(int), xs.astype(int))]
    support = probability_np >= gate.foreground
    area = float(support.mean())
    details = {"objectness": presence, "foreground_fraction": area,
               "largest_component_fraction": 0.0,
               "visible_eligible_fraction": float(eligible.mean())}
    components, _ = label(support & eligible if clustered else support,
                          structure=np.ones((3, 3)))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    component = int(sizes.argmax()) if len(sizes) > 1 else 0
    compact_area = float(sizes[component] / support.size) if component else 0.0
    details["largest_component_fraction"] = compact_area
    positive_region = support & eligible
    if clustered and component:
        positive_region = components == component
    if not positive_region.any():
        positive_region = eligible
    tokens = features.float().cpu()
    positive = _select_tokens(tokens, probability, positive_region, positives)
    if not clustered and eligible_mask is not None and len(positive) < positives:
        positive = _select_tokens(tokens, probability, eligible, positives)
    background_region = eligible & (probability_np <= gate.background)
    if int(background_region.sum()) < negatives:
        background_region = eligible
    negative = _select_tokens(tokens, 1 - probability,
                              background_region, negatives,
                              selected=positive)
    if clustered:
        nearby = []
        if component:
            distance = distance_transform_edt(~positive_region)
            band = eligible & (distance >= 3) & (distance <= 20) & (probability_np < 0.35)
            nearby = _select_tokens(tokens, 1 - probability, band, negatives, selected=positive)
        candidates = {}
        for strategy, background in (("nearby", nearby), ("global", negative)):
            if positive and background:
                candidates[strategy] = {
                    "point_coords": [[float(xs[x]), float(ys[y])] for y, x in positive + background],
                    "point_labels": [1] * len(positive) + [0] * len(background),
                }
        return candidates, details, probability
    # A finite map with spatial variation can always supply the requested
    # points. This keeps uncertainty in the later probabilistic admission
    # score instead of converting it into an early hard rejection.
    if len(positive) != positives or len(negative) != negatives:
        return None, dict(details, reason="insufficient_spatial_tokens"), probability
    coords = [[float(xs[x]), float(ys[y])] for y, x in positive + negative]
    details["reason"] = "learned_current_frame_foreground"
    details["positive_confidence"] = float(probability[tuple(zip(*positive))].mean()) if positive else 0.0
    details["negative_confidence"] = float((1 - probability[tuple(zip(*negative))]).mean()) if negative else 0.0
    return {
        "box_xyxy": None, "point_coords": coords,
        "point_labels": [1] * positives + [0] * negatives,
        "mode": "box_free", "decision": "augmented",
        "selection_strategy": ("visible_field_confidence_spatial_cosine_v1"
                               if eligible_mask is not None else "confidence_spatial_cosine_v1"),
        **details,
    }, details, probability


def acquisition_checkpoint(head, gate, provenance):
    if isinstance(head, MultiScaleForegroundAcquisitionHead):
        format_name = "adeseg_fgpi_acquisition_v3"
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
            "gate": None if gate is None else asdict(gate), "provenance": provenance}


def load_acquisition_checkpoint(path, *, backbone_sha256, lean_source_revision, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    formats = {"adeseg_fgpi_acquisition_v1": 32, "adeseg_fgpi_acquisition_v2": 96,
               "adeseg_fgpi_acquisition_v3": 352}
    channels = formats.get(payload["format"])
    if channels is None or payload.get("in_channels", 32) != channels:
        raise ValueError("Unsupported FGPI acquisition checkpoint")
    provenance = payload["provenance"]
    if (provenance["backbone_sha256"] != backbone_sha256
            or provenance["lean_source_revision"] != lean_source_revision):
        raise ValueError("FGPI head was trained with different Lean-SAM2 features")
    if payload["format"] == "adeseg_fgpi_acquisition_v3":
        head = MultiScaleForegroundAcquisitionHead(
            payload["hidden_channels"], payload.get("stage_width") or 32)
    else:
        head = ForegroundAcquisitionHead(
            channels, payload["hidden_channels"], spatial_context=payload.get("spatial_context", False),
            joint_presence=payload.get("joint_presence", False))
    head.load_state_dict(payload["state_dict"])
    gate = None if payload["gate"] is None else AcquisitionGate(**payload["gate"])
    return head.to(device).eval().requires_grad_(False), gate, provenance
