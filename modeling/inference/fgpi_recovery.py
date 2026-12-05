"""Causal point-only recovery for automatic Lean-SAM2 propagation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

from modeling.modules.fgpi.acquisition_head import (
    CandidateQualityGate,
    early_image_feature,
    learned_candidate,
    visible_field_mask,
)


@dataclass(frozen=True)
class RecoveryPolicy:
    decoder_iou: float = 0.5
    point_agreement: float = 0.5
    temporal_iou: float = 0.2
    reactivation_iou: float = 0.4
    blend_weight: float = 0.5
    blend_min_candidate_iou: float = 0.5

    def __post_init__(self):
        if not 0 < self.blend_weight < 1:
            raise ValueError("blend_weight must be in (0, 1)")
        if not 0 < self.blend_min_candidate_iou <= 1:
            raise ValueError("blend_min_candidate_iou must be in (0, 1]")


def _mask_iou(a, b):
    if b is None:
        return 0.0
    return float(np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1))


class FGPIRecovery:
    """Compare current FGPI evidence with the live trajectory without reprompting it."""

    def __init__(self, predictor, head, gate, *, mode, policy=RecoveryPolicy()):
        from sam2.modeling.sam2_base import SAM2Base

        if not isinstance(gate, CandidateQualityGate) or mode not in (
                "frame_only", "memory", "blend"):
            raise ValueError("FGPI recovery requires learned points and a valid recovery mode")
        if not predictor.directly_add_no_mem_embed:
            raise ValueError("FGPI recovery requires Lean's direct no-memory embedding")
        self.predictor = predictor
        # Bypass the video wrapper, whose decoder mutates SWR history.
        self.decode = SAM2Base._forward_sam_heads.__get__(predictor)
        self.head = head
        self.gate = gate
        self.mode = mode
        self.policy = policy
        self.events = []
        self.previous_mask = None
        self.pending = None
        self.frame_only_output = None

    def output_logits(self, index, logits):
        """Observe the actual trajectory and substitute the export-only result."""
        if self.frame_only_output is not None:
            selected_index, replacement = self.frame_only_output
            if selected_index != index:
                raise RuntimeError("FGPI frame-only replacement does not match current frame")
            self.frame_only_output = None
            logits = replacement
        # Continuity for the next frame must use the mask that was actually
        # emitted. Otherwise frame-only recovery validates against stale native
        # logits even though the corrected mask was accepted for this frame.
        self.previous_mask = logits[0, 0].detach().float().cpu().numpy() > 0
        return logits

    @contextmanager
    def route(self, state, frames, *, first_propagation, available_source):
        predictor = self.predictor
        name = "_encode_memory_in_output"
        if name in vars(predictor):
            raise RuntimeError("FGPI recovery already has a competing memory-write hook")
        native = getattr(predictor, name)

        def write(features, sizes, points, run_encoder, high, presence, output):
            if run_encoder and points is None and output["mask_inputs"] is None:
                (index, (_, backbone)), = state["cached_features"].items()
                if index >= first_propagation and frames[index].frame_index >= available_source:
                    candidate = self._recover(state, index, frames[index], backbone, output)
                    if candidate is not None:
                        low, corrected_high, pointer, corrected_presence, source_logits = candidate
                        if self.mode in ("memory", "blend"):
                            high, presence = corrected_high, corrected_presence
                            output.update(pred_masks=low, pred_masks_high_res=high,
                                          obj_ptr=pointer, object_score_logits=presence)
                            swr = getattr(predictor, "mem_info", None)
                            if swr is not None:
                                swr["mask_region"][-1] = predictor._maybe_dilate_swr_mask(low)
                                swr["obj_scores"][-1] = presence.detach()
                        else:
                            self.frame_only_output = index, source_logits
            return native(features, sizes, points, run_encoder, high, presence, output)

        setattr(predictor, name, write)
        try:
            yield
        finally:
            delattr(predictor, name)

    def _recover(self, state, index, frame, backbone, output):
        if frame.mask_path is not None:
            raise ValueError("FGPI recovery accepts image-only frames")
        predictor = self.predictor
        height, width = state["video_height"], state["video_width"]
        _, native_logits = predictor._get_orig_video_res_output(state, output["pred_masks"])
        native = native_logits[0, 0].detach().float().cpu().numpy() > 0
        levels = backbone["backbone_fpn"]
        early = early_image_feature(backbone, self.head.in_channels,
                                    feature_grid=self.head.feature_grid)
        with Image.open(frame.image_path) as image:
            visible = visible_field_mask(np.asarray(image.convert("RGB")))
        proposal, details, descriptor = learned_candidate(
            self.head, early, (height, width), gate=self.gate, positives=self.gate.positives,
            negatives=self.gate.negatives, eligible_mask=visible)
        previous_pending, self.pending = self.pending, None
        event = {"frame_index": frame.frame_index, "accepted": False}
        self.events.append(event)
        if proposal is None:
            event["reason"] = details["reason"]
            return None

        coords = np.asarray(proposal["point_coords"], dtype=np.float32)
        labels = np.asarray(proposal["point_labels"])
        x, y = coords[labels == 1].astype(int).T
        native_support = float(native[y, x].mean())
        quality = float(self.head.quality_logit(descriptor).sigmoid().item())
        event.update(propagated_point_support=native_support, fgpi_quality=quality)
        if native_support >= self.policy.point_agreement:
            event["reason"] = "propagated_mask_supported"
            return None
        if not 0 <= quality <= 1 or quality < self.gate.threshold:
            event["reason"] = "fgpi_quality_below_threshold"
            return None

        point_coords = torch.as_tensor(coords, device=early.device)
        point_coords = point_coords * (
            predictor.image_size / point_coords.new_tensor([width, height]))
        points = {
            "point_coords": point_coords.unsqueeze(0),
            "point_labels": torch.as_tensor(labels, dtype=torch.int32, device=early.device)[None],
        }
        levels = levels[-predictor.num_feature_levels:]
        features = levels[-1] + predictor.no_mem_embed.reshape(1, -1, 1, 1)
        _, _, ious, low, high, pointer, presence = self.decode(
            features, point_inputs=points, high_res_features=levels[:-1] or None,
            multimask_output=predictor._use_multimask(True, points))
        _, source_logits = predictor._get_orig_video_res_output(state, low)
        candidate = source_logits[0, 0].detach().float().cpu().numpy() > 0
        predicted_iou = float(ious.max().item())
        support = float(candidate[y, x].mean())
        native_present = bool(native.any())
        joint_quality = (quality * predicted_iou) ** 0.5 if 0 <= predicted_iou <= 1 else None
        event.update(decoder_predicted_iou=predicted_iou if np.isfinite(predicted_iou) else None,
                     candidate_point_support=support, propagated_present=native_present,
                     candidate_quality_score=joint_quality)
        if (joint_quality is None or not float(presence.item()) > 0
                or support < self.policy.point_agreement):
            event["reason"] = "candidate_lacks_decoder_or_point_support"
            return None

        track_iou = _mask_iou(candidate, self.previous_mask)
        current_iou = _mask_iou(candidate, native)
        # A localized track can drift to a different region while still
        # predicting foreground. Require consecutive corroboration there too.
        disagrees = current_iou < self.policy.temporal_iou
        if disagrees:
            self.pending = index, candidate
        previous = (previous_pending[1] if previous_pending is not None
                    and previous_pending[0] == index - 1 else None)
        proposal_iou = _mask_iou(candidate, previous)
        event.update(temporal_iou=track_iou, propagated_candidate_iou=current_iou,
                     consecutive_candidate_iou=proposal_iou)
        if (native_present and predicted_iou >= self.policy.decoder_iou
                and track_iou >= self.policy.temporal_iou):
            reason = "track_continuity_confirmed"
        elif (not native_present and predicted_iou >= self.policy.decoder_iou
              and track_iou >= self.policy.reactivation_iou):
            # A native empty mask can be a transient propagation failure.  If
            # the current-frame point candidate is strong and still overlaps
            # the last emitted track, recover immediately instead of waiting
            # for a second candidate frame.  This uses only causal state.
            reason = "reactivated_track_confirmed"
        elif (disagrees and joint_quality >= self.policy.decoder_iou
              and proposal_iou >= self.policy.reactivation_iou):
            reason = "consecutive_candidates_confirmed"
        else:
            event["reason"] = "candidate_lacks_temporal_confirmation"
            return None
        event.update(accepted=True, reason=reason)
        if self.mode == "blend":
            weight = self.policy.blend_weight
            mixed_low = torch.lerp(output["pred_masks"].to(low), low, weight)
            _, mixed_source = predictor._get_orig_video_res_output(state, mixed_low)
            mixed_array = mixed_source[0, 0].detach().float().cpu().numpy()
            mixed_mask = mixed_array > 0
            mixed_support = float(mixed_mask[y, x].mean())
            mixed_candidate_iou = _mask_iou(mixed_mask, candidate)
            blend_applied = (bool(np.isfinite(mixed_array).all())
                             and mixed_support >= self.policy.point_agreement
                             and mixed_candidate_iou >= self.policy.blend_min_candidate_iou)
            if blend_applied:
                low, source_logits = mixed_low, mixed_source
                high = torch.lerp(output["pred_masks_high_res"].to(high), high, weight)
            event.update(blend_applied=blend_applied, blend_point_support=mixed_support,
                         blend_candidate_iou=mixed_candidate_iou,
                         correction_weight=weight if blend_applied else 1.0)
        return low, high, pointer, presence, source_logits
