"""Produce frozen automatic Lean-SAM2 masks from FGPI and optional YOLO prompts.

This is the *same* pinned Lean-SAM2 Hiera-B+ backbone as the downstream
multiscale memory-write experiment. Only image-only manifest rows and
authenticated YOLO detections are read; no ground-truth paths are accepted.
The resulting first-frame binary mask is frozen and independently hashed.
No later-frame propagation is run by this prompt producer.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from modeling.device import resolve_device
from modeling.prompts.seed_ranking import SeedRanker, detector_mask_containment
from modeling.modules.fgpi import FGPI, FGPIConfig
from modeling.modules.fgpi.acquisition_head import (
    CandidateQualityGate, early_image_feature, load_acquisition_checkpoint, visible_field_mask,
    PROPAGATION_DICE_TARGETS,
)
from datasets.video import load_manifest, stage_frames
from scripts.detection_provenance import load_detector_records, verify_detection_export
from scripts.export_yolo_detections import (
    predict_detection, validate_detector_parameters, write_detection_export,
)
from scripts.run_lean_memory_fusion_ablation import file_sha256, require_digest


PROTOCOL = "adeseg_lean_acquisition_fgpi_frozen_initial_mask_v22"
HEATMAP_PROMPT_MODE = "heatmap_points_with_optional_yolo_box"
FGPI_CONFIRMATION_IOU = 0.20
FGPI_STRONG_CONFIRMATION_IOU = 0.40
PROMPT_MODE_ORDER = ("combined", "box_only", "box_free")
PROMPT_STATUS_RANK = {
    "admitted": 3,
    "admitted_immediately": 3,
    "confirms_previous": 3,
    "box_provisional_confirmed": 3,
    "confirmation_pending": 2,
    "candidate_pending": 1,
    "temporal_mismatch": 1,
    "box_provisional": 0.5,
}
SOFT_ACQUISITION = {
    "foreground_power": 1.0,
    "defer_score": 0.20,
    "temperature": 0.12,
    "detector_logit_weight": 1.5,
    "oversize_penalty_power": 0.5,
    "evidence_decay": 0.30,
    "evidence_threshold": 0.65,
    "calibration": "uncalibrated_decoded_mask_score",
}


def _soft_iou(probability, coverage):
    intersection = (probability * coverage).sum()
    union = (probability + coverage - probability * coverage).sum()
    return float(intersection / union.clamp_min(1e-6))


def accumulate_evidence(previous, weight):
    """A bounded mean, with zero support on frames without a decoded mask."""
    decay = SOFT_ACQUISITION["evidence_decay"]
    return decay * previous + (1.0 - decay) * weight


def score_acquisition(mask, foreground, objectness, detection):
    """Measure how much early-feature evidence supports the decoded mask."""
    h, w = foreground.shape
    height, width = mask.shape
    coverage = F.interpolate(
        torch.from_numpy(mask).float()[None, None], size=(h, w), mode="area")[0, 0]
    policy = SOFT_ACQUISITION
    # Discount diffuse foreground responses that can otherwise reward mask spill.
    mask_iou = _soft_iou(foreground.pow(policy["foreground_power"]), coverage)
    foreground_mass = float(foreground.mean())
    mask_area = float(coverage.mean())
    # Penalize only masks that are larger than the early-feature support. The
    # fractional power keeps this as a soft preference instead of a size gate.
    oversize_ratio = min(1.0, foreground_mass / max(mask_area, 1e-6))
    extent_support = oversize_ratio ** policy["oversize_penalty_power"]
    containment = None
    detector_logit = 0.0
    if detection is not None:
        x0, y0, x1, y1 = detection["box_xyxy"]
        # Fractional cell coverage keeps agreement continuous in box coordinates.
        x = torch.arange(w, dtype=foreground.dtype)
        y = torch.arange(h, dtype=foreground.dtype)
        x_coverage = ((x + 1).clamp(max=x1 * w / width)
                      - x.clamp(min=x0 * w / width)).clamp_min(0)
        y_coverage = ((y + 1).clamp(max=y1 * h / height)
                      - y.clamp(min=y0 * h / height)).clamp_min(0)
        box_coverage = y_coverage[:, None] * x_coverage[None, :]
        containment = float((coverage * box_coverage).sum() / coverage.sum().clamp_min(1e-6))
        detector_logit = policy["detector_logit_weight"] * detection["confidence"] * (
            2 * containment - 1)
    score = objectness * mask_iou * extent_support
    logit = (score - policy["defer_score"]) / policy["temperature"] + detector_logit
    return {
        "soft_foreground_iou": mask_iou,
        "foreground_mass": foreground_mass,
        "mask_area": mask_area,
        "oversize_ratio": oversize_ratio,
        "extent_support": extent_support,
        "detector_mask_containment": containment,
        "detector_admission_logit_shift": detector_logit,
        "acquisition_score": score,
        "admission_weight": 1 / (1 + math.exp(-logit)),
    }


def load_admission_calibration(path):
    """Load a frozen candidate-quality logistic calibration."""
    payload = json.loads(Path(path).read_text(encoding="utf8"))
    required = ("features", "mean", "scale", "coefficients", "intercept", "calibration")
    if any(key not in payload for key in required):
        raise ValueError("Admission calibration is missing required fields")
    if payload["features"] != ["objectness", "sam2_predicted_iou",
                                "soft_foreground_iou", "log_mask_area"]:
        raise ValueError("Unsupported admission calibration features")
    if any(len(payload[key]) != 4 for key in ("mean", "scale", "coefficients")):
        raise ValueError("Admission calibration vectors must have length four")
    if any(not math.isfinite(value) for key in ("mean", "scale", "coefficients")
           for value in payload[key]) or not math.isfinite(payload["intercept"]):
        raise ValueError("Admission calibration parameters must be finite")
    if any(scale <= 0 for scale in payload["scale"]):
        raise ValueError("Admission calibration scales must be positive")
    if not 0 <= payload["calibration"]["threshold"] <= 1:
        raise ValueError("Admission calibration threshold must be in [0, 1]")
    return payload


def learned_admission_weight(objectness, scores, predicted_iou, calibration):
    """Apply the frozen logistic candidate-quality model to one decoded mask."""
    if predicted_iou is None:
        raise ValueError("Learned admission requires SAM2 predicted IoU")
    values = np.asarray([
        objectness, predicted_iou, scores["soft_foreground_iou"],
        math.log(max(scores["mask_area"], 1e-6)),
    ], dtype=float)
    normalized = (values - np.asarray(calibration["mean"], dtype=float)) / np.asarray(
        calibration["scale"], dtype=float)
    logit = float(np.dot(normalized, calibration["coefficients"]) + calibration["intercept"])
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, logit))))


def mask_iou(first, second):
    """Return binary IoU between decoded seed candidates."""
    if first.shape != second.shape or first.ndim != 2 or second.ndim != 2:
        raise ValueError("Candidate masks must have matching image geometry")
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / max(int(union), 1))


def admission_policy(decoder_iou_threshold=None, calibration=None, *, gate=None,
                     min_yolo_containment=None, quality_target=None,
                     quality_threshold=None, prefer_confirmed_quality=False,
                     confirm_with_detector=False, single_frame_confirmation=False,
                     require_box_fgpi_support=False, unified_prompts=False,
                     immediate_seed_confidence=None):
    if immediate_seed_confidence is not None and (
            not isinstance(gate, CandidateQualityGate)
            or not 0 < immediate_seed_confidence <= 1
            or unified_prompts or require_box_fgpi_support or single_frame_confirmation
            or confirm_with_detector or min_yolo_containment is not None):
        raise ValueError("Immediate seed confidence requires independent learned prompt admission")
    if unified_prompts and (not isinstance(gate, CandidateQualityGate)
                            or single_frame_confirmation):
        raise ValueError("Unified prompts require learned heatmaps and one decode per frame")
    if isinstance(gate, CandidateQualityGate):
        if decoder_iou_threshold is not None or calibration is not None:
            raise ValueError("Learned FGPI does not support legacy admission scores")
        if min_yolo_containment is not None and not 0 < min_yolo_containment <= 1:
            raise ValueError("Minimum YOLO containment must be in (0, 1]")
        threshold = gate.threshold if quality_threshold is None else quality_threshold
        if not 0 < threshold <= 1:
            raise ValueError("FGPI quality threshold must be in (0, 1]")
        score = ("short_horizon_candidate_dice" if quality_target in PROPAGATION_DICE_TARGETS
                 else "decoded_candidate_dice")
        policy = {"score": score, "quality_threshold": threshold,
                  "ranking_score": "decoder_predicted_iou",
                  "min_yolo_containment": 0.5 if min_yolo_containment is None else min_yolo_containment,
                  "box_decoder_iou_threshold": 0.5,
                  "provisional_box_decoder_iou_threshold": 0.4,
                  "confirmation_iou": FGPI_CONFIRMATION_IOU,
                  "strong_confirmation_iou": FGPI_STRONG_CONFIRMATION_IOU}
        if prefer_confirmed_quality:
            policy["confirmation_selection"] = "higher_decoder_predicted_iou"
        if confirm_with_detector:
            policy["detector_confirmation"] = {"min_confidence": 0.7, "min_box_iou": 0.6}
        if single_frame_confirmation:
            policy["same_frame_mask_iou"] = policy["strong_confirmation_iou"]
        if require_box_fgpi_support:
            policy["box_fgpi_support_threshold"] = threshold
        if gate.variable_point_counts:
            policy["variable_point_counts"] = True
        if unified_prompts:
            policy["unified_prompts"] = True
            policy["point_budgets"] = [gate.positives, gate.negatives]
        else:
            policy["temporal_confirmation"] = "same_prompt_mode"
        if immediate_seed_confidence is not None:
            policy["immediate_seed_confidence"] = immediate_seed_confidence
        return policy
    if prefer_confirmed_quality:
        raise ValueError("Confirmed-quality selection requires a learned-point FGPI checkpoint")
    if confirm_with_detector or single_frame_confirmation:
        raise ValueError("Detector confirmation requires a learned-point FGPI checkpoint")
    if require_box_fgpi_support:
        raise ValueError("Box foreground support requires a learned-point FGPI checkpoint")
    if quality_threshold is not None:
        raise ValueError("Quality threshold override requires a learned-point FGPI checkpoint")
    if min_yolo_containment is not None:
        raise ValueError("YOLO containment requires a learned-point FGPI checkpoint")
    if calibration is not None:
        if decoder_iou_threshold is not None:
            raise ValueError("Choose one FGPI admission score")
        score = "learned_logistic_v1"
        threshold = calibration["calibration"]["threshold"]
    elif decoder_iou_threshold is not None:
        score = "fgpi_presence_times_sam2_predicted_iou"
        threshold = decoder_iou_threshold
    else:
        return SOFT_ACQUISITION
    if not 0 <= threshold <= 1:
        raise ValueError("FGPI admission evidence threshold must be between 0 and 1")
    return {"score": score, "evidence_decay": SOFT_ACQUISITION["evidence_decay"],
            "evidence_threshold": threshold}


def candidate_rejection_reason(quality, containment, policy):
    minimum = policy["min_yolo_containment"]
    if ("immediate_seed_confidence" not in policy and minimum is not None
            and containment is not None and containment < minimum):
        return "candidate_outside_yolo_box"
    if quality < policy["quality_threshold"]:
        return "candidate_quality_below_threshold"
    return None


def box_candidate_evidence(predicted_iou, containment, policy, *, fgpi_support=None):
    if predicted_iou is None or not math.isfinite(predicted_iou) or containment is None:
        raise ValueError("Box-only admission requires decoder IoU and box containment")
    quality = min(1.0, max(0.0, predicted_iou))
    if ("immediate_seed_confidence" not in policy
            and containment < policy["min_yolo_containment"]):
        return quality, "candidate_outside_yolo_box"
    if "box_fgpi_support_threshold" in policy:
        if fgpi_support is None or not 0 <= fgpi_support <= 1:
            raise ValueError("Box foreground support requires a finite FGPI score in [0, 1]")
        if fgpi_support < policy["box_fgpi_support_threshold"]:
            return quality, "box_fgpi_support_below_threshold"
    if quality < policy["box_decoder_iou_threshold"]:
        return quality, "box_only_decoder_quality_below_threshold"
    return quality, None


def confirmation_status(overlap, reason, policy, *, anchor_overlap=None,
                        mode=None, pending_mode=None):
    strong = policy["strong_confirmation_iou"]
    if reason is not None:
        if (reason == "box_only_decoder_quality_below_threshold"
                and mode == pending_mode == "box_only" and overlap is not None
                and overlap >= strong):
            return "confirms_previous"
        return "deferred"
    if overlap is None:
        return "candidate_pending"
    minimum = policy["confirmation_iou"]
    if overlap < minimum:
        return "temporal_mismatch"
    if overlap >= strong or (anchor_overlap is not None and anchor_overlap >= minimum):
        return "admitted"
    return "confirmation_pending"


def confirmation_predecessor(mode, policy, mode_history, shared_history):
    """Use only matching prompt history for independently decoded candidates."""
    confirmation = policy.get("temporal_confirmation")
    if confirmation == "same_prompt_mode":
        return mode_history.get(mode, (None, None))
    if confirmation == "per_prompt_mode":
        return mode_history.get(mode, shared_history)
    return shared_history


def compare_provisional_box(attempt, provisional, previous_attempt):
    return (provisional is not None
            and previous_attempt is not None
            and previous_attempt["detector_box"] is None
            and provisional["frame_index"] + 1 == previous_attempt["frame_index"]
            and previous_attempt["frame_index"] + 1 == attempt["frame_index"]
            and attempt["prompt_mode"] == provisional["prompt_mode"] == "box_only"
            and attempt.get("status_reason") in (None, "box_only_decoder_quality_below_threshold"))


def provisional_box_status(attempt, status, policy):
    if "immediate_seed_confidence" in policy:
        return status
    if attempt["prompt_mode"] != "box_only" or status in ("admitted", "confirms_previous"):
        return status
    reason = attempt.get("status_reason")
    if reason not in (None, "box_only_decoder_quality_below_threshold"):
        return status
    weight = attempt.get("admission_weight", 0)
    if policy["provisional_box_decoder_iou_threshold"] <= weight < policy["box_decoder_iou_threshold"]:
        return "box_provisional"
    if (attempt.get("provisional_box_iou", 0) >= policy["strong_confirmation_iou"]
            and weight >= policy["box_decoder_iou_threshold"]):
        return "box_provisional_confirmed"
    return status


def seed_confidence(attempt):
    """Combine evidence from the prompt inputs that actually decoded this mask."""
    confidence = min(attempt["decoder_predicted_iou"], attempt["admission_weight"])
    mode = attempt["prompt_mode"]
    if mode == "box_only":
        confidence = min(confidence, attempt["detector_confidence"])
    if mode in ("combined", "box_only"):
        confidence = min(confidence, attempt["detector_mask_containment"])
    return confidence


def accepts_immediately(attempt, reason, policy):
    threshold = policy.get("immediate_seed_confidence")
    return threshold is not None and reason is None and seed_confidence(attempt) >= threshold


def confirmed_seed(attempt, previous, policy):
    if attempt["status"] in ("admitted_immediately", "box_provisional_confirmed"):
        return attempt
    if attempt["status"] in ("admitted", "confirms_previous") and previous is not None:
        return previous if select_previous_candidate(attempt, previous, policy) else attempt
    return None


def select_prompt_attempt(attempts, pending, policy, *, pending_by_mode=None):
    """Rank by temporal status, then by the decoded mask's predicted IoU."""
    def decoder_iou(attempt):
        value = attempt.get("decoder_predicted_iou")
        return float(value) if value is not None and math.isfinite(float(value)) else -1.0

    def rank(attempt):
        status = attempt["status"]
        previous = (pending if pending_by_mode is None
                    else pending_by_mode.get(attempt["prompt_mode"]))
        seed = confirmed_seed(attempt, previous, policy) or attempt
        status_rank = PROMPT_STATUS_RANK.get(status, 0)
        if "immediate_seed_confidence" in policy:
            confidence = seed_confidence(seed) if "admission_weight" in seed else -1.0
            return status_rank, confidence, decoder_iou(seed), status == "admitted_immediately"
        score = seed.get("seed_ranking_score") if status_rank == 3 else None
        return (status_rank, status == "deferred",
                decoder_iou(seed) if score is None else score,
                status in ("admitted", "box_provisional_confirmed"))

    return max(attempts, key=rank)


def select_previous_candidate(attempt, pending_attempt, policy):
    """Return whether the earlier candidate wins an adjacent confirmation."""
    return attempt["status"] == "confirms_previous" or (
        pending_attempt is not None
        and policy.get("confirmation_selection") == "higher_decoder_predicted_iou"
        and (pending_attempt.get("decoder_predicted_iou") is not None
             and attempt.get("decoder_predicted_iou") is not None
             and pending_attempt["decoder_predicted_iou"] > attempt["decoder_predicted_iou"])
    )


def select_detector_confirmed_box(current, previous, policy):
    """Use adjacent YOLO detections to confirm a box-only seed after mask confirmation fails."""
    rule = policy.get("detector_confirmation")
    if (rule is None or current is None or previous is None
            or current.get("detector_box") is None or previous.get("detector_box") is None
            or previous["frame_index"] + 1 != current["frame_index"]
            or min(current["detector_confidence"], previous["detector_confidence"])
            < rule["min_confidence"]):
        return None
    if box_iou(previous["detector_box"], current["detector_box"]) < rule["min_box_iou"]:
        return None
    # Use the current mask when eligible so it can be emitted immediately.
    return next((attempt for attempt in (current, previous)
                 if "admission_weight" in attempt and "status_reason" not in attempt), None)


def box_iou(first, second):
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - intersection
    return intersection / union if union > 0 else 0.0


def same_frame_pair(attempts, policy):
    """Return eligible standalone point and box decodes for same-frame confirmation."""
    if "same_frame_mask_iou" not in policy:
        return None
    by_mode = {item["prompt_mode"]: item for item in attempts
               if "admission_weight" in item and "status_reason" not in item}
    if "box_free" in by_mode and "box_only" in by_mode:
        return by_mode["box_free"], by_mode["box_only"]


def select_same_frame_candidate(attempt, pair, policy):
    if pair is None or attempt["same_frame_mask_iou"] < policy["same_frame_mask_iou"]:
        return None
    return max(pair, key=lambda item: item["decoder_predicted_iou"])


def _decode_candidate(fgpi, predictor, state, prompt, *, capture_iou):
    if not capture_iou:
        return fgpi.initialize(predictor, state, 0, 1, prompt), None
    predicted_ious = []

    def capture(_module, _args, output):
        predicted_ious.append(output[1])

    with predictor.sam_mask_decoder.register_forward_hook(capture):
        result = fgpi.initialize(predictor, state, 0, 1, prompt)
    if len(predicted_ious) != 1 or not torch.isfinite(predicted_ious[0]).all():
        raise RuntimeError("Expected one Lean mask decoder call with finite IoU estimates")
    # Lean chooses the largest IoU in multimask mode and returns one IoU otherwise.
    return result, float(predicted_ious[0].max())


@torch.inference_mode()
def decode_frame_candidate(predictor, staged_image, fgpi, head, gate, *,
                           restrict_visible_field=True, capture_iou=False):
    """Run the native one-frame point decoder for quality training and legacy export."""
    state = predictor.init_state(
        video_path=str(staged_image.parent), offload_video_to_cpu=True, offload_state_to_cpu=False)
    try:
        return decode_staged_candidate(
            predictor, state, staged_image, fgpi, head, gate,
            restrict_visible_field=restrict_visible_field, capture_iou=capture_iou)
    finally:
        predictor.reset_state(state)


@torch.inference_mode()
def decode_staged_candidate(predictor, state, staged_image, fgpi, head, gate, *,
                            restrict_visible_field=True, capture_iou=False):
    """Decode points at local frame zero of an initialized Lean video state."""
    proposal = construct_point_proposal(
        predictor, state, staged_image, fgpi, head, gate, restrict_visible_field)
    return decode_proposal(predictor, state, fgpi, proposal, capture_iou=capture_iou)


def construct_point_proposal(predictor, state, staged_image, fgpi, head, gate,
                             restrict_visible_field):
    height, width = int(state["video_height"]), int(state["video_width"])
    eligible_mask = None
    if restrict_visible_field:
        with Image.open(staged_image) as image:
            if image.size != (width, height):
                raise RuntimeError("Lean frame preprocessing changed source-image geometry")
            eligible_mask = visible_field_mask(np.asarray(image.convert("RGB")))
    _, backbone, *_ = predictor._get_image_feature(state, frame_idx=0, batch_size=1)
    tokens = early_image_feature(
        backbone, getattr(head, "in_channels", 32),
        feature_grid=getattr(head, "feature_grid", "middle"))
    return fgpi.construct_box_free(
        tokens, (height, width), head=head, gate=gate, eligible_mask=eligible_mask)


def decode_proposal(predictor, state, fgpi, proposal, *, capture_iou):
    prompt, details, features = proposal
    if prompt is None:
        return None, details, features, None, None
    height, width = int(state["video_height"]), int(state["video_width"])
    (frame_idx, object_ids, logits), predicted_iou = _decode_candidate(
        fgpi, predictor, state, prompt, capture_iou=capture_iou)
    if (frame_idx != 0 or list(object_ids) != [1]
            or not isinstance(logits, torch.Tensor)
            or tuple(logits.shape) != (1, 1, height, width)
            or not torch.isfinite(logits).all()):
        raise RuntimeError("Lean first-frame automatic prompt output contract changed")
    return prompt, details, features, logits[0, 0].float().cpu().numpy() > 0, predicted_iou


@torch.inference_mode()
def decode_frame_alternatives(predictor, staged_image, fgpi, head, gate, *, detector,
                              unified=False):
    """Decode each available prompt in an isolated video state."""
    proposal_state = predictor.init_state(
        video_path=str(staged_image.parent), offload_video_to_cpu=True, offload_state_to_cpu=False)
    try:
        points, details, descriptor = construct_point_proposal(
            predictor, proposal_state, staged_image, fgpi, head, gate,
            restrict_visible_field=True)
        proposals = {"box_free": (points, details, descriptor)}
        if detector is not None:
            box = [float(value) for value in detector["box_xyxy"]]
            proposals["box_only"] = ({
                "box_xyxy": box, "point_coords": [], "point_labels": [],
                "mode": "box_only", "decision": "augmented", "selection_strategy": "yolo_box",
            }, details if unified and points is None else {}, descriptor)
            if points is not None:
                proposals["combined"] = (
                    dict(points, box_xyxy=box, mode="combined"), details, descriptor)
        if unified:
            # Pick the inputs before decoding. FGPI proposals never see YOLO.
            mode = next(mode for mode in PROMPT_MODE_ORDER if mode in proposals)
            return [decode_proposal(
                predictor, proposal_state, fgpi, proposals[mode], capture_iou=True)]
        results = []
        for mode in PROMPT_MODE_ORDER:
            if mode in proposals:
                if proposals[mode][0] is None:
                    results.append((None, details, descriptor, None, None))
                    continue
                # Each candidate gets an isolated decoder state. Only the proposal
                # tensors are shared, so prompt state cannot leak between modes.
                state = predictor.init_state(
                    video_path=str(staged_image.parent), offload_video_to_cpu=True,
                    offload_state_to_cpu=False)
                try:
                    results.append(decode_proposal(
                        predictor, state, fgpi, proposals[mode], capture_iou=True))
                finally:
                    predictor.reset_state(state)
        return results
    finally:
        predictor.reset_state(proposal_state)


def learned_attempt(result, attempt, head, policy, previous, anchor, *, provisional_box=None,
                    previous_attempt=None):
    prompt, details, descriptor, mask, predicted_iou = result
    mode = prompt["mode"] if prompt is not None else None
    attempt = dict(details, **attempt, prompt_mode=mode)
    if prompt is None:
        return dict(attempt, status="learned_abstain")
    if predicted_iou is None or not 0 <= predicted_iou <= 1:
        raise RuntimeError("Learned prompt candidates require a decoder IoU in [0, 1]")
    attempt["decoder_predicted_iou"] = predicted_iou
    mask_pixels = int(np.count_nonzero(mask))
    attempt["decoded_mask_fraction"] = mask_pixels / mask.size
    box = attempt["detector_box"] if mode in ("combined", "box_only") else None
    if box is not None:
        x0, y0, x1, y1 = box
        height, width = mask.shape
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("YOLO box does not fit the candidate mask geometry")
        attempt["detector_box_fraction"] = (x1 - x0) * (y1 - y0) / mask.size
        if mode == "combined" and "point_coords" in prompt:
            points_in_box = [
                label
                for (x, y), label in zip(
                    prompt["point_coords"], prompt["point_labels"], strict=True)
                if x0 <= x < x1 and y0 <= y < y1
            ]
            attempt["positive_points_in_yolo_box"] = points_in_box.count(1)
            attempt["negative_points_in_yolo_box"] = points_in_box.count(0)
    if not mask_pixels:
        return dict(attempt, status="empty_initial_mask")

    containment = detector_mask_containment(mask, box) if box is not None else None
    if mode == "box_only":
        support = None
        if "box_fgpi_support_threshold" in policy:
            with torch.inference_mode():
                support = float(head.quality_logit(descriptor).sigmoid().item())
            if not 0 <= support <= 1:
                raise FloatingPointError("Non-finite FGPI box support")
            attempt["box_fgpi_support"] = support
        quality, reason = box_candidate_evidence(
            predicted_iou, containment, policy, fgpi_support=support)
    else:
        with torch.inference_mode():
            quality = float(head.quality_logit(descriptor).sigmoid().item())
        if not math.isfinite(quality):
            raise FloatingPointError("Non-finite FGPI candidate quality")
        reason = candidate_rejection_reason(quality, containment, policy)
        attempt["point_proposal_quality"] = quality
    attempt.update(admission_weight=quality, detector_mask_containment=containment)
    if accepts_immediately(attempt, reason, policy):
        return dict(attempt, status="admitted_immediately")
    if reason is not None:
        attempt["status_reason"] = reason
    overlap = anchor_overlap = None
    if (previous is not None and previous[2].frame_index + 1 == attempt["frame_index"]
            and reason != "candidate_outside_yolo_box"):
        overlap = mask_iou(previous[1], mask)
        attempt["confirmation_iou"] = overlap
        if anchor is not None and reason is None:
            anchor_overlap = mask_iou(anchor[1], mask)
            attempt["confirmation_anchor_iou"] = anchor_overlap
    status = confirmation_status(
        overlap, reason, policy, anchor_overlap=anchor_overlap, mode=mode,
        pending_mode=previous[3]["prompt_mode"] if previous is not None else None)
    provisional = provisional_box[1] if provisional_box else None
    if ("immediate_seed_confidence" not in policy
            and compare_provisional_box(attempt, provisional, previous_attempt)):
        attempt["provisional_box_iou"] = mask_iou(provisional_box[0], mask)
    attempt["status"] = provisional_box_status(attempt, status, policy)
    return attempt


def produce_sequence(predictor, frames, detections, output, *,
                     acquisition_head, acquisition_gate, positives=1,
                     negatives=1, detect_frame=None, restrict_visible_field=True,
                     decoder_iou_threshold=None, admission_calibration=None,
                     min_yolo_containment=None, quality_threshold=None,
                     prefer_confirmed_quality=False, confirm_with_detector=False,
                     single_frame_confirmation=False, require_box_fgpi_support=False,
                     unified_prompts=False, seed_ranker=None, immediate_seed_confidence=None):
    """Scan image-only frames and admit only a stable decoded seed candidate."""
    if acquisition_head is None or acquisition_gate is None:
        raise ValueError("Learned FGPI requires a head and point selection settings")
    if not frames:
        raise ValueError("Expected at least one frame")
    if any(frame.mask_path is not None for frame in frames):
        raise ValueError("GT-bearing manifest cannot enter Lean prompt generation")
    fgpi = FGPI(FGPIConfig(positive_points=positives, negative_points=negatives))
    learned_points = isinstance(acquisition_gate, CandidateQualityGate)
    if seed_ranker is not None and (
            not learned_points or unified_prompts or immediate_seed_confidence is not None):
        raise ValueError("Seed ranking requires independent learned FGPI prompt alternatives")
    if learned_points and (
            (positives, negatives) != (acquisition_gate.positives, acquisition_gate.negatives)
            or not restrict_visible_field):
        raise ValueError("Learned FGPI requires the point budgets and visible field used in calibration")
    detection_rows = detections
    if detections and not learned_points:
        detection_rows = [min(detections, key=lambda row: row["frame_index"])]
    detections_by_frame = {row["frame_index"]: row for row in detection_rows}
    attempts = []
    evidence_state = 0.0
    use_decoder_iou = decoder_iou_threshold is not None or admission_calibration is not None
    policy = admission_policy(
        decoder_iou_threshold, admission_calibration, gate=acquisition_gate,
        min_yolo_containment=min_yolo_containment, quality_threshold=quality_threshold,
        prefer_confirmed_quality=prefer_confirmed_quality,
        confirm_with_detector=confirm_with_detector,
        single_frame_confirmation=single_frame_confirmation,
        require_box_fgpi_support=require_box_fgpi_support, unified_prompts=unified_prompts,
        immediate_seed_confidence=immediate_seed_confidence)
    threshold = policy["quality_threshold" if learned_points else "evidence_threshold"]
    detector_stopped = False
    pending_candidate = None
    confirmation_anchor = None
    mode_history = {}
    provisional_box = None
    previous_box_candidate = None
    selected_candidate = None
    detector_confirmed = False
    with tempfile.TemporaryDirectory(prefix="adeseg_lean_fgpi_prompt_") as stage:
        directory = Path(stage)
        for frame in frames:
            previous_attempt = attempts[-1] if attempts else None
            selected = None
            if detect_frame is not None:
                if not detector_stopped:
                    selected = detect_frame(frame)
                    detector_stopped = selected is not None and not learned_points
            else:
                selected = detections_by_frame.get(frame.frame_index)
            source = "learned_current_frame"
            selected_frame_index = frame.frame_index
            selected_box = selected["box_xyxy"] if selected else None
            selected_confidence = selected["confidence"] if selected else None
            context = dict(frame_index=selected_frame_index, source=source,
                           detector_box=selected_box, detector_confidence=selected_confidence)
            stage_frames([frame], directory)
            staged_image = directory / "000000.jpg"
            try:
                if learned_points:
                    results = decode_frame_alternatives(
                        predictor, staged_image, fgpi, acquisition_head, acquisition_gate,
                        detector=selected, **({"unified": True} if unified_prompts else {}))
                    point_prompt = next(
                        (candidate[0] for candidate in results
                         if candidate[0] is not None and candidate[0]["mode"] == "box_free"), None)
                    frame_attempts = []
                    predecessors = {}
                    for candidate in results:
                        candidate_prompt = candidate[0]
                        mode = candidate_prompt["mode"] if candidate_prompt is not None else None
                        previous, anchor = confirmation_predecessor(
                            mode, policy, mode_history, (pending_candidate, confirmation_anchor))
                        predecessors[mode] = previous
                        recorded = learned_attempt(
                            candidate, context, acquisition_head, policy, previous, anchor,
                            provisional_box=provisional_box, previous_attempt=previous_attempt)
                        if seed_ranker is not None and recorded.get("decoded_mask_fraction"):
                            recorded["seed_ranking_score"] = seed_ranker.score(
                                candidate[3], candidate[4], selected, point_prompt, mode)
                        frame_attempts.append(recorded)
                    attempt = select_prompt_attempt(
                        frame_attempts, None, policy, pending_by_mode={
                            mode: candidate[3] if candidate is not None else None
                            for mode, candidate in predecessors.items()
                        })
                    result = next(candidate for candidate, recorded in zip(results, frame_attempts)
                                  if recorded is attempt)
                    if policy.get("temporal_confirmation") is not None:
                        mode_history = {
                            recorded["prompt_mode"]: (
                                (candidate[0], candidate[3], frame, recorded),
                                predecessors[recorded["prompt_mode"]]
                                if recorded["status"] == "confirmation_pending" else None,
                            )
                            for candidate, recorded in zip(results, frame_attempts, strict=True)
                            if "admission_weight" in recorded and "status_reason" not in recorded
                        }
                    box_candidate = next(
                        ((candidate[0], candidate[3], frame, recorded)
                         for candidate, recorded in zip(results, frame_attempts)
                         if recorded["prompt_mode"] == "box_only"), None)
                    if box_candidate is not None:
                        provisional_box = (
                            (box_candidate[1], box_candidate[3])
                            if box_candidate[3]["status"] == "box_provisional" else None)
                    if len(frame_attempts) > 1:
                        attempt = dict(attempt, alternate_prompt_attempts=[
                            candidate for candidate in frame_attempts if candidate is not attempt
                        ])
                    pair = same_frame_pair(frame_attempts, policy)
                    if pair is not None:
                        masks = {item["prompt_mode"]: candidate[3]
                                 for candidate, item in zip(results, frame_attempts)}
                        attempt["same_frame_mask_iou"] = mask_iou(
                            masks["box_free"], masks["box_only"])
                else:
                    result = decode_frame_candidate(
                        predictor, staged_image, fgpi, acquisition_head, acquisition_gate,
                        restrict_visible_field=restrict_visible_field, capture_iou=use_decoder_iou)
            finally:
                staged_image.unlink()

            prompt, details, features, mask, predicted_iou = result
            if not learned_points:
                attempt = dict(details, **context,
                               prompt_mode=prompt["mode"] if prompt is not None else None)
            attempts.append(attempt)
            if learned_points:
                previous = predecessors[attempt["prompt_mode"]]
                earlier = previous[3] if previous is not None else None
                confirmed = confirmed_seed(attempt, earlier, policy)
                if confirmed is not None:
                    selected_candidate = (previous if confirmed is earlier
                                          else (prompt, mask, frame, attempt))
                    break
                confirmed = select_same_frame_candidate(attempt, pair, policy)
                if confirmed is not None:
                    candidate = next(candidate for candidate, recorded in zip(results, frame_attempts)
                                     if recorded is confirmed)
                    selected_candidate = (candidate[0], candidate[3], frame, confirmed)
                    break
                current_box_attempt = box_candidate[3] if box_candidate is not None else None
                confirmed = select_detector_confirmed_box(
                    current_box_attempt,
                    previous_box_candidate[3] if previous_box_candidate is not None else None,
                    policy)
                if confirmed is not None:
                    selected_candidate = (box_candidate if confirmed is current_box_attempt
                                          else previous_box_candidate)
                    detector_confirmed = True
                    break
                previous_box_candidate = box_candidate
            if prompt is None or mask is None or not mask.any():
                attempt["status"] = "learned_abstain" if prompt is None else "empty_initial_mask"
                pending_candidate = None
                confirmation_anchor = None
                if not learned_points:
                    evidence_state = accumulate_evidence(evidence_state, 0.0)
                    attempt["evidence_state"] = evidence_state
                continue

            if learned_points:
                confirmation_anchor = (predecessors[attempt["prompt_mode"]]
                                       if attempt["status"] == "confirmation_pending" else None)
                pending_candidate = ((prompt, mask, frame, attempt)
                                     if "status_reason" not in attempt else None)
            else:
                scores = score_acquisition(mask, features, details["objectness"], selected)
                if admission_calibration is not None:
                    scores["sam2_predicted_iou"] = predicted_iou
                    scores["admission_weight"] = learned_admission_weight(
                        details["objectness"], scores, predicted_iou, admission_calibration)
                elif use_decoder_iou:
                    scores["sam2_predicted_iou"] = predicted_iou
                    scores["admission_weight"] = (
                        details["objectness"] * min(1.0, max(0.0, predicted_iou)))
                evidence_state = accumulate_evidence(evidence_state, scores["admission_weight"])
                attempt.update(scores, evidence_state=evidence_state,
                               status="admitted" if evidence_state >= threshold else "deferred")
                if attempt["status"] == "admitted":
                    selected_candidate = (prompt, mask, frame, attempt)
                    break

    scan_end_frame = attempts[-1]["frame_index"]
    diagnostic = {
        "source_frames": len(frames),
        "scan_end_frame": scan_end_frame,
        "attempts": attempts,
        **({"detector_confirmed": True} if detector_confirmed else {}),
        **({"admission_evidence": evidence_state} if not learned_points else {}),
    }
    if selected_candidate is None:
        status = ("empty_initial_mask" if all(a["status"] == "empty_initial_mask" for a in attempts)
                  else "learned_abstain")
        return None, dict(diagnostic, status=status)
    prompt, mask, selected_frame, selected_attempt = selected_candidate
    selected_image_sha256 = file_sha256(selected_frame.image_path)
    name = frames[0].video_id
    relative_mask = Path("automatic_masks") / name / (
        f"{selected_attempt['frame_index']:06d}.png")
    destination = output / relative_mask
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Refusing to overwrite frozen first-frame mask")
    Image.fromarray(mask.astype(np.uint8) * 255).save(destination)
    row = {
        "video_id": name,
        "frame_index": selected_attempt["frame_index"],
        "available_frame_index": scan_end_frame,
        "mask_path": relative_mask.as_posix(),
        "image_sha256": selected_image_sha256,
        "mask_sha256": file_sha256(destination),
        "prompt_origin": "automatic_mask",
        # Replay the original decoder inputs and check the resulting PNG.
        "direct_prompt": prompt,
    }
    return row, {
        "status": "completed",
        **diagnostic,
        "selected_frame": selected_attempt["frame_index"],
        "admission_threshold": (policy["box_decoder_iou_threshold"] if prompt["mode"] == "box_only"
                                else threshold),
        "admission_weight": selected_attempt["admission_weight"],
        "selected_image_sha256": selected_image_sha256,
        "prompt_mode": prompt["mode"],
        "acquisition_source": selected_attempt["source"],
        "prompt_details": prompt,
        "initial_mask_sha256": row["mask_sha256"],
        "initial_foreground_pixels": int(mask.sum()),
        "post_prompt_frames": sum(
            frame.frame_index > selected_frame.frame_index for frame in frames),
    }


def export_lean_prompts(manifest, detections, detector_checkpoint,
                        detector_sha256, backbone, backbone_sha256,
                        output, *, acquisition_checkpoint, split="dev",
                        positives=5, negatives=5, device="auto",
                        detector_model=None, detector_options=None,
                        restrict_visible_field=True, decoder_iou_threshold=None,
                        admission_calibration=None, min_yolo_containment=None,
                        quality_threshold=None, prefer_confirmed_quality=False,
                        variable_point_counts=False, confirm_with_detector=False,
                        single_frame_confirmation=False, require_box_fgpi_support=False,
                        unified_prompts=False, seed_ranking_checkpoint=None,
                        immediate_seed_confidence=None):
    from scripts.run_author_baseline import build_author_predictor, source_identity
    device = resolve_device(device)
    manifest = Path(manifest).resolve(strict=True)
    backbone = Path(backbone).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite Lean automatic prompt export")
    if (type(positives) is not int or not 1 <= positives <= 8
            or type(negatives) is not int or not 1 <= negatives <= 8):
        raise ValueError("Invalid FGPI point budgets")
    live_detector = detector_model is not None
    if min_yolo_containment is not None and detections is None:
        raise ValueError("YOLO containment requires live or exported detections")
    if (confirm_with_detector or single_frame_confirmation or require_box_fgpi_support) and detections is None:
        raise ValueError("Detector admission options require live or exported detections")
    if live_detector or any(value is not None for value in (
            detections, detector_checkpoint, detector_sha256)):
        if detections is None or detector_checkpoint is None or detector_sha256 is None:
            raise ValueError("Detector evidence requires detections, checkpoint, and SHA256")
        detections = Path(detections).resolve(strict=not live_detector)
        if live_detector:
            if (detections.exists()
                    or detections.with_name(detections.name + ".metadata.json").exists()):
                raise FileExistsError("Refusing to overwrite frozen YOLO detections")
            if detector_options is None:
                raise ValueError("Live YOLO evidence requires detector options")
            options = dict(detector_options)
            options["device"] = resolve_device(options["device"])
            validate_detector_parameters(options["target_class"], options["image_size"],
                                         options["yolo_conf"], options["iou"])
        detector_checkpoint = Path(detector_checkpoint).resolve(strict=True)
        if file_sha256(detector_checkpoint) != require_digest(detector_sha256):
            raise ValueError("YOLO detector checkpoint SHA256 mismatch")
    if file_sha256(backbone) != require_digest(backbone_sha256):
        raise ValueError("Lean-SAM2 checkpoint SHA256 mismatch")
    if admission_calibration is not None:
        admission_calibration = load_admission_calibration(admission_calibration)
    repo, revision = source_identity("lean")
    acquisition_provenance = None
    if acquisition_checkpoint is None:
        raise ValueError("Learned acquisition checkpoint is required")
    acquisition_checkpoint = Path(acquisition_checkpoint).resolve(strict=True)
    acquisition_head, acquisition_gate, acquisition_provenance = load_acquisition_checkpoint(
        acquisition_checkpoint, backbone_sha256=backbone_sha256,
        lean_source_revision=revision, device=device)
    acquisition_sha256 = file_sha256(acquisition_checkpoint)
    seed_ranker = None
    if seed_ranking_checkpoint is not None:
        if (not isinstance(acquisition_gate, CandidateQualityGate) or unified_prompts
                or immediate_seed_confidence is not None):
            raise ValueError("Seed ranking requires independent learned FGPI prompt alternatives")
        seed_ranker = SeedRanker.load(seed_ranking_checkpoint,
                                      acquisition_sha256=acquisition_sha256,
                                      backbone_sha256=backbone_sha256,
                                      detector_sha256=detector_sha256)
        policy_ranker_sha256 = file_sha256(seed_ranking_checkpoint)
    if variable_point_counts:
        if not isinstance(acquisition_gate, CandidateQualityGate):
            raise ValueError("Variable point counts require learned heatmaps")
        acquisition_gate = replace(acquisition_gate, variable_point_counts=True)
    policy = admission_policy(decoder_iou_threshold, admission_calibration, gate=acquisition_gate,
                              min_yolo_containment=min_yolo_containment,
                              quality_target=acquisition_provenance.get("quality_target"),
                              quality_threshold=quality_threshold,
                              prefer_confirmed_quality=prefer_confirmed_quality,
                              confirm_with_detector=confirm_with_detector,
                              single_frame_confirmation=single_frame_confirmation,
                              require_box_fgpi_support=require_box_fgpi_support,
                              unified_prompts=unified_prompts,
                              immediate_seed_confidence=immediate_seed_confidence)
    if isinstance(acquisition_gate, CandidateQualityGate) and (
            (positives, negatives) != (acquisition_gate.positives, acquisition_gate.negatives)
            or not restrict_visible_field):
        raise ValueError("Learned FGPI requires the point budgets and visible field used in calibration")
    videos = load_manifest(
        manifest, split, require_contiguous=True, require_jpeg=True,
        safe_output_ids=True, require_masks=False)
    if live_detector:
        detection_rows, processed_frames = [], dict.fromkeys(videos, 0)

        def detect_frame(frame):
            record = predict_detection(detector_model, frame, **options)
            processed_frames[frame.video_id] += 1
            if record is not None:
                detection_rows.append(record)
            return record

    else:
        detect_frame = None
    if detections is not None and not live_detector:
        detection_receipt = verify_detection_export(
            manifest, detections, detector_checkpoint, split=split,
            image_only_manifest=True)
        coverage = detection_receipt.get("processed_frames_per_video")
        if min_yolo_containment is not None and coverage is not None and any(
                coverage[name] != len(frames) for name, frames in videos.items()):
            raise ValueError("YOLO containment requires a full export or a live detector")
        frozen_detections = load_detector_records(detections, videos)
    else:
        detection_receipt = None
        frozen_detections = {name: [] for name in videos}
    output.mkdir(parents=True)
    rows, diagnostics = [], {}
    for name, frames in sorted(videos.items()):
        predictor = build_author_predictor(
            SimpleNamespace(method="lean", checkpoint=backbone, device=device),
            repo)
        try:
            row, diagnostic = produce_sequence(
                predictor, frames, frozen_detections.get(name, []), output,
                positives=positives, negatives=negatives,
                acquisition_head=acquisition_head,
                acquisition_gate=acquisition_gate, detect_frame=detect_frame,
                restrict_visible_field=restrict_visible_field,
                decoder_iou_threshold=decoder_iou_threshold,
                admission_calibration=admission_calibration,
                min_yolo_containment=min_yolo_containment,
                quality_threshold=quality_threshold,
                prefer_confirmed_quality=prefer_confirmed_quality,
                confirm_with_detector=confirm_with_detector,
                single_frame_confirmation=single_frame_confirmation,
                require_box_fgpi_support=require_box_fgpi_support,
                unified_prompts=unified_prompts, seed_ranker=seed_ranker,
                immediate_seed_confidence=immediate_seed_confidence)
        finally:
            del predictor
        diagnostics[name] = diagnostic
        if live_detector:
            diagnostic["detector_frames_processed"] = processed_frames[name]
        if row is not None:
            rows.append(row)
    if live_detector:
        write_detection_export(
            manifest, detector_checkpoint, detections, detection_rows,
            split=split, image_only_manifest=True, processed_frames=processed_frames,
            total_frames=sum(map(len, videos.values())), **options)
        detection_receipt = verify_detection_export(
            manifest, detections, detector_checkpoint, split=split,
            image_only_manifest=True)
    # A cohort with zero promptable videos is a real detector/initialization
    # failure. Persist its zero-coverage receipt for independent assessment;
    # downstream memory inference still refuses an empty prompt manifest.
    prompts_file = output / "frozen_prompts.jsonl"
    with prompts_file.open("x", encoding="utf8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    completed = sum(x["status"] == "completed" for x in diagnostics.values())
    persisted_rows = [
        line for line in prompts_file.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    if len(persisted_rows) != len(rows) or len(persisted_rows) != completed:
        raise RuntimeError("Frozen prompt manifest row count does not match diagnostics")
    receipt = {
        "protocol": PROTOCOL,
        "producer_source_sha256": file_sha256(Path(__file__).resolve()),
        "mode": (HEATMAP_PROMPT_MODE if isinstance(acquisition_gate, CandidateQualityGate)
                 else "box_free"), "split": split,
        "soft_acquisition": (dict(policy, seed_ranking_sha256=policy_ranker_sha256)
                             if seed_ranker is not None else policy),
        "admission_calibration": admission_calibration,
        "image_only_manifest_sha256": file_sha256(manifest),
        "detections_sha256": (
            file_sha256(detections) if detections is not None else None),
        "detection_metadata_sha256": (
            detection_receipt["metadata_sha256"]
            if detection_receipt is not None else None),
        "detector_checkpoint_sha256": detector_sha256,
        "acquisition_checkpoint_sha256": acquisition_sha256,
        "acquisition_provenance": acquisition_provenance,
        "lean_checkpoint_sha256": backbone_sha256,
        "lean_source_revision": revision,
        "positive_points": positives, "negative_points": negatives,
        "restrict_visible_field": restrict_visible_field,
        "source_video_count": len(videos),
        "promptable_video_count": completed,
        "learned_abstain_count": sum(
            x["status"] == "learned_abstain" for x in diagnostics.values()),
        "empty_initial_mask_count": sum(
            x["status"] == "empty_initial_mask" for x in diagnostics.values()),
        "promptable_video_fraction": completed / len(videos),
        "usable_for_memory_propagation": completed > 0,
        "frozen_prompt_manifest_sha256": file_sha256(prompts_file),
        "per_video": diagnostics,
        "detector_calls": (sum(processed_frames.values()) if live_detector else None),
        "warning": "No inference GT consumed. Frozen masks are automatic, not oracle. "
                   "Fused-video propagation is a separate authenticated run.",
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", "utf8")
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True,
                   help="STRICT image-only JSONL with no mask field")
    p.add_argument("--detections", type=Path)
    p.add_argument("--detector-checkpoint", type=Path)
    p.add_argument("--detector-sha256")
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Same pinned Lean-SAM2 Hiera-B+ weights as memory runner")
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    p.add_argument("--acquisition-checkpoint", type=Path, required=True,
                   help="Kvasir-trained learned FGPI acquisition checkpoint")
    p.add_argument("--positives", type=int, default=5)
    p.add_argument("--negatives", type=int, default=5)
    p.add_argument("--variable-point-counts", action="store_true",
                   help="Treat heatmap point budgets as maxima")
    p.add_argument("--decoder-iou-threshold", type=float,
                   help="Admit using smoothed FGPI presence times SAM2 predicted IoU")
    p.add_argument("--admission-calibration", type=Path,
                   help="Frozen logistic candidate-quality calibration JSON")
    p.add_argument("--min-yolo-containment", type=float,
                   help="Minimum fraction of a learned FGPI mask inside a same-frame YOLO box")
    p.add_argument("--quality-threshold", type=float,
                   help="Override the learned FGPI admission threshold")
    p.add_argument("--immediate-seed-confidence", type=float,
                   help="Admit strong independent seeds without temporal confirmation")
    p.add_argument("--prefer-confirmed-quality", action="store_true",
                   help="Keep the higher-quality candidate after adjacent confirmation")
    p.add_argument("--confirm-with-detector", action="store_true",
                   help="Allow adjacent high-confidence overlapping YOLO boxes to confirm a box-only seed")
    p.add_argument("--single-frame-confirmation", action="store_true",
                   help="Allow agreement between eligible standalone point and box masks")
    p.add_argument("--unified-prompts", action="store_true",
                   help="Decode all available point and box inputs together in one native call")
    p.add_argument("--seed-ranking-checkpoint", type=Path,
                   help="Frozen learned ranker for admissible independent prompt candidates")
    p.add_argument("--require-box-fgpi-support", action="store_true",
                   help="Require the same-frame FGPI score to support box-only admission")
    p.add_argument("--unrestricted-points", action="store_true",
                   help="Allow points anywhere in the frame for a matched control")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    a = p.parse_args(argv)
    receipt = export_lean_prompts(
        a.manifest, a.detections, a.detector_checkpoint,
        a.detector_sha256, a.checkpoint, a.checkpoint_sha256,
        a.output, split=a.split,
        positives=a.positives, negatives=a.negatives,
        variable_point_counts=a.variable_point_counts,
        device=a.device,
        decoder_iou_threshold=a.decoder_iou_threshold,
        admission_calibration=a.admission_calibration,
        min_yolo_containment=a.min_yolo_containment,
        immediate_seed_confidence=a.immediate_seed_confidence,
        quality_threshold=a.quality_threshold,
        prefer_confirmed_quality=a.prefer_confirmed_quality,
        confirm_with_detector=a.confirm_with_detector,
        single_frame_confirmation=a.single_frame_confirmation,
        require_box_fgpi_support=a.require_box_fgpi_support,
        unified_prompts=a.unified_prompts,
        seed_ranking_checkpoint=a.seed_ranking_checkpoint,
        restrict_visible_field=not a.unrestricted_points,
        acquisition_checkpoint=a.acquisition_checkpoint)
    print(json.dumps({
        "protocol": receipt["protocol"],
        "mode": receipt["mode"],
        "promptable": receipt["promptable_video_count"],
        "total": receipt["source_video_count"],
        "coverage": receipt["promptable_video_fraction"],
    }, indent=2))


if __name__ == "__main__":
    main()
