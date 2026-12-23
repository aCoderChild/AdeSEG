"""Run the Lean-SAM2 PolypGen ablation with optional CAFE and prompts.

The ``yolo`` mode is a strict YOLO-box-only condition. It does not construct
CAPG. YOLO supplies the initialization box once, while Lean-SAM2 propagates
causally through the sequence.

The ``independent`` mode evaluates YOLO-box-only and CAPG-points-only
initializations in separate Lean-SAM2 states, then propagates the selected
candidate. ``yolo_first_capg_recovery`` keeps those sources separate in a
staged policy. It uses the first accepted YOLO box and searches with CAPG
points only when YOLO has no accepted box. ``yolo`` and ``capg`` remain
explicit single-source controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Make both ``python scripts/...`` and ``python -m scripts...`` resolve the
# repository packages consistently.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.io import load_binary_mask
from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
)
from modeling.device import resolve_device
from modeling.evaluation.eval import calculate_scores
from modeling.inference.infer import (
    SAM2VideoPredictorModified,
    resolve_cafe_update_scale,
)
from modeling.modules.CAPG import (
    CAPG, CAPGConfig, CAPG_FEATURE_CHANNELS, load_acquisition_checkpoint,
    validate_calibration, validate_capg_prompt,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEQUENCES = tuple(f"seq{i}" for i in range(2, 24) if i != 7)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _receipt_prompt_contract(prompt_mode: str) -> dict:
    """Describe the actual prompt source used by the selected ablation."""
    if prompt_mode == "yolo":
        return {
            "initialization": (
                "strict YOLO box-only; no CAPG fallback; all-background before initialization"
            ),
            "prompt_inputs": "YOLO box only, with all-background output before initialization",
            "capg_generated_in_every_mode": False,
        }
    if prompt_mode == "capg":
        return {
            "initialization": "CAPG points only when a valid candidate is available",
            "prompt_inputs": "CAPG points only",
            "capg_generated_in_every_mode": True,
        }
    if prompt_mode == "independent":
        return {
            "initialization": (
                "independent YOLO-box-only and CAPG-points-only candidates; "
                "select one by decoder quality"
            ),
            "prompt_inputs": "separate YOLO-box-only and CAPG-points-only candidates",
            "capg_generated_in_every_mode": True,
        }
    if prompt_mode == "yolo_first_capg_recovery":
        return {
            "initialization": (
                "YOLO box-only when accepted; CAPG points-only recovery when YOLO fails"
            ),
            "prompt_inputs": "separate YOLO-box-only or CAPG-points-only initialization",
            "capg_generated_in_every_mode": True,
        }
    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def _frames(sequence_dir: Path) -> list[tuple[int, Path, Path]]:
    images = {int(path.stem): path for path in (sequence_dir / "images").glob("*.jpg")}
    masks = {int(path.stem): path for path in (sequence_dir / "masks").glob("*.jpg")}
    if not images or set(images) != set(masks):
        raise ValueError(f"Image/mask frame mismatch in {sequence_dir}")
    return [(index, images[index], masks[index]) for index in sorted(images)]


def _yolo_box(model, image: Path, *, device: str, confidence: float, image_size: int, iou: float):
    results = model.predict(
        source=str(image), imgsz=image_size, conf=confidence, iou=iou,
        device=device, max_det=100, verbose=False,
    )
    if len(results) != 1:
        raise RuntimeError("YOLO returned an unexpected number of results")
    boxes = results[0].boxes
    if boxes is None:
        return None
    with Image.open(image) as source:
        width, height = source.size
    candidates = []
    xyxy = boxes.xyxy.detach().float().cpu()
    scores = boxes.conf.detach().float().cpu()
    classes = boxes.cls.detach().float().cpu()
    for box, score, cls in zip(xyxy, scores, classes):
        if int(float(cls)) != 0:
            continue
        values = [float(value) for value in box]
        score = float(score)
        x0, y0, x1, y1 = values
        if not np.isfinite(values + [score]).all() or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("YOLO returned an invalid box")
        candidates.append((score, values))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (-item[0], tuple(item[1])))


def _point_confidence(prompt, index):
    """Return a CAPG point score for telemetry, never prompt weighting."""
    calibrated = prompt.get("point_calibrated_confidences")
    raw = prompt.get("point_confidences")
    count = len(prompt.get("point_coords") or [])
    for name, values, kind in ((
        ("point_calibrated_confidences", calibrated, "calibrated"),
        ("point_confidences", raw, "raw"),
    )):
        if values is not None:
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"CAPG {name} are misaligned")
            return float(values[index]), kind
    return None, "missing"


def _box_only_prompt(detection):
    """Build the native prompt for the explicit YOLO-only ablation."""
    if detection is None:
        raise ValueError("YOLO-only prompting requires a detector box")
    confidence, box = detection
    return {
        "mode": "box_only",
        "box_xyxy": list(box),
        "point_coords": [],
        "point_labels": [],
        "point_sources": [],
        "selection_strategy": "yolo_box_only",
        "yolo_confidence": float(confidence),
    }


def _prompt_for_mode(capg_prompt, detection, *, mode, image_hw):
    """Select the requested prompt ablation."""
    if mode == "capg":
        if not isinstance(capg_prompt, dict):
            raise ValueError("CAPG prompting requires a generated point prompt")
        validate_capg_prompt(capg_prompt, image_hw=image_hw)
        prompt = dict(capg_prompt)
        prompt.pop("box_xyxy", None)
        prompt["mode"] = "box_free"
        return prompt, {
            "prompt_mode": mode,
            "prompt_inputs": "capg_points_only",
            "capg_points_generated": len(prompt.get("point_coords", [])),
            "capg_points_used": len(prompt.get("point_coords", [])),
            "yolo_available": detection is not None,
            "yolo_box_added": False,
            "yolo_fallback": False,
            "selection_strategy": "capg_points_only",
        }
    if mode == "yolo":
        if detection is None:
            return None, {
                "prompt_mode": mode,
                "yolo_box_added": False,
                "yolo_confidence": None,
                "capg_points_generated": 0,
                "capg_points_used": 0,
                "capg_points_rejected": [],
                "yolo_fallback": False,
                "selection_strategy": "yolo_no_detection",
            }
        return _box_only_prompt(detection), {
            "prompt_mode": mode,
            "yolo_box_added": True,
            "yolo_confidence": float(detection[0]),
            "capg_points_generated": 0,
            "capg_points_used": 0,
            "capg_points_rejected": [],
            "yolo_fallback": False,
            "selection_strategy": "yolo_box_only",
        }
    if mode == "independent":
        raise ValueError("independent mode requires candidate selection")
    if mode == "yolo_first_capg_recovery":
        if detection is not None:
            return _box_only_prompt(detection), {
                "prompt_mode": mode,
                "prompt_inputs": "yolo_box_only",
                "yolo_available": True,
                "yolo_box_added": True,
                "capg_points_generated": 0,
                "capg_points_used": 0,
                "yolo_fallback": False,
                "selection_strategy": "yolo_first",
            }
        if not isinstance(capg_prompt, dict):
            raise ValueError("CAPG recovery requires a generated point prompt")
        validate_capg_prompt(capg_prompt, image_hw=image_hw)
        prompt = dict(capg_prompt)
        prompt.pop("box_xyxy", None)
        prompt["mode"] = "box_free"
        return prompt, {
            "prompt_mode": mode,
            "prompt_inputs": "capg_points_only",
            "yolo_available": False,
            "yolo_box_added": False,
            "capg_points_generated": len(prompt.get("point_coords", [])),
            "capg_points_used": len(prompt.get("point_coords", [])),
            "yolo_fallback": True,
            "selection_strategy": "capg_recovery",
        }
    raise ValueError(f"Unsupported prompt mode: {mode}")


def _select_independent_candidate(
    predictor, video_path, frame_index, detection, *,
    minimum_predicted_iou, minimum_object_presence,
):
    """Evaluate isolated YOLO and CAPG prompts, then select one candidate.

    Each candidate gets a fresh Lean-SAM2 state.  This keeps the two prompt
    sources independent while using the decoder's native quality outputs for
    a single validation-defined arbitration rule.
    """
    seed_state = predictor.init_state(
        video_path=video_path,
        offload_video_to_cpu=True,
        offload_state_to_cpu=False,
    )
    try:
        image_hw = (int(seed_state["video_height"]), int(seed_state["video_width"]))
        capg_prompt, capg_details = predictor._make_capg_prompt_with_details(
            seed_state, frame_index
        )
    finally:
        predictor.reset_state(seed_state)
    if not capg_prompt.get("point_coords") or 1 not in capg_prompt.get(
        "point_labels", []
    ):
        raise RuntimeError("CAPG must provide at least one foreground point")

    candidates = []
    prompts = [("capg", capg_prompt, {"prompt_inputs": "capg_points_only"})]
    if detection is not None:
        prompts.insert(0, ("yolo", _box_only_prompt(detection), {
            "prompt_inputs": "yolo_box_only",
        }))
    for source, prompt, prompt_metadata in prompts:
        state = predictor.init_state(
            video_path=video_path,
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        try:
            predictor.initialize(
                state, frame_index=frame_index, object_id=1, prompt=prompt
            )
            quality = _quality_decision(
                predictor.initialization_quality(state, frame_index, object_id=1),
                minimum_predicted_iou=minimum_predicted_iou,
                minimum_object_presence=minimum_object_presence,
            )
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            quality = {
                "predicted_iou": None,
                "object_presence": None,
                "accepted": False,
                "reasons": [f"candidate_error:{type(error).__name__}"],
                "action": "reject",
                "error": str(error),
            }
        finally:
            predictor.reset_state(state)
        candidates.append({
            "source": source,
            "quality": quality,
            "score": _candidate_quality_score(quality),
            "prompt": prompt,
            "prompt_metadata": prompt_metadata,
        })
    accepted = [item for item in candidates if item["score"] is not None]
    selected = max(accepted, key=lambda item: item["score"]) if accepted else None
    return {
        "frame_index": int(frame_index),
        "detection": detection,
        "image_hw": image_hw,
        "capg_prompt": capg_prompt,
        "capg_details": capg_details,
        "selected": selected,
        "candidates": candidates,
    }


def _select_independent_capg_initialization(
    predictor, video_path, frame_count, *, capg_frame_window,
    minimum_predicted_iou, minimum_object_presence,
):
    """Search early frames with CAPG-only candidates when YOLO is absent."""
    candidates = []
    errors = []
    for frame_index in range(min(frame_count, capg_frame_window)):
        try:
            result = _select_independent_candidate(
                predictor, video_path, frame_index, None,
                minimum_predicted_iou=minimum_predicted_iou,
                minimum_object_presence=minimum_object_presence,
            )
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            errors.append({
                "frame_index": frame_index,
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        result["candidate_errors"] = []
        candidates.append(result)
    accepted = [item for item in candidates if item["selected"] is not None]
    selected = max(
        accepted,
        key=lambda item: item["selected"]["score"],
    ) if accepted else None
    return {
        "selected": selected,
        "candidates": candidates,
        "candidate_errors": errors,
    }


def _quality_decision(quality, *, minimum_predicted_iou=None,
                      minimum_object_presence=None):
    """Normalize decoder quality and optionally apply fixed runtime thresholds."""
    quality = quality or {}
    predicted_iou = quality.get("predicted_iou")
    object_presence = quality.get("object_presence")
    def finite(value):
        try:
            return value is not None and np.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    normalized_iou = float(predicted_iou) if finite(predicted_iou) else None
    normalized_presence = float(object_presence) if finite(object_presence) else None
    reasons = []
    if minimum_predicted_iou is not None:
        if normalized_iou is None:
            reasons.append("predicted_iou_missing")
        elif normalized_iou < minimum_predicted_iou:
            reasons.append("predicted_iou_below_threshold")
    if minimum_object_presence is not None:
        if normalized_presence is None:
            reasons.append("object_presence_missing")
        elif normalized_presence < minimum_object_presence:
            reasons.append("object_presence_below_threshold")
    actionable = minimum_predicted_iou is not None or minimum_object_presence is not None
    accepted = (None if not actionable else not reasons)
    return {
        "predicted_iou": normalized_iou,
        "object_presence": normalized_presence,
        "accepted": accepted,
        "reasons": reasons,
        "action": (
            "record_only" if accepted is None
            else ("accept" if accepted else "reject")
        ),
    }


def _candidate_quality_score(decision):
    """Rank accepted candidates with the geometric mean of two decoder scores."""
    if decision.get("accepted") is not True:
        return None
    iou = decision.get("predicted_iou")
    presence = decision.get("object_presence")
    if iou is None or presence is None:
        return None
    return float(np.sqrt(max(0.0, iou) * max(0.0, presence)))


def _mask_box_iou(mask, box):
    """Return the bounding-box IoU between a binary mask and a detector box."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.any():
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    ys, xs = np.where(mask)
    mask_box = (float(xs.min()), float(ys.min()),
                float(xs.max() + 1), float(ys.max() + 1))
    x0, y0, x1, y1 = (float(value) for value in box)
    if not (x1 > x0 and y1 > y0):
        return None
    intersection = max(0.0, min(mask_box[2], x1) - max(mask_box[0], x0)) * max(
        0.0, min(mask_box[3], y1) - max(mask_box[1], y0)
    )
    mask_area = (mask_box[2] - mask_box[0]) * (mask_box[3] - mask_box[1])
    box_area = (x1 - x0) * (y1 - y0)
    union = mask_area + box_area - intersection
    return intersection / union if union > 0 else None


def _mask_box_coverage(mask, box):
    """Return the detector-box area covered by a propagated mask."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.any():
        return 0.0
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    height, width = mask.shape
    x0, y0, x1, y1 = (float(value) for value in box)
    x0 = max(0, min(width, int(np.floor(x0))))
    y0 = max(0, min(height, int(np.floor(y0))))
    x1 = max(0, min(width, int(np.ceil(x1))))
    y1 = max(0, min(height, int(np.ceil(y1))))
    if x1 <= x0 or y1 <= y0:
        return None
    return float(mask[y0:y1, x0:x1].sum()) / float((x1 - x0) * (y1 - y0))


def _box_iou(first, second):
    """Return IoU for two finite xyxy boxes."""
    if (not isinstance(first, (list, tuple))
            or not isinstance(second, (list, tuple))
            or len(first) != 4 or len(second) != 4):
        return None
    x0 = max(float(first[0]), float(second[0]))
    y0 = max(float(first[1]), float(second[1]))
    x1 = min(float(first[2]), float(second[2]))
    y1 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else None


def _initialization_is_reliable(quality, minimum_predicted_iou,
                                minimum_object_presence=None):
    """Apply the same decoder-quality thresholds used during propagation."""
    decision = _quality_decision(
        quality,
        minimum_predicted_iou=minimum_predicted_iou,
        minimum_object_presence=minimum_object_presence,
    )
    return decision["accepted"] is not False


def _next_accepted_detection(detections, start, end, minimum_confidence):
    """Find the next detector-supported frame in the current episode."""
    for index in range(start, end + 1):
        detection = detections.get(index)
        if detection is not None and float(detection[0]) >= minimum_confidence:
            return index
    return None



def _collect_yolo_detections(frames, yolo, *, device, confidence, image_size, iou):
    """Run the detector once per frame so recovery is causal and reproducible."""
    return {
        offset: _yolo_box(
            yolo, image, device=device, confidence=confidence,
            image_size=image_size, iou=iou,
        )
        for offset, (_, image, _) in enumerate(frames)
    }


def _select_capg_candidate(candidates):
    """Select the strongest CAPG frame using held-out point confidence."""
    if not candidates:
        raise RuntimeError("CAPG produced no candidate initialization prompts")
    valid = []
    for candidate in candidates:
        score = candidate.get("positive_calibrated_confidence")
        if score is None:
            score = candidate.get("positive_confidence")
        if isinstance(score, (int, float)) and np.isfinite(score):
            valid.append(candidate)
    if not valid:
        raise RuntimeError("CAPG produced no finite positive confidence scores")
    def ranking_score(item):
        calibrated = item.get("positive_calibrated_confidence")
        return float(item["positive_confidence"] if calibrated is None else calibrated)

    return max(valid, key=lambda item: (ranking_score(item),
                                        -int(item["frame_index"])))


def _detector_episodes(detections, minimum_confidence, *, miss_tolerance=2,
                       continuation_confidence=None,
                       minimum_transition_iou=0.1,
                       minimum_episode_hits=3):
    """Return detector-supported temporal episodes without using annotations.

    A short run of detector misses closes an episode.  This prevents Lean-SAM2
    memory from being propagated through an empty interval while tolerating an
    isolated detector miss inside an active episode.
    """
    if type(miss_tolerance) is not int or miss_tolerance < 1:
        raise ValueError("miss_tolerance must be a positive integer")
    if type(minimum_episode_hits) is not int or minimum_episode_hits < 1:
        raise ValueError("minimum_episode_hits must be a positive integer")
    if continuation_confidence is None:
        continuation_confidence = minimum_confidence
    if (not np.isfinite(float(minimum_confidence))
            or not np.isfinite(float(continuation_confidence))
            or not 0 <= float(continuation_confidence) <= 1
            or not 0 <= float(minimum_confidence) <= 1):
        raise ValueError("detector confidence thresholds must be between 0 and 1")
    if (not np.isfinite(float(minimum_transition_iou))
            or not 0 <= float(minimum_transition_iou) <= 1):
        raise ValueError("minimum_transition_iou must be between 0 and 1")
    episodes = []
    start = None
    misses = 0
    previous_box = None
    for index in range(len(detections)):
        threshold = minimum_confidence if start is None else continuation_confidence
        detection = detections[index]
        if start is not None and misses:
            # A weak detection may continue a stable run, but it cannot bridge
            # a detector miss. Requiring a fresh strong hit prevents false
            # detections in an empty interval from keeping the memory alive.
            threshold = minimum_confidence
        hit = detection is not None and float(detection[0]) >= threshold
        if hit and start is not None:
            box_iou = _box_iou(previous_box, detection[1])
            if box_iou is None or box_iou < minimum_transition_iou:
                if float(detection[0]) >= minimum_confidence:
                    # A strong detector score cannot make a spatially
                    # unrelated box part of the same temporal episode. Keep
                    # the current detection as the first frame of a new one.
                    episode_end = index - misses - 1
                    if episode_end >= start:
                        episodes.append((start, episode_end))
                    start = index
                    misses = 0
                    previous_box = list(detection[1])
                    continue
                hit = False
        if start is None:
            if hit:
                start = index
                misses = 0
                previous_box = list(detection[1])
            continue
        if hit:
            misses = 0
            previous_box = list(detection[1])
            continue
        misses += 1
        if misses >= miss_tolerance:
            episodes.append((start, index - misses))
            start = None
            misses = 0
            previous_box = None
    if start is not None:
        episodes.append((start, len(detections) - 1 - misses))
    def strong_hits(start, end):
        return sum(
            detections[index] is not None
            and float(detections[index][0]) >= minimum_confidence
            for index in range(start, end + 1)
        )

    # A detector can produce a confident box for an empty frame.  Require a
    # short, temporally supported run before creating a new Lean-SAM2 state.
    # Adjacent short fragments are treated as one unconfirmed transition. This
    # prevents a one-frame box jump from discarding the only valid episode,
    # while a genuinely persistent transition is still split by the normal
    # IoU rule. Weak continuation detections do not count as confirmation.
    confirmed = []
    for episode in episodes:
        if (confirmed and episode[0] == confirmed[-1][1] + 1
                and strong_hits(*confirmed[-1]) < minimum_episode_hits
                and strong_hits(*episode) < minimum_episode_hits):
            confirmed[-1] = (confirmed[-1][0], episode[1])
        else:
            confirmed.append(episode)
    return [episode for episode in confirmed
            if strong_hits(*episode) >= minimum_episode_hits]


def _find_initialization(frames, yolo, *, device, confidence, image_size, iou,
                         minimum_yolo_confidence, capg_prompt_for_frame=None,
                         capg_frame_window=16, forward_only=False,
                         use_yolo=True, detections=None):
    """Choose the first accepted YOLO frame or the best early CAPG candidate."""
    if type(capg_frame_window) is not int or capg_frame_window < 1:
        raise ValueError("capg_frame_window must be a positive integer")
    tested = 0
    detector_frames = frames
    if not use_yolo:
        detector_frames = ()
    for offset, (_, image, _) in enumerate(detector_frames):
        detection = (
            detections[offset] if detections is not None else
            _yolo_box(yolo, image, device=device, confidence=confidence,
                      image_size=image_size, iou=iou)
        )
        tested += 1
        if detection is not None and detection[0] >= minimum_yolo_confidence:
            return {
                "frame_index": offset,
                "detection": detection,
                "detector_frames_tested": tested,
                "source": "yolo",
                "capg_prompt": None,
                "capg_details": None,
                "capg_candidates": [],
            }
    if capg_prompt_for_frame is None:
        return {
            "frame_index": None,
            "detection": None,
            "detector_frames_tested": tested,
            "source": "yolo_no_detection",
            "capg_prompt": None,
            "capg_details": None,
            "capg_candidates": [],
        }
    candidates = []
    candidate_errors = []
    # Initialization may inspect a short prefix.  The selected state still
    # propagates according to the rollout policy.
    candidate_count = min(len(frames), capg_frame_window)
    for offset in range(candidate_count):
        try:
            prompt, details = capg_prompt_for_frame(offset)
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            candidate_errors.append({
                "frame_index": offset,
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        if prompt is None:
            candidate_errors.append({
                "frame_index": offset,
                "error": "CAPG returned no prompt",
            })
            continue
        candidates.append({
            "frame_index": offset,
            "prompt": prompt,
            "positive_confidence": details.get("positive_confidence"),
            "positive_calibrated_confidence": details.get(
                "positive_calibrated_confidence"),
            "positive_peak": details.get("positive_peak"),
            "negative_confidence": details.get("negative_confidence"),
            "positive_point_count": details.get("positive_point_count"),
            "negative_point_count": details.get("negative_point_count"),
            "visibility_source": details.get("visibility_source"),
            "visible_eligible_fraction": details.get("visible_eligible_fraction"),
            "global_heatmap_fallback": details.get("global_heatmap_fallback"),
            "positive_fallback_reason": details.get("positive_fallback_reason"),
            "positive_selection_mode": details.get("positive_selection_mode"),
            "object_presence_known": details.get("object_presence_known", False),
            "positive_prompt_required": details.get("positive_prompt_required", True),
        })
    if not candidates:
        raise RuntimeError(
            "CAPG produced no usable initialization candidate: "
            + json.dumps(candidate_errors, sort_keys=True)
        )
    selected = _select_capg_candidate(candidates)
    return {
        "frame_index": int(selected["frame_index"]),
        "detection": None,
        "detector_frames_tested": tested,
        "source": "capg",
        "capg_prompt": selected["prompt"],
        "capg_details": selected,
        "capg_candidates": [
            {key: value for key, value in candidate.items() if key != "prompt"}
            for candidate in candidates
        ],
        "capg_candidate_errors": candidate_errors,
    }


def _stage(frames: list[tuple[int, Path, Path]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for offset, (_, image, _) in enumerate(frames):
        (directory / f"{offset:06d}.jpg").symlink_to(image.resolve())


def _sequence_metrics(rows, initialization_frame):
    """Return full-sequence and post-initialization metrics for one rollout."""
    full_scores = [float(row["scores"]["dice"]) for row in rows]
    present_scores = [
        float(row["scores"]["dice"])
        for row in rows if row.get("ground_truth_foreground")
    ]
    if initialization_frame is None:
        return {
            "status": "initialization_failed",
            "mean_dice": None,
            "present_dice": None,
            "mean_dice_from_initialization": None,
            "present_dice_from_initialization": None,
            "scored_from_frame": None,
            "scored_frames": 0,
        }
    start = int(initialization_frame)
    rollout_rows = [
        row for offset, row in enumerate(rows)
        if int(row.get("prediction_frame_index", offset)) >= start
    ]
    rollout_scores = [float(row["scores"]["dice"]) for row in rollout_rows]
    rollout_present = [
        float(row["scores"]["dice"])
        for row in rollout_rows if row.get("ground_truth_foreground")
    ]
    return {
        "status": "completed",
        "mean_dice": float(np.mean(full_scores)) if full_scores else None,
        "present_dice": float(np.mean(present_scores)) if present_scores else None,
        "mean_dice_from_initialization": (
            float(np.mean(rollout_scores)) if rollout_scores else None
        ),
        "present_dice_from_initialization": (
            float(np.mean(rollout_present)) if rollout_present else None
        ),
        "scored_from_frame": start,
        "scored_frames": len(rollout_rows),
    }


def _aggregate_results(results):
    """Aggregate completed sequences without treating failed runs as zeros."""
    completed = [row for row in results if row.get("status", "completed") == "completed"]
    def mean_of(rows, key):
        values = [row.get(key) for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None
    return {
        "completed_sequences": len(completed),
        "requested_sequences": len(results),
        "failed_initialization_sequences": [
            row["sequence"] for row in results
            if row.get("status") == "initialization_failed"
        ],
        "mean_sequence_dice": mean_of(completed, "mean_dice"),
        "mean_present_sequence_dice": mean_of(completed, "present_dice"),
        "mean_sequence_dice_from_initialization": mean_of(
            completed, "mean_dice_from_initialization"
        ),
        "mean_present_sequence_dice_from_initialization": mean_of(
            completed, "present_dice_from_initialization"
        ),
    }



def _run_detector_episode(
    predictor, state, frames, *, start, end, detection, detections,
    prompt_mode, image_hw, minimum_predicted_iou, minimum_object_presence,
    minimum_yolo_confidence, detector_continuation_confidence,
    minimum_mask_box_iou, minimum_mask_box_coverage,
    unreliable_frame_termination, alignment_failure_termination=1,
    initialization_only=False, capg_prompt_override=None,
    capg_details_override=None,
):
    """Initialize and propagate one detector-supported episode in a clean state."""
    capg_prompt = None
    capg_details = None
    if prompt_mode != "yolo":
        if capg_prompt_override is None:
            capg_prompt, capg_details = predictor._make_capg_prompt_with_details(
                state, start
            )
        else:
            capg_prompt = capg_prompt_override
            capg_details = capg_details_override
        if not capg_prompt.get("point_coords") or 1 not in capg_prompt.get(
            "point_labels", []
        ):
            raise RuntimeError("CAPG must provide at least one foreground point")
    prompt, metadata = _prompt_for_mode(
        capg_prompt, detection, mode=prompt_mode, image_hw=image_hw
    )
    predictor.initialize(state, frame_index=start, object_id=1, prompt=prompt)
    metadata["initialization_quality"] = _quality_decision(
        predictor.initialization_quality(state, start, object_id=1),
        minimum_predicted_iou=minimum_predicted_iou,
        minimum_object_presence=minimum_object_presence,
    )
    metadata["selected_by_decoder_quality"] = False
    if not _initialization_is_reliable(
        metadata["initialization_quality"], minimum_predicted_iou,
        minimum_object_presence,
    ):
        metadata["rejected"] = True
        metadata["rejection_reason"] = "initial_predicted_iou_below_threshold"
        restart_frame = _next_accepted_detection(
            detections, start + 1, end, minimum_yolo_confidence
        )
        return {
            "propagated": {},
            "quality": {},
            "capg_prompt": capg_prompt,
            "capg_details": capg_details,
            "metadata": metadata,
            "restart_frame": restart_frame,
            "termination_frame": None,
        }
    metadata["rejected"] = False
    if initialization_only:
        return {
            "propagated": {},
            "quality": {},
            "capg_prompt": capg_prompt,
            "capg_details": capg_details,
            "metadata": metadata,
            "restart_frame": None,
            "termination_frame": None,
        }
    propagated = {}
    quality_by_frame = {}
    restart_frame = None
    termination_frame = None
    termination_reason = None
    unreliable_frames = 0
    alignment_failures = 0
    for frame_index, object_ids, logits in predictor.propagate_in_video(
        state,
        start_frame_idx=start,
        max_frame_num_to_track=end - start,
        reverse=False,
    ):
        if object_ids != [1] or logits.ndim != 4 or logits.shape[0:2] != (1, 1):
            raise RuntimeError("Unexpected Lean-SAM2 propagation output")
        mask = logits[0, 0].detach().cpu().numpy() > 0
        frame_index = int(frame_index)
        quality = _quality_decision(
            predictor.frame_quality(frame_index),
            minimum_predicted_iou=minimum_predicted_iou,
            minimum_object_presence=minimum_object_presence,
        )
        quality_unreliable = quality["accepted"] is False
        detector_box_iou = None
        detector_box_coverage = None
        geometry_unreliable = False
        frame_detection = detections.get(frame_index)
        if (prompt_mode == "yolo" and frame_detection is not None
                and float(frame_detection[0]) >= detector_continuation_confidence):
            detector_box_iou = _mask_box_iou(mask, frame_detection[1])
            detector_box_coverage = _mask_box_coverage(mask, frame_detection[1])
            geometry_unreliable = (
                detector_box_iou is None
                or detector_box_iou < minimum_mask_box_iou
                or detector_box_coverage < minimum_mask_box_coverage
            )
        quality.update({
            "detector_confidence": (
                float(frame_detection[0]) if frame_detection is not None else None
            ),
            "detector_box_iou": detector_box_iou,
            "detector_box_coverage": detector_box_coverage,
            "geometry_unreliable": geometry_unreliable,
        })
        if geometry_unreliable:
            quality["reasons"].append("detector_box_alignment_below_threshold")
        quality["accepted"] = not quality["reasons"]
        quality["action"] = "accept" if quality["accepted"] else "reject"
        high_confidence_alignment_failure = (
            frame_detection is not None
            and float(frame_detection[0]) >= minimum_yolo_confidence
            and geometry_unreliable
        )
        if high_confidence_alignment_failure:
            alignment_failures += 1
        else:
            alignment_failures = 0
        quality_unreliable = quality_unreliable or geometry_unreliable
        if quality_unreliable:
            unreliable_frames += 1
        else:
            unreliable_frames = 0
        propagated[frame_index] = mask
        quality_by_frame[frame_index] = quality
        if (
            alignment_failure_termination
            and alignment_failures >= alignment_failure_termination
        ):
            termination_frame = frame_index
            termination_reason = "detector_box_alignment"
            propagated.pop(frame_index, None)
            break
        if (unreliable_frame_termination
                and unreliable_frames >= unreliable_frame_termination):
            termination_frame = frame_index
            termination_reason = "decoder_quality"
            propagated.pop(frame_index, None)
            break
    if (restart_frame is None and termination_frame is None
            and set(propagated) != set(range(start, end + 1))):
        raise RuntimeError(
            f"Lean-SAM2 returned an incomplete episode {start}:{end}"
        )
    return {
        "propagated": propagated,
        "quality": quality_by_frame,
        "capg_prompt": capg_prompt,
        "capg_details": capg_details,
        "metadata": metadata,
        "restart_frame": restart_frame,
        "termination_frame": termination_frame,
        "termination_reason": termination_reason,
    }


def _run_selected_rollout(
    predictor, state, *, frames, init_frame, prompt, minimum_predicted_iou,
    minimum_object_presence, forward_only,
):
    """Run one selected prompt over the complete sequence.

    YOLO and CAPG are compared in isolated states before this function is
    called.  The selected prompt then receives one continuous temporal state.
    Detector misses are telemetry, not episode boundaries, so missing boxes do
    not turn otherwise propagated frames into background predictions.
    """
    predictor.initialize(state, frame_index=init_frame, object_id=1, prompt=prompt)
    initialization_quality = _quality_decision(
        predictor.initialization_quality(state, init_frame, object_id=1),
        minimum_predicted_iou=minimum_predicted_iou,
        minimum_object_presence=minimum_object_presence,
    )
    metadata = {
        "initialization_quality": initialization_quality,
        "selected_by_decoder_quality": True,
        "rejected": initialization_quality["accepted"] is False,
    }
    if metadata["rejected"]:
        return {
            "propagated": {},
            "quality": {},
            "metadata": metadata,
        }

    propagated = {}
    quality_by_frame = {}
    calls = ((init_frame, False),) if forward_only else (
        ((init_frame, False),) if init_frame == 0 else
        ((init_frame, True), (init_frame, False))
    )
    for start_frame, reverse in calls:
        for frame_index, object_ids, logits in predictor.propagate_in_video(
            state,
            start_frame_idx=start_frame,
            reverse=reverse,
        ):
            if object_ids != [1] or logits.ndim != 4 or logits.shape[:2] != (1, 1):
                raise RuntimeError("Unexpected Lean-SAM2 propagation output")
            frame_index = int(frame_index)
            propagated[frame_index] = (
                logits[0, 0].detach().cpu().numpy() > 0
            )
            quality_by_frame[frame_index] = _quality_decision(
                predictor.frame_quality(frame_index),
                minimum_predicted_iou=minimum_predicted_iou,
                minimum_object_presence=minimum_object_presence,
            )
    return {
        "propagated": propagated,
        "quality": quality_by_frame,
        "metadata": metadata,
    }


def run_sequence(predictor, yolo, frames, output_dir, *, device,
                 yolo_conf, yolo_image_size, yolo_iou, init_yolo_conf,
                 capg_frame_window=16, forward_only=False,
                 prompt_mode="independent", minimum_predicted_iou=0.7,
                 minimum_object_presence=0.5,
                 minimum_mask_box_iou=0.3, minimum_mask_box_coverage=0.35,
                 detector_continuation_confidence=0.25,
                 minimum_detector_transition_iou=0.1,
                 minimum_detector_episode_hits=3,
                 unreliable_frame_termination=8,
                 alignment_failure_termination=1, resume=False):
    sequence = frames[0][1].parents[1].name
    sequence_output = output_dir / sequence
    if sequence_output.exists():
        if not resume or (sequence_output / "frames.json").exists():
            raise FileExistsError(sequence_output)
        shutil.rmtree(sequence_output)
    sequence_output.mkdir(parents=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"{sequence}_", dir=output_dir) as staged:
        _stage(frames, Path(staged))
        capg_enabled = prompt_mode != "yolo"
        detections = (
            _collect_yolo_detections(
                frames, yolo, device=device, confidence=yolo_conf,
                image_size=yolo_image_size, iou=yolo_iou,
            ) if prompt_mode != "capg" else {}
        )
        image_hw = None
        propagated = {}
        quality_by_frame = {}
        episode_records = []
        recovery_events = []
        first_detection = None
        first_capg_prompt = {}
        first_capg_details = None
        first_prompt_metadata = None
        first_accepted_frame = None
        initialization = None

        # The strict YOLO control is the matched box-only baseline. It uses
        # one native prompt and one continuous rollout. CAPG is not built in
        # this mode, and detector boxes after initialization are telemetry.
        if prompt_mode == "yolo":
            accepted_frames = [
                index for index, detection in detections.items()
                if detection is not None and float(detection[0]) >= init_yolo_conf
            ]
            if accepted_frames:
                start = min(accepted_frames)
                detection = detections[start]
                state = predictor.init_state(
                    video_path=staged,
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=False,
                )
                try:
                    image_hw = (int(state["video_height"]), int(state["video_width"]))
                    rollout = _run_selected_rollout(
                        predictor, state, frames=frames, init_frame=start,
                        prompt=_box_only_prompt(detection),
                        minimum_predicted_iou=None,
                        minimum_object_presence=None,
                        forward_only=forward_only,
                    )
                    metadata = rollout["metadata"]
                    metadata.update({
                        "prompt_mode": "yolo",
                        "selected_candidate": "yolo",
                        "selected_by_decoder_quality": False,
                        "temporal_policy": "single_continuous_rollout",
                    })
                    propagated.update(rollout["propagated"])
                    quality_by_frame.update(rollout["quality"])
                    first_detection = detection
                    first_accepted_frame = start
                    first_prompt_metadata = metadata
                    episode_records.append({
                        "start_frame": start,
                        "end_frame": len(frames) - 1,
                        "source": "yolo",
                        "yolo_confidence": float(detection[0]),
                        "prompt": metadata,
                    })
                finally:
                    predictor.reset_state(state)
            initialization = {
                "frame_index": first_accepted_frame,
                "detection": first_detection,
                "detector_frames_tested": len(detections),
                "source": "yolo" if first_accepted_frame is not None else "yolo_no_detection",
                "capg_prompt": {},
                "capg_details": None,
                "capg_candidates": [],
            }
        elif prompt_mode == "yolo_first_capg_recovery":
            accepted_frames = [
                index for index, detection in detections.items()
                if detection is not None and float(detection[0]) >= init_yolo_conf
            ]
            if accepted_frames:
                start = min(accepted_frames)
                detection = detections[start]
                state = predictor.init_state(
                    video_path=staged,
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=False,
                )
                try:
                    image_hw = (int(state["video_height"]), int(state["video_width"]))
                    capg_prompt, capg_details = (
                        predictor._make_capg_prompt_with_details(state, start)
                    )
                    rollout = _run_selected_rollout(
                        predictor, state, frames=frames, init_frame=start,
                        prompt=_box_only_prompt(detection),
                        minimum_predicted_iou=None,
                        minimum_object_presence=None,
                        forward_only=forward_only,
                    )
                    metadata = rollout["metadata"]
                    metadata.update({
                        "prompt_mode": prompt_mode,
                        "selected_candidate": "yolo",
                        "selected_by_decoder_quality": False,
                        "prompt_inputs": "yolo_box_only",
                        "capg_generated_independently": True,
                        "temporal_policy": "single_continuous_rollout",
                    })
                    propagated.update(rollout["propagated"])
                    quality_by_frame.update(rollout["quality"])
                    first_detection = detection
                    first_capg_prompt = dict(capg_prompt)
                    first_capg_details = capg_details
                    first_accepted_frame = start
                    first_prompt_metadata = metadata
                    episode_records.append({
                        "start_frame": start,
                        "end_frame": len(frames) - 1,
                        "source": "yolo",
                        "yolo_confidence": float(detection[0]),
                        "prompt": metadata,
                    })
                finally:
                    predictor.reset_state(state)
            initialization = {
                "frame_index": first_accepted_frame,
                "detection": first_detection,
                "detector_frames_tested": len(detections),
                "source": "yolo" if first_accepted_frame is not None else "yolo_no_detection",
                "capg_prompt": first_capg_prompt,
                "capg_details": first_capg_details,
                "capg_candidates": [],
            }
        elif prompt_mode == "independent":
            # Compare candidates only at the first detector-supported frames.
            # Once a source is selected, keep one temporal state for the full
            # sequence. Detector misses are evidence for telemetry, not state
            # boundaries.
            accepted_frames = [
                index for index, detection in detections.items()
                if detection is not None and float(detection[0]) >= init_yolo_conf
            ]
            selected_info = None
            for start in accepted_frames:
                detection = detections[start]
                selection = _select_independent_candidate(
                    predictor, staged, start, detection,
                    minimum_predicted_iou=minimum_predicted_iou,
                    minimum_object_presence=minimum_object_presence,
                )
                candidate_rows = [
                    {
                        "source": candidate["source"],
                        "score": candidate["score"],
                        "quality": candidate["quality"],
                        "prompt_metadata": candidate["prompt_metadata"],
                    }
                    for candidate in selection["candidates"]
                ]
                if selection["selected"] is not None:
                    selected_info = (start, detection, selection, candidate_rows)
                    break
                recovery_events.append({
                    "frame": start,
                    "action": "reject_independent_initialization_candidates",
                    "candidates": candidate_rows,
                })

            if selected_info is not None:
                start, detection, selection, candidate_rows = selected_info
                selected = selection["selected"]
                state = predictor.init_state(
                    video_path=staged,
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=False,
                )
                try:
                    image_hw = (int(state["video_height"]), int(state["video_width"]))
                    rollout = _run_selected_rollout(
                        predictor, state, frames=frames, init_frame=start,
                        prompt=selected["prompt"],
                        minimum_predicted_iou=minimum_predicted_iou,
                        minimum_object_presence=minimum_object_presence,
                        forward_only=forward_only,
                    )
                    metadata = rollout["metadata"]
                    metadata.update({
                        "prompt_mode": "independent",
                        "selected_candidate": selected["source"],
                        "candidate_score": selected["score"],
                        "candidate_quality": selected["quality"],
                        "candidate_evaluations": candidate_rows,
                        "capg_points_kept_independent": True,
                        "temporal_policy": "single_continuous_rollout",
                    })
                    propagated.update(rollout["propagated"])
                    quality_by_frame.update(rollout["quality"])
                    if not metadata["rejected"]:
                        episode_records.append({
                            "start_frame": start,
                            "end_frame": len(frames) - 1,
                            "source": selected["source"],
                            "yolo_confidence": float(detection[0]),
                            "prompt": metadata,
                            "capg_details": selection["capg_details"],
                        })
                        recovery_events.append({
                            "frame": start,
                            "action": "independent_candidate_selected",
                            "selected_candidate": selected["source"],
                            "candidate_score": selected["score"],
                            "temporal_policy": "single_continuous_rollout",
                        })
                    first_detection = detection
                    first_accepted_frame = start
                    first_capg_prompt = dict(selection["capg_prompt"])
                    first_capg_details = selection["capg_details"]
                    first_prompt_metadata = metadata
                finally:
                    predictor.reset_state(state)
            initialization = {
                "frame_index": first_accepted_frame,
                "detection": first_detection,
                "detector_frames_tested": len(detections),
                "source": "independent" if first_accepted_frame is not None else "independent_no_candidate",
                "capg_prompt": first_capg_prompt,
                "capg_details": first_capg_details,
                "capg_candidates": [],
            }
        if first_accepted_frame is None and prompt_mode != "yolo":
            # No detector candidate passed the decoder check. Search a small
            # early window with CAPG-only candidates, then use the same
            # continuous rollout policy if one is accepted.
            state = predictor.init_state(
                video_path=staged,
                offload_video_to_cpu=True,
                offload_state_to_cpu=False,
            )
            try:
                image_hw = (int(state["video_height"]), int(state["video_width"]))
                if prompt_mode == "independent":
                    search = _select_independent_capg_initialization(
                        predictor, staged, len(frames),
                        capg_frame_window=capg_frame_window,
                        minimum_predicted_iou=minimum_predicted_iou,
                        minimum_object_presence=minimum_object_presence,
                    )
                    selected_result = search["selected"]
                    if selected_result is None:
                        initialization = {
                            "frame_index": None,
                            "detection": None,
                            "detector_frames_tested": len(detections),
                            "source": "independent_no_candidate",
                            "capg_prompt": None,
                            "capg_details": None,
                            "capg_candidates": [],
                        }
                    else:
                        selected_candidate = selected_result["selected"]
                        initialization = {
                            "frame_index": selected_result["frame_index"],
                            "detection": None,
                            "detector_frames_tested": len(detections),
                            "source": "capg",
                            "capg_prompt": selected_candidate["prompt"],
                            "capg_details": selected_result["capg_details"],
                            "capg_candidates": [
                                {
                                    "frame_index": item["frame_index"],
                                    "selected_candidate": (
                                        item["selected"]["source"]
                                        if item["selected"] is not None else None
                                    ),
                                    "candidates": [
                                        {
                                            "source": candidate["source"],
                                            "score": candidate["score"],
                                            "quality": candidate["quality"],
                                        }
                                        for candidate in item["candidates"]
                                    ],
                                }
                                for item in search["candidates"]
                            ],
                        }
                else:
                    initialization = _find_initialization(
                        frames, yolo, device=device, confidence=yolo_conf,
                        image_size=yolo_image_size, iou=yolo_iou,
                        minimum_yolo_confidence=init_yolo_conf,
                        capg_prompt_for_frame=(
                            (lambda frame_index: predictor._make_capg_prompt_with_details(
                                state, frame_index
                            )) if capg_enabled else None
                        ),
                        capg_frame_window=capg_frame_window,
                        use_yolo=False,
                        detections={},
                    )
                init_frame = initialization["frame_index"]
                detection = initialization["detection"]
                capg_prompt = initialization["capg_prompt"]
                capg_details = initialization["capg_details"]
                if init_frame is not None and capg_prompt is None and capg_enabled:
                    capg_prompt, capg_details = predictor._make_capg_prompt_with_details(
                        state, init_frame
                    )
                if init_frame is not None and capg_enabled and (
                    not capg_prompt.get("point_coords")
                    or 1 not in capg_prompt.get("point_labels", [])
                ):
                    raise RuntimeError("CAPG must provide at least one foreground point")
                if init_frame is not None:
                    if prompt_mode == "independent":
                        prompt = capg_prompt
                        metadata = {
                            "prompt_mode": "independent",
                            "selection_strategy": "capg_only_decoder_quality",
                            "prompt_inputs": "capg_points_only",
                            "selected_candidate": "capg",
                            "capg_points_kept_independent": True,
                        }
                    else:
                        prompt, metadata = _prompt_for_mode(
                            capg_prompt, detection, mode=prompt_mode, image_hw=image_hw
                        )
                    rollout = _run_selected_rollout(
                        predictor, state, frames=frames, init_frame=init_frame,
                        prompt=prompt,
                        minimum_predicted_iou=minimum_predicted_iou,
                        minimum_object_presence=minimum_object_presence,
                        forward_only=forward_only,
                    )
                    metadata.update(rollout["metadata"])
                    propagated.update(rollout["propagated"])
                    quality_by_frame.update(rollout["quality"])
                    first_detection = detection
                    first_capg_prompt = dict(capg_prompt or {})
                    first_capg_details = capg_details
                    first_prompt_metadata = metadata
                    first_accepted_frame = init_frame
            finally:
                predictor.reset_state(state)

        rows = []
        height = int(image_hw[0]) if image_hw else 0
        width = int(image_hw[1]) if image_hw else 0
        for frame_index in range(len(frames)):
            source_index, _, mask_path = frames[frame_index]
            truth = load_binary_mask(mask_path).astype(bool)
            predicted = propagated.get(frame_index)
            if predicted is None:
                predicted = np.zeros_like(truth, dtype=bool)
            scores = calculate_scores(predicted, truth)
            Image.fromarray(predicted.astype(np.uint8) * 255).save(
                sequence_output / f"{source_index:06d}.png"
            )
            rows.append({
                "frame_index": source_index,
                "prediction_frame_index": frame_index,
                "scores": scores,
                "ground_truth_foreground": bool(truth.any()),
                "prediction_foreground": bool(predicted.any()),
                "prediction_source": "leansam2" if frame_index in propagated else "uninitialized",
                "decoder_quality": quality_by_frame.get(
                    frame_index, _quality_decision(None)
                ),
            })
    if len(rows) != len(frames):
        raise RuntimeError(f"Incomplete propagation for {sequence}: {len(rows)} / {len(frames)}")
    metrics = _sequence_metrics(rows, initialization["frame_index"] if initialization else None)
    return {
        "sequence": sequence,
        "frames": len(rows),
        "seconds": time.monotonic() - started,
        "yolo_box": first_detection[1] if first_detection is not None else None,
        "yolo_confidence": first_detection[0] if first_detection is not None else None,
        "initialization_frame": (
            int(initialization["frame_index"])
            if initialization and initialization["frame_index"] is not None else None
        ),
        "initialization_source": initialization["source"] if initialization else "none",
        "detector_frames_tested": int(initialization["detector_frames_tested"]) if initialization else 0,
        "initialization_yolo_confidence": init_yolo_conf,
        "capg_positive_confidence": (
            float(first_capg_details.get("positive_confidence"))
            if first_capg_details and first_capg_details.get("positive_confidence") is not None
            else None
        ),
        "capg_positive_calibrated_confidence": (
            float(first_capg_details.get("positive_calibrated_confidence"))
            if first_capg_details and first_capg_details.get("positive_calibrated_confidence") is not None
            else None
        ),
        "capg_initialization_candidates": initialization["capg_candidates"] if initialization else [],
        "capg_point_confidences": first_capg_prompt.get("point_confidences"),
        "capg_point_calibrated_confidences": first_capg_prompt.get(
            "point_calibrated_confidences"
        ),
        "detector_prompt": first_prompt_metadata,
        "prompt_mode": prompt_mode,
        "capg_prompt_before_detector": first_capg_prompt,
        "capg_prompt_before_mode": first_capg_prompt,
        "capg_prompt": first_capg_prompt,
        "yolo_detections": {
            str(index): (
                {"confidence": float(value[0]), "box": list(value[1])}
                if value is not None else None
            ) for index, value in detections.items()
        },
        "recovery_events": recovery_events,
        "episodes": episode_records,
        **metrics,
        "frames_detail": rows,
    }
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/positive_cropped")
    parser.add_argument("--capg-checkpoint", type=Path,
                        default=ROOT / "checkpoints/capg_heatmaps_multiscale_352_bicubic_finetuned_v1.pt")
    parser.add_argument(
        "--capg-calibration", type=Path, default=None,
        help="Optional held-out CAPG calibration JSON matching the checkpoint.",
    )
    parser.add_argument(
        "--no-capg-calibration", action="store_true",
        help="Disable score calibration when no calibration file matches the CAPG checkpoint.",
    )
    parser.add_argument("--lean-checkpoint", type=Path, default=ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--yolo-checkpoint", type=Path, default=ROOT / "checkpoints/polypgen_yolov8n.pt")
    parser.add_argument(
        "--cafe-checkpoint", type=Path, default=None,
        help="Optional trained CAFE adapter checkpoint. Omit for native Lean-SAM2.",
    )
    parser.add_argument(
        "--native-memory-slots", type=int, default=7,
        help="Native Lean-SAM2 frame-memory slots used by the CAFE comparison.",
    )
    parser.add_argument(
        "--decoded-foreground-anchor", action="store_true",
        help="Seed Lean-SAM2's foreground anchor from the decoded box/point mask.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume an interrupted run from sequence_results.json in output-dir.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-image-size", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--init-yolo-conf", type=float, default=0.7,
                        help="Minimum detector confidence accepted for initialization")
    parser.add_argument(
        "--detector-continuation-conf", type=float, default=0.25,
        help="Minimum detector confidence used as continuation evidence.",
    )
    parser.add_argument(
        "--minimum-detector-transition-iou", type=float, default=0.1,
        help=("Minimum box IoU for a weak detection to continue an active "
              "detector episode."),
    )
    parser.add_argument(
        "--minimum-detector-episode-hits", type=int, default=3,
        help=("Require this many strong consecutive detector-supported frames "
              "before starting an episode."),
    )
    parser.add_argument(
        "--unreliable-frame-termination", "--detector-miss-termination",
        dest="unreliable_frame_termination", type=int, default=8,
        help=("Terminate YOLO propagation after this many consecutive frames "
              "with unreliable decoder quality."),
    )
    parser.add_argument(
        "--alignment-failure-termination", type=int, default=1,
        help=("Terminate after this many consecutive high-confidence YOLO "
              "frames whose mask box is misaligned. Use 0 to disable."),
    )
    parser.add_argument(
        "--minimum-predicted-iou", type=float, default=0.7,
        help="Reject a detector initialization below Lean-SAM2 predicted IoU.",
    )
    parser.add_argument(
        "--minimum-object-presence", type=float, default=0.5,
        help="Reject or terminate when Lean-SAM2 object presence is below this value.",
    )
    parser.add_argument(
        "--minimum-mask-box-iou", type=float, default=0.3,
        help="Terminate propagation after mask and detector boxes diverge.",
    )
    parser.add_argument(
        "--minimum-mask-box-coverage", type=float, default=0.35,
        help="Terminate propagation when detector-box coverage is too low.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("independent", "capg", "yolo", "yolo_first_capg_recovery"),
        default="independent",
        help=(
            "Prompt source. independent evaluates isolated YOLO-box-only and "
            "CAPG-point-only candidates, then selects one. capg and yolo are "
            "the single-source controls. yolo_first_capg_recovery uses a YOLO box first and CAPG-only recovery when YOLO fails."
        ),
    )
    parser.add_argument("--capg-init-window", type=int, default=16,
                        help="Number of early frames scored when YOLO has no accepted box")
    parser.add_argument(
        "--forward-only", action="store_true",
        help="Use forward-only propagation from the selected initialization frame.",
    )
    parser.add_argument(
        "--telemetry", action="store_true",
        help="Save per-frame CAFE diagnostics beside each sequence's frames.json.",
    )
    parser.add_argument(
        "--disable-cafe-update", action="store_true",
        help="Run the identity-update control while keeping the CAFE hook installed.",
    )
    parser.add_argument(
        "--cafe-update-scale", type=float, default=None,
        help=("Optional CAFE x2 residual scale. When a checkpoint is supplied, "
               "the value must match its training metadata."),
    )
    parser.add_argument("--sequences", nargs="*", default=list(EXPECTED_SEQUENCES))
    args = parser.parse_args(argv)
    if args.capg_init_window < 1:
        raise ValueError("--capg-init-window must be positive")
    if args.cafe_update_scale is not None and (
        not np.isfinite(args.cafe_update_scale) or args.cafe_update_scale < 0
    ):
        raise ValueError("--cafe-update-scale must be finite and non-negative")
    for name in (
        "yolo_conf", "yolo_iou", "init_yolo_conf",
        "minimum_predicted_iou", "minimum_mask_box_iou",
        "minimum_mask_box_coverage", "minimum_object_presence",
        "detector_continuation_conf",
        "minimum_detector_transition_iou",
    ):
        value = getattr(args, name)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")
    if type(args.yolo_image_size) is not int or args.yolo_image_size < 1:
        raise ValueError("--yolo-image-size must be a positive integer")
    if (type(args.unreliable_frame_termination) is not int
            or args.unreliable_frame_termination < 1):
        raise ValueError("--unreliable-frame-termination must be a positive integer")
    if (type(args.minimum_detector_episode_hits) is not int
            or args.minimum_detector_episode_hits < 1):
        raise ValueError("--minimum-detector-episode-hits must be positive")
    if (type(args.alignment_failure_termination) is not int
            or args.alignment_failure_termination < 0):
        raise ValueError("--alignment-failure-termination must be non-negative")
    if type(args.native_memory_slots) is not int or args.native_memory_slots < 0:
        raise ValueError("--native-memory-slots must be a non-negative integer")
    requested_sequences = tuple(args.sequences)
    if (not requested_sequences or len(requested_sequences) != len(set(requested_sequences))
            or not set(requested_sequences) <= set(EXPECTED_SEQUENCES)):
        raise ValueError("Sequences must be a non-empty subset of PolypGen seq2-6 and seq8-23")
    device = resolve_device(args.device)
    capg_enabled = args.prompt_mode in (
        "independent", "capg", "yolo_first_capg_recovery"
    )
    yolo_enabled = args.prompt_mode in (
        "independent", "yolo", "yolo_first_capg_recovery"
    )
    required_paths = [args.lean_checkpoint]
    if yolo_enabled:
        required_paths.append(args.yolo_checkpoint)
    if capg_enabled:
        required_paths.append(args.capg_checkpoint)
    if args.cafe_checkpoint is not None:
        required_paths.append(args.cafe_checkpoint)
    for path in required_paths:
        path = path.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    if args.resume:
        results_path = output / "sequence_results.json"
        if not results_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without {results_path}"
            )
        results = json.loads(results_path.read_text(encoding="utf8"))
        if not isinstance(results, list):
            raise ValueError("sequence_results.json must contain a list")
        completed = {row.get("sequence") for row in results}
        unknown = completed - set(requested_sequences)
        if unknown:
            raise ValueError(
                "Resume output contains sequences outside the requested cohort: "
                + ", ".join(sorted(unknown))
            )
        sequences = tuple(sequence for sequence in requested_sequences if sequence not in completed)
    else:
        sequences = requested_sequences
    lean_checkpoint_path = args.lean_checkpoint.resolve(strict=True)
    lean_checkpoint_sha256 = sha256(lean_checkpoint_path)
    head = None
    head_provenance = None
    calibration = None
    if capg_enabled:
        payload = torch.load(
            args.capg_checkpoint.resolve(strict=True), map_location="cpu", weights_only=True
        )
        provenance = payload.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("CAPG checkpoint provenance must be a mapping")
        if provenance.get("backbone_sha256") != lean_checkpoint_sha256:
            raise ValueError(
                "CAPG checkpoint provenance does not match the selected Lean-SAM2 checkpoint"
            )
        if provenance.get("lean_source_revision") != LEAN_AUTHOR_REVISION:
            raise ValueError(
                "CAPG checkpoint provenance does not match the pinned Lean-SAM2 source"
            )
        head, head_provenance = load_acquisition_checkpoint(
            args.capg_checkpoint, backbone_sha256=provenance["backbone_sha256"],
            lean_source_revision=provenance["lean_source_revision"], device=device,
        )
        if head.in_channels != CAPG_FEATURE_CHANNELS:
            raise ValueError("Production CAPG requires the fixed multiscale feature contract")
    from types import SimpleNamespace
    predictor = build_lean_sam2_predictor(
        SimpleNamespace(method="lean", checkpoint=str(lean_checkpoint_path), device=device)
    )
    predictor.anchor_from_decoded_mask = args.decoded_foreground_anchor
    if yolo_enabled:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is required for the enabled YOLO detector") from exc
        yolo = YOLO(str(args.yolo_checkpoint.resolve(strict=True)))
    else:
        yolo = None
    if capg_enabled and args.capg_calibration is not None and not args.no_capg_calibration:
        calibration_path = args.capg_calibration.resolve(strict=True)
        calibration = validate_calibration(json.loads(
            calibration_path.read_text(encoding="utf8")
        ), expected_point_budget={"positive": 5, "negative": 5})
        expected_hash = sha256(args.capg_checkpoint.resolve())
        if calibration.get("checkpoint_sha256") != expected_hash:
            raise ValueError("CAPG calibration was produced for a different checkpoint")
        budget = calibration.get("point_budget", {})
        if budget != {"positive": 5, "negative": 5}:
            raise ValueError("CAPG calibration point budget does not match inference")
    cafe_payload = None
    if args.cafe_checkpoint is not None:
        cafe_payload = torch.load(
            args.cafe_checkpoint.resolve(strict=True),
            map_location="cpu",
            weights_only=True,
        )
        cafe_update_scale = resolve_cafe_update_scale(
            args.cafe_update_scale, cafe_payload
        )
    else:
        cafe_update_scale = resolve_cafe_update_scale(args.cafe_update_scale)

    telemetry = [] if args.telemetry else None
    adapter = SAM2VideoPredictorModified(
        predictor,
        capg=CAPG(CAPGConfig()) if capg_enabled else None,
        capg_head=head,
        capg_calibration=calibration, telemetry=telemetry,
        cafe_update_enabled=not args.disable_cafe_update,
        cafe_update_scale=cafe_update_scale,
    )
    if args.cafe_checkpoint is not None:
        from modeling.modules.CAFE import LeanCMSAReader

        cafe_path = args.cafe_checkpoint.resolve(strict=True)
        cafe = LeanCMSAReader().to(device)
        cafe.load_checkpoint(cafe_path)
        cafe.freeze_attention().eval()
        adapter.cafe = cafe
        adapter.native_memory_slots = args.native_memory_slots
    for sequence in sequences:
        frames = _frames((args.data_root / sequence).resolve(strict=True))
        method = {
            "independent": "CAPG/YOLO-independent",
            "capg": "CAPG",
            "yolo": "YOLO",
            "yolo_first_capg_recovery": "YOLO-first-CAPG-recovery",
        }[args.prompt_mode]
        label = f"{method}+CAFE+Lean-SAM2" if args.cafe_checkpoint is not None else f"{method}+Lean-SAM2"
        print(f"[{label}] {sequence}: {len(frames)} frames", flush=True)
        if telemetry is not None:
            telemetry.clear()
        result = run_sequence(adapter, yolo, frames, output,
                              device=device, yolo_conf=args.yolo_conf,
                              yolo_image_size=args.yolo_image_size, yolo_iou=args.yolo_iou,
                              init_yolo_conf=args.init_yolo_conf,
                              capg_frame_window=args.capg_init_window,
                              forward_only=args.forward_only,
                              prompt_mode=args.prompt_mode,
                              minimum_predicted_iou=args.minimum_predicted_iou,
                              minimum_object_presence=args.minimum_object_presence,
                              minimum_mask_box_iou=args.minimum_mask_box_iou,
                              minimum_mask_box_coverage=args.minimum_mask_box_coverage,
                              detector_continuation_confidence=(
                                  args.detector_continuation_conf
                              ),
                              minimum_detector_transition_iou=(
                                  args.minimum_detector_transition_iou
                              ),
                              minimum_detector_episode_hits=(
                                  args.minimum_detector_episode_hits
                              ),
                              unreliable_frame_termination=(
                                  args.unreliable_frame_termination
                              ),
                              alignment_failure_termination=(
                                  args.alignment_failure_termination
                              ), resume=args.resume)
        (output / sequence / "frames.json").write_text(json.dumps(result["frames_detail"], indent=2) + "\n")
        if telemetry is not None:
            (output / sequence / "telemetry.json").write_text(
                json.dumps(telemetry, indent=2) + "\n"
            )
        result.pop("frames_detail")
        results.append(result)
        (output / "sequence_results.json").write_text(json.dumps(results, indent=2) + "\n")
    prompt_contract = _receipt_prompt_contract(args.prompt_mode)
    if args.cafe_checkpoint is not None:
        cafe_policy = "conditioned_and_latest_forward_causal"
    elif args.forward_only:
        cafe_policy = "forward_causal"
    else:
        cafe_policy = "native_bidirectional"
    receipt = {
        "format": (
            "adeseg_capg_cafe_lean_polypgen_ablation_v1"
            if args.cafe_checkpoint is not None
            else "adeseg_capg_lean_polypgen_ablation_v1"
        ),
        "sequences": list(requested_sequences),
        "device": device,
        "decoded_foreground_anchor": predictor.anchor_from_decoded_mask,
        "lean_source_revision": LEAN_AUTHOR_REVISION,
        "lean_checkpoint_sha256": lean_checkpoint_sha256,
        "capg_checkpoint_sha256": (
            sha256(args.capg_checkpoint.resolve()) if capg_enabled else None
        ),
        "yolo_checkpoint_sha256": (
            sha256(args.yolo_checkpoint.resolve()) if yolo_enabled else None
        ),
        "capg_provenance": head_provenance,
        "capg_architecture": {
            "feature_channels": CAPG_FEATURE_CHANNELS,
            "thesis_multiscale_channels": [32, 64, 256],
        },
        "yolo": {"enabled": yolo_enabled, "class": 0, "confidence": args.yolo_conf,
                 "image_size": args.yolo_image_size, "iou": args.yolo_iou,
                 "initialization_confidence": args.init_yolo_conf,
                 "continuation_confidence": args.detector_continuation_conf,
                 "minimum_transition_iou": args.minimum_detector_transition_iou,
                 "minimum_episode_hits": args.minimum_detector_episode_hits},
        "capg_initialization": {
            "candidate_window": args.capg_init_window,
            "selection": (
                "decoder_quality_geometric_mean_over_isolated_yolo_and_capg_candidates"
                if args.prompt_mode == "independent" else (
                    "calibrated_CAPG_point_confidence_for_CAPG_candidate_frames"
                    if args.prompt_mode == "capg" else (
                        "first_accepted_yolo_box_then_calibrated_CAPG_recovery"
                        if args.prompt_mode == "yolo_first_capg_recovery"
                        else "first_accepted_yolo_box"
                    )
                )
            ),
            "ground_truth_used": False,
            "cafe_policy": cafe_policy,
        },
        "prompt_contract": {
            "prompt_mode": args.prompt_mode,
            "initialization": prompt_contract["initialization"],
            "prompt_inputs": prompt_contract["prompt_inputs"],
            "capg_generated_in_every_mode": prompt_contract[
                "capg_generated_in_every_mode"
            ],
            "ground_truth_used_for_initialization": False,
            "ground_truth_used_for_scoring": True,
        },
        "ground_truth_used_for_scoring": True,
        "cafe": {
            "enabled": args.cafe_checkpoint is not None,
            "checkpoint": str(args.cafe_checkpoint.resolve()) if args.cafe_checkpoint is not None else None,
            "checkpoint_sha256": sha256(args.cafe_checkpoint.resolve()) if args.cafe_checkpoint is not None else None,
            "native_memory_slots": args.native_memory_slots if args.cafe_checkpoint is not None else None,
            "history_representation": (
                "enriched_fpn"
                if args.cafe_checkpoint is not None else None
            ),
            "update_enabled": (not args.disable_cafe_update) if args.cafe_checkpoint is not None else None,
            "update_scale": cafe_update_scale if args.cafe_checkpoint is not None else None,
            "attention_frozen": True if args.cafe_checkpoint is not None else None,
            "adapter_format": cafe_payload.get("format") if cafe_payload is not None else None,
        },
        "capg_calibration": (
            {"path": str(args.capg_calibration.resolve()),
             "sha256": sha256(args.capg_calibration.resolve())}
            if calibration is not None else None
        ),
        "prompt_inputs": {
            "mode": args.prompt_mode,
            "strategy": {
                "independent": "isolated_yolo_box_only_or_capg_points_only_selected_by_decoder_quality",
                "capg": "validated_capg_points_only",
                "yolo": "yolo_box_only",
                "yolo_first_capg_recovery": "yolo_box_only_then_capg_points_only_on_yolo_failure",
            }[args.prompt_mode],
            "box_policy": {
                "independent": "evaluated_as_a_separate_box_only_candidate",
                "capg": "not_used",
                "yolo": "YOLO box only",
                "yolo_first_capg_recovery": "YOLO box only when accepted",
            }[args.prompt_mode],
            "point_policy": (
                "generated_in_independent_capg_and_recovery_modes"
                if capg_enabled else "not_generated"
            ),
        },
        "temporal_state_policy": {
            "action": (
                "single_causal_yolo_initialization_rollout_with_quality_termination"
                if args.prompt_mode == "yolo"
                else (
                    "isolated_prompt_candidate_selection_then_single_continuous_rollout"
                    if args.prompt_mode == "independent"
                    else (
                        "single_causal_yolo_initialization_or_capg_recovery_rollout"
                        if args.prompt_mode == "yolo_first_capg_recovery"
                        else "clean_state_restart_per_detector_episode"
                    )
                )
            ),
            "ground_truth_used": False,
            "minimum_predicted_iou": args.minimum_predicted_iou,
            "minimum_object_presence": args.minimum_object_presence,
            "minimum_mask_box_iou": args.minimum_mask_box_iou,
            "minimum_mask_box_coverage": args.minimum_mask_box_coverage,
            "unreliable_frame_termination": args.unreliable_frame_termination,
            "alignment_failure_termination": args.alignment_failure_termination,
            "minimum_detector_episode_hits": args.minimum_detector_episode_hits,
            "recovery": (
                "reject_low_quality_initialization; "
                "terminate_after_high_confidence_detector_box_misalignment; "
                "terminate_after_sustained_unreliable_decoder_quality"
            ),
        },
        "results": results,
        "evaluation": _aggregate_results(results),
    }
    # Keep the historical top-level names for downstream readers. They now
    # aggregate completed sequences only and become null when none completed.
    receipt.update({
        "mean_sequence_dice": receipt["evaluation"]["mean_sequence_dice"],
        "mean_present_sequence_dice": receipt["evaluation"][
            "mean_present_sequence_dice"
        ],
    })
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"output": str(output), "sequences": len(results),
                      "mean_sequence_dice": receipt["mean_sequence_dice"]}, indent=2))


if __name__ == "__main__":
    main()
