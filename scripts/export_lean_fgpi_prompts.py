"""Produce frozen automatic Lean-SAM2 masks from learned box-free FGPI prompts.

This is the *same* pinned Lean-SAM2 Hiera-B+ backbone as the downstream
multiscale memory-write experiment. Only image-only manifest rows and
authenticated YOLO detections are read; no ground-truth paths are accepted.
The resulting first-frame binary mask is frozen and independently hashed.
No later-frame propagation is run by this prompt producer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from adeseg.device import resolve_device
from adeseg.modules.fgpi import FGPI, FGPIConfig
from adeseg.modules.fgpi.acquisition import (
    early_image_feature, load_acquisition_checkpoint, visible_field_mask,
)
from datasets.video import load_manifest, stage_frames
from scripts.detection_provenance import load_detector_records, verify_detection_export
from scripts.export_yolo_detections import (
    predict_detection, validate_detector_parameters, write_detection_export,
)
from scripts.run_lean_memory_fusion_ablation import file_sha256, require_digest


PROTOCOL = "adeseg_lean_acquisition_fgpi_frozen_initial_mask_v6"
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


def admission_policy(decoder_iou_threshold=None, calibration=None):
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


def produce_sequence(predictor, frames, detections, output, *,
                     acquisition_head, acquisition_gate, positives=1,
                     negatives=1, detect_frame=None, restrict_visible_field=True,
                     decoder_iou_threshold=None, admission_calibration=None):
    """Return prompt row and diagnostic; no GT, no previous/future mask is read."""
    if acquisition_head is None or acquisition_gate is None:
        raise ValueError("Learned FGPI requires a head and point selection settings")
    if not frames:
        raise ValueError("Expected at least one frame")
    if any(frame.mask_path is not None for frame in frames):
        raise ValueError("GT-bearing manifest cannot enter Lean prompt generation")
    fgpi = FGPI(FGPIConfig(positive_points=positives, negative_points=negatives))
    first_detection = min(detections, key=lambda row: row["frame_index"], default=None)
    attempts = []
    evidence_state = 0.0
    use_decoder_iou = decoder_iou_threshold is not None or admission_calibration is not None
    threshold = admission_policy(decoder_iou_threshold, admission_calibration)["evidence_threshold"]
    detector_stopped = False
    with tempfile.TemporaryDirectory(prefix="adeseg_lean_fgpi_prompt_") as stage:
        directory = Path(stage)
        for position, frame in enumerate(frames):
            selected = None
            if detect_frame is not None:
                if not detector_stopped:
                    selected = detect_frame(frame)
                    detector_stopped = selected is not None
            elif first_detection is not None and first_detection["frame_index"] == frame.frame_index:
                selected = first_detection
            source = "learned_current_frame"
            selected_frame_index = frame.frame_index
            selected_box = selected["box_xyxy"] if selected else None
            selected_confidence = selected["confidence"] if selected else None
            stage_frames([frame], directory)
            with torch.inference_mode():
                state = predictor.init_state(
                    video_path=stage, offload_video_to_cpu=True, offload_state_to_cpu=False)
                try:
                    height, width = int(state["video_height"]), int(state["video_width"])
                    eligible_mask = None
                    if restrict_visible_field:
                        with Image.open(frame.image_path) as image:
                            if image.size != (width, height):
                                raise RuntimeError("Lean frame preprocessing changed source-image geometry")
                            eligible_mask = visible_field_mask(np.asarray(image.convert("RGB")))
                    image_hw = (height, width)
                    _, backbone, *_ = predictor._get_image_feature(
                        state, frame_idx=0, batch_size=1)
                    tokens = early_image_feature(
                        backbone, getattr(acquisition_head, "in_channels", 32))
                    prompt, details, foreground = fgpi.construct_box_free(
                        tokens, image_hw, head=acquisition_head, gate=acquisition_gate,
                        eligible_mask=eligible_mask)
                    if prompt is None:
                        evidence_state = accumulate_evidence(evidence_state, 0.0)
                        attempts.append(dict(details, status="learned_abstain",
                                             frame_index=selected_frame_index, source=source,
                                             evidence_state=evidence_state))
                        continue
                    (local_frame, object_ids, logits), predicted_iou = _decode_candidate(
                        fgpi, predictor, state, prompt, capture_iou=use_decoder_iou)
                    if (local_frame != 0 or list(object_ids) != [1]
                            or not isinstance(logits, torch.Tensor)
                            or tuple(logits.shape) != (1, 1, height, width)
                            or not torch.isfinite(logits).all()):
                        raise RuntimeError("Lean first-frame automatic prompt output contract changed")
                    mask = logits[0, 0].detach().float().cpu().numpy() > 0
                    if mask.any():
                        scores = score_acquisition(mask, foreground, details["objectness"], selected)
                        if admission_calibration is not None:
                            scores["sam2_predicted_iou"] = predicted_iou
                            scores["admission_weight"] = learned_admission_weight(
                                details["objectness"], scores, predicted_iou, admission_calibration)
                        elif use_decoder_iou:
                            scores["sam2_predicted_iou"] = predicted_iou
                            scores["admission_weight"] = (
                                details["objectness"] * min(1.0, max(0.0, predicted_iou)))
                        evidence_state = accumulate_evidence(evidence_state, scores["admission_weight"])
                        admitted = evidence_state >= threshold
                        attempts.append(dict(
                            details, **scores, evidence_state=evidence_state,
                            status="admitted" if admitted else "deferred",
                            frame_index=selected_frame_index, source=source,
                            detector_box=selected_box, detector_confidence=selected_confidence))
                        if admitted:
                            break
                        continue
                    evidence_state = accumulate_evidence(evidence_state, 0.0)
                    attempts.append({"status": "empty_initial_mask", "frame_index": selected_frame_index,
                                     "source": source, "evidence_state": evidence_state})
                finally:
                    predictor.reset_state(state)
                    (directory / "000000.jpg").unlink()
        else:
            status = ("learned_abstain" if any(a["status"] != "empty_initial_mask" for a in attempts)
                      else "empty_initial_mask")
            return None, {"status": status, "source_frames": len(frames), "attempts": attempts,
                          "admission_evidence": evidence_state}
    selected_image_sha256 = file_sha256(frame.image_path)
    name = frames[0].video_id
    relative_mask = Path("automatic_masks") / name / (
        f"{selected_frame_index:06d}.png")
    destination = output / relative_mask
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Refusing to overwrite frozen first-frame mask")
    Image.fromarray(mask.astype(np.uint8) * 255).save(destination)
    row = {
        "video_id": name,
        "frame_index": selected_frame_index,
        "mask_path": relative_mask.as_posix(),
        "image_sha256": selected_image_sha256,
        "mask_sha256": file_sha256(destination),
        "prompt_origin": "automatic_mask",
        # Replay the original decoder inputs and check the resulting PNG.
        "direct_prompt": prompt,
    }
    return row, {
        "status": "completed",
        "source_frames": len(frames),
        "selected_frame": selected_frame_index,
        "admission_evidence": evidence_state,
        "admission_threshold": threshold,
        "admission_weight": scores["admission_weight"],
        "selected_image_sha256": selected_image_sha256,
        "prompt_mode": prompt["mode"],
        "acquisition_source": source,
        "attempts": attempts,
        "prompt_details": prompt,
        "initial_mask_sha256": row["mask_sha256"],
        "initial_foreground_pixels": int(mask.sum()),
        "post_prompt_frames": len(frames) - position - 1,
    }


def export_lean_prompts(manifest, detections, detector_checkpoint,
                        detector_sha256, backbone, backbone_sha256,
                        output, *, acquisition_checkpoint, split="dev",
                        positives=1, negatives=1, device="auto",
                        detector_model=None, detector_options=None,
                        restrict_visible_field=True, decoder_iou_threshold=None,
                        admission_calibration=None):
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
                admission_calibration=admission_calibration)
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
        "mode": "box_free", "split": split,
        "soft_acquisition": admission_policy(decoder_iou_threshold, admission_calibration),
        "admission_calibration": admission_calibration,
        "image_only_manifest_sha256": file_sha256(manifest),
        "detections_sha256": (
            file_sha256(detections) if detections is not None else None),
        "detection_metadata_sha256": (
            detection_receipt["metadata_sha256"]
            if detection_receipt is not None else None),
        "detector_checkpoint_sha256": detector_sha256,
        "acquisition_checkpoint_sha256": file_sha256(acquisition_checkpoint),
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
    p.add_argument("--positives", type=int, default=1)
    p.add_argument("--negatives", type=int, default=1)
    p.add_argument("--decoder-iou-threshold", type=float,
                   help="Admit using smoothed FGPI presence times SAM2 predicted IoU")
    p.add_argument("--admission-calibration", type=Path,
                   help="Frozen logistic candidate-quality calibration JSON")
    p.add_argument("--unrestricted-points", action="store_true",
                   help="Allow points anywhere in the frame for a matched control")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    a = p.parse_args(argv)
    receipt = export_lean_prompts(
        a.manifest, a.detections, a.detector_checkpoint,
        a.detector_sha256, a.checkpoint, a.checkpoint_sha256,
        a.output, split=a.split,
        positives=a.positives, negatives=a.negatives,
        device=a.device,
        decoder_iou_threshold=a.decoder_iou_threshold,
        admission_calibration=a.admission_calibration,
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
