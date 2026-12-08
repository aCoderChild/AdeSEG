"""Evaluate automatic FGPI and optional YOLO initialization and propagation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
from statistics import mean
import tempfile

from modeling.inference.lean_fusion_checkpoint import get_fusion
from modeling.modules.fgpi.acquisition_head import (
    CandidateQualityGate, load_acquisition_checkpoint, validate_quality_initialization,
)
from modeling.prompts.manifest import load_frozen_prompts
from modeling.prompts.replay import file_sha256
from datasets.video import load_manifest
from scripts.evaluate_lean_fusion_video import _require_drive_output, run_inference, score_run
from scripts.export_lean_fgpi_prompts import (
    HEATMAP_PROMPT_MODE, PROMPT_MODE_ORDER,
    accepts_immediately, accumulate_evidence, admission_policy, box_candidate_evidence,
    candidate_rejection_reason, compare_provisional_box, confirmation_predecessor,
    confirmation_status, confirmed_seed,
    export_lean_prompts,
    learned_admission_weight, load_admission_calibration, provisional_box_status,
    select_detector_confirmed_box,
    select_prompt_attempt,
    same_frame_pair, select_same_frame_candidate,
)
from scripts.export_yolo_detections import (
    DEFAULT_YOLO_CONFIDENCE,
    DEFAULT_YOLO_IMAGE_SIZE,
)
from scripts.detection_provenance import load_detector_records
from scripts.verify_lean_prompt_provenance import verify_prompt_producer


POLYPGEN_SEQUENCES = {f"seq{i}" for i in range(2, 24) if i != 7}


def _verify_learned_decision(attempt, pending_candidate, policy, sequence, *,
                             anchor=None, provisional_box=None,
                             previous_attempt=None):
    mode = attempt["prompt_mode"]
    if mode is not None:
        iou = attempt.get("decoder_predicted_iou")
        if type(iou) not in (int, float) or not 0 <= iou <= 1:
            raise ValueError(f"Invalid decoder IoU for {sequence}")
    elif "decoder_predicted_iou" in attempt:
        raise ValueError(f"Unexpected decoder IoU for {sequence}")
    if "decoded_mask_fraction" in attempt:
        fraction = attempt["decoded_mask_fraction"]
        if (mode is None or type(fraction) not in (int, float)
                or not 0 <= fraction <= 1
                or (fraction == 0) != (attempt["status"] == "empty_initial_mask")):
            raise ValueError(f"Invalid decoded mask fraction for {sequence}")
    if "detector_box_fraction" in attempt:
        fraction = attempt["detector_box_fraction"]
        if (mode not in ("combined", "box_only") or type(fraction) not in (int, float)
                or not 0 < fraction <= 1):
            raise ValueError(f"Invalid detector box fraction for {sequence}")
    for label in ("positive", "negative"):
        key = f"{label}_points_in_yolo_box"
        if key in attempt:
            count = attempt[key]
            total = attempt.get(f"{label}_point_count")
            if (mode != "combined" or type(count) is not int
                    or type(total) is not int or not 0 <= count <= total):
                raise ValueError(f"Invalid {label} point count in YOLO box for {sequence}")
    if attempt["status"] in ("empty_initial_mask", "learned_abstain"):
        if any(field in attempt for field in (
                "admission_weight", "point_proposal_quality", "confirmation_iou",
                "confirmation_anchor_iou", "status_reason", "detector_mask_containment",
                "provisional_box_iou", "box_fgpi_support")):
            raise ValueError(f"Unexpected candidate weight for {sequence}")
        return None
    weight = attempt["admission_weight"]
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError(f"Invalid acquisition evidence for {sequence}")
    containment = attempt["detector_mask_containment"]
    if mode in ("combined", "box_only"):
        valid_containment = type(containment) in (int, float) and 0 <= containment <= 1
    else:
        valid_containment = containment is None
    if not valid_containment:
        raise ValueError(f"Invalid detector mask containment for {sequence}")
    support = attempt.get("box_fgpi_support")
    if mode == "box_only" and "box_fgpi_support_threshold" in policy:
        if type(support) not in (int, float) or not 0 <= support <= 1:
            raise ValueError(f"Invalid box FGPI support for {sequence}")
    elif "box_fgpi_support" in attempt:
        raise ValueError(f"Unexpected box FGPI support for {sequence}")
    if mode == "box_only":
        decoder_weight, reason = box_candidate_evidence(
            attempt["decoder_predicted_iou"], containment, policy, fgpi_support=support)
        if decoder_weight != weight or "point_proposal_quality" in attempt:
            raise ValueError(f"Invalid box-only quality for {sequence}")
    else:
        if attempt.get("point_proposal_quality") != weight:
            raise ValueError(f"Invalid point-proposal quality for {sequence}")
        reason = candidate_rejection_reason(weight, containment, policy)
    if accepts_immediately(attempt, reason, policy):
        if (attempt["status"] != "admitted_immediately" or any(
                field in attempt for field in ("status_reason", "confirmation_iou",
                                               "confirmation_anchor_iou", "provisional_box_iou"))):
            raise ValueError(f"Invalid immediate acquisition decision for {sequence}")
        return None
    overlap = attempt.get("confirmation_iou")
    anchor_overlap = attempt.get("confirmation_anchor_iou")
    if (pending_candidate is not None
            and pending_candidate["frame_index"] + 1 == attempt["frame_index"]
            and reason != "candidate_outside_yolo_box"):
        if type(overlap) not in (int, float) or not 0 <= overlap <= 1:
            raise ValueError(f"Invalid temporal confirmation for {sequence}")
    elif "confirmation_iou" in attempt:
        raise ValueError(f"Unexpected temporal confirmation for {sequence}")
    if anchor is not None and overlap is not None and reason is None:
        if type(anchor_overlap) not in (int, float) or not 0 <= anchor_overlap <= 1:
            raise ValueError(f"Invalid temporal anchor confirmation for {sequence}")
    elif "confirmation_anchor_iou" in attempt:
        raise ValueError(f"Unexpected temporal anchor confirmation for {sequence}")
    expected = confirmation_status(
        overlap, reason, policy, anchor_overlap=anchor_overlap, mode=mode,
        pending_mode=pending_candidate["prompt_mode"] if pending_candidate is not None else None)
    if ("immediate_seed_confidence" not in policy
            and compare_provisional_box(attempt, provisional_box, previous_attempt)):
        provisional_iou = attempt.get("provisional_box_iou")
        if type(provisional_iou) not in (float, int) or not 0 <= provisional_iou <= 1:
            raise ValueError(f"Invalid provisional box overlap for {sequence}")
    elif "provisional_box_iou" in attempt:
        raise ValueError(f"Unexpected provisional box overlap for {sequence}")
    expected = provisional_box_status(attempt, expected, policy)
    if attempt["status"] != expected or attempt.get("status_reason") != reason:
        raise ValueError(f"Invalid acquisition decision for {sequence}")
    return reason


def _verify_prompt_mode(attempt, has_box, pending_candidate, policy, sequence, *,
                        anchor=None, provisional_box=None,
                        previous_attempt=None, mode_history=None):
    alternates = attempt.get("alternate_prompt_attempts", [])
    if policy.get("unified_prompts"):
        mode = attempt["prompt_mode"]
        positive = attempt.get("positive_point_count", 0)
        negative = attempt.get("negative_point_count", 0)
        has_points = (
            positive > 0 if policy.get("variable_point_counts")
            else positive == policy["point_budgets"][0] and negative == policy["point_budgets"][1])
        expected = (("combined" if has_points else "box_only") if has_box
                    else "box_free" if has_points else None)
        if ("alternate_prompt_attempts" in attempt or "same_frame_mask_iou" in attempt
                or mode != expected
                or (attempt["status"] == "learned_abstain") != (mode is None)):
            raise ValueError(f"Invalid unified prompt evidence for {sequence}")
        _verify_learned_decision(attempt, pending_candidate, policy, sequence, anchor=anchor,
                                 provisional_box=provisional_box,
                                 previous_attempt=previous_attempt)
        return attempt if mode == "box_only" else None
    if not isinstance(alternates, list) or len(alternates) not in ((1, 2) if has_box else (0,)):
        raise ValueError(f"Invalid alternate prompts for {sequence}")
    for alternate in alternates:
        if (not isinstance(alternate, dict)
                or "alternate_prompt_attempts" in alternate
                or any(alternate.get(field) != attempt[field] for field in (
                    "frame_index", "source", "detector_box", "detector_confidence"))):
            raise ValueError(f"Invalid alternate prompt evidence for {sequence}")
    items = [attempt, *alternates]
    if any((item["status"] == "learned_abstain") != (item["prompt_mode"] is None)
           for item in items):
        raise ValueError(f"Invalid prompt mode for {sequence}")
    by_mode = {item["prompt_mode"]: item for item in items}
    point_mode = None if None in by_mode else "box_free"
    expected = {point_mode}
    if has_box:
        expected.add("box_only")
        if point_mode == "box_free":
            expected.add("combined")
    if len(by_mode) != len(items) or by_mode.keys() != expected:
        raise ValueError(f"Invalid alternate prompt modes for {sequence}")
    ordered = [by_mode[mode] for mode in PROMPT_MODE_ORDER if mode in by_mode]
    if point_mode is None:
        ordered.append(by_mode[None])
    history = mode_history or {}
    predecessors = {}
    for item in ordered:
        previous, previous_anchor = confirmation_predecessor(
            item["prompt_mode"], policy, history, (pending_candidate, anchor))
        predecessors[item["prompt_mode"]] = previous
        _verify_learned_decision(item, previous, policy, sequence, anchor=previous_anchor,
                                 provisional_box=provisional_box,
                                 previous_attempt=previous_attempt)
    if "combined" in by_mode:
        combined, points = by_mode["combined"], by_mode["box_free"]
        if (any(combined.get(key) != points.get(key)
                for key in ("positive_point_count", "negative_point_count"))
                or ("point_proposal_quality" in combined and "point_proposal_quality" in points
                    and combined["point_proposal_quality"] != points["point_proposal_quality"])):
            raise ValueError(f"Inconsistent heatmap proposal for {sequence}")
    box = by_mode.get("box_only", {})
    if "box_fgpi_support" in box and any(
            "point_proposal_quality" in item
            and item["point_proposal_quality"] != box["box_fgpi_support"] for item in ordered):
        raise ValueError(f"Inconsistent box FGPI support for {sequence}")
    if ([item for item in ordered if item is not attempt] != alternates
            or select_prompt_attempt(ordered, pending_candidate, policy,
                                     pending_by_mode=predecessors) is not attempt):
        raise ValueError(f"Invalid alternate prompt decision for {sequence}")
    pair = same_frame_pair(ordered, policy)
    if (any("same_frame_mask_iou" in item for item in alternates)
            or ("same_frame_mask_iou" in attempt) != (pair is not None)):
        raise ValueError(f"Unexpected same-frame agreement for {sequence}")
    if pair is not None:
        overlap = attempt["same_frame_mask_iou"]
        if type(overlap) not in (int, float) or not 0 <= overlap <= 1:
            raise ValueError(f"Invalid same-frame agreement for {sequence}")
    return by_mode.get("box_only")


def verify_prompts(args, manifest, videos, detections_file, revision, acquisition_digest,
                   gate, provenance):
    prompts = load_frozen_prompts(manifest, videos, allow_empty=True)
    verify_prompt_producer(
        manifest, image_manifest=args.image_manifest,
        backbone_sha256=args.backbone_sha256, lean_source_revision=revision,
        require_verified=True, expected_source_videos=len(videos),
        expected_prompt_count=len(prompts), split=args.split,
        allow_empty=True,
        expected_acquisition_checkpoint_sha256=acquisition_digest,
    )
    receipt = json.loads(manifest.with_name("receipt.json").read_text())
    calibration = (load_admission_calibration(args.admission_calibration)
                   if args.admission_calibration is not None else None)
    learned_points = isinstance(gate, CandidateQualityGate)
    policy = admission_policy(calibration=calibration, gate=gate,
                              min_yolo_containment=args.min_yolo_containment,
                              quality_target=provenance.get("quality_target"),
                              quality_threshold=args.quality_threshold,
                              prefer_confirmed_quality=args.prefer_confirmed_quality,
                              confirm_with_detector=getattr(args, "confirm_with_detector", False),
                              single_frame_confirmation=getattr(args, "single_frame_confirmation", False),
                              require_box_fgpi_support=getattr(args, "require_box_fgpi_support", False),
                              unified_prompts=getattr(args, "unified_prompts", False),
                              immediate_seed_confidence=getattr(args, "immediate_seed_confidence", None))
    metadata = (detections_file.with_name(detections_file.name + ".metadata.json")
                if detections_file is not None else None)
    if (set(receipt["per_video"]) != set(videos)
            or receipt["mode"] != (HEATMAP_PROMPT_MODE if learned_points else "box_free")
            or receipt["detector_checkpoint_sha256"] != args.detector_sha256
            or receipt["detections_sha256"] != (file_sha256(detections_file) if metadata else None)
            or receipt["detection_metadata_sha256"] != (file_sha256(metadata) if metadata else None)
            or receipt["positive_points"] != args.positives
            or receipt["negative_points"] != args.negatives
            or receipt["restrict_visible_field"] != (not args.unrestricted_points)
            or receipt["acquisition_provenance"] != provenance
            or receipt["soft_acquisition"] != policy
            or receipt.get("admission_calibration") != calibration):
        raise ValueError("Unexpected automatic prompt provenance")
    detections = load_detector_records(detections_file, videos) if metadata else {}
    detector_counts = None
    if receipt["detector_calls"] is not None:
        detector_counts = json.loads(metadata.read_text())["processed_frames_per_video"]
        if receipt["detector_calls"] != sum(detector_counts.values()):
            raise ValueError("YOLO call count differs from detection metadata")
    threshold = policy["quality_threshold" if learned_points else "evidence_threshold"]
    if learned_points and (
            (args.positives, args.negatives) != (gate.positives, gate.negatives)
            or args.unrestricted_points):
        raise ValueError("Learned FGPI settings differ from the calibrated checkpoint")
    for sequence, frames in videos.items():
        prompt = prompts.get(sequence)
        diagnostic = receipt["per_video"][sequence]
        status = diagnostic["status"]
        boxes = detections.get(sequence, ())
        scan_end_frame = diagnostic["scan_end_frame"]
        if prompt is not None and scan_end_frame < prompt["frame_index"]:
            raise ValueError(f"Acquisition scan ends before prompt for {sequence}")
        if ((prompt is not None and prompt["available_frame_index"] != scan_end_frame)
                or (prompt is None and scan_end_frame != frames[-1].frame_index)
                or diagnostic["source_frames"] != len(frames)):
            raise ValueError(f"Invalid acquisition availability for {sequence}")
        if detector_counts is not None:
            count = detector_counts[sequence]
            expected_end = (
                boxes[0]["frame_index"] if boxes and not learned_points else scan_end_frame)
            if (diagnostic["detector_frames_processed"] != count
                    or not 1 <= count <= len(frames)
                    or (not learned_points and len(boxes) > 1)
                    or any(box["frame_index"] > expected_end for box in boxes)
                    or expected_end > scan_end_frame
                    or frames[count - 1].frame_index != expected_end):
                raise ValueError(f"YOLO prefix ends at the wrong frame for {sequence}")
        attempts = diagnostic["attempts"]
        selected = None
        if (not attempts or attempts[-1]["frame_index"] != scan_end_frame
                or [attempt["frame_index"] for attempt in attempts]
                != [frame.frame_index for frame in frames[:len(attempts)]]):
            raise ValueError(f"Invalid acquisition timeline for {sequence}")
        evidence = {box["frame_index"]: box for box in (boxes if learned_points else boxes[:1])}
        evidence_state = 0.0
        pending_candidate = None
        confirmation_anchor = None
        mode_history = {}
        provisional_box = None
        previous_attempt = None
        previous_box_attempt = None
        detector_confirmed = False
        for attempt in attempts:
            frame_index = attempt["frame_index"]
            decision = attempt["status"]
            box = evidence.get(frame_index, {})
            if (attempt["detector_box"] != box.get("box_xyxy")
                    or attempt["detector_confidence"] != box.get("confidence")):
                raise ValueError(f"Invalid detector evidence for {sequence}")
            if learned_points:
                shared_history = pending_candidate, confirmation_anchor
                previous, _ = confirmation_predecessor(
                    attempt["prompt_mode"], policy, mode_history, shared_history)
                box_attempt = _verify_prompt_mode(
                    attempt, bool(box), pending_candidate, policy, sequence,
                    anchor=confirmation_anchor, provisional_box=provisional_box,
                    previous_attempt=previous_attempt, mode_history=mode_history)
                if policy.get("temporal_confirmation") is not None:
                    mode_history = {
                        item["prompt_mode"]: (
                            item, confirmation_predecessor(
                                item["prompt_mode"], policy, mode_history, shared_history)[0]
                            if item["status"] == "confirmation_pending" else None,
                        )
                        for item in (attempt, *attempt.get("alternate_prompt_attempts", ()))
                        if "admission_weight" in item and "status_reason" not in item
                    }
                if box:
                    provisional_box = (box_attempt if box_attempt is not None
                                       and box_attempt["status"] == "box_provisional" else None)
                previous_attempt = attempt
            elif attempt["prompt_mode"] != (None if decision == "learned_abstain" else "box_free"):
                raise ValueError(f"Invalid prompt mode for {sequence}")
            if decision in ("empty_initial_mask", "learned_abstain"):
                if any(field in attempt for field in (
                        "admission_weight", "point_proposal_quality", "confirmation_iou", "status_reason")):
                    raise ValueError(f"Unexpected candidate weight for {sequence}")
                pending_candidate = None
                confirmation_anchor = None
                if not learned_points:
                    evidence_state = accumulate_evidence(evidence_state, 0.0)
            elif learned_points:
                reason = attempt.get("status_reason")
                selected = confirmed_seed(attempt, previous, policy)
                confirmation_anchor = previous if decision == "confirmation_pending" else None
                pending_candidate = attempt if reason is None else None
            else:
                weight = attempt["admission_weight"]
                if not 0 <= weight <= 1:
                    raise ValueError(f"Invalid acquisition evidence for {sequence}")
                if calibration is not None and weight != learned_admission_weight(
                        attempt["objectness"], attempt, attempt["sam2_predicted_iou"], calibration):
                    raise ValueError(f"Learned admission weight differs for {sequence}")
                evidence_state = accumulate_evidence(evidence_state, weight)
                if decision != ("admitted" if evidence_state >= threshold else "deferred"):
                    raise ValueError(f"Invalid acquisition decision for {sequence}")
                if decision == "admitted":
                    selected = attempt
            if learned_points:
                if selected is None:
                    pair = same_frame_pair([attempt, *attempt.get("alternate_prompt_attempts", [])],
                                           policy)
                    selected = select_same_frame_candidate(attempt, pair, policy)
                if selected is None:
                    selected = select_detector_confirmed_box(
                        box_attempt, previous_box_attempt, policy)
                    detector_confirmed = selected is not None
                previous_box_attempt = box_attempt
            if (learned_points and "evidence_state" in attempt) or (
                    not learned_points and attempt.get("evidence_state") != evidence_state):
                raise ValueError(f"Invalid acquisition evidence state for {sequence}")
            if selected is not None and frame_index != scan_end_frame:
                raise ValueError(f"Acquisition continued after admission for {sequence}")
        selected_frame = selected["frame_index"] if selected is not None else None
        if ((learned_points and "admission_evidence" in diagnostic) or (
                not learned_points and diagnostic.get("admission_evidence") != evidence_state)
                or selected_frame != (prompt["frame_index"] if prompt is not None else None)
                or diagnostic.get("detector_confirmed") is not (True if detector_confirmed else None)):
            raise ValueError(f"Invalid acquisition decision for {sequence}")
        if prompt is None:
            expected = ("empty_initial_mask"
                        if all(a["status"] == "empty_initial_mask" for a in attempts)
                        else "learned_abstain")
            if status != expected:
                raise ValueError(f"Unexplained missing learned prompt for {sequence}")
            continue
        details = prompt["direct_prompt"]
        mode = selected["prompt_mode"]
        selected_threshold = policy["box_decoder_iou_threshold"] if mode == "box_only" else threshold
        matches = (diagnostic["acquisition_source"] == "learned_current_frame"
                   and details["mode"] == diagnostic["prompt_mode"] == mode
                   and details["box_xyxy"] == (None if mode == "box_free" else selected["detector_box"])
                   and details == diagnostic["prompt_details"])
        if learned_points and mode != "box_only":
            labels = details["point_labels"]
            point_counts = (labels.count(1), labels.count(0))
            if (point_counts != (selected["positive_point_count"], selected["negative_point_count"])
                    or not 1 <= point_counts[0] <= gate.positives
                    or not 0 <= point_counts[1] <= gate.negatives
                    or (not gate.variable_point_counts
                        and point_counts != (gate.positives, gate.negatives))):
                raise ValueError(f"Point counts differ from the acquisition policy for {sequence}")
            if mode == "combined":
                x0, y0, x1, y1 = details["box_xyxy"]
                inside = [
                    label for (x, y), label in zip(details["point_coords"], labels, strict=True)
                    if x0 <= x < x1 and y0 <= y < y1
                ]
                for name, label in (("positive", 1), ("negative", 0)):
                    key = f"{name}_points_in_yolo_box"
                    if key in selected and selected[key] != inside.count(label):
                        raise ValueError(f"{name.capitalize()} points in YOLO box differ for {sequence}")
        if (status != "completed"
                or diagnostic["selected_frame"] != prompt["frame_index"]
                or diagnostic["admission_threshold"] != selected_threshold
                or diagnostic["admission_weight"] != selected["admission_weight"]
                or not matches):
            raise ValueError(f"Prompt acquisition differs from the receipt for {sequence}")
    return prompts


def evaluate(args):
    output = _require_drive_output(args.output)
    with tempfile.TemporaryDirectory(prefix="adeseg_fgpi_eval_") as directory:
        return _evaluate(args, output, Path(directory))


def _evaluate(args, output, staging_dir):
    from scripts.run_author_baseline import source_identity
    videos = load_manifest(
        args.image_manifest, args.split, require_contiguous=True, require_jpeg=True,
        safe_output_ids=True, require_masks=False,
    )
    if args.sequence_23 and args.sequences:
        raise ValueError("Use either --sequence-23 or --sequences, not both")
    if args.development_cohort and (
            args.split != "dev" or args.sequence_23 or not args.sequences):
        raise ValueError("Development evaluation requires split dev and explicit --sequences")
    expected_sequences = (
        {"seq23"} if args.sequence_23
        else set(args.sequences) if args.sequences
        else POLYPGEN_SEQUENCES
    )
    invalid_sequences = set() if args.development_cohort else expected_sequences - POLYPGEN_SEQUENCES
    if invalid_sequences:
        raise ValueError(f"Sequences outside the requested cohort: {sorted(invalid_sequences)}")
    if set(videos) != expected_sequences:
        raise ValueError(f"Unexpected evaluation sequences: {sorted(videos)}")
    if file_sha256(args.backbone) != args.backbone_sha256:
        raise ValueError(f"Unexpected checkpoint SHA256 for {args.backbone}")
    initialization = args.initialization_mode
    fusion_arm = "native" if args.fusion_checkpoint is None else "fusion"
    _, revision = source_identity("lean")
    _, gate, provenance = load_acquisition_checkpoint(
        args.acquisition_checkpoint, backbone_sha256=args.backbone_sha256,
        lean_source_revision=revision, device="cpu")
    if args.variable_point_counts:
        if not isinstance(gate, CandidateQualityGate):
            raise ValueError("Variable point counts require learned heatmaps")
        gate = replace(gate, variable_point_counts=True)
    validate_quality_initialization(provenance, initialization)
    indexed_spatial_rope = args.device == "mps"
    get_fusion(
        fusion_arm, args.fusion_checkpoint, args.fusion_sha256, args.backbone_sha256,
        args.fusion_train_manifest_sha256, "cpu", initialization_mode=initialization,
        lean_source_revision=revision, indexed_spatial_rope=indexed_spatial_rope,
        propagation_image_encoder="dense_hiera" if args.dense_propagation_encoder else "native_lean",
        causal_pointer_prefix=args.causal_pointer_prefix,
    )
    acquisition_digest = file_sha256(args.acquisition_checkpoint)
    detections_file = args.detections
    detector_model = detector_options = None
    if args.detector_checkpoint is not None and detections_file is None:
        from ultralytics import YOLO

        if file_sha256(args.detector_checkpoint) != args.detector_sha256:
            raise ValueError("Unexpected YOLO checkpoint SHA256")
        detector_model = YOLO(str(args.detector_checkpoint))
        detector_options = dict(target_class=0, image_size=args.imgsz,
                                yolo_conf=args.yolo_conf, iou=0.7,
                                device=args.detector_device)
        detections_file = staging_dir / "detections.jsonl"

    staged_initialization = staging_dir / "initialization"
    receipt = export_lean_prompts(
        args.image_manifest, detections_file, args.detector_checkpoint,
        args.detector_sha256, args.backbone, args.backbone_sha256,
        staged_initialization, acquisition_checkpoint=args.acquisition_checkpoint,
        split=args.split, device=args.device, positives=args.positives,
        negatives=args.negatives, restrict_visible_field=not args.unrestricted_points,
        detector_model=detector_model, detector_options=detector_options,
        admission_calibration=args.admission_calibration,
        min_yolo_containment=args.min_yolo_containment,
        immediate_seed_confidence=getattr(args, "immediate_seed_confidence", None),
        quality_threshold=args.quality_threshold,
        prefer_confirmed_quality=args.prefer_confirmed_quality,
        confirm_with_detector=args.confirm_with_detector,
        single_frame_confirmation=args.single_frame_confirmation,
        require_box_fgpi_support=args.require_box_fgpi_support,
        variable_point_counts=args.variable_point_counts,
        unified_prompts=args.unified_prompts,
    )
    manifest = staged_initialization / "frozen_prompts.jsonl"
    prompts = verify_prompts(args, manifest, videos, detections_file, revision,
                             acquisition_digest, gate, provenance)
    print("PROMPT COVERAGE", len(prompts), len(videos), flush=True)

    arm = "modified_tamp"
    _propagate(args, manifest, staging_dir / arm, prompts)
    results = {}
    if not args.skip_scoring:
        labeled = load_manifest(
            args.label_manifest, args.split, require_contiguous=True, require_jpeg=True,
            safe_output_ids=True, require_masks=True,
        )
        image_keys = lambda inventory: {
            (name, frame.frame_index): frame.image_path.resolve()
            for name, frames in inventory.items() for frame in frames
        }
        if image_keys(labeled) != image_keys(videos):
            raise ValueError("Scoring manifest must refer to the same source frames")
        results[arm] = _score_arm(args, staging_dir, arm, videos, prompts)

    shutil.copytree(staging_dir, output)

    with (output / "summary.json").open("x") as stream:
        json.dump({
            "sequence_count": len(videos),
            "cohort": "development" if args.development_cohort else "PolypGen",
            "acquisition_mode": receipt["mode"],
            "admission_policy": receipt["soft_acquisition"],
            "acquisition_checkpoint_sha256": acquisition_digest,
            "acquisition": receipt["per_video"],
            "initialization": initialization,
            "fusion_checkpoint_sha256": args.fusion_sha256,
            "scoring": "full timeline with empty outputs before prompt availability",
            "arms": results,
        }, stream, indent=2)
        stream.write("\n")
    print("DONE", output, flush=True)


def _propagate(args, manifest, staged_run, prompts):
    initialization = args.initialization_mode
    inference_options = {
        "direct_prompts": initialization == "direct_prompt",
        "automatic_mask_reprompt": initialization == "mask_reprompt",
    }
    # Drive can evict newly written PNGs before scoring reads them.
    run = run_inference(
        image_manifest=args.image_manifest, split=args.split,
        prompt_manifest=manifest,
        backbone=args.backbone, backbone_sha256=args.backbone_sha256,
        fusion_checkpoint=args.fusion_checkpoint, fusion_sha256=args.fusion_sha256,
        fusion_train_manifest_sha256=args.fusion_train_manifest_sha256,
        output=staged_run, device=args.device,
        **inference_options,
        indexed_spatial_rope=args.device == "mps",
        allow_missing_prompts=True,
        dense_propagation_encoder=args.dense_propagation_encoder,
        causal_pointer_prefix=args.causal_pointer_prefix,
        gate_empty_memory_writes=args.gate_empty_memory_writes,
        gate_memory_area_jumps=args.gate_memory_area_jumps,
        allow_temporary_output=True,
    )
    expected_prediction_arm = ["native"] if args.fusion_checkpoint is None else ["fusion"]
    if (run["labels_read_during_inference"] or run["prediction_arms"] != expected_prediction_arm
            or run["initialization_mode"] != initialization
            or run["object_pointer_timeline"] != (
                "observed_prefix" if args.causal_pointer_prefix else "full_clip")
            or run["propagation_mask_source"] != "native_sam2"
            or run["automatic_tamp_anchor_source"] != (
                "frozen_automatic_mask" if initialization == "direct_prompt" else None)
            or {n for n, r in run["sequences"].items() if r["status"] == "completed"}
            != prompts.keys()
            or run["propagation_memory_mask_source"] != "native_sam2"
            or any(run["sequences"][n]["available_frame_index"] != p["available_frame_index"]
                   for n, p in prompts.items())):
        raise RuntimeError(f"Unexpected inference receipt for {staged_run.name}")


def _score_arm(args, staging_dir, arm, videos, prompts):
    staged_run = staging_dir / arm
    staged_scores = staging_dir / f"{arm}_scores"
    score = score_run(staged_run, args.label_manifest, staged_scores,
                      include_unprompted=True,
                      allow_temporary_output=True)
    if (score["run_receipt_sha256"] != file_sha256(staged_run / "receipt.json")
            or score["scored_timeline_frames"] != sum(map(len, videos.values()))
            or any(row["native_present_dice"] is None
                   and row["present_frames"] > 0
                   for row in score["per_sequence"].values())):
        raise RuntimeError(f"Incomplete scoring for {arm}")
    initial_dice, initial_iou = {}, {}
    propagated_dice = {name: [] for name in videos}
    propagated_iou = {name: [] for name in videos}
    for row in score["per_frame"]:
        name = row["sequence"]
        prompt = prompts.get(name)
        if prompt is not None:
            if row["frame_index"] == prompt["frame_index"] and row["has_prediction"]:
                initial_dice[name] = row["native_dice"]
                initial_iou[name] = row["native_iou"]
            elif "anchor_dice" in row:
                initial_dice[name] = row["anchor_dice"]
                initial_iou[name] = row["anchor_iou"]
            elif (row["has_prediction"] and row["gt_present"]
                  and row["frame_index"] > prompt["frame_index"]):
                propagated_dice[name].append(row["native_dice"])
                propagated_iou[name].append(row["native_iou"])
    result = {key: value for key, value in score.items()
              if key.startswith("native_")
              or key in ("present_frames", "empty_frames", "per_sequence")}
    result.update({
        "initialized_sequences": len(prompts),
        "initial_dice": initial_dice,
        "initial_iou": initial_iou,
        "propagated_present_dice": {
            name: mean(values) if values else None for name, values in propagated_dice.items()
        },
        "propagated_present_iou": {
            name: mean(values) if values else None for name, values in propagated_iou.items()
        },
    })
    print("SCORED", arm, result["native_equal_sequence_full_timeline_dice"], flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image-manifest", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fusion-checkpoint", type=Path,
                        help="Enrich native memory writes with trained early-feature fusion")
    parser.add_argument("--label-manifest", type=Path)
    parser.add_argument("--detector-checkpoint", type=Path,
                        help="Run YOLO during FGPI initialization")
    parser.add_argument("--detector-sha256")
    parser.add_argument("--detections", type=Path,
                        help="Replay detections from an authenticated export")
    parser.add_argument("--backbone-sha256", required=True)
    parser.add_argument("--fusion-sha256")
    parser.add_argument("--fusion-train-manifest-sha256")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--initialization-mode", choices=("mask_reprompt", "direct_prompt"),
                        default="mask_reprompt",
                        help="Replay the frozen FGPI mask or its point metadata into Lean-SAM2")
    parser.add_argument("--dense-propagation-encoder", action="store_true",
                        help="Use the frozen full Hiera encoder during propagation")
    pointer_timeline = parser.add_mutually_exclusive_group()
    pointer_timeline.add_argument("--causal-pointer-prefix", action="store_true", default=True,
                                  help="Use observed-prefix pointer positions (default)")
    pointer_timeline.add_argument("--full-clip-pointer-timeline", action="store_false",
                                  dest="causal_pointer_prefix",
                                  help="Reproduce historical full-clip pointer normalization")
    parser.add_argument("--gate-empty-memory-writes", action="store_true",
                        help="Skip spatial memory encoding for empty propagation masks")
    parser.add_argument("--gate-memory-area-jumps", action="store_true",
                        help="Skip spatial memory encoding after abrupt mask-area changes")
    parser.add_argument("--detector-device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_YOLO_IMAGE_SIZE)
    parser.add_argument("--yolo-conf", type=float, default=DEFAULT_YOLO_CONFIDENCE)
    parser.add_argument("--acquisition-checkpoint", type=Path, required=True)
    parser.add_argument("--positives", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--negatives", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--variable-point-counts", action="store_true",
                        help="Treat heatmap point budgets as maxima")
    parser.add_argument("--unrestricted-points", action="store_true",
                        help="Allow points anywhere in the frame for a matched control")
    parser.add_argument("--sequence-23", action="store_true",
                        help="Evaluate a manifest containing only seq23")
    parser.add_argument("--sequences", nargs="+", metavar="SEQ",
                        help="Evaluate a selected subset, for example seq11 seq23")
    parser.add_argument("--development-cohort", action="store_true",
                        help="Use explicitly listed development sequences")
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--admission-calibration", type=Path,
                        help="Frozen logistic candidate-quality calibration JSON")
    parser.add_argument("--min-yolo-containment", type=float,
                        help="Minimum fraction of a learned FGPI mask inside a same-frame YOLO box")
    parser.add_argument("--quality-threshold", type=float,
                        help="Override the learned FGPI admission threshold")
    parser.add_argument("--immediate-seed-confidence", type=float,
                        help="Admit strong independent seeds without temporal confirmation")
    parser.add_argument("--prefer-confirmed-quality", action="store_true",
                        help="Keep the higher-quality candidate after adjacent confirmation")
    parser.add_argument("--confirm-with-detector", action="store_true",
                        help="Allow adjacent high-confidence overlapping YOLO boxes to confirm a box-only seed")
    parser.add_argument("--single-frame-confirmation", action="store_true",
                        help="Allow agreement between eligible standalone point and box masks")
    parser.add_argument("--unified-prompts", action="store_true",
                        help="Decode all available point and box inputs together in one native call")
    parser.add_argument("--require-box-fgpi-support", action="store_true",
                        help="Require the same-frame FGPI score to support box-only admission")
    args = parser.parse_args(argv)
    fusion_inputs = (args.fusion_checkpoint, args.fusion_sha256,
                     args.fusion_train_manifest_sha256)
    if any(fusion_inputs) and not all(fusion_inputs):
        parser.error("Provide --fusion-checkpoint, --fusion-sha256, and "
                     "--fusion-train-manifest-sha256 together")
    if (args.detector_checkpoint is None) != (args.detector_sha256 is None) or (
            args.detections is not None and args.detector_checkpoint is None):
        parser.error("YOLO evidence requires --detector-checkpoint and --detector-sha256")
    if (args.label_manifest is None) != args.skip_scoring:
        parser.error("Provide --label-manifest for scoring, or pass --skip-scoring")
    evaluate(args)


if __name__ == "__main__":
    main()
