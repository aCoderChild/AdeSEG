"""Evaluate box-free FGPI acquisition and TAMP propagation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from datasets.video import load_manifest
from scripts.evaluate_lean_fusion_video import _require_drive_output, run_inference, score_run
from scripts.export_lean_fgpi_prompts import (
    accumulate_evidence, admission_policy, export_lean_prompts,
    learned_admission_weight, load_admission_calibration,
)
from scripts.export_yolo_detections import (
    DEFAULT_YOLO_CONFIDENCE,
    DEFAULT_YOLO_IMAGE_SIZE,
)
from scripts.detection_provenance import load_detector_records
from scripts.run_lean_memory_fusion_ablation import file_sha256, get_fusion, load_frozen_prompts
from scripts.verify_lean_prompt_provenance import verify_prompt_producer


POLYPGEN_SEQUENCES = {f"seq{i}" for i in range(2, 24) if i != 7}


def verify_prompts(args, manifest, videos, detections_file, revision, acquisition_digest):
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
    policy = admission_policy(calibration=calibration)
    metadata = (detections_file.with_name(detections_file.name + ".metadata.json")
                if detections_file is not None else None)
    if (set(receipt["per_video"]) != set(videos)
            or receipt["detector_checkpoint_sha256"] != args.detector_sha256
            or receipt["detections_sha256"] != (file_sha256(detections_file) if metadata else None)
            or receipt["detection_metadata_sha256"] != (file_sha256(metadata) if metadata else None)
            or receipt["positive_points"] != args.positives
            or receipt["negative_points"] != args.negatives
            or receipt["restrict_visible_field"] != (not args.unrestricted_points)
            or receipt["soft_acquisition"] != policy
            or receipt.get("admission_calibration") != calibration):
        raise ValueError("Unexpected automatic prompt provenance")
    detections = load_detector_records(detections_file, videos) if metadata else {}
    counts = None
    if receipt["detector_calls"] is not None:
        counts = json.loads(metadata.read_text())["processed_frames_per_video"]
        if receipt["detector_calls"] != sum(counts.values()):
            raise ValueError("YOLO call count differs from detection metadata")
    threshold = policy["evidence_threshold"]
    for sequence, frames in videos.items():
        prompt = prompts.get(sequence)
        diagnostic = receipt["per_video"][sequence]
        status = diagnostic["status"]
        boxes = detections.get(sequence, ())
        last_frame = prompt["frame_index"] if prompt is not None else frames[-1].frame_index
        if counts is not None:
            count = counts[sequence]
            expected_end = boxes[0]["frame_index"] if boxes else last_frame
            if (diagnostic["detector_frames_processed"] != count
                    or not 1 <= count <= len(frames)
                    or len(boxes) > 1
                    or expected_end > last_frame
                    or frames[count - 1].frame_index != expected_end):
                raise ValueError(f"YOLO prefix ends at the wrong frame for {sequence}")
        attempts = diagnostic["attempts"]
        admitted = []
        if ([attempt["frame_index"] for attempt in attempts]
                != [frame.frame_index for frame in frames if frame.frame_index <= last_frame]):
            raise ValueError(f"Invalid acquisition timeline for {sequence}")
        evidence = {box["frame_index"]: box for box in boxes[:1]}
        evidence_state = 0.0
        for attempt in attempts:
            decision = attempt["status"]
            if decision in ("empty_initial_mask", "learned_abstain"):
                weight = 0.0
                if "admission_weight" in attempt:
                    raise ValueError(f"Unexpected candidate weight for {sequence}")
                evidence_state = accumulate_evidence(evidence_state, weight)
            else:
                weight = attempt["admission_weight"]
                box = evidence.get(attempt["frame_index"], {})
                if (not 0 <= weight <= 1
                        or attempt["detector_box"] != box.get("box_xyxy")
                        or attempt["detector_confidence"] != box.get("confidence")):
                    raise ValueError(f"Invalid acquisition evidence for {sequence}")
                if calibration is not None and weight != learned_admission_weight(
                        attempt["objectness"], attempt, attempt["sam2_predicted_iou"], calibration):
                    raise ValueError(f"Learned admission weight differs for {sequence}")
                evidence_state = accumulate_evidence(evidence_state, weight)
                if decision != ("admitted" if evidence_state >= threshold else "deferred"):
                    raise ValueError(f"Invalid acquisition decision for {sequence}")
            if attempt["evidence_state"] != evidence_state:
                raise ValueError(f"Invalid acquisition evidence state for {sequence}")
            if decision == "admitted":
                admitted.append(attempt["frame_index"])
        if (diagnostic["admission_evidence"] != evidence_state
                or admitted != ([last_frame] if prompt is not None else [])):
            raise ValueError(f"Invalid acquisition decision for {sequence}")
        if prompt is None:
            expected = ("empty_initial_mask"
                        if all(a["status"] == "empty_initial_mask" for a in attempts)
                        else "learned_abstain")
            if status != expected:
                raise ValueError(f"Unexplained missing learned prompt for {sequence}")
            continue
        details = prompt["direct_prompt"]
        matches = (diagnostic["acquisition_source"] == "learned_current_frame"
                   and details["mode"] == "box_free"
                   and details["box_xyxy"] is None
                   and details.get("detector_confidence") is None
                   and details == diagnostic["prompt_details"])
        if (status != "completed" or diagnostic["selected_frame"] != prompt["frame_index"]
                or diagnostic["admission_threshold"] != threshold
                or diagnostic["admission_weight"] != attempts[-1]["admission_weight"]
                or not matches):
            raise ValueError(f"Prompt acquisition differs from the receipt for {sequence}")
    return prompts


def evaluate(args):
    from scripts.run_author_baseline import source_identity
    output = _require_drive_output(args.output)
    videos = load_manifest(
        args.image_manifest, args.split, require_contiguous=True, require_jpeg=True,
        safe_output_ids=True, require_masks=False,
    )
    if args.sequence_23 and args.sequences:
        raise ValueError("Use either --sequence-23 or --sequences, not both")
    expected_sequences = (
        {"seq23"} if args.sequence_23
        else set(args.sequences) if args.sequences
        else POLYPGEN_SEQUENCES
    )
    invalid_sequences = expected_sequences - POLYPGEN_SEQUENCES
    if invalid_sequences:
        raise ValueError(f"Unsupported PolypGen sequences: {sorted(invalid_sequences)}")
    if set(videos) != expected_sequences:
        raise ValueError(f"Unexpected evaluation sequences: {sorted(videos)}")
    if file_sha256(args.backbone) != args.backbone_sha256:
        raise ValueError(f"Unexpected checkpoint SHA256 for {args.backbone}")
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
    initialization = "direct_prompt"
    fusion_arm = "native" if args.fusion_checkpoint is None else "fusion"
    get_fusion(
        fusion_arm, args.fusion_checkpoint, args.fusion_sha256, args.backbone_sha256,
        args.fusion_train_manifest_sha256, "cpu", initialization_mode=initialization,
    )
    _, revision = source_identity("lean")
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
        detections_file = output / "detections.jsonl"
    output.mkdir()
    receipt = export_lean_prompts(
        args.image_manifest, detections_file, args.detector_checkpoint,
        args.detector_sha256, args.backbone, args.backbone_sha256,
        output / "box_free", acquisition_checkpoint=args.acquisition_checkpoint,
        split=args.split, device=args.device, positives=args.positives,
        negatives=args.negatives, restrict_visible_field=not args.unrestricted_points,
        detector_model=detector_model, detector_options=detector_options,
        admission_calibration=args.admission_calibration,
    )
    manifest = output / "box_free" / "frozen_prompts.jsonl"
    prompts = verify_prompts(args, manifest, videos, detections_file, revision,
                             acquisition_digest)
    print("PROMPT COVERAGE", len(prompts), len(videos), flush=True)

    arm = "box_free_modified_tamp"
    run = run_inference(
        image_manifest=args.image_manifest, split=args.split,
        prompt_manifest=manifest,
        backbone=args.backbone, backbone_sha256=args.backbone_sha256,
        fusion_checkpoint=args.fusion_checkpoint, fusion_sha256=args.fusion_sha256,
        fusion_train_manifest_sha256=args.fusion_train_manifest_sha256,
        output=output / arm, device=args.device,
        direct_prompts=True,
        indexed_spatial_rope=args.device == "mps",
        allow_missing_prompts=True,
        fgpi_recovery_checkpoint=args.acquisition_checkpoint if args.fgpi_recovery else None,
    )
    expected_prediction_arm = ["native"] if args.fusion_checkpoint is None else ["fusion"]
    if (run["labels_read_during_inference"] or run["prediction_arms"] != expected_prediction_arm
            or run["initialization_mode"] != initialization
            or run["propagation_mask_source"] != "native_sam2"
            or run["automatic_tamp_anchor_source"] != "frozen_automatic_mask"
            or {n for n, r in run["sequences"].items() if r["status"] == "completed"}
            != prompts.keys()):
        raise RuntimeError(f"Unexpected inference receipt for {arm}")
    results = {}
    if not args.skip_scoring:
        score = score_run(output / arm, args.label_manifest, output / f"{arm}_scores",
                          include_unprompted=True)
        if (score["run_receipt_sha256"] != file_sha256(output / arm / "receipt.json")
                or score["scored_timeline_frames"] != sum(map(len, videos.values()))
                or any(row["native_present_dice"] is None
                       for row in score["per_sequence"].values())):
            raise RuntimeError(f"Incomplete scoring for {arm}")
        initial_dice, initial_iou = {}, {}
        propagated_dice = {name: [] for name in videos}
        propagated_iou = {name: [] for name in videos}
        for row in score["per_frame"]:
            name = row["sequence"]
            prompt = prompts.get(name)
            if prompt is not None:
                if row["frame_index"] == prompt["frame_index"]:
                    if not row["has_prediction"]:
                        raise RuntimeError(f"Initialization prediction missing for {name}")
                    initial_dice[name] = row["native_dice"]
                    initial_iou[name] = row["native_iou"]
                elif row["gt_present"] and row["frame_index"] > prompt["frame_index"]:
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
        results[arm] = result
        print("SCORED", arm, result["native_equal_sequence_present_dice"], flush=True)

    with (output / "summary.json").open("x") as stream:
        json.dump({
            "sequence_count": len(videos),
            "acquisition_mode": "box_free",
            "acquisition_checkpoint_sha256": acquisition_digest,
            "acquisition": receipt["per_video"],
            "initialization": initialization,
            "fusion_checkpoint_sha256": args.fusion_sha256,
            "scoring": "full timeline with initialization, propagation, and empty outputs before initialization",
            "arms": results,
        }, stream, indent=2)
        stream.write("\n")
    print("DONE", output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image-manifest", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fusion-checkpoint", type=Path,
                        help="Enrich native memory writes with trained early-feature fusion")
    parser.add_argument("--label-manifest", type=Path)
    parser.add_argument("--detector-checkpoint", type=Path,
                        help="Run YOLO until its first box or FGPI admission")
    parser.add_argument("--detector-sha256")
    parser.add_argument("--detections", type=Path,
                        help="Replay the first detection per sequence from an authenticated export")
    parser.add_argument("--backbone-sha256", required=True)
    parser.add_argument("--fusion-sha256")
    parser.add_argument("--fusion-train-manifest-sha256")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--detector-device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_YOLO_IMAGE_SIZE)
    parser.add_argument("--yolo-conf", type=float, default=DEFAULT_YOLO_CONFIDENCE)
    parser.add_argument("--acquisition-checkpoint", type=Path, required=True)
    parser.add_argument("--positives", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--negatives", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--unrestricted-points", action="store_true",
                        help="Allow points anywhere in the frame for a matched control")
    parser.add_argument("--sequence-23", action="store_true",
                        help="Evaluate a manifest containing only seq23")
    parser.add_argument("--sequences", nargs="+", metavar="SEQ",
                        help="Evaluate a selected subset, for example seq11 seq23")
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--admission-calibration", type=Path,
                        help="Frozen logistic candidate-quality calibration JSON")
    parser.add_argument("--fgpi-recovery", action="store_true",
                        help="Check propagated masks with FGPI before writing spatial memory")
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
