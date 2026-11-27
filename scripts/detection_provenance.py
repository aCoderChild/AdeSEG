"""Authenticate a frozen YOLO detection export before publication-grade FGPI runs."""
from __future__ import annotations

import json
from pathlib import Path

from datasets.video import load_manifest
from scripts.infer_med_video import sha256


def load_detector_records(path, videos):
    """Load authenticated YOLO rows keyed by video while pinning source images."""
    path = Path(path).resolve(strict=True)
    mapping, seen = {}, set()
    source_indexes = {
        video: {frame.frame_index: frame for frame in frames}
        for video, frames in videos.items()
    }
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        required = {"video_id", "frame_index", "box_xyxy", "confidence", "image_sha256"}
        if not isinstance(record, dict) or set(record) != required:
            raise ValueError(f"Detection row {number}: unexpected or missing fields")
        name, index = record["video_id"], record["frame_index"]
        if (name not in source_indexes or type(index) is not int
                or index not in source_indexes[name] or (name, index) in seen):
            raise ValueError(f"Detection row {number}: unknown or duplicate video frame")
        seen.add((name, index))
        if record["image_sha256"] != sha256(source_indexes[name][index].image_path):
            raise ValueError(f"Detection source image SHA256 mismatch: {name}:{index}")
        if (type(record["confidence"]) not in (int, float)
                or not 0 <= record["confidence"] <= 1):
            raise ValueError("Detector confidence must be in [0,1]")
        mapping.setdefault(name, []).append(record)
    for name in mapping:
        mapping[name].sort(key=lambda row: row["frame_index"])
    return mapping


def verify_detection_export(manifest, detections, detector_checkpoint, *,
                            split, image_only_manifest=False):
    manifest=Path(manifest).resolve(strict=True)
    detections=Path(detections).resolve(strict=True)
    checkpoint=Path(detector_checkpoint).resolve(strict=True)
    if type(image_only_manifest) is not bool:
        raise ValueError("image_only_manifest must be boolean")
    metadata=detections.with_name(detections.name+".metadata.json")
    if not metadata.is_file():
        raise FileNotFoundError(
            f"Missing YOLO export metadata: {metadata}. "
            "Re-export with scripts.export_yolo_detections, or explicitly "
            "approve unverified legacy detections."
        )
    row=json.loads(metadata.read_text(encoding="utf-8"))
    required={
        "schema":"adeseg_fgpi_yolo_single_box_per_frame_v1",
        "manifest_sha256":sha256(manifest),
        "detections_sha256":sha256(detections),
        "detector_checkpoint_sha256":sha256(checkpoint),
        "split":split,
        "ground_truth_used_in_detection":False,
        "policy":"top-confidence target-class YOLO detection per frame",
    }
    if not isinstance(row,dict) or any(row.get(k)!=v for k,v in required.items()):
        raise ValueError("YOLO export metadata does not match authenticated study inputs")
    # Legacy annotation-bearing exports did not include this flag. Treat the
    # absence as False ONLY; image-only exports must explicitly authenticate
    # True so the new GT-free path cannot accept a legacy artifact by mistake.
    mode = row.get("image_only_manifest", False)
    if type(mode) is not bool or mode != image_only_manifest:
        raise ValueError("YOLO export metadata image-only mode mismatch")
    if (type(row.get("target_class")) is not int or row["target_class"]<0
            or type(row.get("detected_frames")) is not int
            or type(row.get("total_frames")) is not int
            or type(row.get("image_size")) is not int
            or not 0<=row.get("yolo_conf",-1)<=1
            or not 0<row.get("iou",0)<=1):
        raise ValueError("Invalid frozen YOLO method parameters")
    videos=load_manifest(manifest,split,require_contiguous=True,
                         require_jpeg=True,safe_output_ids=True,
                         require_masks=not image_only_manifest)
    expected_total=sum(len(frames) for frames in videos.values())
    lines=[r for r in detections.read_text(encoding="utf-8").splitlines() if r.strip()]
    if row["total_frames"]!=expected_total or row["detected_frames"]!=len(lines):
        raise ValueError("Frozen YOLO export frame population differs")
    receipt = {"metadata_path":metadata,"metadata_sha256":sha256(metadata),
            "target_class":row["target_class"],"detected_frames":len(lines),
            "total_frames":expected_total}
    if "processed_frames_per_video" in row:
        counts = row["processed_frames_per_video"]
        if (not isinstance(counts, dict) or counts.keys() != videos.keys()
                or any(type(counts[name]) is not int or not 1 <= counts[name] <= len(frames)
                       for name, frames in videos.items())):
            raise ValueError("Invalid processed YOLO frame counts")
        prefix = {(name, frame.frame_index) for name, frames in videos.items()
                  for frame in frames[:counts[name]]}
        for line in lines:
            detection = json.loads(line)
            key = (detection["video_id"], detection["frame_index"])
            if key not in prefix:
                raise ValueError("Detection row is outside the processed YOLO prefix or duplicated")
            prefix.remove(key)
        receipt["processed_frames_per_video"] = counts
    return receipt
