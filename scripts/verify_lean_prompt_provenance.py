"""Verify that frozen Lean initial masks came from the pinned GT-free exporter.

A filename or SHA256 on a mask cannot prove how it was produced. This checks
the exporter receipt, source code hash, declared no-GT code path, image
manifest, pinned backbone, and the exact prompt bytes. It does not attest
honesty of external input data or independently verify patient identity.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.export_lean_fgpi_prompts import HEATMAP_PROMPT_MODE, PROTOCOL
from scripts.run_lean_memory_fusion_ablation import file_sha256


def verify_prompt_producer(prompts_file, *, image_manifest,
                           backbone_sha256, lean_source_revision,
                           require_verified=False,
                           expected_source_videos=None,
                           expected_prompt_count=None,
                           split=None,
                           allow_empty=False,
                           expected_acquisition_checkpoint_sha256=None):
    prompts_file = Path(prompts_file).resolve(strict=True)
    image_manifest = Path(image_manifest).resolve(strict=True)
    receipt_path = prompts_file.parent / "receipt.json"
    if not receipt_path.is_file():
        if require_verified:
            raise ValueError(
                "Missing authenticated GT-free Lean prompt producer receipt")
        return {
            "status": "external_unverified",
            "receipt_sha256": None,
            "note": "Frozen prompt mask SHA256 does not prove it was generated without GT",
        }
    data = json.loads(receipt_path.read_text("utf8"))
    producer = Path(__file__).resolve().with_name("export_lean_fgpi_prompts.py")
    needed = {
        "protocol": PROTOCOL,
        "producer_source_sha256": file_sha256(producer),
        "image_only_manifest_sha256": file_sha256(image_manifest),
        "lean_checkpoint_sha256": backbone_sha256,
        "lean_source_revision": lean_source_revision,
        "frozen_prompt_manifest_sha256": file_sha256(prompts_file),
    }
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in needed.items()):
        raise ValueError(
            "Lean automatic prompt producer receipt is inconsistent "
            "with current source, inputs, backbone, or frozen prompt bytes")
    per_video = data.get("per_video")
    if not isinstance(per_video, dict) or any(
            not isinstance(row, dict) for row in per_video.values()):
        raise ValueError("Malformed automatic prompt producer coverage receipt")
    completed = sum(row.get("status") == "completed" for row in per_video.values())
    mode = data.get("mode")
    if mode not in ("box_free", HEATMAP_PROMPT_MODE):
        raise ValueError("Malformed automatic prompt producer coverage receipt")
    acquisition_digest = data.get("acquisition_checkpoint_sha256")
    acquisition = data.get("acquisition_provenance")
    if (not isinstance(acquisition_digest, str) or len(acquisition_digest) != 64
            or any(c not in "0123456789abcdef" for c in acquisition_digest)
            or not isinstance(acquisition, dict)
            or acquisition.get("backbone_sha256") != backbone_sha256
            or acquisition.get("lean_source_revision") != lean_source_revision):
        raise ValueError("Learned FGPI prompt receipt requires acquisition checkpoint provenance")
    if (expected_acquisition_checkpoint_sha256 is not None
            and acquisition_digest != expected_acquisition_checkpoint_sha256):
        raise ValueError("Acquisition checkpoint digest mismatch")
    detector_digests = [data.get(key) for key in (
        "detections_sha256", "detection_metadata_sha256", "detector_checkpoint_sha256")]
    if any(value is not None for value in detector_digests) and None in detector_digests:
        raise ValueError("Incomplete detector provenance")
    for value in detector_digests:
        if value is not None and (not isinstance(value, str) or len(value) != 64
                                  or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("Malformed optional detector provenance")
    if (type(data.get("source_video_count")) is not int
            or type(data.get("promptable_video_count")) is not int
            or data["source_video_count"] != len(per_video)
            or completed != data["promptable_video_count"]
            or not per_video
            or (completed == 0 and not allow_empty)
            or (split is not None and data.get("split") != split)
            or (expected_source_videos is not None
                and data["source_video_count"] != expected_source_videos)
            or (expected_prompt_count is not None
                and completed != expected_prompt_count)):
        raise ValueError("Malformed automatic prompt producer coverage receipt")
    return {
        "status": "verified_same_backbone_automatic_mask",
        "receipt_sha256": file_sha256(receipt_path),
        "mode": data["mode"],
        "promptable_video_count": completed,
        "source_video_count": data["source_video_count"],
        "note": "Proves a byte-consistent pinned producer receipt, not absence of external data fabrication",
    }
