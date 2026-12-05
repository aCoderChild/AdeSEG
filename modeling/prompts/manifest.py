"""Validate a frozen video prompt manifest and authenticate its assets."""

import json
from pathlib import Path

from PIL import Image

from .points import validate_point_prompt
from .replay import file_sha256


def require_digest(value):
    if not (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value)):
        raise ValueError("Expected lowercase SHA256 digest")
    return value


def validate_direct_prompt(prompt, image_path):
    """Validate frozen points against the original image dimensions."""
    with Image.open(image_path) as im:
        width, height = im.size
    validate_point_prompt(prompt, (height, width))
    return True


def load_frozen_prompts(path, videos, *, allow_empty=False, defer_asset_checks=False,
                        supervised_training=False, validate_direct_metadata=True):
    """One immutable prompt per eligible video; missing videos are explicit skips."""
    path = Path(path).resolve(strict=True)
    prompts = {}
    for lineno, line in enumerate(path.read_text("utf8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Bad prompt JSON line {lineno}") from exc
        expected = {"video_id", "frame_index", "mask_path", "image_sha256",
                    "mask_sha256", "prompt_origin"}
        optional = {"direct_prompt", "available_frame_index"}
        if (not isinstance(row, dict)
                or not expected <= row.keys()
                or row.keys() - expected - optional):
            raise ValueError(f"Unexpected prompt fields on line {lineno}")
        video, frame_idx = row["video_id"], row["frame_index"]
        if (video not in videos or video in prompts or type(frame_idx) is not int
                or frame_idx not in {f.frame_index for f in videos[video]}):
            raise ValueError(f"Unknown, duplicate or invalid prompt at line {lineno}")
        available = row.get("available_frame_index", frame_idx)
        if (type(available) is not int or available < frame_idx
                or available not in {f.frame_index for f in videos[video]}):
            raise ValueError(f"Invalid prompt availability frame at line {lineno}")
        expected_origin = "supervised_training_mask" if supervised_training else "automatic_mask"
        if row["prompt_origin"] != expected_origin:
            raise ValueError(f"Expected frozen prompts of origin {expected_origin}")
        image = next(f for f in videos[video] if f.frame_index == frame_idx)
        mask_path = (path.parent / str(row["mask_path"])).resolve()
        image_digest = require_digest(row["image_sha256"])
        mask_digest = require_digest(row["mask_sha256"])
        if image.mask_path is not None and mask_path == image.mask_path.resolve():
            raise ValueError("GT-path prompt leakage")
        if not defer_asset_checks:
            if not mask_path.is_file():
                raise ValueError("Missing prompt mask")
            if (file_sha256(image.image_path) != image_digest
                    or file_sha256(mask_path) != mask_digest):
                raise ValueError("Frozen prompt checksum mismatch")
            if validate_direct_metadata and "direct_prompt" in row:
                validate_direct_prompt(row["direct_prompt"], image.image_path)
        prompts[video] = dict(row, resolved_mask=str(mask_path))
    if not prompts and not allow_empty:
        raise ValueError("No frozen automatic prompts supplied")
    return prompts
