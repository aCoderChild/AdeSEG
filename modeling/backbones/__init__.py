"""Frozen, separately verified pretrained segmentation backbones."""

from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
    verify_lean_sam2_repository,
)
from modeling.backbones.medsam2_adapter import (
    MEDSAM2_LATEST_SHA256,
    build_verified_medsam2_latest,
    build_video_predictor,
    verify_medsam2_latest,
)

__all__ = [
    "LEAN_AUTHOR_REVISION",
    "build_lean_sam2_predictor",
    "verify_lean_sam2_repository",
    "MEDSAM2_LATEST_SHA256",
    "build_verified_medsam2_latest",
    "build_video_predictor",
    "verify_medsam2_latest",
]
