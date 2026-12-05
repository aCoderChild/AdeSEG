"""Public package exports for the active research modules."""
from modeling.backbones.medsam2_adapter import MEDSAM2_LATEST_SHA256
from modeling.backbones.lean_sam2_adapter import LEAN_AUTHOR_REVISION
from modeling.losses.segmentation import (
    cmsa_boundary_loss,
    robust_bce_dice_loss,
)
from modeling.losses.foreground_preservation import positive_preservation_penalty
from modeling.memory.spatial_position_encoding import indexed_spatial_rope_mps
from modeling.evaluation.segmentation_metrics import calculate_scores
def test_backbone_exports_are_pinned():
    assert len(MEDSAM2_LATEST_SHA256) == 64
    assert len(LEAN_AUTHOR_REVISION) == 40


def test_inference_and_loss_exports_exist():
    assert callable(indexed_spatial_rope_mps)
    assert callable(calculate_scores)
    assert callable(cmsa_boundary_loss)
    assert callable(robust_bce_dice_loss)
    assert callable(positive_preservation_penalty)
