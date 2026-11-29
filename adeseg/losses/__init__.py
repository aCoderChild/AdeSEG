"""Training-only objectives. They are never injected into video inference."""

from .foreground_preservation import (
    expand_logits,
    positive_preservation_penalty,
    positive_teacher_penalty,
)
from .segmentation import cmsa_boundary_loss, robust_bce_dice_loss

__all__ = [
    "cmsa_boundary_loss",
    "expand_logits",
    "positive_preservation_penalty",
    "positive_teacher_penalty",
    "robust_bce_dice_loss",
]
