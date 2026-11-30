"""Box-free FGPI from early image features."""
from __future__ import annotations

from dataclasses import dataclass

from .prompts import apply_fgpi_prompt
from .acquisition import (
    AcquisitionGate, ForegroundAcquisitionHead, MultiScaleForegroundAcquisitionHead,
    PromptRetention,
    acquisition_loss,
    learned_candidate, visible_field_mask,
)


@dataclass(frozen=True)
class FGPIConfig:
    positive_points: int = 5
    negative_points: int = 5

    def __post_init__(self):
        if (type(self.positive_points) is not int
                or type(self.negative_points) is not int
                or not 1 <= self.positive_points <= 8
                or not 1 <= self.negative_points <= 8):
            raise ValueError("FGPI fixed point budgets are invalid")


class FGPI:
    """Construct learned points from frozen early image features."""

    def __init__(self, config: FGPIConfig | None = None):
        self.config = config if config is not None else FGPIConfig()
        if not isinstance(self.config, FGPIConfig):
            raise TypeError("FGPI requires FGPIConfig")

    def construct_box_free(self, features, image_hw, *, head, gate,
                           eligible_mask=None):
        return learned_candidate(
            head, features, image_hw, gate=gate,
            positives=self.config.positive_points, negatives=self.config.negative_points,
            eligible_mask=eligible_mask,
        )

    @staticmethod
    def initialize(predictor, state, frame_index, object_id, prompt):
        return apply_fgpi_prompt(predictor, state, frame_index, object_id, prompt)


__all__ = ["FGPI", "FGPIConfig", "AcquisitionGate",
           "ForegroundAcquisitionHead", "MultiScaleForegroundAcquisitionHead", "PromptRetention",
           "acquisition_loss", "visible_field_mask"]
