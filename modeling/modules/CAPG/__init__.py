"""Context-Aware Point Generation (CAPG) for point-prompt initialization."""
from __future__ import annotations

from dataclasses import dataclass

from .prompt_generation import (
    apply_capg_prompt, validate_capg_prompt,
)
from .click_selection import select_clicks
from .acquisition_head import (
    CAPG_FEATURE_CHANNELS, CAPG_STAGE_CHANNELS, CAPG_TARGET_MODE, CAPG_TARGET_PROTOCOL,
    CAPG_SELECTION_PROTOCOL,
    CAPG_TARGET_RESOLUTION,
    CAPG_SOURCE_COORDINATE_MAPPING,
    CHECKPOINT_FORMAT,
    MultiScaleForegroundAcquisitionHead, acquisition_checkpoint,
    early_image_feature, learned_candidate, load_acquisition_checkpoint,
    point_heatmap_loss, point_heatmap_targets, visible_field_mask,
    visible_field_mask_from_normalized_frame,
)
from .calibrate_capg import (
    CALIBRATION_FORMAT, calibrate_capg, calibrate_score,
    fit_point_calibration, validate_calibration,
)


@dataclass(frozen=True)
class CAPGConfig:
    positive_points: int = 5
    negative_points: int = 5

    def __post_init__(self):
        if (type(self.positive_points) is not int
                or type(self.negative_points) is not int
                or not 1 <= self.positive_points <= 8
                or not 1 <= self.negative_points <= 8):
            raise ValueError("CAPG point budgets are invalid")


class CAPG:
    """Construct point prompts from frozen Lean-SAM2 early features."""

    def __init__(self, config: CAPGConfig | None = None):
        self.config = config if config is not None else CAPGConfig()
        if not isinstance(self.config, CAPGConfig):
            raise TypeError("CAPG requires CAPGConfig")

    def construct_points(self, features, image_hw, *, head, eligible_mask=None):
        return learned_candidate(
            head, features, image_hw,
            positives=self.config.positive_points, negatives=self.config.negative_points,
            eligible_mask=eligible_mask,
        )

    @staticmethod
    def initialize(predictor, state, frame_index, object_id, prompt):
        return apply_capg_prompt(predictor, state, frame_index, object_id, prompt)


__all__ = ["CAPG", "CAPGConfig", "CAPG_STAGE_CHANNELS", "CAPG_FEATURE_CHANNELS",
           "CAPG_TARGET_MODE", "CAPG_TARGET_PROTOCOL", "CAPG_TARGET_RESOLUTION",
           "CAPG_SELECTION_PROTOCOL",
           "CAPG_SOURCE_COORDINATE_MAPPING",
           "CHECKPOINT_FORMAT", "apply_capg_prompt",
           "acquisition_checkpoint", "MultiScaleForegroundAcquisitionHead",
           "early_image_feature",
           "learned_candidate", "load_acquisition_checkpoint",
           "point_heatmap_loss", "point_heatmap_targets", "validate_capg_prompt",
           "visible_field_mask", "visible_field_mask_from_normalized_frame",
           "select_clicks", "CALIBRATION_FORMAT", "calibrate_capg",
           "calibrate_score", "fit_point_calibration", "validate_calibration"]
