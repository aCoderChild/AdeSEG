"""Compatibility imports for FGPI point replay."""

from modeling.prompts.points import (
    apply_point_prompt as apply_fgpi_prompt,
    validate_point_prompt as validate_box_free_prompt,
)

__all__ = ["apply_fgpi_prompt", "validate_box_free_prompt"]
