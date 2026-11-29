"""Compatibility imports for the historical modeling namespace."""
from adeseg.losses.foreground_preservation import (
    expand_logits,
    positive_preservation_penalty,
)

__all__ = ["expand_logits", "positive_preservation_penalty"]
