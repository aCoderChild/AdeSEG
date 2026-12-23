"""Context-Aware Feature Enrichment (CAFE) built on the CMSA-Net reader."""

from .cmsa import (
    ADAPTER_FORMAT,
    CAFE_HISTORY_POLICY,
    CAFE_DEFAULT_UPDATE_SCALE,
    CMSA_CLASS,
    CMSA_PAPER_ATTN_DROPOUT,
    CMSA_PAPER_DIM,
    CMSA_PAPER_FFN_DROPOUT,
    CMSA_PAPER_FFN_RATIO,
    CMSA_PAPER_NUM_HEADS,
    CMSA_PAPER_NUM_REFS,
    CMSA_PAPER_PROJ_DROPOUT,
    CMSA_PROJECT_ROOT,
    CMSA_SOURCE,
    LeanCMSAReader,
    implementation_sha256,
)
from .memory_update import apply_cafe_to_predictor

__all__ = [
    "ADAPTER_FORMAT",
    "CAFE_HISTORY_POLICY",
    "CAFE_DEFAULT_UPDATE_SCALE",
    "CMSA_CLASS",
    "CMSA_PAPER_ATTN_DROPOUT",
    "CMSA_PAPER_DIM",
    "CMSA_PAPER_FFN_DROPOUT",
    "CMSA_PAPER_FFN_RATIO",
    "CMSA_PAPER_NUM_HEADS",
    "CMSA_PAPER_NUM_REFS",
    "CMSA_PAPER_PROJ_DROPOUT",
    "CMSA_PROJECT_ROOT",
    "CMSA_SOURCE",
    "LeanCMSAReader",
    "implementation_sha256",
    "apply_cafe_to_predictor",
]
