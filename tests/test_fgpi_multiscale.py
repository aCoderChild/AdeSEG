import torch

from adeseg.modules.fgpi import PromptRetention
from adeseg.modules.fgpi.acquisition import (
    MultiScaleForegroundAcquisitionHead,
    early_image_feature,
)


def test_all_fpn_stages_are_aligned_and_fused():
    backbone = {"backbone_fpn": [
        torch.randn(1, 32, 16, 16),
        torch.randn(1, 64, 8, 8),
        torch.randn(1, 256, 4, 4),
    ]}
    features = early_image_feature(backbone, 352)
    assert features.shape == (1, 352, 8, 8)
    output = MultiScaleForegroundAcquisitionHead()(features, image_hw=(32, 32))
    assert output["foreground_logits"].shape == (1, 1, 32, 32)
    assert output["objectness_logits"].shape == (1,)


def test_prompt_retention_uses_requested_hysteresis():
    retention = PromptRetention()
    assert retention.keep_threshold == 0.5
    assert retention.replace_threshold == 0.7
    previous = {"id": "old"}
    candidate = {"id": "new"}
    assert retention.select(previous, candidate, previous_score=0.5, candidate_score=0.69) is previous
    assert retention.select(previous, candidate, previous_score=0.5, candidate_score=0.7) is candidate
    assert retention.select(None, candidate, previous_score=0.0, candidate_score=0.49) is None
