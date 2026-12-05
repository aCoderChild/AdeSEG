import pytest
import torch
from modeling.modules.fgpi.acquisition_head import (
    MultiScaleForegroundAcquisitionHead,
    CandidateQualityGate,
    DECODED_DICE_TARGET,
    HEATMAP_QUALITY_INPUT,
    acquisition_checkpoint,
    early_image_feature,
    load_acquisition_checkpoint,
    point_heatmap_loss,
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


def test_learned_points_have_separate_maps_and_heatmap_quality_head():
    features = torch.randn(2, 352, 8, 8)
    head = MultiScaleForegroundAcquisitionHead(learned_points=True)
    output = head(features)
    assert output["point_logits"].shape == (2, 2, 8, 8)
    assert output["quality_features"].shape == (2, 64, 8, 8)
    target = torch.zeros_like(output["point_logits"])
    target[:, 0, 2:6, 2:6] = 1
    target[:, 1, 0:2, 0:2] = 1
    loss = point_heatmap_loss(output["point_logits"], target)
    loss.backward()
    descriptor = head.quality_descriptor(output["quality_features"], output["point_logits"])
    quality = head.quality_logit(descriptor)
    assert quality.shape == (2,)
    assert torch.isfinite(quality).all()
    no_visibility = torch.zeros((8, 8), dtype=torch.bool)
    empty = head.quality_descriptor(output["quality_features"], output["point_logits"], no_visibility)
    assert torch.equal(empty, torch.zeros_like(empty))
    assert torch.isfinite(head.quality_logit(empty)).all()
    assert CandidateQualityGate(0.7).positives == 5


def test_variable_point_gate_accepts_sparse_heatmaps():
    from modeling.modules.fgpi.acquisition_head import learned_candidate

    class SparseHead:
        quality_descriptor = staticmethod(MultiScaleForegroundAcquisitionHead.quality_descriptor)

        def __call__(self, features):
            logits = torch.full((1, 2, 8, 8), -8.0)
            logits[:, 0, 3:5, 3:5] = 8.0
            logits[:, 1, 0, 0] = 8.0
            return {"point_logits": logits, "quality_features": features.unsqueeze(0)}

    features = torch.randn(1, 4, 8, 8)
    prompt, details, _ = learned_candidate(
        SparseHead(), features, (32, 32),
        gate=CandidateQualityGate(0.5, 5, 5, variable_point_counts=True),
        positives=5, negatives=5)
    assert prompt is not None
    assert details["positive_point_count"] >= 1
    assert details["negative_point_count"] >= 0
    assert 1 in prompt["point_labels"]


def test_quality_descriptor_uses_both_maps_and_excludes_invisible_tokens():
    hidden = torch.tensor([[[[1., 5., 99.]]]])
    logits = torch.tensor([[[[10., -10., 10.]], [[-10., 10., 10.]]]])
    eligible = torch.tensor([[True, True, False]])
    descriptor = MultiScaleForegroundAcquisitionHead.quality_descriptor(hidden, logits, eligible)
    torch.testing.assert_close(descriptor[0, :2], torch.tensor([1., 5.]), atol=0.001, rtol=0)
    torch.testing.assert_close(descriptor[0, 2:4], torch.tensor([0.5, 0.5]))


def test_old_mask_quality_weights_can_only_initialize_training(tmp_path):
    head = MultiScaleForegroundAcquisitionHead(learned_points=True)
    identity = dict(backbone_sha256="a", lean_source_revision="b")
    path = tmp_path / "head.pt"
    payload = acquisition_checkpoint(
        head, CandidateQualityGate(0.5), dict(identity, quality_target=DECODED_DICE_TARGET))
    torch.save(payload, path)
    loaded, _, provenance = load_acquisition_checkpoint(path, **identity, device="cpu")
    torch.testing.assert_close(loaded.quality[0].weight, head.quality[0].weight)
    assert provenance["quality_input"] == HEATMAP_QUALITY_INPUT

    payload["format"] = "adeseg_fgpi_acquisition_v4"
    del payload["provenance"]["quality_input"]
    payload["state_dict"]["quality.0.weight"] = head.quality[0].weight[:, :-3]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="requires retraining"):
        load_acquisition_checkpoint(path, **identity, device="cpu")
    loaded, _, _ = load_acquisition_checkpoint(
        path, **identity, device="cpu", initialize_training=True)
    torch.testing.assert_close(loaded.spatial[3].weight, head.spatial[3].weight)
    assert loaded.quality[0].in_features == head.quality[0].in_features
