import pytest
import torch

from modeling.memory.memory_feature_fusion import EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig
from scripts.kvasir_memory_ungated_preservation import memory_reconstruction_loss, validate_existing


def test_ungated_residual_does_not_depend_on_object_presence():
    config = MemoryFeatureFusionConfig(preserve_native_no_object=False)
    model = EarlyFeatureMemoryFusion(config).eval()
    with torch.no_grad():
        model.output_projection.bias.fill_(0.5)
    early = [torch.randn(1, channels, 2, 2) for channels in config.early_channels]
    native = torch.randn(1, config.memory_channels, 2, 2)
    mask = torch.randn(1, 1, 2, 2)
    absent = model(early, native, mask, torch.tensor([-2.0]))
    present = model(early, native, mask, torch.tensor([2.0]))
    assert torch.equal(absent, present)
    assert not torch.equal(absent, native)


def test_dev_loss_uses_native_preservation_and_has_gradient():
    config = MemoryFeatureFusionConfig(preserve_native_no_object=False)
    native = torch.tensor([[[[0.0, 1.0]]]])
    teacher = native + 0.05
    predicted = native.clone().requires_grad_()
    loss = memory_reconstruction_loss(predicted, native, teacher, torch.tensor([-1.0]), config)
    loss.backward()
    assert loss.item() > 0
    assert torch.count_nonzero(predicted.grad).item() == 2


def test_validation_refuses_existing_outputs(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "fusion_kvasir_selected.pt").write_bytes(b"keep")
    backbone = tmp_path / "backbone.pt"
    backbone.write_bytes(b"backbone")
    with pytest.raises(FileExistsError, match="overwrite"):
        validate_existing(tmp_path, backbone, "cpu")
    assert (tmp_path / "checkpoints" / "fusion_kvasir_selected.pt").read_bytes() == b"keep"
