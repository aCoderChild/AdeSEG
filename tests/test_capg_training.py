import numpy as np
import torch

from modeling.modules.CAPG.acquisition_head import (
    MultiScaleForegroundAcquisitionHead,
    acquisition_checkpoint,
    learned_candidate,
    point_heatmap_loss,
    point_heatmap_targets,
    visible_field_mask_from_normalized_frame,
    _point_grid,
)
import pytest
from modeling.training.capg_trainer import _point_target


def test_safe_center_targets_prioritize_object_interior():
    truth = np.zeros((9, 9), dtype=bool)
    truth[2:7, 2:7] = True
    targets = point_heatmap_targets(truth, np.ones_like(truth), mode="safe_center_v3")
    assert targets.shape == (2, 9, 9)
    assert targets[0, 4, 4] > targets[0, 2, 2]
    assert targets[1, 1, 1] > targets[1, 0, 0]
    assert targets[1, 4, 4] == 0


def test_safe_center_empty_frame_has_no_positive_target():
    truth = np.zeros((8, 8), dtype=bool)
    targets = point_heatmap_targets(truth, np.ones_like(truth), mode="safe_center_v3")
    assert not targets[0].any()
    assert targets[1].all()


def test_safe_center_targets_ignore_invisible_pixels():
    truth = np.zeros((9, 9), dtype=bool)
    truth[2:7, 2:7] = True
    visible = np.ones_like(truth)
    visible[4, 4] = False
    targets = point_heatmap_targets(truth, visible, mode="safe_center_v3")
    assert targets[:, 4, 4].tolist() == [0.0, 0.0]


def test_targets_reject_nonbinary_visibility():
    truth = np.zeros((4, 4), dtype=bool)
    with pytest.raises(ValueError, match="visible"):
        point_heatmap_targets(truth, np.full_like(truth, 2, dtype=np.uint8))


def test_head_rejects_invalid_feature_tensors():
    head = MultiScaleForegroundAcquisitionHead()
    with pytest.raises(ValueError, match="floating-point"):
        head([[[]]])
    with pytest.raises(ValueError, match="finite"):
        head(torch.zeros(352, 0, 4))


def test_point_rank_v3_loss_supports_empty_frames():
    logits = torch.zeros((2, 2, 4, 4), requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, 0, 1, 1] = 1
    target[0, 1, 2, 2] = 1
    target[1, 1] = 1
    loss = point_heatmap_loss(logits, target, objective="point_rank_v3", point_budget=3)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_point_target_passes_target_mode_and_resizes():
    mask = torch.zeros((8, 8))
    mask[2:6, 2:6] = 1
    visible = torch.ones_like(mask, dtype=torch.bool)
    target = _point_target(mask, visible, (4, 4), target_mode="safe_center_v3")
    assert target.shape == (1, 2, 4, 4)
    assert float(target[0, 0].max()) > 0


def test_normalized_frame_visibility_maps_to_source_shape():
    rgb = torch.full((3, 32, 48), 0.8)
    mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
    normalized = (rgb - mean) / std
    mask = visible_field_mask_from_normalized_frame(normalized, (20, 30))
    assert mask.shape == (20, 30)
    assert mask.dtype == bool
    assert mask.any()


def test_capg_empty_visibility_does_not_emit_invisible_positive():
    head = MultiScaleForegroundAcquisitionHead()
    features = torch.zeros(352, 4, 4)
    prompt, details = learned_candidate(
        head, features, (16, 16), positives=1, negatives=1,
        eligible_mask=np.zeros((16, 16), dtype=bool),
    )
    assert prompt is None
    assert details["positive_prompt_required"] is True
    assert details["global_heatmap_fallback"] is False
    assert details["positive_fallback_reason"] == "empty_visibility_mask"
    assert details["reason"] == "no_visible_source_pixels"


def test_visible_cells_emit_coordinates_on_visible_pixels():
    probability = np.ones((2, 2), dtype=np.float32)
    visible = np.zeros((8, 8), dtype=bool)
    visible[0, 0] = True
    visible[7, 7] = True
    xs, ys, eligible = _point_grid(probability, (8, 8), visible)
    assert eligible.any()
    for row, col in zip(*np.where(eligible)):
        assert visible[int(ys[row, col]), int(xs[row, col])]


def test_checkpoint_declares_resolution_protocol():
    payload = acquisition_checkpoint(MultiScaleForegroundAcquisitionHead())
    assert payload["feature_channels"] == 352
    assert payload["target_protocol"] == {
        "target_mode": "safe_center_v3",
        "target_resolution": "feature_grid",
        "feature_target_projection": "positive_max_pool_negative_area",
        "calibration_resolution": "source_image",
        "source_coordinate_mapping": "feature_cell_visible_representatives_to_source_pixels",
        "negative_target": "visible_boundary_safe_hard_background",
    }


def test_checkpoint_rejects_provenance_channel_mismatch(tmp_path):
    payload = acquisition_checkpoint(
        MultiScaleForegroundAcquisitionHead(),
        {"backbone_sha256": "backbone", "lean_source_revision": "revision",
         "feature_channels": 128},
    )
    path = tmp_path / "capg.pt"
    torch.save(payload, path)
    from modeling.modules.CAPG.acquisition_head import load_acquisition_checkpoint
    with pytest.raises(ValueError, match="provenance"):
        load_acquisition_checkpoint(
            path, backbone_sha256="backbone", lean_source_revision="revision",
            device="cpu",
        )


def test_checkpoint_rejects_declared_channel_mismatch(tmp_path):
    payload = acquisition_checkpoint(
        MultiScaleForegroundAcquisitionHead(),
        {"backbone_sha256": "backbone", "lean_source_revision": "revision",
         "feature_channels": 352},
    )
    payload["feature_channels"] = 128
    path = tmp_path / "capg.pt"
    torch.save(payload, path)
    from modeling.modules.CAPG.acquisition_head import load_acquisition_checkpoint
    with pytest.raises(ValueError, match="feature_channels"):
        load_acquisition_checkpoint(
            path, backbone_sha256="backbone", lean_source_revision="revision",
            device="cpu",
        )
