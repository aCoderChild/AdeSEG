from pathlib import Path

import torch
from PIL import Image
import numpy as np
import pytest
from types import SimpleNamespace

from datasets.video import ManifestFrame
from modeling.backbones._external_sam2 import external_sam2
from modeling.inference.fgpi_recovery import FGPIRecovery
from modeling.modules.fgpi.acquisition_head import CandidateQualityGate

with external_sam2(Path("external/Lean-SAM2")):
    from sam2.modeling.sam2_base import SAM2Base


class _Predictor:
    directly_add_no_mem_embed = True
    training = False
    num_maskmem = 7
    track_step = SAM2Base.track_step
    _encode_memory_in_output = SAM2Base._encode_memory_in_output

    def __init__(self):
        self.mem_info = {"mask_region": [], "obj_scores": []}
        self.encoder_inputs = []

    def _maybe_dilate_swr_mask(self, mask):
        return mask.detach() > 0

    def _track_step(self, index, _cond, _features, _position, _sizes, points,
                    mask_inputs, entries, *_args):
        if index == 1:
            low, pointer, presence = _logits(-1), torch.tensor([2.]), torch.tensor([3.])
        else:
            prior = entries[index - 1]
            low, pointer, presence = (prior["maskmem_features"].float(),
                                      prior["obj_ptr"], prior["object_score_logits"])
        self.mem_info["mask_region"].append(low > 0)
        self.mem_info["obj_scores"].append(presence.detach())
        return {"mask_inputs": mask_inputs}, (None, None, None, low, low, pointer, presence), None, None

    def _encode_new_memory(self, **kwargs):
        self.encoder_inputs.append(kwargs)
        low = kwargs["pred_masks_high_res"]
        return low.to(torch.bfloat16), [torch.ones_like(low)]


def _logits(value):
    return torch.full((1, 1, 2, 2), float(value))


def test_accepted_memory_correction_is_emitted_and_encoded():
    predictor = _Predictor()
    recovery = FGPIRecovery(
        predictor, None,
        CandidateQualityGate(threshold=0.1, positives=1, negatives=1),
        mode="memory",
    )
    replacement = (
        _logits(4), _logits(4), torch.tensor([5.]), torch.tensor([6.]), _logits(4)
    )
    recovery._recover = lambda _state, index, *_args: replacement if index == 1 else None
    state = {"cached_features": {}}
    frames = [ManifestFrame("synthetic", i, Path(f"{i}.jpg"), None) for i in range(3)]
    entries = {0: {"maskmem_features": _logits(7).to(torch.bfloat16),
                   "obj_ptr": torch.tensor([8.]),
                   "object_score_logits": torch.tensor([9.])}}
    outputs = []
    context = recovery.route(state, frames, first_propagation=1, available_source=0)
    with context:
        for index in (1, 2):
            state["cached_features"] = {index: (None, {})}
            output = predictor.track_step(index, False, [], [], [], None, None,
                                          entries, 3)
            entries[index] = output
            outputs.append(recovery.output_logits(index, output["pred_masks"]))

    assert outputs[0].min().item() == 4
    assert outputs[1].min().item() == 4
    assert entries[1]["obj_ptr"].item() == 5
    assert entries[2]["obj_ptr"].item() == 5
    assert predictor.encoder_inputs[0]["object_score_logits"].item() == 6
    assert predictor.mem_info["obj_scores"][0].item() == 6
    assert entries[0]["maskmem_features"].min().item() == 7
    assert entries[0]["obj_ptr"].item() == 8


def test_frame_only_replacement_updates_continuity_reference():
    predictor = _Predictor()
    recovery = FGPIRecovery(
        predictor, None,
        CandidateQualityGate(threshold=0.1, positives=1, negatives=1),
        mode="frame_only",
    )
    replacement = _logits(2)
    recovery.frame_only_output = (3, replacement)
    emitted = recovery.output_logits(3, _logits(-2))
    assert torch.equal(emitted, replacement)
    assert recovery.previous_mask.all()


def test_empty_native_mask_can_reactivate_from_previous_emitted_track(monkeypatch, tmp_path):
    predictor = _Predictor()
    predictor.image_size = 2
    predictor.no_mem_embed = torch.zeros(1)
    predictor.num_feature_levels = 1
    predictor._use_multimask = lambda *_: False
    predictor._get_orig_video_res_output = lambda _state, logits: (logits, logits)
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (2, 2)).save(path)
    recovery = FGPIRecovery(
        predictor, SimpleNamespace(in_channels=1, feature_grid="middle",
                                   quality_logit=lambda _: torch.tensor(3.0)),
        CandidateQualityGate(threshold=0.1, positives=1, negatives=1),
        mode="memory",
    )
    recovery.previous_mask = np.ones((2, 2), dtype=bool)
    old = _logits(-2)
    recovery.decode = lambda *args, **kwargs: (
        None, None, torch.tensor([0.8]), _logits(4), _logits(4),
        torch.tensor([5.]), torch.tensor([6.])
    )
    monkeypatch.setattr("modeling.inference.fgpi_recovery.early_image_feature",
                        lambda *_args, **_kwargs: old)
    monkeypatch.setattr("modeling.inference.fgpi_recovery.learned_candidate",
                        lambda *_args, **_kwargs: (
                            {"point_coords": [[0, 0], [1, 1]], "point_labels": [1, 0]}, {}, None))
    result = recovery._recover(
        {"video_height": 2, "video_width": 2}, 1,
        ManifestFrame("synthetic", 1, path, None), {"backbone_fpn": [old]},
        {"pred_masks": old, "pred_masks_high_res": old},
    )
    assert result is not None
    assert recovery.events[-1]["reason"] == "reactivated_track_confirmed"


@pytest.mark.parametrize("old_values, expected_weight", [
    ([-1., 2., 2., 2.], 0.5),
    ([-1., -1., -3., 1.], 0.5),   # No native/candidate overlap, but the blend is localized.
    ([-9., -1., -3., 1.], 1.0),   # The blend would lose positive-point support.
    ([-1., -1., 8., 8.], 1.0),    # The blend would retain too much unrelated foreground.
])
def test_blend_preserves_points_and_candidate_identity(tmp_path, monkeypatch, old_values,
                                                       expected_weight):
    predictor = _Predictor()
    predictor.image_size = 2
    predictor.no_mem_embed = torch.zeros(1)
    predictor.num_feature_levels = 1
    predictor._use_multimask = lambda *_: False
    predictor._get_orig_video_res_output = lambda _state, logits: (logits, logits)
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (2, 2)).save(path)
    recovery = FGPIRecovery(
        predictor, SimpleNamespace(in_channels=1, feature_grid="middle",
                                   quality_logit=lambda _: torch.tensor(3.0)),
        CandidateQualityGate(threshold=0.1, positives=1, negatives=1),
        mode="blend",
    )
    old = torch.tensor(old_values).reshape(1, 1, 2, 2)
    proposed = torch.tensor([4., -4., -4., -4.]).reshape_as(old)
    recovery.previous_mask = proposed[0, 0].numpy() > 0
    recovery.decode = lambda *args, **kwargs: (
        None, None, torch.tensor([0.8]), proposed, proposed,
        torch.tensor([5.]), torch.tensor([6.])
    )
    monkeypatch.setattr("modeling.inference.fgpi_recovery.early_image_feature",
                        lambda *_args, **_kwargs: old)
    monkeypatch.setattr("modeling.inference.fgpi_recovery.learned_candidate",
                        lambda *_args, **_kwargs: (
                            {"point_coords": [[0, 0], [1, 1]], "point_labels": [1, 0]}, {}, None))
    low, high, pointer, presence, source = recovery._recover(
        {"video_height": 2, "video_width": 2}, 1,
        ManifestFrame("synthetic", 1, path, None), {"backbone_fpn": [old]},
        {"pred_masks": old, "pred_masks_high_res": old},
    )
    event = recovery.events[-1]
    assert event["propagated_candidate_iou"] == 0
    assert event["correction_weight"] == expected_weight
    assert event["blend_applied"] is (expected_weight < 1)
    assert torch.equal(low, torch.lerp(old, proposed, expected_weight))
    assert torch.equal(high, low)
    assert torch.equal(source, low)
    assert pointer.item() == 5
    assert presence.item() == 6
