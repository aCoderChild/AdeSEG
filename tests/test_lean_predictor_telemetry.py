import sys
from collections import deque
from pathlib import Path

import pytest
import torch


SAM2_ROOT = Path(__file__).resolve().parents[1] / "external/Lean-SAM2"
if str(SAM2_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM2_ROOT))

from sam2.sam2_video_predictor_topk_insurance import SAM2VideoPredictor
from sam2.modeling.sam2_base import SAM2Base
from sam2.sam2_video_predictor_swr_wrapper import SAM2VideoPredictorWithSWR
from sam2.modeling.cross_frame_merge import (
    cfm_collect_contiguous_recent_non_cond,
    cfm_on_frame_write,
)
from modeling.modules.CAPG.prompt_generation import apply_capg_prompt


def test_topk_compact_output_preserves_decoder_quality_signals():
    predictor = SAM2VideoPredictor.__new__(SAM2VideoPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.fill_hole_area = 0
    predictor._get_image_feature = lambda state, frame_idx, batch_size: (
        None, None, None, None, None
    )
    predictor.track_step = lambda **kwargs: {
        "maskmem_features": None,
        "pred_masks": torch.zeros(1, 1, 2, 2),
        "obj_ptr": torch.zeros(1, 1),
        "object_score_logits": torch.tensor([[2.0]]),
        "predicted_iou": torch.tensor([0.75]),
    }
    predictor._get_maskmem_pos_enc = lambda state, output: None

    compact, _ = predictor._run_single_frame_inference(
        inference_state={"storage_device": "cpu", "num_frames": 1},
        obj_idx=0,
        output_dict={},
        frame_idx=0,
        batch_size=1,
        is_init_cond_frame=True,
        point_inputs=None,
        mask_inputs=None,
        reverse=False,
        run_mem_encoder=False,
    )

    assert compact["predicted_iou"] == 0.75
    assert abs(
        compact["object_presence"] - float(torch.sigmoid(torch.tensor(2.0)))
    ) < 1e-7


def test_topk_compact_output_preserves_cafe_rejection():
    predictor = SAM2VideoPredictor.__new__(SAM2VideoPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.fill_hole_area = 0
    predictor._get_image_feature = lambda state, frame_idx, batch_size: (
        None, None, None, None, None
    )
    predictor.track_step = lambda **kwargs: {
        "maskmem_features": None,
        "pred_masks": torch.zeros(1, 1, 2, 2),
        "obj_ptr": None,
        "object_score_logits": torch.tensor([[2.0]]),
        "predicted_iou": torch.tensor([0.75]),
        "cafe_memory_rejected": True,
    }
    predictor._get_maskmem_pos_enc = lambda state, output: None

    compact, _ = predictor._run_single_frame_inference(
        inference_state={"storage_device": "cpu", "num_frames": 1},
        obj_idx=0,
        output_dict={},
        frame_idx=0,
        batch_size=1,
        is_init_cond_frame=False,
        point_inputs=None,
        mask_inputs=None,
        reverse=False,
        run_mem_encoder=False,
    )

    assert compact["cafe_memory_rejected"] is True


def _memory_test_base():
    model = SAM2Base.__new__(SAM2Base)
    torch.nn.Module.__init__(model)
    model.register_parameter(
        "_test_parameter", torch.nn.Parameter(torch.empty(0), requires_grad=False)
    )
    model.enable_cross_frame_merge = False
    model._memory_bank_log = lambda message: None
    model._insurance_debug_emit = lambda event, payload: None
    model._anchor_debug_lookup_obj_id = lambda state, obj_idx: None
    model.insurance_debug = False
    model.insurance_debug_log_every = 0
    model.insurance_debug_dump_jsonl = None
    model._insurance_debug_dump_failed = False
    return model


@pytest.mark.parametrize("mode,decoded_anchor", [
    ("box_only", True), ("box_free", True),
    ("box_only", False), ("mask", False),
])
def test_foreground_anchor_uses_the_conditioning_mask(mode, decoded_anchor):
    predictor = SAM2VideoPredictor.__new__(SAM2VideoPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.image_size = 2
    predictor.non_overlap_masks = False
    predictor.clear_non_cond_mem_around_input = False
    predictor.enable_cross_frame_merge = False
    predictor.anchor_from_decoded_mask = decoded_anchor
    predictor.anchor_ratio = 1.0
    predictor.anchor_min_tokens = 1
    predictor.anchor_max_tokens = 4
    predictor._anchor_debug_emit = lambda *args, **kwargs: None
    logits = torch.tensor([[[[0.0, -0.5], [0.2, -0.1]]]])
    memory = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    predictor._run_single_frame_inference = lambda **kwargs: (
        {"pred_masks": logits, "maskmem_features": None, "object_score_logits": None},
        logits,
    )
    predictor._run_memory_encoder = lambda **kwargs: (memory, [torch.zeros_like(memory)])
    state = {
        "device": torch.device("cpu"),
        "storage_device": torch.device("cpu"),
        "video_height": 2,
        "video_width": 2,
        "obj_id_to_idx": {},
        "obj_idx_to_id": {},
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "frames_tracked_per_obj": {},
    }
    if mode == "mask":
        predictor.add_new_mask(state, 3, 1, torch.tensor([[1, 0], [0, 0]]))
    else:
        apply_capg_prompt(predictor, state, 3, 1, {
            "mode": mode,
            "point_coords": [] if mode == "box_only" else [[0.0, 1.0]],
            "point_labels": [] if mode == "box_only" else [1],
            "box_xyxy": None if mode == "box_free" else [0.0, 0.0, 2.0, 2.0],
        })
        assert not state["mask_inputs_per_obj"][0]
    predictor.propagate_in_video_preflight(state)
    output = state["output_dict_per_obj"][0]
    cond = output["cond_frame_outputs"][3]
    output["anchor_mgr"] = {"enabled": True}
    output["non_cond_frame_outputs"][4] = {"anchor_similarity_cache": torch.ones(4)}
    predictor._maybe_init_anchor_from_prompt(
        output, [(cond, 0, 4, True)], torch.ones(4), state, 0,
    )

    anchor = output["anchor_mgr"]
    if mode == "mask" or decoded_anchor:
        expected_idx = 0 if mode == "mask" else 2
        assert anchor["initialized"]
        assert anchor["prompt_frame_idx"] == 3
        assert anchor["mask_source"] == (
            "explicit_mask" if mode == "mask" else "decoded_conditioning_mask"
        )
        assert anchor["anchor_token_idx_in_prompt"].tolist() == [expected_idx]
        torch.testing.assert_close(anchor["anchor_tokens"], memory.flatten(2)[0, :, expected_idx][None])
    else:
        assert not anchor["enabled"]
        assert anchor["disabled_reason"] == "no_conditioning_foreground"

    predictor.clear_all_prompts_in_frame(state, 3, 1, need_output=False)
    assert "anchor_mgr" not in output
    assert "anchor_similarity_cache" not in output["non_cond_frame_outputs"][4]


@pytest.mark.parametrize("bad_logit", [-1.0, float("inf"), float("nan")])
def test_decoded_foreground_anchor_skips_invalid_or_background_masks(bad_logit):
    model = _memory_test_base()
    model.anchor_from_decoded_mask = True
    state = {"point_inputs_per_obj": {0: {3: None, 4: None}}}
    unprompted_mask = torch.ones(1, 1, 2, 2)
    bad_mask = torch.full_like(unprompted_mask, bad_logit)
    output = {3: {"pred_masks": bad_mask}, 5: {"pred_masks": unprompted_mask}}
    assert model._find_anchor_init_mask(state, 0, output) == (None, None, 0, None)

    output[4] = {"pred_masks": unprompted_mask}
    frame, mask, area, source = model._find_anchor_init_mask(state, 0, output)
    assert (frame, area, source) == (4, 4, "decoded_conditioning_mask")
    assert mask.all()


def test_lean_memory_pruning_and_insurance_use_token_sequences():
    model = _memory_test_base()
    model.enable_insurance_bank = True
    model.insurance_occl_thr = 0.7
    model.insurance_max_frames = 3

    features = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    positions = torch.ones_like(features)
    previous = {
        "maskmem_features": features,
        "maskmem_pos_enc": [positions],
        "pending_keep_idx": torch.tensor([0, 3]),
        "smr_state": "pending",
    }
    model._materialize_memory_entry(previous, torch.device("cpu"))

    assert previous["smr_state"] == "pruned"
    assert previous["maskmem_features_seq"].shape == (2, 1, 2)
    assert previous["maskmem_pos_seq"].shape == (2, 1, 2)
    assert previous["maskmem_features"] is None

    state = {"insurance_mem_bank": {}, "storage_device": torch.device("cpu")}
    previous.update({"occlusion_score": 0.9, "frame_idx": 4})
    for frame_idx in range(5):
        previous["frame_idx"] = frame_idx
        model._try_push_insurance_memory(previous, state, obj_idx=0)

    bank = state["insurance_mem_bank"][0]
    assert isinstance(bank, deque)
    assert len(bank) == 3
    assert all(item["mem_seq"].shape[0] == 2 for item in bank)


def test_rejected_frame_is_not_added_to_insurance_or_cfm_recent_window():
    model = _memory_test_base()
    model.enable_insurance_bank = True
    model.insurance_occl_thr = 0.7
    model.insurance_max_frames = 3
    rejected = {
        "frame_idx": 1,
        "cafe_memory_rejected": True,
        "occlusion_score": 0.95,
        "maskmem_features_seq": torch.ones(2, 1, 2),
        "maskmem_pos_seq": torch.zeros(2, 1, 2),
    }
    state = {"insurance_mem_bank": {}, "storage_device": torch.device("cpu")}
    model._try_push_insurance_memory(rejected, state, obj_idx=0)
    assert state["insurance_mem_bank"] == {}

    output_dict = {
        "non_cond_frame_outputs": {
            0: {"frame_idx": 0},
            1: rejected,
        }
    }
    assert cfm_collect_contiguous_recent_non_cond(
        output_dict, frame_idx=2, recent_prev_count=2
    ) == []

    model.enable_cross_frame_merge = True
    cfm_on_frame_write(model, output_dict, rejected, frame_idx=1, is_cond=False)
    assert output_dict.get("cfm_state") is None


def test_lean_ema_history_updates_from_displaced_memory():
    model = _memory_test_base()
    model.enable_ema_history_bank = True
    model.ema_history_bank_mode = "global_broadcast"
    model.ema_history_decay = 0.7
    model.ema_history_soft_gate = False
    model.ema_history_area_gate = False
    model.ema_history_debug = False
    model._ema_history_debug_emit = lambda payload: None
    model.reset_module_timing_stats()
    previous = {
        "frame_idx": 0,
        "maskmem_features_seq": torch.ones(2, 1, 2),
        "maskmem_pos_seq": torch.zeros(2, 1, 2),
    }
    outputs = {"non_cond_frame_outputs": {0: previous}}

    model.ema_history_on_frame_write(outputs, {}, frame_idx=1)

    history = outputs["ema_history_state"]
    assert history["update_count"] == 1
    assert history["token"].shape == (1, 1, 2)


def test_read_time_ema_keeps_tentative_recovery_only_for_next_frame():
    model = _memory_test_base().eval()
    model.enable_ema_history_bank = True
    model.ema_history_bank_mode = "fuse_into_latest_old_tail"
    model.ema_history_soft_gate = False
    model.ema_history_resident_prune = True
    model.enable_insurance_bank = False
    model.hidden_dim = model.mem_dim = 2
    model.num_maskmem = 4
    model.max_cond_frames_in_attn = 1
    model.memory_temporal_stride_for_eval = 1
    model.maskmem_tpos_enc = torch.zeros(4, 1, 1, 2)
    model.use_obj_ptrs_in_encoder = True
    model.max_obj_ptrs_in_encoder = 4
    model.only_obj_ptrs_in_the_past_for_eval = True
    model.use_signed_tpos_enc_to_obj_ptrs = True
    model.add_tpos_enc_to_obj_ptrs = False
    model.reset_module_timing_stats()

    def entry(frame_idx):
        return {
            "frame_idx": frame_idx,
            "maskmem_features_seq": torch.full((1, 1, 2), float(frame_idx)),
            "maskmem_pos_seq": torch.zeros(1, 1, 2),
            "obj_ptr": torch.full((1, 2), float(10 + frame_idx)),
        }

    observed_tokens = []

    def attention(curr, memory, **kwargs):
        observed_tokens.append(memory[:, 0, 0].tolist())
        return curr[-1], None

    model.memory_attention = attention
    tentative = {**entry(2), "cafe_recovery_admitted": True}
    outputs = {
        "cond_frame_outputs": {0: entry(0)},
        "non_cond_frame_outputs": {1: entry(1), 2: tentative},
    }
    vision = [torch.zeros(1, 1, 2)]
    model._prepare_memory_conditioned_features(
        3, False, vision, vision, [(1, 1)], outputs, num_frames=5
    )
    assert outputs["ema_history_state"]["last_absorbed_frame_idx"] == 1
    assert 2.0 in observed_tokens[-1]  # spatial token from frame 2
    assert 12.0 in observed_tokens[-1]  # object pointer from frame 2

    outputs["non_cond_frame_outputs"][3] = entry(3)
    model._prepare_memory_conditioned_features(
        4, False, vision, vision, [(1, 1)], outputs, num_frames=5
    )
    assert outputs["ema_history_state"]["last_absorbed_frame_idx"] == 1
    assert 2.0 not in observed_tokens[-1]
    assert 12.0 not in observed_tokens[-1]
    assert 2 not in outputs["non_cond_frame_outputs"]


def test_tarr_anchor_rescue_returns_matching_windows():
    predictor = SAM2VideoPredictorWithSWR.__new__(SAM2VideoPredictorWithSWR)
    predictor.swr_anchor_rescue_enable = True
    predictor.swr_anchor_rescue_only_when_risky = False
    predictor.swr_full_fallback_area_change_thr = 0.0
    predictor.swr_anchor_rescue_wb_theta = 0.5
    predictor.swr_anchor_rescue_max_win = 0
    predictor.tarr_delay = False
    predictor._swr_anchor_affinity_pending = [
        {
            "affinity": torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
            "hw": (2, 2),
            "source_frame_idx": 0,
            "reverse": False,
        }
    ]
    predictor._swr_current_context = {"frame_idx": 1, "reverse": False}
    predictor.swr_selector = type("Selector", (), {"window_size": 2})()

    selected = predictor._compute_anchor_rescue_windows(
        (4, 4), torch.device("cpu"), low_conf=False, mask_empty=False, mask_area_rel_change=None
    )

    assert selected.tolist() == [0]
    assert predictor._swr_anchor_affinity_pending == []
