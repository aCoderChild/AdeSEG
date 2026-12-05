import pytest
import torch

from modeling.inference.prompt_anchor_runtime import route_prompt_mask_anchor


class Predictor:
    def _find_anchor_init_prompt_frame(self, state, obj_idx):
        return state.get("lookup", {}).get(
            obj_idx, (None, None, False, 0, "no_mask_prompt_for_object"))


def test_prompt_mask_seeds_native_anchor_lookup_and_cleans_up():
    predictor = Predictor()
    mask = torch.zeros(4, 5, dtype=torch.bool)
    mask[1:3, 2:4] = True
    state = {"obj_id_to_idx": {1: 0}}
    original = predictor._find_anchor_init_prompt_frame
    with route_prompt_mask_anchor(predictor, state=state, prompt_frame=7, prompt_mask=mask):
        frame, returned, available, area, reason = (
            predictor._find_anchor_init_prompt_frame(state, 0))
        assert frame == 7
        assert torch.equal(returned, mask)
        assert available is True
        assert area == 4
        assert reason is None
        assert predictor._find_anchor_init_prompt_frame(dict(state), 0) == original(state, 0)
        assert predictor._find_anchor_init_prompt_frame(state, 1) == original(state, 1)
        native_result = (2, mask, True, 4, None)
        state["lookup"] = {0: native_result}
        assert predictor._find_anchor_init_prompt_frame(state, 0) is native_result
    assert predictor._find_anchor_init_prompt_frame.__func__ is original.__func__
    assert "_find_anchor_init_prompt_frame" not in vars(predictor)


def test_prompt_mask_anchor_rejects_empty_mask():
    with pytest.raises(ValueError, match="target pixels"):
        with route_prompt_mask_anchor(
            Predictor(), state={"obj_id_to_idx": {1: 0}}, prompt_frame=0,
            prompt_mask=torch.zeros(2, 2, dtype=torch.bool),
        ):
            pytest.fail("Accepted an empty automatic mask")
