"""Shared Lean-SAM2 propagation encoder configuration."""

from contextlib import contextmanager

import torch


@contextmanager
def use_dense_propagation_encoder(predictor):
    """Force Lean's exact full encoder for every propagation image."""
    name = "_select_windows_effsam2_aligned"
    encoder = getattr(predictor, "image_encoder", None)
    if (name in vars(predictor) or not callable(getattr(predictor, name, None))
            or not callable(getattr(encoder, "bypass_train_forward", None))):
        raise RuntimeError("Dense propagation requires the pinned Lean-SAM2 window encoder")
    encoded = []

    def select_all_windows(feat_hw_stage2, device):
        total = predictor._swr_total_windows(feat_hw_stage2)
        selected = torch.arange(total, device=device, dtype=torch.long)
        predictor.mem_info.update(mask_region=[], obj_scores=[], pt_sen_region=[],
                                  sel_win_id=selected)
        # Lean forwards sel_win_ids=None to Hiera when force_full_encoder is set.
        predictor.swr_selector.last_stats = {
            "total_windows": total, "num_selected": total, "force_full_encoder": True,
        }
        encoded.append(total)
        return selected

    setattr(predictor, name, select_all_windows)
    try:
        yield encoded
    finally:
        delattr(predictor, name)
