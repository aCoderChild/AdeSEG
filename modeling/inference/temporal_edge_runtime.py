"""Route a sequence-local detail cache to Lean-SAM2's native decoder."""

from contextlib import contextmanager
import inspect


@contextmanager
def route_temporal_edge_memory(predictor, adapter, *, training=False, identity_control=False):
    if predictor.training or (training and any(p.requires_grad for p in predictor.parameters())):
        raise ValueError("Temporal edge memory requires a frozen evaluation backbone")
    if not training and (adapter.training or not (
            adapter.is_identity_initialized() if identity_control
            else adapter._trained_checkpoint_loaded)):
        raise ValueError("Temporal edge inference requires trained weights or a zero control")
    names = ("track_step", "_forward_sam_heads")
    if any(name in vars(predictor) for name in names):
        raise RuntimeError("Conflicting tracking or decoder hooks")
    track, decode = (getattr(predictor, name) for name in names)
    track_signature = inspect.signature(track)
    previous = None
    active = None

    def forward(backbone_features, point_inputs=None, mask_inputs=None,
                high_res_features=None, multimask_output=False):
        if active is not None:
            active["skips"] = high_res_features
            if previous is not None:
                high_res_features = [
                    adapter(high_res_features, active["key"], previous), high_res_features[1]]
        return decode(backbone_features=backbone_features, point_inputs=point_inputs,
                      mask_inputs=mask_inputs, high_res_features=high_res_features,
                      multimask_output=multimask_output)

    def step(*args, **kwargs):
        nonlocal active, previous
        bound = track_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        if arguments["track_in_reverse"]:
            raise ValueError("Temporal edge memory expects forward propagation")
        if arguments["is_init_cond_frame"] or arguments["mask_inputs"] is not None:
            previous = None
            return track(*args, **kwargs)
        if (arguments["point_inputs"] is not None or not arguments["run_mem_encoder"]):
            return track(*args, **kwargs)
        features = arguments["current_vision_feats"][-1]
        size = arguments["feat_sizes"][-1]
        key = features.permute(1, 2, 0).reshape(features.shape[1], features.shape[2], *size)
        active = {"key": key}
        try:
            output = track(*args, **kwargs)
            shallow, middle = active["skips"]
            previous = tuple(tensor.detach() for tensor in (
                shallow, middle, key, output["pred_masks"].detach().float().sigmoid()))
            return output
        finally:
            active = None

    predictor.track_step = step
    predictor._forward_sam_heads = forward
    try:
        yield
    finally:
        del predictor.track_step
        del predictor._forward_sam_heads
