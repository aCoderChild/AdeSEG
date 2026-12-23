"""Apply CAFE's multiscale feature update to a Lean-SAM2 predictor."""
from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from contextlib import contextmanager
from types import MethodType

import torch

from .cmsa import CAFE_HISTORY_POLICY, LeanCMSAReader


CAFE_QUALITY_THRESHOLD = 0.5
CAFE_RECOVERY_MIN_IOU = 0.4
CAFE_RECOVERY_MIN_PRESENCE = 0.8
# Temporal admission is intentionally conservative. A propagated frame can be
# rejected when decoder quality or object presence is unavailable, its mask is
# empty, or its geometry makes an implausible jump from the last reliable mask.
CAFE_MIN_AREA_RATIO = 0.25
CAFE_MAX_AREA_RATIO = 2.5
CAFE_MIN_TEMPORAL_IOU = 0.4


def _as_bchw(features, sizes, reader):
    if not isinstance(features, (tuple, list)) or len(features) != 3:
        raise ValueError("CAFE requires three Lean-SAM2 FPN levels")
    if not isinstance(sizes, (tuple, list)) or len(sizes) != 3:
        raise ValueError("CAFE requires three FPN spatial sizes")
    result = []
    batch_size = None
    device = None
    dtype = None
    for level, (tokens, size, channels) in enumerate(
        zip(features, sizes, reader.channels)
    ):
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in size)
            or any(value <= 0 for value in size)
        ):
            raise ValueError(f"Invalid FPN size at x{level}: {size!r}")
        height, width = size
        if (
            not isinstance(tokens, torch.Tensor)
            or tokens.ndim != 3
            or tokens.shape[0] != height * width
            or tokens.shape[2] != channels
        ):
            shape = tuple(tokens.shape) if isinstance(tokens, torch.Tensor) else type(tokens)
            raise ValueError(f"Invalid Lean FPN shape at x{level}: {shape}")
        if not torch.is_floating_point(tokens):
            raise TypeError(f"CAFE Lean FPN x{level} must be floating point")
        if device is None:
            device, dtype = tokens.device, tokens.dtype
        elif tokens.device != device or tokens.dtype != dtype:
            raise ValueError(
                "CAFE FPN levels must share device and dtype: "
                f"expected {device}/{dtype}, got x{level}={tokens.device}/{tokens.dtype}"
            )
        if batch_size is None:
            batch_size = tokens.shape[1]
        elif tokens.shape[1] != batch_size:
            raise ValueError(
                "CAFE FPN levels must share a batch size: "
                f"x0={batch_size}, x{level}={tokens.shape[1]}"
            )
        result.append(
            tokens.permute(1, 2, 0).reshape(
                tokens.shape[1], channels, height, width
            )
        )
    return result


def _as_tokens(features, reference):
    if len(features) != 3 or any(value.ndim != 4 for value in features):
        raise ValueError("CAFE reader must return three BCHW levels")
    converted = []
    for level, (value, native) in enumerate(zip(features, reference)):
        if not torch.is_floating_point(value):
            raise TypeError(f"CAFE reader returned a non-floating x{level}")
        if value.device != native.device or value.dtype != native.dtype:
            raise RuntimeError(
                f"CAFE changed the device/dtype contract at x{level}: "
                f"got {value.device}/{value.dtype}, "
                f"expected {native.device}/{native.dtype}"
            )
        if (
            value.shape[0] != native.shape[1]
            or value.shape[1] != native.shape[2]
            or value.shape[-2] * value.shape[-1] != native.shape[0]
        ):
            raise RuntimeError(f"CAFE changed the batch/channel contract at x{level}")
        converted.append(value.flatten(2).permute(2, 0, 1))
    return converted


@contextmanager
def apply_cafe_to_predictor(
    predictor,
    reader: LeanCMSAReader,
    *,
    training=False,
    detach_history=None,
    telemetry=None,
    native_memory_slots=None,
    update_enabled=True,
    update_scale=None,
    temporal_sanity=None,
    manage_memory=True,
):
    """Temporarily apply CAFE enrichment to a Lean-SAM2 predictor.

    With ``manage_memory=False``, CAFE only enriches Lean-SAM2's FPN features.
    The native decoder, memory encoder, memory slots, and memory-attention bank
    keep their normal behavior. CMSA receives the conditioned frame and the
    latest enriched frame as its two causal references. The older admission
    policy remains available with ``manage_memory=True`` for compatibility, but
    it is not part of the CAFE enrichment ablation.
    """
    if not isinstance(reader, LeanCMSAReader):
        raise TypeError("reader must be a LeanCMSAReader")
    if type(training) is not bool:
        raise TypeError("training must be a boolean")
    if detach_history is not None and type(detach_history) is not bool:
        raise TypeError("detach_history must be a boolean or None")
    if telemetry is not None and not isinstance(telemetry, list):
        raise TypeError("telemetry must be a list or None")
    if native_memory_slots is not None and (
        type(native_memory_slots) is not int or native_memory_slots < 0
    ):
        raise ValueError("native_memory_slots must be a non-negative integer or None")
    if type(update_enabled) is not bool:
        raise TypeError("update_enabled must be a boolean")
    if type(manage_memory) is not bool:
        raise TypeError("manage_memory must be a boolean")
    if temporal_sanity is not None and type(temporal_sanity) is not bool:
        raise TypeError("temporal_sanity must be a boolean or None")
    if update_scale is None:
        update_scale = reader.update_scale
    elif isinstance(update_scale, bool) or not isinstance(update_scale, (int, float)):
        raise TypeError("update_scale must be a finite non-negative number")
    else:
        update_scale = float(update_scale)
        if not math.isfinite(update_scale) or update_scale < 0:
            raise ValueError("update_scale must be a finite non-negative number")
        if not math.isclose(update_scale, reader.update_scale, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "CAFE runtime update scale does not match the reader contract: "
                f"requested={update_scale}, reader={reader.update_scale}"
            )
    if getattr(predictor, "training", False):
        raise ValueError("CAFE requires an evaluation-mode predictor")
    if training:
        if not reader.training:
            raise ValueError("CAFE training requires a train-mode reader")
        if any(parameter.requires_grad for parameter in reader.attention_parameters):
            raise ValueError("CAFE training requires frozen attention weights")
    elif reader.training:
        raise ValueError("CAFE inference requires an eval-mode reader")
    if detach_history is None:
        detach_history = not training
    if temporal_sanity is None:
        temporal_sanity = True

    track = getattr(predictor, "track_step", None)
    if not callable(track):
        raise TypeError("Predictor does not expose track_step")
    encode_name = "_encode_memory_in_output"
    encode = getattr(predictor, encode_name, None)
    if not callable(encode):
        encode_name = "_encode_new_memory"
        encode = getattr(predictor, encode_name, None)
    if not callable(encode):
        raise TypeError("Predictor does not expose a Lean memory encoder")
    if "track_step" in vars(predictor) or encode_name in vars(predictor):
        raise RuntimeError("Predictor already has a runtime hook installed")

    track_signature = inspect.signature(track)
    encode_signature = inspect.signature(encode)
    run_memory_encoder = getattr(predictor, "_run_memory_encoder", None)
    run_memory_encoder_signature = (
        inspect.signature(run_memory_encoder)
        if callable(run_memory_encoder) else None
    )
    new_memory_encoder = getattr(predictor, "_encode_new_memory", None)
    new_memory_encoder_signature = (
        inspect.signature(new_memory_encoder)
        if callable(new_memory_encoder) else None
    )
    propagate = getattr(predictor, "propagate_in_video", None)
    raw_propagate = None
    if training and callable(propagate):
        propagate_descriptor = getattr(type(predictor), "propagate_in_video", None)
        if propagate_descriptor is not None:
            raw_propagate = inspect.unwrap(propagate_descriptor)
    # Keep a stable conditioning anchor and the latest reliable propagated
    # frame. This gives CMSA a long-lived appearance reference plus local
    # temporal context without maintaining a second rolling history bank.
    conditioned_features = None
    conditioned_frame = None
    latest_features = None
    latest_frame = None
    latest_is_tentative = False
    last_reliable_frame = None
    last_reliable_mask = None
    consecutive_memory_rejections = 0
    # Delayed memory encoding is keyed by frame for the single-object polyp
    # tracking path used by this adapter.
    memory_features_by_frame = {}
    # A low-quality frame can be presented to the native memory encoder later
    # by ``propagate_in_video_preflight``. Keep an explicit skip set so the
    # delayed call cannot accidentally write that frame into Lean-SAM2's
    # native memory bank.
    skip_memory_frames = set()
    # Frames removed by a prompt rewind may still be visited by the predictor's
    # preflight pass. Remember them so that pass cannot fall back to the native
    # features and recreate a stale memory entry.
    discarded_memory_frames = set()
    skip_all_memory_encoding = native_memory_slots == 0
    seen_object_index = None
    active = {"features": None}
    previous_num_maskmem = None
    if hasattr(predictor, "num_maskmem") and native_memory_slots is not None:
        previous_num_maskmem = predictor.num_maskmem
        predictor.num_maskmem = min(int(previous_num_maskmem), native_memory_slots)

    def wrapped_track(self, *args, **kwargs):
        bound = track_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        frame = bound.arguments.get("frame_idx")
        if frame is None:
            raise ValueError("track_step must provide frame_idx")
        if bound.arguments.get("track_in_reverse", False):
            raise ValueError("CAFE routing only supports forward tracking")
        is_conditioning = bool(bound.arguments.get("is_init_cond_frame", False))
        has_prompt = (
            is_conditioning
            or bound.arguments.get("point_inputs") is not None
            or bound.arguments.get("mask_inputs") is not None
        )
        object_index = bound.arguments.get("obj_idx")
        nonlocal seen_object_index
        if object_index is not None:
            if seen_object_index is None:
                seen_object_index = object_index
            elif object_index != seen_object_index:
                raise ValueError(
                    "CAFE supports one tracked object per inference state"
                )
        # A prompt starts a new CAFE conditioning anchor. Native Lean-SAM2
        # memory before the prompt is retained by the predictor, while all
        # delayed writes owned by the old CAFE branch are discarded. Keeping
        # an older pending write would associate it with the new prompt after
        # a rewind.
        nonlocal conditioned_features, conditioned_frame, latest_features
        nonlocal latest_frame, latest_is_tentative, last_reliable_frame, last_reliable_mask
        nonlocal consecutive_memory_rejections
        if has_prompt:
            conditioned_features = None
            conditioned_frame = None
            latest_features = None
            latest_frame = None
            latest_is_tentative = False
            last_reliable_frame = None
            last_reliable_mask = None
            consecutive_memory_rejections = 0
            discarded_memory_frames.update(memory_features_by_frame)
            discarded_memory_frames.update(skip_memory_frames)
            memory_features_by_frame.clear()
            skip_memory_frames.clear()
            discarded_memory_frames.discard(frame)
        else:
            discarded_memory_frames.discard(frame)
        if not has_prompt and last_reliable_frame is not None and frame <= last_reliable_frame:
            raise ValueError("CAFE tracking requires increasing frame indices")

        native = bound.arguments.get("current_vision_feats")
        current = _as_bchw(native, bound.arguments.get("feat_sizes"), reader)

        if not manage_memory:
            # Pure CAFE ablation: change only the FPN features.  Lean-SAM2
            # continues to decide when and how to write its native memory.
            history = []
            if not has_prompt and conditioned_features is not None:
                history.append(conditioned_features)
                history.append(
                    latest_features
                    if latest_features is not None and latest_frame != conditioned_frame
                    else conditioned_features
                )
            history = [
                [value.to(device=current[level].device, dtype=current[level].dtype)
                 for level, value in enumerate(old)]
                for old in history
            ]
            enriched = (
                reader(current, history, update_scale=update_scale)
                if update_enabled else list(current)
            )
            for level, (value, expected) in enumerate(zip(enriched, current)):
                if value.shape != expected.shape or value.device != expected.device:
                    raise RuntimeError(f"CAFE changed FPN geometry at x{level}")
                if not torch.isfinite(value).all():
                    raise FloatingPointError("CAFE produced non-finite FPN features")
            active["features"] = _as_tokens(enriched, native)
            bound.arguments["current_vision_feats"] = active["features"]
            if not bound.arguments.get("run_mem_encoder", True):
                memory_features_by_frame[frame] = active["features"]
            try:
                result = track(*bound.args, **bound.kwargs)
                if update_enabled:
                    snapshot = (
                        [value.detach() for value in enriched]
                        if detach_history else list(enriched)
                    )
                    if has_prompt or conditioned_features is None:
                        conditioned_features = snapshot
                        conditioned_frame = frame
                    latest_features = snapshot
                    latest_frame = frame
                if telemetry is not None:
                    record = {
                        "event": "frame",
                        "frame_idx": int(frame),
                        "history_count": len(history),
                        "history_policy": CAFE_HISTORY_POLICY,
                        "conditioned_frame": conditioned_frame,
                        "latest_frame": latest_frame,
                        "history_representation": "enriched_fpn" if update_enabled else "native_fpn",
                        "update_enabled": update_enabled,
                        "update_scale": update_scale,
                        "is_conditioning": is_conditioning,
                        "has_prompt": has_prompt,
                        "memory_management": False,
                        "memory_rejected": False,
                        "history_rejected": False,
                        "memory_write": isinstance(result, Mapping) and result.get("maskmem_features") is not None,
                    }
                    if update_enabled:
                        record.update(reader.diagnostics())
                    telemetry.append(record)
                return result
            except Exception:
                memory_features_by_frame.pop(frame, None)
                raise
            finally:
                active["features"] = None

        run_mem_encoder = bool(bound.arguments.get("run_mem_encoder", True))
        # Propagation normally asks Lean-SAM2 to encode every predicted mask
        # immediately.  CAFE cannot decide whether that mask is safe for the
        # native bank until the decoder output is available, so defer native
        # memory encoding for unprompted frames.  Prompted frames keep the
        # native behavior and are always admitted as the conditioning anchor.
        defer_memory_encoding = update_enabled and not has_prompt and run_mem_encoder
        if defer_memory_encoding and "run_mem_encoder" in bound.arguments:
            bound.arguments["run_mem_encoder"] = False
        history = []
        if not has_prompt and conditioned_features is not None:
            history.append(conditioned_features)
            if latest_is_tentative and latest_frame != frame - 1:
                latest_features = None
                latest_frame = None
                latest_is_tentative = False
            if latest_features is not None and latest_frame != conditioned_frame:
                history.append(latest_features)
            else:
                # CMSA has two references. On the first propagated frame the
                # anchor is intentionally used for both reference positions.
                history.append(conditioned_features)
        history = [
            [value.to(device=current[level].device, dtype=current[level].dtype)
             for level, value in enumerate(old)]
            for old in history
        ]
        enriched = (
            reader(current, history, update_scale=update_scale)
            if update_enabled else list(current)
        )
        for level, (value, expected) in enumerate(zip(enriched, current)):
            if value.shape != expected.shape or value.device != expected.device:
                raise RuntimeError(f"CAFE changed FPN geometry at x{level}")
            if not torch.isfinite(value).all():
                raise FloatingPointError("CAFE produced non-finite FPN features")

        active["features"] = _as_tokens(enriched, native)
        bound.arguments["current_vision_feats"] = active["features"]
        if not run_mem_encoder:
            # Conditioning outputs are encoded later by
            # propagate_in_video_preflight. Preserve the enriched features so
            # that this delayed memory write does not fall back to native FPN.
            memory_features_by_frame[frame] = active["features"]
        try:
            result = track(*bound.args, **bound.kwargs)
            quality = _quality_values(result)
            # Image-coordinate geometry is meaningful between adjacent frames.
            # After an occlusion or missed admission, an older mask can be
            # spatially stale even when the object has been recovered.
            temporal_checked = (
                temporal_sanity and last_reliable_frame == frame - 1
                and last_reliable_mask is not None
            )
            temporal = _temporal_values(
                result, last_reliable_mask if temporal_checked else None
            )
            quality_known = (
                quality["predicted_iou"] is not None
                and quality["object_presence"] is not None
            )
            # A returning target can have an uncertain boundary. Only relax
            # the IoU threshold after a rejected frame and with strong presence.
            recovered = (
                update_enabled
                and consecutive_memory_rejections > 0
                and quality_known
                and CAFE_RECOVERY_MIN_IOU <= quality["predicted_iou"] < CAFE_QUALITY_THRESHOLD
                and quality["object_presence"] >= CAFE_RECOVERY_MIN_PRESENCE
                and temporal["has_foreground"] is True
            )
            # A rapid motion or scale change can make adjacent masks overlap
            # weakly even when the decoder is confident about the current
            # object. Do not discard that frame solely because of the
            # geometry check. Its strong decoder scores are the evidence used
            # to admit the new native memory entry.
            strong_temporal_recovery = (
                update_enabled
                and temporal["reasons"]
                and quality_known
                and quality["predicted_iou"] >= CAFE_QUALITY_THRESHOLD
                and quality["object_presence"] >= CAFE_RECOVERY_MIN_PRESENCE
                and temporal["has_foreground"] is True
                # A confident decoder score can tolerate a rapid motion or
                # scale change, but it should still retain a modest spatial
                # connection to the last admitted mask. This prevents a
                # full-frame false positive from entering native memory.
                and temporal["iou"] is not None
                and temporal["iou"] >= 0.3
            )
            # Prompted frames are the external initialization contract. Their
            # quality is evaluated by the caller, so a low decoder score must
            # not change the temporal CAFE ablation or discard the anchor.
            # Only unprompted propagated frames are admitted conditionally.
            memory_rejected = update_enabled and not has_prompt and (
                temporal["has_foreground"] is False
                or (bool(temporal["reasons"]) and not strong_temporal_recovery)
                or not quality_known
                or (bool(quality["reasons"]) and not recovered)
            )
            if recovered and not memory_rejected and isinstance(result, dict):
                # A tentative recovery can guide recent-frame attention, but
                # Lean-SAM2 should keep it out of longer-lived memory.
                result["cafe_recovery_admitted"] = True
            # A frame that is unsafe for Lean-SAM2 memory is also unsafe for
            # CAFE history. Keeping two admission thresholds lets a bad mask
            # continue influencing CMSA after it has been rejected by the
            # native memory bank.
            history_rejected = memory_rejected
            if defer_memory_encoding and not memory_rejected:
                # Encode only after the decoder-quality and temporal checks
                # have accepted the frame.  The original encoder method is
                # used here so its result is written into Lean-SAM2's normal
                # output payload and subsequently into its native memory bank.
                values = {
                    "current_vision_feats": active["features"],
                    "feat_sizes": bound.arguments.get("feat_sizes"),
                    "point_inputs": bound.arguments.get("point_inputs"),
                    "run_mem_encoder": True,
                    "high_res_masks": result.get("pred_masks_high_res")
                    if isinstance(result, Mapping) else None,
                    "pred_masks_high_res": result.get("pred_masks_high_res")
                    if isinstance(result, Mapping) else None,
                    "object_score_logits": result.get("object_score_logits")
                    if isinstance(result, Mapping) else None,
                    "current_out": result,
                    "is_mask_from_pts": bound.arguments.get("point_inputs") is not None,
                }
                encode_kwargs = {
                    name: values[name]
                    for name in encode_signature.parameters
                    if name in values
                }
                encoded = encode(**encode_kwargs)
                # Lean-SAM2's native memory encoder returns the tensors that
                # the caller stores in the current output.  A direct call
                # bypasses that caller, so copy the returned memory into the
                # output before the predictor compacts it for the bank.
                if encoded is not None:
                    if (
                        not isinstance(encoded, (tuple, list))
                        or len(encoded) != 2
                    ):
                        raise RuntimeError(
                            "Lean memory encoder must return "
                            "(maskmem_features, maskmem_pos_enc)"
                        )
                    result["maskmem_features"], result["maskmem_pos_enc"] = encoded
                # This frame was deferred only by CAFE and has now been
                # encoded with the enriched features. Do not leave a second
                # pending entry for the predictor's later preflight pass.
                memory_features_by_frame.pop(frame, None)
                skip_memory_frames.discard(frame)
            if memory_rejected and isinstance(result, dict):
                # The native memory encoder may already have produced these
                # fields. Clear every native token-memory representation so a
                # rejected frame cannot enter either memory path.
                for key in (
                    "maskmem_features",
                    "maskmem_pos_enc",
                    "maskmem_features_seq",
                    "maskmem_pos_seq",
                ):
                    if key in result:
                        result[key] = None
                # Lean-SAM2 also feeds object pointers to memory attention.
                # A rejected frame must not remain usable through that path.
                if "obj_ptr" in result:
                    result["obj_ptr"] = None
                result["cafe_memory_rejected"] = True
                # TARR must search all windows after a rejected prediction.
                # Its normal first-frame selection already implements this.
                # Discard only the unreliable routing hints, not its anchors.
                routing = getattr(self, "mem_info", None)
                if isinstance(routing, dict):
                    routing["sel_win_id"] = None
                    routing["mask_region"] = []
                    routing["pt_sen_region"] = []
                    routing["obj_scores"] = []
                    self._swr_prev_mask_area_ratio = None
            if memory_rejected and (defer_memory_encoding or not run_mem_encoder):
                memory_features_by_frame.pop(frame, None)
                skip_memory_frames.add(frame)

            if memory_rejected:
                consecutive_memory_rejections += 1
                # After a short failure run, stop using the stale local feature
                # as a CMSA reference. The conditioned feature remains a stable
                # appearance anchor and allows recovery without detector input.
                if consecutive_memory_rejections >= 2:
                    latest_features = None
                    latest_frame = None
                    latest_is_tentative = False
            else:
                consecutive_memory_rejections = 0

            history_cached = False
            if not history_rejected:
                snapshot = (
                    [value.detach() for value in enriched]
                    if detach_history else list(enriched)
                )
                if has_prompt or (conditioned_features is None and not recovered):
                    conditioned_features = snapshot
                    conditioned_frame = frame
                latest_features = snapshot
                latest_frame = frame
                latest_is_tentative = recovered
                if not recovered:
                    last_reliable_mask = temporal["mask"]
                    last_reliable_frame = frame
                history_cached = True

            if telemetry is not None:
                record = {
                    "event": "frame",
                    "frame_idx": int(frame),
                    "history_count": len(history),
                    "history_policy": CAFE_HISTORY_POLICY,
                    "conditioned_frame": conditioned_frame,
                    "latest_frame": latest_frame,
                    "history_representation": (
                        "enriched_fpn" if update_enabled else "native_fpn"
                    ),
                    "update_enabled": update_enabled,
                    "update_scale": update_scale,
                    "is_conditioning": is_conditioning,
                    "has_prompt": has_prompt,
                    "predicted_iou": quality["predicted_iou"],
                    "object_presence": quality["object_presence"],
                    "quality_known": quality_known,
                    "quality_reliable": quality_known and not quality["reasons"],
                    "quality_reasons": quality["reasons"],
                    "recovery_admitted": (
                        recovered or strong_temporal_recovery
                    ) and not memory_rejected,
                    "strong_temporal_recovery": strong_temporal_recovery,
                    "temporal_area_ratio": temporal["area_ratio"],
                    "temporal_iou": temporal["iou"],
                    "temporal_checked": temporal_checked,
                    "temporal_reasons": temporal["reasons"],
                    "history_cached": history_cached,
                    "memory_rejected": memory_rejected,
                    "history_rejected": history_rejected,
                    "consecutive_memory_rejections": consecutive_memory_rejections,
                    "memory_write": (
                        isinstance(result, Mapping)
                        and result.get("maskmem_features") is not None
                    ),
                    "object_pointer_admitted": (
                        isinstance(result, Mapping)
                        and result.get("obj_ptr") is not None
                    ),
                }
                if update_enabled:
                    record.update(reader.diagnostics())
                if isinstance(result, Mapping):
                    record["has_masks"] = "pred_masks_high_res" in result
                telemetry.append(record)
            return result
        except Exception:
            memory_features_by_frame.pop(frame, None)
            skip_memory_frames.discard(frame)
            discarded_memory_frames.discard(frame)
            raise
        finally:
            active["features"] = None

    def wrapped_encode(self, *args, **kwargs):
        if active["features"] is None:
            return encode(*args, **kwargs)
        bound = encode_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if "current_vision_feats" not in bound.arguments:
            raise RuntimeError("Lean memory encoder lacks current_vision_feats")
        bound.arguments["current_vision_feats"] = active["features"]
        return encode(*bound.args, **bound.kwargs)

    def wrapped_run_memory_encoder(self, *args, **kwargs):
        if run_memory_encoder is None:
            raise RuntimeError("Lean predictor does not expose _run_memory_encoder")
        bound = run_memory_encoder_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        frame = bound.arguments.get("frame_idx")
        if skip_all_memory_encoding:
            memory_features_by_frame.pop(frame, None)
            skip_memory_frames.discard(frame)
            return None, None
        if frame in discarded_memory_frames:
            discarded_memory_frames.remove(frame)
            return None, None
        if frame in skip_memory_frames:
            skip_memory_frames.remove(frame)
            memory_features_by_frame.pop(frame, None)
            return None, None
        features = memory_features_by_frame.pop(frame, None)
        if features is None:
            return run_memory_encoder(*args, **kwargs)
        previous = active["features"]
        active["features"] = features
        try:
            return run_memory_encoder(*args, **kwargs)
        finally:
            active["features"] = previous

    def wrapped_new_memory_encoder(self, *args, **kwargs):
        if new_memory_encoder is None:
            raise RuntimeError("Lean predictor does not expose _encode_new_memory")
        bound = new_memory_encoder_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if active["features"] is not None:
            if "current_vision_feats" not in bound.arguments:
                raise RuntimeError("Lean memory encoder lacks current_vision_feats")
            bound.arguments["current_vision_feats"] = active["features"]
        return new_memory_encoder(*bound.args, **bound.kwargs)

    def wrapped_propagate(self, *args, **kwargs):
        # Lean-SAM2 decorates public propagation with inference_mode. Training
        # needs the same implementation with that decorator removed.
        return raw_propagate(self, *args, **kwargs)

    try:
        predictor.track_step = MethodType(wrapped_track, predictor)
        setattr(predictor, encode_name, MethodType(wrapped_encode, predictor))
        if callable(run_memory_encoder):
            if "_run_memory_encoder" in vars(predictor):
                raise RuntimeError("Predictor already has a runtime memory hook installed")
            predictor._run_memory_encoder = MethodType(wrapped_run_memory_encoder, predictor)
        if callable(new_memory_encoder) and encode_name != "_encode_new_memory":
            if "_encode_new_memory" in vars(predictor):
                raise RuntimeError("Predictor already has a runtime memory encoder hook installed")
            predictor._encode_new_memory = MethodType(wrapped_new_memory_encoder, predictor)
        if raw_propagate is not None:
            if "propagate_in_video" in vars(predictor):
                raise RuntimeError("Predictor already has a runtime propagation hook installed")
            predictor.propagate_in_video = MethodType(wrapped_propagate, predictor)
        yield
    finally:
        if getattr(predictor.track_step, "__func__", None) is wrapped_track:
            delattr(predictor, "track_step")
        if getattr(getattr(predictor, encode_name, None), "__func__", None) is wrapped_encode:
            delattr(predictor, encode_name)
        if getattr(getattr(predictor, "_run_memory_encoder", None), "__func__", None) is wrapped_run_memory_encoder:
            delattr(predictor, "_run_memory_encoder")
        if getattr(getattr(predictor, "_encode_new_memory", None), "__func__", None) is wrapped_new_memory_encoder:
            delattr(predictor, "_encode_new_memory")
        if (
            getattr(getattr(predictor, "propagate_in_video", None), "__func__", None)
            is wrapped_propagate
        ):
            delattr(predictor, "propagate_in_video")
        if previous_num_maskmem is not None:
            predictor.num_maskmem = previous_num_maskmem


def _scalar(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        value = value.detach().float().reshape(-1)[0].item()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _quality_values(result):
    if not isinstance(result, Mapping):
        return {"predicted_iou": None, "object_presence": None, "reasons": []}
    predicted_iou = _scalar(result.get("predicted_iou"))
    object_presence = _scalar(result.get("object_presence"))
    if object_presence is None:
        logits = _scalar(result.get("object_score_logits"))
        if logits is not None:
            object_presence = float(torch.sigmoid(torch.tensor(logits)).item())
    reasons = []
    if predicted_iou is not None and predicted_iou < CAFE_QUALITY_THRESHOLD:
        reasons.append("predicted_iou_below_threshold")
    if object_presence is not None and object_presence < CAFE_QUALITY_THRESHOLD:
        reasons.append("object_presence_below_threshold")
    return {
        "predicted_iou": predicted_iou,
        "object_presence": object_presence,
        "reasons": reasons,
    }


def _temporal_values(result, previous_mask):
    """Measure a propagated mask against the last admitted mask.

    Decoder logits are used only for memory admission. Missing masks leave the
    temporal check inconclusive.
    """
    current = None
    if isinstance(result, Mapping):
        for key in ("pred_masks_high_res", "pred_masks", "mask_logits"):
            value = result.get(key)
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                current = value.detach() > 0
                break
    current_area = None
    if current is not None:
        while current.ndim > 2:
            current = current[0]
        current_area = int(current.sum().item())
    values = {
        "mask": current,
        "has_foreground": None if current_area is None else current_area > 0,
        "area_ratio": None,
        "iou": None,
        "reasons": [],
    }
    if current is None or previous_mask is None or current.shape != previous_mask.shape:
        return values
    previous_area = int(previous_mask.sum().item())
    if previous_area == 0:
        area_ratio = None if current_area == 0 else float("inf")
    else:
        area_ratio = current_area / previous_area
    union = (current | previous_mask).sum().item()
    iou = 1.0 if union == 0 else float((current & previous_mask).sum().item() / union)
    area_jump = (
        area_ratio is not None
        and (area_ratio < CAFE_MIN_AREA_RATIO or area_ratio > CAFE_MAX_AREA_RATIO)
    )
    reasons = (
        ["temporal_mask_geometry_jump"]
        if area_jump and iou < CAFE_MIN_TEMPORAL_IOU
        else []
    )
    return {**values, "area_ratio": area_ratio, "iou": iou, "reasons": reasons}


__all__ = [
    "apply_cafe_to_predictor",
    "CAFE_QUALITY_THRESHOLD",
    "CAFE_MIN_AREA_RATIO",
    "CAFE_MAX_AREA_RATIO",
    "CAFE_MIN_TEMPORAL_IOU",
]
