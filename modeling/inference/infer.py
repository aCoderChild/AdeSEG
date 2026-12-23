"""AdeSEG's thin lifecycle adapter around the native Lean-SAM2 predictor."""
from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from modeling.modules.CAPG import (
    CAPG, apply_capg_prompt, calibrate_score, early_image_feature,
    validate_calibration, visible_field_mask_from_normalized_frame,
)
from modeling.modules.CAFE import CAFE_DEFAULT_UPDATE_SCALE

if TYPE_CHECKING:
    from modeling.modules.CAFE import LeanCMSAReader


def resolve_cafe_update_scale(requested, checkpoint_payload=None):
    """Resolve the scale used by a CAFE adapter at inference time.

    Detector-trained CAFE checkpoints record the residual scale used during
    training. When that metadata is present, an explicit runtime value must
    match it so evaluation cannot silently apply a different temporal update.
    """
    if requested is not None:
        if isinstance(requested, bool) or not isinstance(requested, (int, float)):
            raise TypeError("CAFE update scale must be a finite non-negative number")
        requested = float(requested)
        if not math.isfinite(requested) or requested < 0:
            raise ValueError("CAFE update scale must be a finite non-negative number")

    checkpoint_scale = None
    if checkpoint_payload is not None:
        if not isinstance(checkpoint_payload, dict):
            raise TypeError("CAFE checkpoint payload must be a mapping")
        checkpoint_scale = checkpoint_payload.get(
            "update_scale", CAFE_DEFAULT_UPDATE_SCALE
        )
        if isinstance(checkpoint_scale, bool) or not isinstance(
            checkpoint_scale, (int, float)
        ):
            raise ValueError("CAFE checkpoint update_scale is invalid")
        checkpoint_scale = float(checkpoint_scale)
        if not math.isfinite(checkpoint_scale) or checkpoint_scale < 0:
            raise ValueError("CAFE checkpoint update_scale is invalid")

    if checkpoint_scale is not None:
        if requested is not None and not math.isclose(
            requested, checkpoint_scale, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "CAFE runtime update scale does not match the trained checkpoint: "
                f"requested={requested}, checkpoint={checkpoint_scale}"
            )
        return checkpoint_scale
    return CAFE_DEFAULT_UPDATE_SCALE if requested is None else requested


class SAM2VideoPredictorModified(torch.nn.Module):
    """Compose CAPG and CAFE with an already-built Lean-SAM2 predictor.

    The wrapped predictor remains responsible for image encoding, mask
    decoding, memory encoding, memory-bank updates, and video propagation.
    The adapter only adds prompt initialization and the CAFE feature-update
    hook around the native lifecycle.
    """

    def __init__(
        self,
        predictor,
        *,
        cafe: "LeanCMSAReader | None" = None,
        capg: CAPG | None = None,
        capg_head=None,
        eligible_mask=None,
        telemetry=None,
        native_memory_slots=None,
        cafe_update_enabled=True,
        cafe_update_scale=None,
        capg_calibration=None,
    ):
        super().__init__()
        if predictor is None:
            raise TypeError("predictor is required")
        if not callable(getattr(predictor, "init_state", None)):
            raise TypeError("predictor must expose Lean-SAM2 init_state")
        if not callable(getattr(predictor, "propagate_in_video", None)):
            raise TypeError("predictor must expose Lean-SAM2 propagate_in_video")
        if cafe is not None:
            from modeling.modules.CAFE import LeanCMSAReader

            if not isinstance(cafe, LeanCMSAReader):
                raise TypeError("cafe must be a LeanCMSAReader or None")
        if capg is not None and not isinstance(capg, CAPG):
            raise TypeError("capg must be a CAPG or None")
        if capg_head is not None and capg is None:
            capg = CAPG()
        if telemetry is not None and not isinstance(telemetry, list):
            raise TypeError("telemetry must be a list or None")

        # Register the native predictor as a submodule when it is an nn.Module.
        # This preserves parameters, state_dict(), train/eval(), and device
        # movement for callers that treat this adapter as the model itself.
        self.predictor = predictor
        self.cafe = cafe
        self.capg = capg
        self.capg_head = capg_head
        self.eligible_mask = eligible_mask
        self.telemetry = telemetry
        self.native_memory_slots = native_memory_slots
        self.cafe_update_enabled = cafe_update_enabled
        self.cafe_update_scale = cafe_update_scale
        if capg_calibration is not None:
            expected_budget = None
            if capg is not None:
                expected_budget = {
                    "positive": capg.config.positive_points,
                    "negative": capg.config.negative_points,
                }
            capg_calibration = validate_calibration(
                capg_calibration, expected_point_budget=expected_budget
            )
        self.capg_calibration = capg_calibration
        self._state = None
        self._cafe_context = None
        self._frame_quality = {}

    def __getattr__(self, name):
        """Expose native Lean-SAM2 attributes to existing integrations."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.predictor, name)

    def init_state(self, *args, **kwargs):
        """Initialize a native Lean-SAM2 video inference state."""
        if self._state is not None:
            raise RuntimeError("reset_state must be called before init_state")
        self._state = self.predictor.init_state(*args, **kwargs)
        return self._state

    def _make_capg_prompt(self, state, frame_index):
        prompt, _ = self._make_capg_prompt_with_details(state, frame_index)
        return prompt

    def _capg_eligible_mask(self, state, frame_index):
        """Return caller-supplied visibility or derive it from the native frame."""
        if self.eligible_mask is not None:
            if callable(self.eligible_mask):
                return self.eligible_mask(state, frame_index)
            return self.eligible_mask
        images = state.get("images") if isinstance(state, dict) else None
        if images is None:
            return None
        try:
            image = images[frame_index]
            image_hw = (int(state["video_height"]), int(state["video_width"]))
            return visible_field_mask_from_normalized_frame(image, image_hw)
        except (IndexError, KeyError, TypeError, ValueError, RuntimeError):
            # Some lightweight predictor test doubles do not expose decoded
            # frames. CAPG remains usable without an optional visibility mask.
            return None

    def _make_capg_prompt_with_details(self, state, frame_index):
        """Build a CAPG prompt and retain its confidence telemetry.

        The prompt-only method remains the public internal entry point used by
        existing callers.  Initialization policies that need to compare a
        small set of candidate frames can use the returned CAPG details without
        running the encoder a second time for the selected frame.
        """
        if self.capg is None or self.capg_head is None:
            raise ValueError("capg and capg_head are required when prompt is omitted")
        get_feature = getattr(self.predictor, "_get_image_feature", None)
        if not callable(get_feature):
            raise TypeError("predictor must expose Lean-SAM2 _get_image_feature for CAPG")
        with torch.inference_mode():
            _, backbone_out, _, _, _ = get_feature(
                state, frame_idx=frame_index, batch_size=1
            )
        current = (
            backbone_out.get("backbone_fpn")
            if isinstance(backbone_out, dict)
            else None
        )
        if current is None:
            raise RuntimeError("Lean-SAM2 features do not contain backbone_fpn")
        features = early_image_feature({"backbone_fpn": current})
        eligible_mask = self._capg_eligible_mask(state, frame_index)
        if eligible_mask is None:
            raise RuntimeError(
                "CAPG visibility mask is unavailable. Provide eligible_mask or "
                "use a Lean-SAM2 state exposing decoded frames."
            )
        prompt, details = self.capg.construct_points(
            features,
            (int(state["video_height"]), int(state["video_width"])),
            head=self.capg_head,
            eligible_mask=eligible_mask,
        )
        details["visibility_source"] = (
            "caller" if self.eligible_mask is not None else "native_frame"
        )
        if prompt is None:
            reason = details.get("reason", "unknown_reason")
            raise RuntimeError(
                "CAPG did not produce an initialization prompt: " + str(reason)
            )
        if self.capg_calibration is not None:
            confidences = prompt.get("point_confidences") or []
            labels = prompt.get("point_labels") or []
            if len(confidences) != len(labels):
                raise ValueError("CAPG point confidences and labels are misaligned")
            calibrated = []
            calibrated_positive = []
            calibrated_negative = []
            for value, label in zip(confidences, labels):
                channel = "positive" if label == 1 else "negative"
                calibrated_value = calibrate_score(
                    value, self.capg_calibration[channel]
                )
                calibrated.append(calibrated_value)
                (calibrated_positive if label == 1 else calibrated_negative).append(
                    calibrated_value
                )
            prompt["point_calibrated_confidences"] = calibrated
            details["positive_calibrated_confidence"] = float(
                sum(calibrated_positive) / len(calibrated_positive)
            ) if calibrated_positive else 0.0
            details["negative_calibrated_confidence"] = float(
                sum(calibrated_negative) / len(calibrated_negative)
            ) if calibrated_negative else 0.0
        return prompt, details

    def _install_cafe(self):
        if self.cafe is None or self._cafe_context is not None:
            return
        from modeling.modules.CAFE import apply_cafe_to_predictor

        context = apply_cafe_to_predictor(
            self.predictor,
            self.cafe,
            telemetry=self.telemetry,
            native_memory_slots=self.native_memory_slots,
            manage_memory=False,
            update_enabled=self.cafe_update_enabled,
            update_scale=self.cafe_update_scale,
        )
        context.__enter__()
        self._cafe_context = context

    def initialize(self, state, *, frame_index=0, object_id=1, prompt=None):
        """Add an explicit or CAPG-generated prompt through Lean-SAM2."""
        if state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        if frame_index < 0 or frame_index >= int(
            state.get("num_frames", frame_index + 1)
        ):
            raise ValueError("prompt frame is outside the initialized video")
        if prompt is None:
            prompt = self._make_capg_prompt(state, frame_index)
        self._install_cafe()
        try:
            return apply_capg_prompt(
                self.predictor,
                state,
                frame_index=frame_index,
                object_id=object_id,
                prompt=prompt,
            )
        except Exception:
            self._close_cafe()
            raise

    def add_new_points_or_box(self, state, *args, **kwargs):
        """Delegate the native interactive prompt API."""
        if state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        self._install_cafe()
        try:
            return self.predictor.add_new_points_or_box(state, *args, **kwargs)
        except Exception:
            self._close_cafe()
            raise

    def add_new_mask(self, state, *args, **kwargs):
        """Delegate native mask prompting while keeping CAFE active."""
        if state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        self._install_cafe()
        try:
            return self.predictor.add_new_mask(state, *args, **kwargs)
        except Exception:
            self._close_cafe()
            raise

    def propagate_in_video(self, *args, **kwargs):
        """Delegate propagation to Lean-SAM2's native memory pipeline."""
        if self._state is None:
            raise RuntimeError("init_state must be called before propagation")
        state = args[0] if args else kwargs.get("inference_state")
        if state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        self._install_cafe()
        self._frame_quality.clear()
        for frame_index, object_ids, logits in self.predictor.propagate_in_video(
            *args, **kwargs
        ):
            obj_idx = state["obj_id_to_idx"].get(object_ids[0]) if object_ids else None
            quality = {}
            if obj_idx is not None:
                outputs = state["output_dict_per_obj"][obj_idx]
                output = (outputs["cond_frame_outputs"].get(frame_index)
                          or outputs["non_cond_frame_outputs"].get(frame_index))
                if output is not None:
                    quality = {
                        "predicted_iou": output.get("predicted_iou"),
                        "object_presence": output.get("object_presence"),
                    }
            self._frame_quality[int(frame_index)] = quality
            yield frame_index, object_ids, logits

    def frame_quality(self, frame_index):
        """Return decoder quality telemetry for the most recent frame output."""
        return dict(self._frame_quality.get(int(frame_index), {}))

    def initialization_quality(self, state, frame_index, object_id=1):
        """Return native decoder quality for the current prompt output."""
        if state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        obj_idx = state["obj_id_to_idx"].get(object_id)
        if obj_idx is None:
            return {}
        output = state["temp_output_dict_per_obj"][obj_idx]
        for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
            current = output[key].get(int(frame_index))
            if current is not None:
                return {
                    "predicted_iou": current.get("predicted_iou"),
                    "object_presence": current.get("object_presence"),
                }
        return {}

    def infer_video(
        self,
        video_path,
        prompt=None,
        *,
        object_id=1,
        start_frame_idx=None,
        max_frames=None,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
    ):
        """Run one video from source path to CPU logits and binary masks."""
        if prompt is not None and not isinstance(prompt, dict):
            raise TypeError("prompt must be a CAPG prompt dictionary or None")
        prompt_frame = 0 if prompt is None else prompt.get("frame_index", 0)
        if type(prompt_frame) is not int or prompt_frame < 0:
            raise ValueError("prompt.frame_index must be a non-negative integer")
        propagation_start = prompt_frame if start_frame_idx is None else start_frame_idx
        if type(propagation_start) is not int or propagation_start < prompt_frame:
            raise ValueError(
                "start_frame_idx must be an integer at or after the prompt frame"
            )

        state = self.init_state(
            video_path=str(video_path),
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
        )
        try:
            self.initialize(
                state,
                frame_index=prompt_frame,
                object_id=object_id,
                prompt=prompt,
            )
            results = []
            for frame_idx, object_ids, logits in self.propagate_in_video(
                state,
                start_frame_idx=propagation_start,
                max_frame_num_to_track=max_frames,
                reverse=False,
            ):
                if not isinstance(logits, torch.Tensor) or not torch.isfinite(logits).all():
                    raise FloatingPointError("Lean-SAM2 returned non-finite mask logits")
                cpu_logits = logits.detach().cpu().clone()
                results.append({
                    "frame_index": int(frame_idx),
                    "object_ids": tuple(int(value) for value in object_ids),
                    "logits": cpu_logits,
                    "masks": cpu_logits > 0,
                })
            if not results:
                raise RuntimeError("Lean-SAM2 returned no propagated frames")
            return results
        finally:
            self.reset_state(state)

    def _close_cafe(self):
        context, self._cafe_context = self._cafe_context, None
        if context is not None:
            context.__exit__(None, None, None)

    def reset_state(self, state=None):
        """Remove CAFE hooks and reset the wrapped native predictor state."""
        if state is not None and state is not self._state:
            raise ValueError("state was not created by this predictor adapter")
        active_state = self._state if state is None else state
        self._close_cafe()
        self._frame_quality.clear()
        try:
            if active_state is not None:
                return self.predictor.reset_state(active_state)
        finally:
            if active_state is self._state:
                self._state = None


__all__ = ["SAM2VideoPredictorModified"]
