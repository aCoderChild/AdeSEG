"""Causal interactive inference for one Lean-SAM2 object."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from modeling.inference import prompt_anchor_runtime
from datasets.video import IMAGE_MEAN, IMAGE_STD, ManifestFrame, stage_frames
from modeling.prompts.replay import (
    file_sha256,
    initialize_frozen_lean_prompt,
    load_frozen_prompt_mask,
)


class InteractiveLeanVideoSession:
    """Run Lean-SAM2 on one arriving frame at a time.

    Pass an image-only ManifestFrame to step, with the initial frozen prompt
    on the frame where it becomes available. The native state carries past
    memory forward and its frame count is always the number received so far.
    The optional propagation context is installed once per prompted session.
    Use the session as a context manager to release model state and hooks.
    """

    def __init__(self, source, prompt=None, predictor_factory=None, *,
                 initialization_mode="mask_reprompt", propagation_context=None,
                 gradient_mode=False):
        if initialization_mode not in ("mask_reprompt", "direct_prompt"):
            raise ValueError("Unknown Lean initialization mode")
        if predictor_factory is None and callable(source) and prompt is None:
            self._predictor_factory = source
            self._source_iter = None
        elif callable(predictor_factory) and prompt is not None:
            self._require_immediate_prompt(prompt)
            self._predictor_factory = predictor_factory
            self._source_iter = iter(source)
        else:
            raise TypeError("Use (predictor_factory) or (frames, prompt, predictor_factory)")
        self._source_prompt = prompt
        self._pending_frame = None
        self._prompted = False
        self._received = []
        self._initialization_mode = initialization_mode
        self._propagation_context = propagation_context
        if type(gradient_mode) is not bool:
            raise ValueError("gradient_mode must be boolean")
        self._gradient_mode = gradient_mode
        self._predictor = None
        self._state = None
        self._hooks = ExitStack()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    @property
    def received_frames(self):
        return tuple(frame.frame_index for frame in self._received)

    def current_objectness_logit(self):
        """Return the latest propagated frame's native presence logit for training."""
        outputs = self._state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
        return outputs[len(self._received) - 1]["object_score_logits"]

    def step(self, frame=None, *, frozen_prompt=None):
        """Consume one frame and return its causal prediction or waiting state."""
        if self._closed:
            raise RuntimeError("Interactive session is closed")
        if self._source_iter is not None:
            if frozen_prompt is not None:
                raise ValueError("Legacy sessions already have a frozen prompt")
            if self._pending_frame is None:
                self._pending_frame = next(self._source_iter)
            frame = self._pending_frame
            if not self._received:
                frozen_prompt = self._source_prompt
        self._validate_frame(frame)
        if frozen_prompt is not None:
            if self._prompted:
                raise ValueError("A frozen prompt has already been supplied")
            self._validate_prompt(frozen_prompt, frame)
            if self._initialization_mode == "direct_prompt":
                prompt_anchor_runtime.validate_automatic_anchor_prompt(
                    self._initialization_mode, frozen_prompt)
        try:
            with self._execution_context():
                logits = self._advance(frame, frozen_prompt)
                if self._gradient_mode and frozen_prompt is not None:
                    self._map_state_tensors(self._state, self._materialize_tensor)
        except Exception:
            self.close()
            raise
        self._received.append(frame)
        self._pending_frame = None
        result = {
            "status": "waiting_for_prompt" if logits is None else "predicted",
            "frame_index": frame.frame_index,
            "prefix_length": len(self._received),
            # Keep causal metadata unambiguous: the current frame is separate.
            "past_frame_indices": [
                item.frame_index for item in self._received[:-1]
            ],
            "logits": logits,
        }
        if logits is not None:
            pixels = int((logits > 0).sum().item())
            result.update(
                height=logits.shape[0], width=logits.shape[1],
                predicted_present=pixels > 0, predicted_pixels=pixels,
            )
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._hooks.close()
        finally:
            state, self._state = self._state, None
            predictor, self._predictor = self._predictor, None
            if state is not None:
                predictor.reset_state(state)

    def _validate_frame(self, frame):
        if not isinstance(frame, ManifestFrame):
            raise TypeError("step expects a ManifestFrame")
        if frame.mask_path is not None:
            raise ValueError("Interactive frames must not include ground-truth masks")
        if type(frame.frame_index) is not int or frame.frame_index < 0:
            raise ValueError("Interactive frame index must be a nonnegative integer")
        if self._received:
            previous = self._received[-1]
            if frame.video_id != previous.video_id or frame.frame_index != previous.frame_index + 1:
                raise ValueError(
                    f"Interactive session expects frame {previous.frame_index + 1}"
                )
        if not frame.image_path.is_file():
            raise FileNotFoundError(frame.image_path)

    @staticmethod
    def _require_immediate_prompt(prompt):
        anchor = prompt["frame_index"]
        available = prompt.get("available_frame_index", anchor)
        if type(available) is not int or available != anchor:
            raise ValueError("Interactive inference requires a prompt available on its source frame")

    @staticmethod
    def _validate_prompt(prompt, frame):
        if (not isinstance(prompt, dict)
                or prompt.get("frame_index") != frame.frame_index
                or prompt.get("video_id") not in (None, frame.video_id)):
            raise ValueError("Frozen prompt must match the arriving frame")
        InteractiveLeanVideoSession._require_immediate_prompt(prompt)
        if prompt.get("image_sha256") != file_sha256(frame.image_path):
            raise ValueError("Frozen prompt does not match the arriving frame")
        mask_path = prompt.get("resolved_mask")
        if not mask_path or prompt.get("mask_sha256") != file_sha256(Path(mask_path)):
            raise ValueError("Frozen prompt mask checksum does not match")

    def _execution_context(self):
        return nullcontext() if self._gradient_mode else torch.inference_mode()

    def _propagate(self, predictor, state, current):
        propagate = predictor.propagate_in_video
        if self._gradient_mode:
            # Lean's public propagation method is inference-mode decorated. The
            # opt-in trainer path calls the same implementation without that
            # decorator so adapter gradients can reach a future decoder output.
            propagate = inspect.unwrap(type(predictor).propagate_in_video).__get__(
                predictor, type(predictor))
        return self._call_with_supported_kwargs(
            propagate, state, start_frame_idx=current, reverse=False)

    def _advance(self, frame, prompt):
        current = len(self._received)
        if self._state is None:
            self._predictor = self._predictor_factory().eval().requires_grad_(False)
            with TemporaryDirectory(prefix="adeseg_interactive_") as directory:
                stage_frames([frame], Path(directory))
                self._state = self._call_with_supported_kwargs(
                    self._predictor.init_state,
                    video_path=str(directory),
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=False,
                )
            if self._state["num_frames"] != 1:
                raise RuntimeError("Lean must initialize from exactly one received frame")
        else:
            self._append_frame(frame, current)

        predictor, state = self._predictor, self._state
        if prompt is not None:
            initialize_frozen_lean_prompt(
                predictor, state, prompt, initialization_mode=self._initialization_mode,
                frame_idx=current,
            )
            if self._initialization_mode == "direct_prompt":
                self._hooks.enter_context(prompt_anchor_runtime.route_prompt_mask_anchor(
                    predictor, state=state, prompt_frame=current,
                    prompt_mask=load_frozen_prompt_mask(prompt, state),
                ))
            if self._propagation_context is not None:
                self._hooks.enter_context(self._propagation_context(predictor, state))
            self._prompted = True
        if not self._prompted:
            return None

        # The current frame is the final frame in the native state.
        outputs = iter(self._propagate(predictor, state, current))
        try:
            output = next(outputs, None)
            if (output is None or type(output[0]) is not int or output[0] != current
                    or next(outputs, None) is not None):
                raise RuntimeError("Lean must return exactly the current streaming frame")
            _, object_ids, logits = output
            shape = (1, 1, state["video_height"], state["video_width"])
            if list(object_ids) != [1] or tuple(logits.shape) != shape:
                raise RuntimeError("Unexpected Lean streaming output")
            result = logits[0, 0].float()
            if not self._gradient_mode:
                result = result.detach().cpu().clone()
            if not bool(torch.isfinite(result).all().item()):
                raise FloatingPointError("Nonfinite Lean streaming output")
            return result
        finally:
            close = getattr(outputs, "close", None)
            if close is not None:
                close()

    def _append_frame(self, frame, index):
        state = self._state
        images = state.get("images")
        size = getattr(self._predictor, "image_size", None)
        if size is not None:
            target = (int(size), int(size))
        elif isinstance(images, torch.Tensor):
            target = (images.shape[-1], images.shape[-2])
        elif images:
            previous = images[index - 1]
            target = (previous.shape[-1], previous.shape[-2])
        else:
            target = (state["video_width"], state["video_height"])
        with Image.open(frame.image_path) as image:
            if image.size != (state["video_width"], state["video_height"]):
                raise ValueError("Image dimensions changed within the interactive sequence")
            pixels = np.array(image.convert("RGB").resize(target))
        # Match Lean's synchronous JPEG loader. Past frames remain in temporal memory.
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
        tensor.sub_(torch.from_numpy(IMAGE_MEAN)[:, None, None])
        tensor.div_(torch.from_numpy(IMAGE_STD)[:, None, None])
        state["images"] = {index: tensor.contiguous()}
        state["num_frames"] = index + 1

    @staticmethod
    def _call_with_supported_kwargs(function, *args, **kwargs):
        """Call native and older predictor wrappers through one API boundary."""
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            return function(*args, **kwargs)
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if not accepts_kwargs:
            kwargs = {key: value for key, value in kwargs.items() if key in parameters}
        return function(*args, **kwargs)

    @staticmethod
    def _materialize_tensor(value):
        return value.clone() if value.is_inference() else value

    def detach_memory(self):
        """Truncate training gradients while retaining the causal memory state."""
        if not self._gradient_mode or self._state is None:
            raise RuntimeError("Gradient truncation requires an initialized training session")
        self._map_state_tensors(self._state, torch.Tensor.detach)

    @classmethod
    def _map_state_tensors(cls, value, transform):
        # Routing hooks hold references to Lean's mutable state containers.
        if isinstance(value, torch.Tensor):
            return transform(value)
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = cls._map_state_tensors(item, transform)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = cls._map_state_tensors(item, transform)
        elif type(value) is tuple:
            return tuple(cls._map_state_tensors(item, transform) for item in value)
        return value


def run_interactive_sequence(
    frames,
    prompt,
    predictor_factory,
    *,
    output_dir=None,
    initialization_mode="mask_reprompt",
    propagation_context=None,
):
    """Consume one image-only sequence in arrival order.

    The prompt must be available on its source frame. If ``output_dir`` is given,
    each prediction is persisted immediately after that frame is consumed.
    No labels are opened by this function.
    """
    InteractiveLeanVideoSession._require_immediate_prompt(prompt)
    output = Path(output_dir) if output_dir is not None else None
    if output is not None:
        (output / "native").mkdir(parents=True, exist_ok=False)
    results = []
    with InteractiveLeanVideoSession(
        predictor_factory,
        initialization_mode=initialization_mode,
        propagation_context=propagation_context,
    ) as session:
        for frame in frames:
            frozen = prompt if frame.frame_index == prompt["frame_index"] else None
            result = session.step(frame, frozen_prompt=frozen)
            record = {
                key: value
                for key, value in result.items()
                if key != "logits"
            }
            record["image_sha256"] = file_sha256(frame.image_path)
            logits = result["logits"]
            if logits is not None:
                record.update(logit_min=logits.min().item(), logit_max=logits.max().item(),
                              logit_mean=logits.mean().item())
            if logits is not None and output is not None:
                mask_path = output / "native" / f"{frame.frame_index:06d}.png"
                mask = (logits.numpy() > 0).astype("uint8") * 255
                with mask_path.open("xb") as stream:
                    Image.fromarray(mask).save(stream, format="PNG")
                record["native_file"] = mask_path.name
                record["native_sha256"] = file_sha256(mask_path)
            results.append(record)
    if not any(row["status"] == "predicted" for row in results):
        raise RuntimeError("Interactive sequence ended before its prompt frame")
    return results


__all__ = ["InteractiveLeanVideoSession", "run_interactive_sequence"]
