"""Apply FGPI to propagated masks before Lean-SAM2 writes spatial memory."""

from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from adeseg.modules.fgpi.acquisition import (
    PromptRetention, clustered_candidates, early_image_feature, visible_field_mask,
)


@contextmanager
def route_fgpi_memory(predictor, state, head, *, condition_adapter=None, decoder=None):
    """Supply current-frame FGPI evidence to the adapter or legacy memory writer."""
    name = "_encode_memory_in_output"
    if name in vars(predictor):
        raise RuntimeError("A pre-memory writer is already installed")
    encode = getattr(predictor, name)
    writes = []
    raw_output = None

    def observe(_decoder, _inputs, output):
        nonlocal raw_output
        raw_output = output[:2]

    def write(current_vision_feats, feat_sizes, point_inputs, run_mem_encoder,
              high_res_masks, object_score_logits, current_out):
        nonlocal raw_output
        decoded, raw_output = raw_output, None
        if (not run_mem_encoder or point_inputs is not None
                or (decoder is not None and current_out.get("mask_inputs") is not None)):
            return encode(current_vision_feats, feat_sizes, point_inputs,
                          run_mem_encoder, high_res_masks, object_score_logits, current_out)
        (frame_idx, (_, backbone)), = state["cached_features"].items()
        evidence = head(early_image_feature(backbone, head.in_channels))
        foreground = evidence["foreground_logits"]
        if condition_adapter is not None:
            condition_adapter(foreground, evidence["objectness_logits"])
        else:
            high_res_masks = F.interpolate(
                foreground.to(high_res_masks), size=high_res_masks.shape[-2:],
                mode="bilinear", align_corners=False)
            if not torch.isfinite(high_res_masks).all():
                raise FloatingPointError("Nonfinite FGPI memory mask")
        if decoder is not None:
            if decoded is None:
                raise RuntimeError("Missing raw decoder logits for propagation")
            raw_masks, iou = decoded
            selected = raw_masks.gather(1, iou.argmax(dim=1).view(-1, 1, 1, 1)
                                        .expand(-1, 1, *raw_masks.shape[-2:]))
            if selected.shape != current_out["pred_masks"].shape:
                raise RuntimeError("Raw decoder selection does not match Lean output")
            low = decoder(evidence, selected)
            if low.shape != selected.shape or not torch.isfinite(low).all():
                raise RuntimeError("FGPI decoder correction violated native mask contract")
            high_res_masks = F.interpolate(
                low, size=high_res_masks.shape[-2:], mode="bilinear", align_corners=False)
            current_out["pred_masks"] = low
            current_out["pred_masks_high_res"] = high_res_masks
        result = encode(current_vision_feats, feat_sizes, point_inputs,
                        run_mem_encoder, high_res_masks, object_score_logits, current_out)
        writes.append(frame_idx)
        return result

    if decoder is not None and condition_adapter is None:
        raise ValueError("Decoder correction requires the native residual memory path")
    hook = (None if decoder is None else
            predictor.sam_mask_decoder.register_forward_hook(observe))
    setattr(predictor, name, write)
    try:
        yield writes
    finally:
        delattr(predictor, name)
        if hook is not None:
            hook.remove()


class FGPIRecovery:
    """Reject unsupported masks and retry with current-frame point prompts."""

    def __init__(self, predictor, head, gate, *, viewport=None):
        from sam2.modeling.sam2_base import SAM2Base

        if not predictor.directly_add_no_mem_embed:
            raise RuntimeError("FGPI recovery requires SAM2's direct no-memory embedding")
        self.predictor = predictor
        self.decode_heads = SAM2Base._forward_sam_heads.__get__(predictor)
        self.head = head
        self.gate = gate
        self.viewport = viewport
        self.events = []
        self.reference_feature = None
        self.reference_centroid = None
        self.uncertain_streak = 0
        self.prompt_retention = PromptRetention()
        self.retained_prompt = None

    @contextmanager
    def before_memory_write(self, state, frames):
        predictor = self.predictor
        encode = predictor._encode_memory_in_output

        def encode_checked(current_vision_feats, feat_sizes, point_inputs,
                           run_mem_encoder, high_res_masks, object_score_logits, current_out):
            if run_mem_encoder and point_inputs is None:
                (index, (_, backbone)), = state["cached_features"].items()
                high_res_masks, object_score_logits, run_mem_encoder = self._check_mask(
                    state, frames[index], backbone, high_res_masks, object_score_logits, current_out)
            return encode(current_vision_feats, feat_sizes, point_inputs, run_mem_encoder,
                          high_res_masks, object_score_logits, current_out)

        predictor._encode_memory_in_output = encode_checked
        try:
            yield
        finally:
            del predictor._encode_memory_in_output

    def _check_mask(self, state, frame, backbone, masks, presence, output):
        predictor = self.predictor
        early = early_image_feature(backbone, self.head.in_channels)
        evidence = self.head(early)
        objectness = float(evidence["objectness_logits"].sigmoid().item())
        with Image.open(frame.image_path) as image:
            rgb = image.convert("RGB")
            if self.viewport is not None:
                rgb = rgb.crop(self.viewport)
            visible = visible_field_mask(np.asarray(rgb))

        visible_tensor = torch.as_tensor(visible, device=masks.device)
        visible_tensor = F.interpolate(
            visible_tensor[None, None].float(), size=masks.shape[-2:], mode="nearest"
        ).bool()
        masks = torch.where(visible_tensor, masks, torch.full_like(masks, -32))
        stats = self._mask_stats(early, masks, visible)
        mask_area = stats["area"]
        present = objectness >= self.gate.objectness
        similarity, centroid_jump = self._identity_scores(stats)
        trusted = (present and self.gate.min_area <= mask_area <= self.gate.max_area
                   and similarity >= self.gate.min_appearance_similarity
                   and centroid_jump <= self.gate.max_centroid_jump)
        if trusted:
            self._remember(stats)
            self.uncertain_streak = 0
            output["pred_masks"] = F.interpolate(
                masks, size=output["pred_masks"].shape[-2:], mode="nearest"
            )
            output["pred_masks_high_res"] = masks
            output["object_score_logits"] = presence
            self._update_swr_signal(output, presence)
            return masks, presence, True

        recovered = self._reacquire(state, backbone, early, evidence, visible) if present else None
        self.events.append({
            "frame_index": frame.frame_index,
            "native_area_over_visible_field": mask_area,
            "fgpi_presence": objectness,
            "appearance_similarity": similarity,
            "centroid_jump": centroid_jump,
            "uncertainty_streak": self.uncertain_streak + 1,
            "decision": "reacquired" if recovered is not None else "skipped_memory",
        })
        self.uncertain_streak += 1
        if recovered is None:
            output["pred_masks"] = torch.full_like(output["pred_masks"], -32)
            masks = torch.full_like(masks, -32)
            presence = torch.full_like(presence, -32)
            output["obj_ptr"] = predictor.no_obj_ptr.to(output["obj_ptr"])
        else:
            candidate, candidate_stats = recovered
            _, _, _, output["pred_masks"], masks, output["obj_ptr"], presence = candidate
            self._remember(candidate_stats)
            self.uncertain_streak = 0
        output["pred_masks_high_res"] = masks
        output["object_score_logits"] = presence
        # TARR consumes the latest decoder mask and presence on the next frame.
        self._update_swr_signal(output, presence)
        return masks, presence, recovered is not None

    def _mask_stats(self, early, masks, visible):
        mask = masks > 0
        visible_tensor = torch.as_tensor(visible, device=masks.device)
        visible_tensor = F.interpolate(
            visible_tensor[None, None].float(), size=masks.shape[-2:], mode="nearest"
        ).bool()
        mask = mask & visible_tensor
        area = float(mask.float().mean().item())
        if not mask.any():
            return {"area": area, "feature": None, "centroid": None}
        yx = torch.nonzero(mask[0, 0], as_tuple=False).float()
        centroid = yx[:, [1, 0]].mean(0) / yx.new_tensor(
            [mask.shape[-1], mask.shape[-2]]).clamp_min(1)
        feature_mask = F.interpolate(mask.float(), size=early.shape[-2:], mode="nearest")
        feature = (early * feature_mask).sum(dim=(2, 3)) / feature_mask.sum(dim=(2, 3)).clamp_min(1)
        feature = F.normalize(feature, dim=1)[0].detach()
        return {"area": area, "feature": feature, "centroid": centroid.detach()}

    def _identity_scores(self, stats):
        if self.reference_feature is None or stats["feature"] is None:
            return 1.0, 0.0
        similarity = float(torch.dot(self.reference_feature, stats["feature"]).item())
        centroid_jump = float(torch.linalg.vector_norm(
            self.reference_centroid - stats["centroid"]).item())
        return similarity, centroid_jump

    def _remember(self, stats):
        if stats["feature"] is not None:
            self.reference_feature = stats["feature"]
            self.reference_centroid = stats["centroid"]

    def _update_swr_signal(self, output, presence):
        predictor = self.predictor
        if not hasattr(predictor, "mem_info"):
            return
        if predictor.mem_info["mask_region"]:
            predictor.mem_info["mask_region"][-1] = predictor._maybe_dilate_swr_mask(
                output["pred_masks"])
        if predictor.mem_info["obj_scores"]:
            predictor.mem_info["obj_scores"][-1] = presence.detach()

    def _reacquire(self, state, backbone, early, evidence, visible):
        predictor = self.predictor
        h, w = visible.shape
        prompts = clustered_candidates(
            self.head, early, (h, w), gate=self.gate, eligible_mask=visible, output=evidence)
        if self.retained_prompt is not None:
            prompts = {"retained": self.retained_prompt, **prompts}
        levels = backbone["backbone_fpn"][-predictor.num_feature_levels:]
        features = levels[-1] + predictor.no_mem_embed.reshape(1, -1, 1, 1)
        previous = None
        best_new = None
        best_new_score = float("-inf")
        for strategy, prompt in prompts.items():
            coords = early.new_tensor(prompt["point_coords"], dtype=torch.float32)
            coords *= predictor.image_size / coords.new_tensor([w, h])
            points = {
                "point_coords": coords.unsqueeze(0),
                "point_labels": torch.tensor(
                    [prompt["point_labels"]], dtype=torch.int32, device=early.device),
            }
            candidate = self.decode_heads(
                features, point_inputs=points, high_res_features=levels[:-1] or None,
                multimask_output=predictor._use_multimask(True, points))
            _, logits = predictor._get_orig_video_res_output(state, candidate[3])
            candidate_stats = self._mask_stats(early, logits, visible)
            area = candidate_stats["area"]
            predicted_iou = float(candidate[2].max())
            similarity, centroid_jump = self._identity_scores(candidate_stats)
            score = predicted_iou * similarity
            valid = (self.gate.min_area <= area <= self.gate.max_area
                     and similarity >= self.gate.min_appearance_similarity
                     and centroid_jump <= self.gate.max_centroid_jump)
            if not valid:
                continue
            if strategy == "retained":
                previous = (prompt, candidate, candidate_stats, score)
            elif score > best_new_score:
                best_new = (prompt, candidate, candidate_stats)
                best_new_score = score

        previous_prompt = None if previous is None else previous[0]
        previous_score = 0.0 if previous is None else previous[3]
        new_prompt = None if best_new is None else best_new[0]
        selected_prompt = self.prompt_retention.select(
            previous_prompt, new_prompt,
            previous_score=previous_score, candidate_score=best_new_score)
        if selected_prompt is None:
            self.retained_prompt = None
            return None
        if previous is not None and selected_prompt is previous_prompt:
            self.retained_prompt = previous_prompt
            return previous[1], previous[2]
        self.retained_prompt = selected_prompt
        return best_new[1], best_new[2]
