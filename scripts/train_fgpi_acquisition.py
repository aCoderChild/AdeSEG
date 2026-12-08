"""Train and calibrate FGPI on a frozen public train/development split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from modeling.device import resolve_device
from modeling.modules.fgpi import FGPI, FGPIConfig
from modeling.modules.fgpi.acquisition_head import (
    AcquisitionGate, DECODED_DICE_TARGET, HEATMAP_QUALITY_INPUT, TRANSITION_ROLLOUT_TARGET,
    ForegroundAcquisitionHead, acquisition_checkpoint,
    CandidateQualityGate, MultiScaleForegroundAcquisitionHead, acquisition_loss,
    decoded_mask_dice, early_image_feature, foreground_peak_loss, learned_candidate,
    load_acquisition_checkpoint,
    point_heatmap_loss, point_heatmap_targets, visible_field_mask,
)
from datasets.io import load_binary_mask
from datasets.video import ManifestFrame, stage_frames
from modeling.memory.spatial_rope_mps import indexed_spatial_rope_mps
from scripts.export_lean_fgpi_prompts import decode_frame_candidate, decode_staged_candidate
from scripts.run_author_baseline import build_author_predictor, source_identity
from scripts.run_lean_memory_fusion_ablation import file_sha256
from modeling.training.split_guard import contains_forbidden_source
from modeling.training.wandb_tracking import finalize_tracking, start_wandb


def load_partition(manifest, split_file):
    rows = json.loads(manifest.read_text())
    groups = json.loads(split_file.read_text())
    if not isinstance(groups, dict) or set(groups) not in (
            {"train", "dev"}, {"train", "dev", "test"}):
        raise ValueError("FGPI split must contain train and dev, with optional test")
    if any(not isinstance(groups[name], list)
           or len(groups[name]) != len(set(groups[name]))
           or any(not isinstance(value, str) or not value.strip()
                  for value in groups[name])
           for name in groups):
        raise ValueError("FGPI split groups must be unique nonempty strings")
    if any(contains_forbidden_source(value)
           for values in groups.values() for value in values):
        raise ValueError("PolypGen is forbidden from public FGPI partitions")
    train, dev = set(groups["train"]), set(groups["dev"])
    test = set(groups.get("test", []))
    if not train or not dev or train & dev or train & test or dev & test:
        raise ValueError("Train and dev source groups must be disjoint")
    ids = set()
    observed = {"train": set(), "dev": set()}
    digest_splits = {}
    for row in rows:
        split = row["split"]
        if split not in observed or row["image_id"] in ids:
            raise ValueError("Invalid partition row")
        if any(contains_forbidden_source(row.get(field)) for field in (
                "source_group", "source_dataset", "dataset", "video_id",
                "image_id", "image", "mask", "box_annotation")):
            raise ValueError("PolypGen records are forbidden from public FGPI data")
        ids.add(row["image_id"])
        observed[split].add(row["source_group"])
        annotation = "box_annotation" if "box_annotation" in row else "mask"
        if annotation == "box_annotation" and (split != "train" or row.get("mask") is not None):
            raise ValueError("Box-only supervision requires a training example without a mask")
        for path_key, digest_key in (("image", "image_sha256"), (annotation, "annotation_sha256")):
            digest = file_sha256(Path(row[path_key]))
            if digest != row[digest_key]:
                raise ValueError(f"{path_key} hash mismatch: {row[path_key]}")
            if path_key == "image" and digest_splits.setdefault(digest, split) != split:
                raise ValueError("Duplicate image across splits")
    if observed != {"train": train, "dev": dev}:
        raise ValueError("Source groups do not match the frozen split")
    return rows


def box_support_map(path, shape):
    """Rasterize the LDPolypVideo pixel-corner annotations."""
    count, *coordinates = map(int, Path(path).read_text().split())
    if count < 1 or len(coordinates) != 4 * count:
        raise ValueError(f"Expected a positive public box annotation: {path}")
    height, width = shape
    support = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in np.asarray(coordinates).reshape(-1, 4):
        if not (0 <= x0 < width and x0 <= x1 <= width
                and 0 <= y0 < height and y0 <= y1 <= height):
            raise ValueError(f"Box outside the image: {path}")
        support[y0:min(y1 + 1, height), x0:min(x1 + 1, width)] = True
    return support


def box_point_loss(logits, targets):
    """Train a foreground peak to outrank the strongest outside distractor."""
    inside, outside = targets.bool().unbind(dim=1)
    foreground, background = logits.unbind(dim=1)
    outside_losses = (F.softplus(foreground) + F.softplus(-background)).masked_fill(~outside, 0)
    outside_mean = outside_losses.sum(dim=(1, 2)) / outside.sum(dim=(1, 2)).clamp_min(1)
    return (foreground_peak_loss(foreground, inside, outside) + outside_mean).mean()


def background_crop(rgb, truth, rng):
    """Pick a substantial, mask-empty crop with visible tissue."""
    height, width = truth.shape
    visible = np.asarray(rgb).max(axis=2) > 30
    integral = np.pad(truth.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    for fraction in (0.55, 0.45, 0.35, 0.25):
        h, w = max(1, round(height * fraction)), max(1, round(width * fraction))
        ys, xs = np.meshgrid(np.linspace(0, height - h, 18, dtype=int),
                             np.linspace(0, width - w, 18, dtype=int), indexing="ij")
        sums = (integral[ys + h, xs + w] - integral[ys + h, xs]
                - integral[ys, xs + w] + integral[ys, xs])
        candidates = np.argwhere(sums == 0)
        for i, j in candidates[rng.permutation(len(candidates))]:
            y, x = int(ys[i, j]), int(xs[i, j])
            if visible[y:y + h, x:x + w].mean() >= 0.85:
                return rgb.crop((x, y, x + w, y + h))
    return None


def examples(rows, seed, *, full_frames=False, include_empty=False):
    rng = np.random.default_rng(seed)
    for row in rows:
        path = Path(row["image"])
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        if "box_annotation" in row:
            support = box_support_map(row["box_annotation"], (rgb.height, rgb.width))
            yield path, rgb, support, row["split"], True, None
            continue
        truth = load_binary_mask(row["mask"])
        present = bool(truth.any())
        if truth.shape != (rgb.height, rgb.width) or (
                not full_frames and not include_empty and not present):
            raise ValueError(f"Invalid mask for {row['image_id']}")
        yield path, rgb, truth, row["split"], present, row["mask"]
        if full_frames or not present:
            continue
        crop = background_crop(rgb, truth, rng)
        if crop is not None:
            yield None, crop, np.zeros((crop.height, crop.width), dtype=bool), row["split"], False, None


def capture_features(predictor, rows, directory, device, batch_size, seed, *,
                     full_frames=False, channels=32, learned_points=False, feature_grid="middle"):
    batches = []
    features, masks = None, None
    metadata = []
    capacity = len(rows) if full_frames else 2 * len(rows)

    def flush():
        nonlocal features, masks
        images = torch.stack([x[0] for x in batches]).to(device)
        mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.inference_mode():
            backbone = predictor.forward_image((images - mean) / std)
            if channels == 352 and feature_grid == "fine":
                # Cache native FPN levels before expanding them to the fine grid.
                encoded = tuple(level.to(device="cpu", dtype=torch.float16).numpy()
                                for level in backbone["backbone_fpn"])
            elif channels == 352 and feature_grid == "middle":
                fine_and_middle = early_image_feature(backbone, 96)
                deep = backbone["backbone_fpn"][-1]
                height, width = fine_and_middle.shape[-2:]
                deep_height, deep_width = deep.shape[-2:]
                if height % deep_height or width % deep_width:
                    deep = F.interpolate(deep, size=(height, width), mode="area")
                # Integer-factor area upsampling repeats the native deep values.
                encoded = tuple(level.to(device="cpu", dtype=torch.float16).numpy()
                                for level in (fine_and_middle, deep))
            else:
                fused = early_image_feature(backbone, channels, feature_grid=feature_grid)
                encoded = (fused.to(device="cpu", dtype=torch.float16).numpy(),)
        size = encoded[0].shape[-2:]
        if features is None:
            cache_bytes = capacity * sum(level[0].nbytes for level in encoded)
            available_bytes = shutil.disk_usage(directory).free
            if cache_bytes > available_bytes:
                gib = 1024 ** 3
                raise OSError(
                    f"FGPI feature cache needs {cache_bytes / gib:.2f} GiB at {directory}, "
                    f"with {available_bytes / gib:.2f} GiB available"
                )
            print(f"FGPI feature cache: {cache_bytes / 1024 ** 3:.2f} GiB", flush=True)
            features = tuple(
                np.memmap(directory / f"features_{index}.bin", mode="w+", dtype=level.dtype,
                          shape=(capacity, *level.shape[1:]))
                for index, level in enumerate(encoded))
            masks = (np.empty((capacity, 2, *size), dtype=np.float16) if learned_points
                     else np.empty((capacity, *size), dtype=np.uint8))
        start = len(metadata)
        for cache, level in zip(features, encoded, strict=True):
            cache[start:start + len(batches)] = level
        for offset, (_, rgb, truth, split, present, image_path, mask_path) in enumerate(batches):
            if learned_points:
                visible = visible_field_mask(np.asarray(rgb))
                if present and mask_path is None:
                    targets = torch.from_numpy(np.stack((truth, visible & ~truth))).float()[None]
                    target = F.adaptive_max_pool2d(targets, size)[0]
                    target[1].masked_fill_(target[0].bool(), 0)
                else:
                    targets = point_heatmap_targets(truth, visible)
                    target = F.interpolate(torch.from_numpy(targets)[None],
                                           size=size, mode="nearest-exact")[0]
            else:
                target = F.interpolate(torch.from_numpy(truth).float()[None, None],
                                       size=size, mode="nearest-exact")[0, 0]
            masks[start + offset] = target.numpy()
            metadata.append((split, present, str(image_path) if image_path is not None else None,
                             None if mask_path is None else str(mask_path)))
        batches.clear()
        if len(metadata) // 64 != start // 64:
            print(f"Encoded {len(metadata)} examples", flush=True)

    for source_path, rgb, truth, split, present, mask_path in examples(
            rows, seed, full_frames=full_frames, include_empty=learned_points):
        if source_path is None and learned_points:
            source_path = directory / f"crop_{len(metadata) + len(batches):06d}.jpg"
            rgb.save(source_path, format="JPEG", quality=95)
            with Image.open(source_path) as image:
                rgb = image.convert("RGB")
        pixels = np.asarray(rgb.resize((predictor.image_size, predictor.image_size)))
        image = torch.from_numpy((pixels / 255.0).astype(np.float32)).permute(2, 0, 1)
        batches.append((image, rgb, truth, split, present, source_path, mask_path))
        if len(batches) == batch_size:
            flush()
    if batches:
        flush()
    for cache in features:
        cache.flush()
    return (features if len(features) > 1 else features[0]), masks, metadata


def batches(features, masks, metadata, indices, batch_size, device, *, include_ids=False):
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        if isinstance(features, tuple) and len(features) == 3:
            levels = [torch.from_numpy(level[ids]).to(device=device, dtype=torch.float32)
                      for level in features]
            encoded = early_image_feature({"backbone_fpn": levels}, 352, feature_grid="fine")
        elif isinstance(features, tuple):
            fine_and_middle, deep = (torch.from_numpy(level[ids]).to(device=device, dtype=torch.float32)
                                     for level in features)
            deep = F.interpolate(deep, size=fine_and_middle.shape[-2:], mode="nearest")
            encoded = torch.cat((fine_and_middle, deep), dim=1)
        else:
            encoded = torch.from_numpy(features[ids]).to(device=device, dtype=torch.float32)
        batch = (encoded,
                 torch.from_numpy(masks[ids]).to(device=device, dtype=torch.float32),
                 torch.tensor([metadata[i][1] for i in ids], device=device, dtype=torch.float32))
        yield (*batch, ids) if include_ids else batch


@torch.no_grad()
def dev_predictions(head, features, masks, metadata, indices, batch_size, device):
    probabilities, objectness = [], []
    for encoded, _, _ in batches(features, masks, metadata, indices, batch_size, device):
        output = head(encoded)
        if "point_logits" in output:
            probabilities.append(output["point_logits"][:, 0].sigmoid().cpu().numpy())
        else:
            probabilities.append(output["foreground_logits"][:, 0].sigmoid().cpu().numpy())
            objectness.append(output["objectness_logits"].sigmoid().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(objectness) if objectness else None


def dev_dice(probabilities, truth):
    prediction = probabilities >= 0.5
    intersection = np.count_nonzero(prediction & truth.astype(bool), axis=(1, 2))
    total = prediction.sum(axis=(1, 2)) + truth.sum(axis=(1, 2))
    return float(np.mean(2 * intersection / np.maximum(total, 1)))


def quality_windows(rows, horizon, seeds_per_video):
    """Sample contiguous labeled windows across entries, exits and stable frames."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Propagation horizon must be a positive integer")
    if type(seeds_per_video) is not int or seeds_per_video < 1:
        raise ValueError("Propagation samples per video must be a positive integer")
    grouped = defaultdict(list)
    video_partitions = {}
    windows = []
    for row in rows:
        group = row["source_group"]
        if "video_id" in row or "frame_index" in row:
            video = row.get("video_id")
            index = row.get("frame_index")
            if not isinstance(video, str) or not video.strip() or type(index) is not int or index < 0:
                raise ValueError(f"Invalid labeled video frame identity: {row['image_id']}")
        elif group.startswith("cvc_seq_"):
            image = Path(row["image"])
            frame = image.stem
            if (not frame.isascii() or not frame.isdecimal()
                    or row["image_id"] != f"{group}_{frame}"
                    or image.parent.name != group or Path(row["mask"]).stem != frame):
                raise ValueError(f"Invalid CVC frame identity: {row['image_id']}")
            video, index = group, int(frame)
        else:
            if (row["image_id"].startswith("hyperkvasir_")
                    and not load_binary_mask(Path(row["mask"])).any()):
                windows.append((row["split"], [ManifestFrame(
                    row["image_id"], 0, Path(row["image"]), Path(row["mask"]))]))
            continue
        partition = (row["split"], group)
        if video_partitions.setdefault(video, partition) != partition:
            raise ValueError(f"Video spans multiple source groups or partitions: {video}")
        frame = ManifestFrame(video, index, Path(row["image"]), Path(row["mask"]))
        if row.get("quality_negative_frame") is True:
            if load_binary_mask(frame.mask_path).any():
                raise ValueError(f"Nonempty label for declared negative frame: {row['image_id']}")
            windows.append((row["split"], [frame]))
        else:
            grouped[video].append(frame)
    video_counts = Counter()
    for video, frames in sorted(grouped.items()):
        frames.sort(key=lambda frame: frame.frame_index)
        if len({frame.frame_index for frame in frames}) != len(frames):
            raise ValueError(f"Duplicate labeled frame index: {video}")
        # Keep short entry and exit clips while stopping at the first missing
        # source frame. The training horizon is a maximum rollout length.
        ends = {}
        contiguous_end = len(frames) - 1
        for i in range(len(frames) - 2, -1, -1):
            if frames[i + 1].frame_index != frames[i].frame_index + 1:
                contiguous_end = i
            elif contiguous_end > i:
                ends[i] = min(i + horizon, contiguous_end)
        starts = sorted(ends)
        if not starts:
            continue
        split, _ = video_partitions[video]
        video_counts[split] += 1
        present = [bool(load_binary_mask(frame.mask_path).any()) for frame in frames]
        entry_starts, transition_starts, empty_starts, other_starts = [], [], [], []
        for start in starts:
            if not present[start]:
                empty_starts.append(start)
            elif (start > 0 and not present[start - 1]
                  and frames[start].frame_index == frames[start - 1].frame_index + 1):
                entry_starts.append(start)
            elif not all(present[start + 1:ends[start] + 1]):
                transition_starts.append(start)
            else:
                other_starts.append(start)
        budget = min(len(starts), seeds_per_video)
        pools = (entry_starts, empty_starts, transition_starts, other_starts)
        budgets = [min(len(pool), budget // len(pools)) for pool in pools]
        remaining = budget - sum(budgets)
        while remaining:
            for index, pool in enumerate(pools):
                if remaining and budgets[index] < len(pool):
                    budgets[index] += 1
                    remaining -= 1
        selected = []
        for pool, count in zip(pools, budgets):
            selected.extend(pool[index] for index in np.linspace(0, len(pool) - 1, count, dtype=int))
        windows.extend((split, frames[start:ends[start] + 1]) for start in sorted(selected))
    if not all(video_counts[split] for split in ("train", "dev")):
        raise ValueError("Propagation quality requires labeled video windows in train and dev")
    return windows


def future_mask_dice(predictor, state, mask, frames, *, device):
    """Measure the native mask-reprompt rollout, including the actual conditioning mask."""
    predictor.reset_state(state)
    predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=torch.from_numpy(mask))
    future_present_dice = []
    seen = empty = false_alarms = suppressed = 0
    with ExitStack() as stack:
        if device == "mps":
            stack.enter_context(indexed_spatial_rope_mps(predictor, []))
        outputs = predictor.propagate_in_video(
            state, start_frame_idx=0, max_frame_num_to_track=len(frames) - 1)
        for expected, (local, object_ids, logits) in enumerate(outputs):
            if (type(local) is not int or local != expected or local >= len(frames)
                    or list(object_ids) != [1]
                    or tuple(logits.shape) != (1, 1, *mask.shape)):
                raise RuntimeError("Unexpected Lean rollout frame, object or mask geometry")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite Lean rollout mask")
            pixels = logits[0, 0].float().cpu().numpy()
            prediction = pixels > 0
            truth = load_binary_mask(frames[local].mask_path)
            if truth.shape != mask.shape:
                raise ValueError("Lean rollout and labeled mask have different geometry")
            seen += 1
            if local == 0:
                initial = decoded_mask_dice(prediction, truth)
            elif truth.any():
                dice = decoded_mask_dice(prediction, truth)
                was_suppressed = int((pixels <= -1023.5).all())
                suppressed += was_suppressed
                future_present_dice.append(dice)
            else:
                empty += 1
                false_alarm = int(prediction.any())
                false_alarms += false_alarm
    if seen != len(frames):
        raise RuntimeError("Incomplete Lean quality rollout")
    return dict(initial_dice=initial,
                future_present_dice=(float(np.mean(future_present_dice))
                                     if future_present_dice else None),
                future_present_frames=len(future_present_dice), future_empty_frames=empty,
                future_empty_false_alarms=false_alarms, future_present_suppressions=suppressed,
                future_present_suppression_rate=(
                    float(suppressed / len(future_present_dice))
                    if future_present_dice else None),
                future_empty_false_alarm_rate=(float(false_alarms / empty) if empty else None))


def propagation_quality_target(rollout):
    """Score a seed by initial and causal future mask quality.

    A suppressed prediction already has zero future Dice, so applying a second
    suppression penalty would count the same failure twice. Empty-frame false
    alarms remain a small secondary penalty because they are not represented by
    present-frame Dice.
    """
    initial = float(rollout["initial_dice"])
    future = rollout["future_present_dice"]
    future_quality = initial if future is None else float(future)
    empty_rate = rollout.get("future_empty_false_alarm_rate")
    empty_safety = 1.0 if empty_rate is None else max(0.0, 1.0 - float(empty_rate))
    # The geometric base prevents an empty initial mask from becoming
    # attractive. The modest empty-frame factor keeps acquisition selective
    # without dominating genuine polyp quality.
    geometric_quality = float(np.sqrt(max(0.0, initial) * max(0.0, future_quality)))
    utility = geometric_quality * (0.75 + 0.25 * empty_safety)
    return float(np.clip(utility, 0.0, 1.0))


@torch.inference_mode()
def capture_propagation_quality(predictor, head, windows, gate, device):
    fgpi = FGPI(FGPIConfig(gate.positives, gate.negatives))
    descriptors, targets, metadata, viable = [], [], [], []
    stats = defaultdict(list)
    labeled_windows = defaultdict(Counter)
    for i, (split, frames) in enumerate(windows, start=1):
        with tempfile.TemporaryDirectory(prefix="fgpi_quality_stage_") as temp:
            directory = Path(temp)
            stage_frames(frames, directory)
            state = predictor.init_state(
                video_path=str(directory), offload_video_to_cpu=True, offload_state_to_cpu=False)
            try:
                height, width = int(state["video_height"]), int(state["video_width"])
                for frame in frames:
                    with Image.open(frame.image_path) as image:
                        if image.size != (width, height):
                            raise ValueError(f"Video frame geometry changed in {frame.video_id}")
                _, _, descriptor, mask, _ = decode_staged_candidate(
                    predictor, state, directory / "000000.jpg", fgpi, head, gate)
                truth = load_binary_mask(frames[0].mask_path)
                present = bool(truth.any())
                if present:
                    labeled_windows[split]["present_seeds"] += 1
                    labeled_windows[split]["present_seeds_with_empty_future"] += any(
                        not load_binary_mask(frame.mask_path).any() for frame in frames[1:])
                else:
                    labeled_windows[split]["empty_seeds"] += 1
                has_candidate = mask is not None and bool(mask.any())
                if truth.shape != (height, width):
                    raise ValueError("Decoded candidate and training mask have different geometry")
                if descriptor is None:
                    raise RuntimeError("Heatmap quality capture returned no descriptor")
                descriptors.append(descriptor[0].cpu())
                target = 0.0
                if len(frames) > 1 and present and has_candidate:
                    rollout = future_mask_dice(predictor, state, mask, frames, device=device)
                    target = propagation_quality_target(rollout)
                    stats[split].append(rollout)
                elif len(frames) == 1 and present:
                    raise ValueError("A singleton quality negative has a nonempty label")
                metadata.append((split, present))
                targets.append(target)
                viable.append(has_candidate)
            finally:
                predictor.reset_state(state)
        if i % 16 == 0 or i == len(windows):
            print(f"Captured FGPI quality examples {i}/{len(windows)}", flush=True)
    summary = {}
    for split in ("train", "dev"):
        values = stats[split]
        future = [row["future_present_dice"] for row in values
                  if row["future_present_dice"] is not None]
        summary[split] = dict(
            labeled_windows={
                key: labeled_windows[split][key] for key in (
                    "present_seeds", "present_seeds_with_empty_future", "empty_seeds")
            },
            video_seeds=len(values),
            initial_dice=float(np.mean([row["initial_dice"] for row in values])) if values else None,
            future_present_dice=float(np.mean(future)) if future else None,
            future_empty_false_alarm_rate=(
                float(sum(row["future_empty_false_alarms"] for row in values)
                      / sum(row["future_empty_frames"] for row in values))
                if sum(row["future_empty_frames"] for row in values) else None),
            future_present_suppression_rate=(
                float(sum(row["future_present_suppressions"] for row in values)
                      / sum(row["future_present_frames"] for row in values))
                if sum(row["future_present_frames"] for row in values) else None),
            propagation_target=float(np.mean([propagation_quality_target(row) for row in values]))
            if values else None,
            **{key: sum(row[key] for row in values) for key in (
                "future_present_frames", "future_empty_frames", "future_empty_false_alarms",
                "future_present_suppressions")},
        )
    return metadata, (descriptors, np.asarray(targets, dtype=np.float32), np.asarray(viable)), summary


def capture_decoded_quality(predictor, head, metadata, gate):
    """Decode the frozen point head once per example and cache quality inputs.

    Failed or empty decoded candidates remain in the cache with a zero Dice
    target. They are hard negatives for the admission head and are necessary
    for a useful abstention threshold.
    """
    fgpi = FGPI(FGPIConfig(gate.positives, gate.negatives))
    descriptors, targets, viable = [], [], []
    # Keep the one-frame staging directory off the experiment volume. The
    # feature cache remains on the requested output drive, while this short
    # lived symlink avoids Drive filesystem quota and sync limitations.
    with tempfile.TemporaryDirectory(prefix="fgpi_quality_stage_") as stage:
        image = Path(stage) / "000000.jpg"
        for i, (_, _, image_path, mask_path) in enumerate(metadata, start=1):
            image.symlink_to(Path(image_path).resolve())
            try:
                with torch.no_grad():
                    _, _, descriptor, mask, _ = decode_frame_candidate(
                        predictor, image, fgpi, head, gate)
                    if descriptor is None:
                        raise RuntimeError("Heatmap quality capture returned no descriptor")
                    descriptors.append(descriptor[0].cpu())
                    has_candidate = mask is not None and bool(mask.any())
                    viable.append(has_candidate)
                    targets.append(
                        decoded_mask_dice(mask, load_binary_mask(mask_path))
                        if has_candidate and mask_path is not None else 0.0
                    )
            finally:
                image.unlink()
            if i % 64 == 0 or i == len(metadata):
                print(f"Decoded FGPI examples {i}/{len(metadata)}", flush=True)
    return descriptors, np.asarray(targets, dtype=np.float32), np.asarray(viable, dtype=bool)


def fit_candidate_quality(head, capture, train_indices, dev_indices, dev_present,
                          args, device, rng, run, settings, *, start_step=0,
                          dev_empty_video=None):
    descriptors, targets, viable = capture
    head.eval().requires_grad_(False)
    train = list(train_indices)
    dev = list(dev_indices)
    if not train or not dev or not targets[train].any() or not targets[dev].any():
        raise ValueError("Quality fitting requires positive-quality candidates in train and dev")
    x_train = torch.stack([descriptors[i] for i in train]).to(device)
    y_train = torch.from_numpy(targets[train]).to(device)
    x_dev = torch.stack([descriptors[i] for i in dev]).to(device)
    y_dev = torch.from_numpy(targets[dev]).to(device)
    quality = head.quality.requires_grad_(True)
    optimizer = torch.optim.AdamW(quality.parameters(), lr=0.002)
    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(1, args.epochs + 1):
        quality.train()
        losses = []
        order = rng.permutation(len(train))
        for start in range(0, len(train), args.batch_size):
            ids = torch.as_tensor(order[start:start + args.batch_size], device=device)
            optimizer.zero_grad(set_to_none=True)
            predicted = quality(x_train[ids]).squeeze(-1).sigmoid()
            loss = F.smooth_l1_loss(predicted, y_train[ids])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        quality.eval()
        with torch.no_grad():
            predicted = quality(x_dev).squeeze(-1).sigmoid()
            dev_loss = float(F.smooth_l1_loss(predicted, y_dev))
            dev_mae = float((predicted - y_dev).abs().mean())
        row = dict(quality_epoch=epoch, quality_loss=float(np.mean(losses)),
                   dev_quality_smooth_l1=dev_loss, dev_quality_mae=dev_mae)
        history.append(row)
        print(json.dumps(row), flush=True)
        if run is not None:
            run.log(row, step=start_step + epoch)
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in quality.state_dict().items()}
    if best_state is None:
        raise FloatingPointError("Quality training produced no finite development loss")
    quality.load_state_dict(best_state)
    quality.requires_grad_(False)
    with torch.no_grad():
        scores = quality(x_dev).squeeze(-1).sigmoid().cpu().numpy()

    # Optimize achieved quality over all positive examples. Rejected positives
    # contribute zero, so high coverage cannot hide poor accepted seeds.
    dice = targets[dev_indices]
    if not dev_present.any() or dev_present.all():
        raise ValueError("Quality calibration requires positive and empty development examples")
    trials = []
    for percent in range(5, 101, 5):
        threshold = percent / 100
        admitted = (scores >= threshold) & viable[dev_indices]
        on_positive = admitted & dev_present
        false_rate = float(admitted[~dev_present].mean())
        positive_quality = float(np.where(dev_present & admitted, dice, 0.0).sum()
                                 / dev_present.sum())
        trials.append(dict(threshold=threshold, coverage=float(admitted.mean()),
                           positive_coverage=float(admitted[dev_present].mean()),
                           empty_frame_false_admissions=int(admitted[~dev_present].sum()),
                           empty_frame_false_admission_rate=false_rate,
                           accepted_positive_target=float(dice[on_positive].mean()) if on_positive.any() else None,
                           positive_quality=positive_quality))
        if dev_empty_video is not None and dev_empty_video.any():
            trials[-1].update(
                empty_video_examples=int(dev_empty_video.sum()),
                empty_video_false_admissions=int(admitted[dev_empty_video].sum()),
                empty_video_false_admission_rate=float(admitted[dev_empty_video].mean()),
            )
    # Keep a meaningful fraction of positive candidates while enforcing the
    # false-admission budget. This prevents a high threshold from winning by
    # abstaining on nearly every real polyp.
    eligible = [row for row in trials
                if row["empty_frame_false_admission_rate"] <= 0.02
                and row["positive_coverage"] >= 0.35]
    if not eligible:
        # Small development sets can make the coverage floor infeasible. In
        # that case retain the safety budget and choose the best available
        # positive coverage, instead of silently accepting an empty predictor.
        eligible = [row for row in trials
                    if row["empty_frame_false_admission_rate"] <= 0.02]
    if not eligible:
        raise RuntimeError("No quality threshold meets the development false-admission budget")
    selected = max(eligible, key=lambda row: (
        row["positive_quality"], row["accepted_positive_target"] or -1.0,
        row["positive_coverage"], -row["threshold"]))
    gate = replace(settings, threshold=selected["threshold"])
    return gate, selected, trials, history


def train_quality_only(args, predictor, head, base_gate, rows, device, rng, run,
                       backbone_sha256, revision, initial_checkpoint):
    """Refit only the quality scorer using chronological public video rollouts."""
    if not isinstance(base_gate, CandidateQualityGate):
        raise ValueError("Quality-only training requires a learned-point checkpoint")
    windows = quality_windows(rows, args.future_horizon, args.future_samples_per_video)
    metadata, capture, window_summary = capture_propagation_quality(
        predictor, head, windows, base_gate, device)
    train_indices = np.flatnonzero([split == "train" for split, _ in metadata])
    dev_indices = np.flatnonzero([split == "dev" for split, _ in metadata])
    dev_present = np.asarray([metadata[i][1] for i in dev_indices], dtype=bool)
    negative_video_ids = {row["video_id"] for row in rows if row.get("quality_negative_frame") is True}
    for split, indices in (("train", train_indices), ("dev", dev_indices)):
        negative_stills = sum(
            part == split and len(frames) == 1 and frames[0].video_id not in negative_video_ids
            for part, frames in windows)
        window_summary[split]["explicit_negative_stills"] = negative_stills
        window_summary[split]["empty_video_seeds"] = (
            sum(not metadata[i][1] for i in indices) - negative_stills)
        window_summary[split]["nonempty_candidates"] = int(capture[2][indices].sum())
    gate, metrics, trials, history = fit_candidate_quality(
        head, capture, train_indices, dev_indices, dev_present, args, device, rng, run, base_gate,
        dev_empty_video=np.asarray([
            not metadata[i][1] and (len(windows[i][1]) > 1
                                    or windows[i][1][0].video_id in negative_video_ids)
            for i in dev_indices], dtype=bool))
    provenance = {
        "backbone_sha256": backbone_sha256,
        "lean_source_revision": revision,
        "initial_checkpoint_sha256": initial_checkpoint,
        "quality_target": TRANSITION_ROLLOUT_TARGET,
        "quality_input": HEATMAP_QUALITY_INPUT,
        "training_initialization_mode": "mask_reprompt",
        "quality_target_policy": {
            "formula": (
                "sqrt(initial_dice * future_present_dice_or_initial_dice) * "
                "(0.75 + 0.25*(1-future_empty_false_alarm_rate))"
            ),
            "regression_loss": "smooth_l1_on_sigmoid_quality",
            "future_horizon": args.future_horizon,
            "future_samples_per_video": args.future_samples_per_video,
            "future_source": "labeled_public_video_windows",
            "window_sampling": "evenly_spaced_across_entry_empty_exit_and_stable_starts",
            "window_length_policy": "up_to_future_horizon_without_crossing_frame_gaps",
            "negative_source": "labeled_empty_video_frames_and_hyperkvasir_stills",
            "anchor_source": "decoded_fgpi_mask",
            "propagation": "native_lean_sam2",
            "future_supervision": "all_future_frames_present_dice_and_empty_false_alarm",
            "future_empty_quality": "one_minus_false_alarm_rate_when_empty_frames_exist",
            "without_future_positive": "initial_dice",
            "without_future_empty": "no_empty_frame_penalty",
        },
        "quality_train_examples": int(len(train_indices)),
        "quality_dev_examples": int(len(dev_indices)),
        "quality_window_summary": window_summary,
        "selected_quality_epoch": min(history, key=lambda row: row["dev_quality_smooth_l1"])["quality_epoch"],
        "quality_parent_checkpoint": str(args.initialize_from),
        "trainer_source_sha256": file_sha256(Path(__file__)),
        "acquisition_source_sha256": file_sha256(
            Path(__file__).resolve().parents[1] / "modeling/modules/fgpi/acquisition_head.py"),
        "split_sha256": file_sha256(args.split_file),
        "manifest_sha256": file_sha256(args.manifest),
        "seed": args.seed,
    }
    payload = acquisition_checkpoint(head.cpu(), gate, provenance)
    torch.save(payload, args.output / "fgpi_acquisition.pt")
    report = {
        "mode": "quality_only_propagation_aware",
        "provenance": provenance,
        "quality_history": history,
        "calibration": metrics,
        "gate_trials": trials,
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    if run is not None:
        run.log({f"calibration/{key}": value for key, value in metrics.items()
                 if value is not None}, step=args.epochs + 1)
        finalize_tracking(run, args.output,
                          {"best_quality_dev_smooth_l1": min(
                              row["dev_quality_smooth_l1"] for row in history),
                           "selected_quality_epoch": provenance["selected_quality_epoch"],
                           "quality_threshold": gate.threshold},
                          ("fgpi_acquisition.pt", "training.json"))
        run.finish()
    print(json.dumps({"mode": report["mode"], "calibration": metrics,
                      "window_summary": window_summary}), flush=True)


def calibrate(head, features, masks, indices, present, probabilities, objectness, device):
    """Select the gate using the same connected support and point picker as inference."""
    grid = product((0.35, 0.5, 0.65, 0.8, 0.9, 0.95), (0.55, 0.65, 0.75, 0.85),
                   (0.15, 0.25, 0.35))
    spatial = {}
    for foreground, background in product((0.55, 0.65, 0.75, 0.85), (0.15, 0.25, 0.35)):
        eligible = ((probabilities >= foreground).mean(axis=(1, 2)) >= 0.001
                    ) & (probabilities <= background).any(axis=(1, 2))
        spatial[foreground, background] = eligible
    truth = masks[indices].astype(bool)
    ranked = []
    for presence, foreground, background in grid:
        eligible = (objectness >= presence) & spatial[foreground, background]
        # Cheap ranking of candidates before applying the full runtime selector.
        fg_true = (probabilities * truth).max(axis=(1, 2))
        fg_false = (probabilities * ~truth).max(axis=(1, 2))
        likely_correct = eligible & present & (fg_true > fg_false)
        false_rate = float(eligible[~present].mean())
        ranked.append((float(likely_correct.sum() / present.sum()) - 2 * false_rate,
                       presence, foreground, background))
    best = None
    results = []
    # Cache point results across presence thresholds. The head is evaluated once
    # above, so threshold trials use its exact frozen predictions and tokens.
    class CachedHead:
        def __init__(self, probability, presence):
            self.output = {
                "foreground_logits": torch.logit(torch.from_numpy(probability).clamp(1e-7, 1 - 1e-7))[None, None],
                "objectness_logits": torch.logit(torch.tensor([presence]).clamp(1e-7, 1 - 1e-7)),
            }

        def __call__(self, features):
            return self.output

    selected = {}
    for _, presence, foreground, background in sorted(ranked, reverse=True)[:24]:
        gate = AcquisitionGate(presence, foreground, background)
        accepted = np.zeros(len(indices), dtype=bool)
        correct = np.zeros(len(indices), dtype=bool)
        for j in np.flatnonzero((objectness >= presence) & spatial[foreground, background]):
            index = indices[j]
            key = (j, foreground, background)
            if key not in selected:
                encoded = torch.from_numpy(features[index].astype(np.float32))
                shape = tuple(masks[index].shape)
                prompt, _, _ = learned_candidate(
                    CachedHead(probabilities[j], objectness[j]), encoded, shape,
                    gate=gate, positives=2, negatives=2)
                selected[key] = prompt
            prompt = selected[key]
            if prompt is not None:
                accepted[j] = True
                correct[j] = all(bool(masks[index, int(y), int(x)]) == bool(label)
                                 for (x, y), label in zip(prompt["point_coords"], prompt["point_labels"]))
        true_count = int((correct & present).sum())
        false_count = int(accepted[~present].sum())
        wrong_count = int((accepted & present & ~correct).sum())
        selection = (true_count / int(present.sum()) - 2 * false_count / int((~present).sum())
                     - wrong_count / int(present.sum()))
        result = {"gate": vars(gate), "correct_prompts": true_count,
                  "wrong_prompts_on_positive_images": wrong_count,
                  "learned_prompts_on_background_crops": false_count,
                  "positive_images": int(present.sum()), "background_crops": int((~present).sum())}
        results.append(result)
        if best is None or selection > best[0]:
            best = (selection, gate, result)
    return best[1], best[2], results


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    learning_rate = getattr(args, "learning_rate", 0.002)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rows = load_partition(args.manifest, args.split_file)
    repo, revision = source_identity("lean")
    backbone_sha256 = file_sha256(args.backbone)
    initial_checkpoint = None
    multiscale = getattr(args, "multiscale", False)
    continuous_only = getattr(args, "continuous_only", False)
    channels = 352 if multiscale else 32
    feature_grid = getattr(args, "feature_grid", "middle")
    if feature_grid != "middle" and not multiscale:
        raise ValueError("--feature-grid fine requires --multiscale")
    quality_only = getattr(args, "quality_only", False)
    if args.initialize_from is not None:
        initial_checkpoint = file_sha256(args.initialize_from)
        initial_head, initial_gate, _ = load_acquisition_checkpoint(
            args.initialize_from, backbone_sha256=backbone_sha256,
            lean_source_revision=revision, device="cpu", initialize_training=True)
        if initial_head.in_channels != channels:
            raise ValueError("The initialization checkpoint must use the requested FGPI scales")
        initial_feature_grid = getattr(initial_head, "feature_grid", "middle")
        if initial_feature_grid != feature_grid:
            if quality_only or not getattr(initial_head, "learned_points", False):
                raise ValueError("Changing the FGPI feature grid requires refitting the point head")
            # The convolution weights are grid-independent. Refit both the
            # heatmaps and their quality calibration at the new resolution.
            initial_head.feature_grid = feature_grid
        if continuous_only and getattr(initial_head, "learned_points", False):
            raise ValueError("A learned-point checkpoint requires candidate quality calibration")
    if quality_only and (
            initial_checkpoint is None or not isinstance(initial_gate, CandidateQualityGate)):
        raise ValueError("--quality-only requires a learned-point --initialize-from checkpoint")
    variable_point_counts = getattr(args, "variable_point_counts", False)
    if variable_point_counts and (not multiscale or continuous_only):
        raise ValueError("Variable point counts require learned heatmaps")
    if variable_point_counts and initial_checkpoint is not None:
        if not isinstance(initial_gate, CandidateQualityGate):
            raise ValueError("Variable point counts require a learned-point initialization")
        initial_gate = replace(initial_gate, variable_point_counts=True)
    predictor = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=args.backbone.resolve(), device=device), repo)
    args.output.mkdir(parents=True)
    run = None
    if args.wandb_mode != "disabled":
        run = start_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            mode=args.wandb_mode,
            base_url=args.wandb_base_url,
            config={
                "epochs": args.epochs, "batch_size": args.batch_size,
                "learning_rate": learning_rate,
                "encoder_batch_size": args.encoder_batch_size, "seed": args.seed,
                "multiscale": args.multiscale, "feature_channels": channels,
                "feature_grid": feature_grid,
                "manifest": str(args.manifest), "split_file": str(args.split_file),
                **({"quality_target": TRANSITION_ROLLOUT_TARGET,
                    "quality_input": HEATMAP_QUALITY_INPUT,
                    "training_initialization_mode": "mask_reprompt",
                    "parent_checkpoint_sha256": initial_checkpoint,
                    "future_horizon": args.future_horizon,
                    "future_samples_per_video": args.future_samples_per_video}
                   if quality_only else {}),
            },
            output_dir=args.output,
            tags=["fgpi", "lean-sam2", "multiscale" if args.multiscale else "single-scale"],
        )
    rng = np.random.default_rng(args.seed)
    if initial_checkpoint is None:
        head = (MultiScaleForegroundAcquisitionHead(
                    learned_points=not continuous_only, feature_grid=feature_grid)
                if multiscale else ForegroundAcquisitionHead(channels))
    else:
        head = initial_head.requires_grad_(not quality_only)
    learned_points = getattr(head, "learned_points", False)
    if any("box_annotation" in row for row in rows) and (not learned_points or quality_only):
        raise ValueError("Box supervision requires training the multiscale point head")
    if quality_only:
        head.to(device).eval()
        train_quality_only(args, predictor, head, initial_gate, rows, device, rng, run,
                           backbone_sha256, revision, initial_checkpoint)
        return
    quality_history = []
    with tempfile.TemporaryDirectory(prefix="fgpi_features_", dir=args.output) as directory:
        directory = Path(directory)
        features, masks, metadata = capture_features(
            predictor, rows, directory, device, args.encoder_batch_size, args.seed,
            full_frames=args.full_frames, channels=channels,
            learned_points=learned_points, feature_grid=feature_grid)
        if device == "mps":
            torch.mps.empty_cache()
        counts = Counter((item[0], item[1]) for item in metadata)
        print(f"Encoded split counts: {dict(counts)}", flush=True)
        if any(counts[split, present] == 0 for split, present in product(("train", "dev"), (True, False))):
            raise ValueError("Both classes must have train and dev examples")
        train_indices = np.array([i for i, item in enumerate(metadata) if item[0] == "train"])
        dev_indices = np.array([i for i, item in enumerate(metadata) if item[0] == "dev"])
        dev_present = np.array([metadata[i][1] for i in dev_indices])
        weak_train = np.array([present and mask is None for _, present, _, mask in metadata])
        head.to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.epochs, eta_min=learning_rate * 0.1)
        best_score, best_state, history = -float("inf"), None, []
        for epoch in range(1, args.epochs + 1):
            head.train()
            losses = []
            for encoded, truth, presence, ids in batches(
                    features, masks, metadata, rng.permutation(train_indices), args.batch_size, device,
                    include_ids=True):
                optimizer.zero_grad(set_to_none=True)
                output = head(encoded)
                if "point_logits" in output:
                    logits = output["point_logits"]
                    weak = weak_train[ids]
                    if not weak.any():
                        loss = point_heatmap_loss(logits, truth, objectness=presence)
                    else:
                        strong_ids = np.flatnonzero(~weak).tolist()
                        weak_ids = np.flatnonzero(weak).tolist()
                        loss = len(weak_ids) * box_point_loss(logits[weak_ids], truth[weak_ids])
                        if strong_ids:
                            loss = loss + len(strong_ids) * point_heatmap_loss(
                                logits[strong_ids], truth[strong_ids], objectness=presence[strong_ids])
                        loss = loss / len(ids)
                else:
                    loss = acquisition_loss(output, truth, objectness=presence)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            scheduler.step()
            head.eval()
            probabilities, objectness = dev_predictions(
                head, features, masks, metadata, dev_indices, args.batch_size, device)
            target_maps = masks[dev_indices, 0] if learned_points else masks[dev_indices]
            dice = dev_dice(probabilities[dev_present], target_maps[dev_present])
            if learned_points:
                # A single high-confidence foreground peak can trigger a point prompt.
                empty_examples = probabilities[~dev_present]
                empty_peak_mean = (float(empty_examples.max(axis=(1, 2)).mean())
                                   if len(empty_examples) else 0.0)
                score = 0.5 * (dice + 1 - empty_peak_mean)
                dev_metrics = dict(dev_positive_heatmap_dice=dice,
                                   dev_empty_foreground_peak=empty_peak_mean)
            else:
                p = np.clip(objectness, 1e-7, 1 - 1e-7)
                presence_loss = float(-np.log(np.where(dev_present, p, 1 - p)).mean())
                score = dice - 0.2 * presence_loss
                dev_metrics = dict(dev_dense_dice=dice, dev_objectness_bce=presence_loss)
            row = dict(epoch=epoch, loss=float(np.mean(losses)), selection_score=score, **dev_metrics)
            history.append(row)
            print(json.dumps(row), flush=True)
            if run is not None:
                run.log(row, step=epoch)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        head.load_state_dict(best_state)
        gate, metrics, trials = None, None, []
        if learned_points:
            del features, masks
            settings = (initial_gate if initial_checkpoint is not None else
                        CandidateQualityGate(
                            0.5, variable_point_counts=variable_point_counts))
            quality_metadata = [item for item, weak in zip(metadata, weak_train, strict=True) if not weak]
            quality_train = np.array([i for i, item in enumerate(quality_metadata) if item[0] == "train"])
            quality_dev = np.array([i for i, item in enumerate(quality_metadata) if item[0] == "dev"])
            capture = capture_decoded_quality(predictor, head, quality_metadata, settings)
            gate, metrics, trials, quality_history = fit_candidate_quality(
                head, capture, quality_train, quality_dev, dev_present, args, device, rng, run,
                settings, start_step=args.epochs)
        elif not continuous_only:
            probabilities, objectness = dev_predictions(
                head, features, masks, metadata, dev_indices, args.batch_size, device)
            gate, metrics, trials = calibrate(
                head, features, masks, dev_indices, dev_present, probabilities, objectness, device)
    negative_sources = {
        split: Counter(
            "empty_frames" if mask_path is not None else "background_crops"
            for part, present, _, mask_path in metadata if part == split and not present)
        for split in ("train", "dev")
    }
    used_sources = sorted(negative_sources["train"].keys() | negative_sources["dev"].keys())
    negative_examples = "_and_".join(used_sources)
    provenance = {
        "backbone_sha256": backbone_sha256, "lean_source_revision": revision,
        "negative_examples": negative_examples,
        "continuous_only": gate is None,
        "early_fpn_channels": [32, 64, 256] if channels == 352 else [32],
        "feature_grid": feature_grid,
        "split_sha256": file_sha256(args.split_file),
        "manifest_sha256": file_sha256(args.manifest),
        "trainer_source_sha256": file_sha256(Path(__file__)),
        "acquisition_source_sha256": file_sha256(Path(__file__).resolve().parents[1]
                                                 / "modeling/modules/fgpi/acquisition_head.py"),
        "seed": args.seed, "selected_epoch": max(history, key=lambda r: r["selection_score"])["epoch"],
        "learning_rate": learning_rate,
        "counts": {split: {"positive_images": counts[split, True],
                           **{source: negative_sources[split][source] for source in used_sources}}
                   for split in ("train", "dev")},
    }
    if used_sources == ["background_crops"]:
        provenance["kvasir_split_sha256"] = provenance["split_sha256"]
        provenance["kvasir_manifest_sha256"] = provenance["manifest_sha256"]
    if initial_checkpoint is not None:
        provenance["initial_checkpoint_sha256"] = initial_checkpoint
        provenance["initial_feature_grid"] = initial_feature_grid
    if learned_points:
        provenance["quality_target"] = DECODED_DICE_TARGET
        provenance["quality_input"] = HEATMAP_QUALITY_INPUT
        if weak_train.any():
            provenance["positive_box_training_examples"] = int(weak_train.sum())
        provenance["selected_quality_epoch"] = min(
            quality_history, key=lambda row: row["dev_quality_smooth_l1"])["quality_epoch"]
    torch.save(acquisition_checkpoint(head.cpu(), gate, provenance), args.output / "fgpi_acquisition.pt")
    report = dict(provenance=provenance, history=history, calibration=metrics, gate_trials=trials)
    if learned_points:
        report["quality_history"] = quality_history
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
    if run is not None:
        if learned_points:
            run.log({f"calibration/{key}": value for key, value in metrics.items()
                     if value is not None}, step=2 * args.epochs + 1)
        finalize_tracking(
            run, args.output,
            {"best_selection_score": max(history, key=lambda r: r["selection_score"])["selection_score"],
             "selected_epoch": provenance["selected_epoch"], "feature_channels": channels},
            ("fgpi_acquisition.pt", "training.json"),
        )
        run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "split-file", "backbone", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-grid", choices=("middle", "fine"), default="middle")
    parser.add_argument("--full-frames", action="store_true",
                        help="Train directly on labeled positive and empty frames")
    parser.add_argument("--multiscale", action="store_true",
                        help="Fuse the frozen 32-, 64-, and 256-channel FPN levels")
    parser.add_argument("--continuous-only", action="store_true",
                        help="Train foreground and presence logits without calibrating a prompt gate")
    parser.add_argument("--variable-point-counts", action="store_true",
                        help="Allow sparse heatmaps to emit fewer useful negatives and positives")
    parser.add_argument("--initialize-from", type=Path,
                        help="Continue training an FGPI head from the same backbone. A change "
                             "of feature grid requires refitting the point head and quality.")
    parser.add_argument("--quality-only", action="store_true",
                        help="Freeze FGPI point generation and fit only candidate quality")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.002,
                        help="Peak learning rate for heatmap training")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--encoder-batch-size", type=int, default=2)
    parser.add_argument("--future-horizon", type=int, default=2,
                        help="Nearby future labeled video frames used for quality targets")
    parser.add_argument("--future-samples-per-video", type=int, default=8,
                        help="Maximum seed frames per video used for propagation targets")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-base-url", default="https://forge.coreweave.com/api/wandb")
    parser.add_argument("--wandb-entity", default="adenoid-hypertrophy")
    parser.add_argument("--wandb-project", default="multi-scale")
    parser.add_argument("--wandb-name", default=None)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.encoder_batch_size,
           args.future_horizon, args.future_samples_per_video) < 1:
        parser.error("Epoch, batch, horizon, and sample counts must be positive")
    train(args)


if __name__ == "__main__":
    main()
