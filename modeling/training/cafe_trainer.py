"""Train the CAFE adapter through native Lean-SAM2 mask supervision.

The trainer optimizes CAFE's adapter projections through a caller-supplied
native Lean-SAM2 rollout. This keeps the training objective aligned with the
production segmentation path instead of regressing intermediate FPN features.
Finetuning and checkpoint selection use a one-time mask seed from the first
foreground mask in each sequence. External YOLO/CAPG prompting belongs to the
separate evaluation entry point.
"""

from __future__ import annotations

import hashlib
import argparse
import json
import sys
import tempfile
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.io import load_binary_mask
from datasets.public_polyp import collect_cvc_rows
from datasets.splits import read_manifest_rows, validate_manifest_partitions
from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
)
from modeling.device import resolve_device
from modeling.modules.CAFE import (
    CAFE_HISTORY_POLICY,
    CMSA_PAPER_DIM,
    CMSA_PAPER_NUM_REFS,
    LeanCMSAReader,
    apply_cafe_to_predictor,
)

FPN_CHANNELS = (32, 64, 256)
CMSA_COMMON_CHANNELS = CMSA_PAPER_DIM
CMSA_NUM_REFS = CMSA_PAPER_NUM_REFS
CMSA_MAX_HISTORY = 2
CMSA_ATTENTION_GRID = 16


def _rows(path: Path) -> list[dict]:
    rows = read_manifest_rows(path)
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("tensor_file"), str)
        or not isinstance(row.get("source_group"), str)
        for row in rows
    ):
        raise ValueError("Each CAFE row needs tensor_file and source_group")
    tensor_files = [row["tensor_file"] for row in rows]
    if len(tensor_files) != len(set(tensor_files)):
        raise ValueError("CAFE manifest contains duplicate tensor_file entries")
    return rows


def _levels(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain three FPN levels")
    result = []
    for level in value:
        if not isinstance(level, torch.Tensor) or level.ndim != 4:
            raise ValueError(f"{label} levels must be BCHW tensors")
        if not torch.is_floating_point(level) or not torch.isfinite(level).all():
            raise ValueError(f"{label} levels must be finite floating point tensors")
        result.append(level.float())
    return result


def _mask_sample(path: Path, *, max_history: int = CMSA_MAX_HISTORY):
    """Load a downstream sample with a frame-level segmentation target.

    The native Lean-SAM2 rollout is supplied by the caller because constructing
    its video state depends on the pinned checkpoint and prompt protocol. The
    sample still owns the frozen FPN sequence and the ground-truth mask used by
    the downstream objective.
    """
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or "current" not in value:
        raise ValueError(f"CAFE downstream sample needs current: {path}")
    current = _levels(value["current"], "current")
    history = value.get("history", [])
    if not isinstance(history, (list, tuple)) or len(history) > max_history:
        raise ValueError(f"CAFE downstream history is invalid: {path}")
    history = [_levels(frame, "history frame") for frame in history]
    target = value.get("target_mask", value.get("mask"))
    if not isinstance(target, torch.Tensor):
        target = torch.as_tensor(target) if target is not None else None
    if target is None or target.ndim not in (2, 3, 4):
        raise ValueError(
            f"CAFE downstream sample needs target_mask with shape [H,W] or [B,1,H,W]: {path}"
        )
    target = target.float()
    if target.ndim == 3 and target.shape[0] == 1:
        target = target[0]
    if target.ndim == 2:
        target = target[None, None]
    elif target.ndim == 3:
        target = target[:, None]
    if target.shape[0] != current[0].shape[0] or target.shape[1] != 1:
        raise ValueError(f"CAFE downstream target_mask batch/channel mismatch: {path}")
    if not torch.isfinite(target).all():
        raise ValueError(f"CAFE downstream target_mask must be finite: {path}")
    target = target.clamp(0, 1)
    for level, expected_channels in enumerate(FPN_CHANNELS):
        if current[level].shape[1] != expected_channels:
            raise ValueError(f"CAFE current channel mismatch at level {level}: {path}")
    for frame_index, frame in enumerate(history):
        for level, (source, expected) in enumerate(zip(frame, current)):
            if source.shape != expected.shape:
                raise ValueError(
                    f"CAFE history shape mismatch at frame {frame_index}, level {level}: {path}"
                )
    return {"current": current, "history": history, "target_mask": target}


def downstream_mask_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return a mask loss that also penalizes false foreground on empty frames."""
    if not isinstance(logits, torch.Tensor) or logits.ndim not in (2, 3, 4):
        raise ValueError("CAFE rollout must return mask logits with 2 to 4 dimensions")
    if logits.ndim == 2:
        logits = logits[None, None]
    elif logits.ndim == 3:
        logits = logits[:, None]
    if logits.shape[:2] != target.shape[:2] or not torch.isfinite(logits).all():
        raise ValueError("CAFE rollout returned invalid mask logits")
    if logits.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest-exact")
    target = target.to(device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).flatten(1).sum(1)
    target_area = target.flatten(1).sum(1)
    denominator = probability.flatten(1).sum(1) + target_area
    foreground_dice = 1 - (2 * intersection + 1e-6) / (denominator + 1e-6)
    empty_penalty = probability.flatten(1).mean(1)
    dice = torch.where(target_area == 0, empty_penalty, foreground_dice)
    return bce + dice.mean()


def _build_scheduler(optimizer, *, name: str, epochs: int, learning_rate: float):
    """Create the optional epoch-level learning-rate schedule."""
    if name == "constant":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=learning_rate * 0.1,
        )
    raise ValueError("scheduler must be 'cosine' or 'constant'")


def _rollout_logits(rollout: Callable, reader, sample, *, training: bool):
    result = rollout(reader, sample, training=training)
    if isinstance(result, Mapping):
        result = result.get(
            "logits", result.get("pred_masks_high_res", result.get("pred_masks"))
        )
    elif isinstance(result, (tuple, list)):
        result = result[0]
    if not isinstance(result, torch.Tensor):
        raise TypeError("CAFE rollout must return mask logits or a mapping with logits")
    return result


@torch.no_grad()
def _evaluate_downstream(reader, rows, manifest_path, device, rollout):
    if not rows:
        raise ValueError("CAFE validation requires at least one manifest row")
    reader.eval()
    losses = []
    for row in rows:
        sample = _mask_sample(
            (manifest_path.parent / row["tensor_file"]).resolve(strict=True)
        )
        sample["current"] = [value.to(device) for value in sample["current"]]
        sample["history"] = [
            [value.to(device) for value in frame] for frame in sample["history"]
        ]
        sample["target_mask"] = sample["target_mask"].to(device)
        logits = _rollout_logits(rollout, reader, sample, training=False)
        loss = downstream_mask_loss(logits, sample["target_mask"])
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "CAFE downstream validation loss became non-finite"
            )
        losses.append(float(loss.cpu()))
    return sum(losses) / len(losses)


def train_cafe(
    manifest: str | Path,
    output: str | Path,
    *,
    cmsa_checkpoint: str | Path,
    rollout: Callable,
    validation_manifest: str | Path,
    epochs: int = 2,
    learning_rate: float = 1e-5,
    scheduler: str = "cosine",
    update_scale: float = 1.0,
    device: str = "auto",
    seed: int = 0,
    backbone_sha256: str | None = None,
    gradient_clip_norm: float | None = 1.0,
    residual_loss_weight: float = 1e-3,
):
    """Train adapter projections against native Lean-SAM2 mask logits.

    ``rollout`` must execute the frozen native predictor and install
    :func:`apply_cafe_to_predictor` with ``training=True``. It receives
    ``(reader, sample, training=...)`` and returns mask logits. Keeping this
    boundary explicit prevents the old feature-regression objective from being
    mistaken for downstream retraining.
    """
    if not callable(rollout):
        raise TypeError("rollout must be callable")
    if epochs < 1 or learning_rate <= 0:
        raise ValueError("epochs must be positive and learning_rate must be positive")
    if isinstance(update_scale, bool) or not isinstance(update_scale, (int, float)):
        raise TypeError("update_scale must be a finite non-negative number")
    update_scale = float(update_scale)
    if not torch.isfinite(torch.tensor(update_scale)) or update_scale < 0:
        raise ValueError("update_scale must be a finite non-negative number")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive or None")
    if residual_loss_weight < 0:
        raise ValueError("residual_loss_weight must be non-negative")
    manifest_path = Path(manifest).resolve(strict=True)
    validation_path = Path(validation_manifest).resolve(strict=True)
    checkpoint_path = Path(cmsa_checkpoint).resolve(strict=True)
    rows, validation_rows = _rows(manifest_path), _rows(validation_path)
    validate_manifest_partitions(rows, validation_rows)
    train_files = {
        (manifest_path.parent / row["tensor_file"]).resolve(strict=True) for row in rows
    }
    validation_files = {
        (validation_path.parent / row["tensor_file"]).resolve(strict=True)
        for row in validation_rows
    }
    overlap = train_files & validation_files
    if overlap:
        raise ValueError(
            f"CAFE train and validation manifests overlap: {sorted(overlap)[:3]}"
        )
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    device_name = resolve_device(device)
    torch.manual_seed(seed)
    reader = (
        LeanCMSAReader(
            channels=FPN_CHANNELS,
            common_channels=CMSA_COMMON_CHANNELS,
            num_refs=CMSA_NUM_REFS,
            max_history=CMSA_MAX_HISTORY,
            attention_grid=CMSA_ATTENTION_GRID,
            update_scale=update_scale,
        )
        .to(device_name)
        .train()
    )
    if reader.load_upstream_checkpoint(checkpoint_path) != "upstream_cmsa_attention":
        raise ValueError(
            "CAFE training requires the official CMSA attention checkpoint"
        )
    reader.freeze_attention()
    parameters = list(reader.trainable_adapter_parameters())
    if not parameters:
        raise RuntimeError("CAFE has no trainable adapter parameters")
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    lr_scheduler = _build_scheduler(
        optimizer, name=scheduler, epochs=epochs, learning_rate=learning_rate
    )
    best_validation_loss, best_state = None, None
    losses, epoch_history = [], []
    for epoch in range(epochs):
        reader.train()
        reader.freeze_attention()
        epoch_losses = []
        order = torch.randperm(
            len(rows), generator=torch.Generator().manual_seed(seed + epoch)
        )
        for index in order.tolist():
            sample = _mask_sample(
                (manifest_path.parent / rows[index]["tensor_file"]).resolve(strict=True)
            )
            sample["current"] = [value.to(device_name) for value in sample["current"]]
            sample["history"] = [
                [value.to(device_name) for value in frame]
                for frame in sample["history"]
            ]
            sample["target_mask"] = sample["target_mask"].to(device_name)
            if not sample["history"]:
                # The first frame has no causal context, so CAFE is an
                # identity mapping and cannot receive a training gradient.
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = _rollout_logits(rollout, reader, sample, training=True)
            loss = downstream_mask_loss(logits, sample["target_mask"])
            loss = loss + residual_loss_weight * reader.residual_preservation_loss()
            if not loss.requires_grad or not torch.isfinite(loss):
                raise FloatingPointError(
                    "CAFE downstream loss has no finite adapter gradient"
                )
            loss.backward()
            if any(
                parameter.requires_grad for parameter in reader.attention_parameters
            ):
                raise RuntimeError(
                    "CAFE downstream training unexpectedly unfroze CMSA attention"
                )
            adapter_grads = [
                parameter.grad for parameter in parameters if parameter.grad is not None
            ]
            if len(adapter_grads) != len(parameters):
                parameter_ids = {id(parameter) for parameter in parameters}
                missing = [
                    name
                    for name, parameter in reader.named_parameters()
                    if id(parameter) in parameter_ids and parameter.grad is None
                ]
                raise RuntimeError(
                    "CAFE downstream loss did not reach every adapter projection: "
                    f"missing={missing}"
                )
            if any(not torch.isfinite(gradient).all() for gradient in adapter_grads):
                raise FloatingPointError(
                    "CAFE downstream adapter gradient is non-finite"
                )
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
            optimizer.step()
            value = float(loss.detach().cpu())
            losses.append(value)
            epoch_losses.append(value)
        if not epoch_losses:
            raise RuntimeError(
                "CAFE training requires at least one sample with temporal history"
            )
        validation_loss = _evaluate_downstream(
            reader, validation_rows, validation_path, device_name, rollout
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": sum(epoch_losses) / len(epoch_losses),
            "validation_loss": validation_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        epoch_history.append(record)
        if best_validation_loss is None or validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in reader.state_dict().items()
            }
        if lr_scheduler is not None:
            lr_scheduler.step()
    if not losses or best_state is None:
        raise RuntimeError("CAFE downstream training produced no validation checkpoint")
    reader.load_state_dict(best_state, strict=True)
    payload = reader.checkpoint_payload(
        backbone_sha256=backbone_sha256,
        training_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
    payload.update(
        {
            "objective": "downstream_mask",
            "epochs": epochs,
            "learning_rate": learning_rate,
            "scheduler": scheduler,
            "training_steps": len(losses),
            "last_loss": losses[-1],
            "seed": seed,
            "cmsa_checkpoint": str(checkpoint_path),
            "cmsa_checkpoint_sha256": hashlib.sha256(
                checkpoint_path.read_bytes()
            ).hexdigest(),
            "gradient_clip_norm": gradient_clip_norm,
            "validation_manifest_sha256": hashlib.sha256(
                validation_path.read_bytes()
            ).hexdigest(),
            "epoch_history": epoch_history,
            "checkpoint_selection": "best_validation",
            "best_validation_loss": best_validation_loss,
            "residual_loss_weight": residual_loss_weight,
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _appearance_transform(image: Image.Image, parameters) -> Image.Image:
    brightness, contrast, color, blur_radius = parameters
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    image = ImageEnhance.Color(image).enhance(color)
    if blur_radius is not None:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return image


def _stage(rows, directory: Path, *, augment=False, augmentation_seed=0):
    rng = random.Random(augmentation_seed)
    parameters = (
        rng.uniform(0.85, 1.15),
        rng.uniform(0.85, 1.15),
        rng.uniform(0.9, 1.1),
        rng.uniform(0.4, 1.1) if rng.random() < 0.25 else None,
    )
    for index, row in enumerate(rows):
        target = directory / f"{index:06d}.jpg"
        if not augment:
            target.symlink_to(Path(row["image"]).resolve())
        else:
            with Image.open(Path(row["image"]).resolve()) as source:
                _appearance_transform(source.convert("RGB"), parameters).save(
                    target, format="JPEG", quality=95
                )


def _load_groups(path: Path) -> tuple[set[str], set[str]]:
    payload = json.loads(path.read_text(encoding="utf8"))
    train = payload.get("train_groups")
    validation = payload.get("validation_groups")
    if not isinstance(train, list) or not isinstance(validation, list):
        raise ValueError("CAFE sequence manifest needs train_groups and validation_groups")
    train, validation = set(train), set(validation)
    if not train or not validation or train & validation:
        raise ValueError("CAFE sequence groups must be non-empty and disjoint")
    return train, validation


def _ground_truth_mask_seed(rows: list[dict]) -> tuple[int, torch.Tensor]:
    """Build a detector-independent seed from the first labeled object mask."""
    for frame_index, row in enumerate(rows):
        mask = load_binary_mask(Path(row["mask"]))
        if mask.any():
            return frame_index, torch.from_numpy(mask).bool()
    group = rows[0].get("source_group", "unknown") if rows else "unknown"
    raise ValueError(f"Training sequence has no foreground mask for {group}")


def _detach_state_tensors(value):
    """Detach tensors retained by Lean-SAM2 before the next optimizer step."""
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _detach_state_tensors(item)
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _detach_state_tensors(item)
        return value
    if isinstance(value, tuple):
        return tuple(_detach_state_tensors(item) for item in value)
    return value


def _run_sequence(
    predictor,
    reader,
    rows,
    *,
    device: str,
    training: bool,
    optimizer=None,
    native_memory_slots: int = 7,
    residual_loss_weight: float = 0.0,
    appearance_augmentation: bool = False,
    augmentation_seed: int = 0,
):
    seed_frame, seed_mask = _ground_truth_mask_seed(rows)
    if seed_frame == len(rows) - 1:
        raise ValueError("CAFE requires at least one frame after the mask seed")
    parameters = reader.trainable_adapter_parameters() if training else ()
    losses = []
    with tempfile.TemporaryDirectory(prefix="cafe_cvc_") as staged_dir:
        _stage(
            rows,
            Path(staged_dir),
            augment=appearance_augmentation,
            augmentation_seed=augmentation_seed,
        )
        state = predictor.init_state(
            video_path=staged_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        try:
            with apply_cafe_to_predictor(
                predictor,
                reader,
                training=training,
                detach_history=True,
                native_memory_slots=native_memory_slots,
                manage_memory=False,
            ):
                predictor.add_new_mask(state, frame_idx=seed_frame, obj_id=1, mask=seed_mask)
                for frame_index, object_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=seed_frame, reverse=False
                ):
                    if frame_index == seed_frame:
                        continue
                    if object_ids != [1] or logits.ndim != 4 or logits.shape[:2] != (1, 1):
                        raise RuntimeError("Unexpected native Lean-SAM2 rollout output")
                    target = torch.from_numpy(
                        load_binary_mask(Path(rows[frame_index]["mask"]))
                    )[None, None].to(device=device, dtype=torch.float32)
                    loss = downstream_mask_loss(logits, target)
                    if training:
                        loss = loss + residual_loss_weight * reader.residual_preservation_loss()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("CAFE rollout loss is non-finite")
                    if training:
                        if not loss.requires_grad:
                            raise RuntimeError("CAFE rollout loss is not differentiable")
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        if any(parameter.grad is None for parameter in parameters):
                            raise RuntimeError("A CAFE adapter projection received no gradient")
                        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                        optimizer.step()
                        _detach_state_tensors(state)
                    losses.append(float(loss.detach()))
        finally:
            predictor.reset_state(state)
    if len(losses) != len(rows) - seed_frame - 1:
        raise RuntimeError("CAFE rollout did not score every frame after the mask seed")
    return fmean(losses)


def train_mps(args):
    device = resolve_device(args.device)
    if device != "mps":
        raise ValueError("This entry point is intentionally local MPS training")
    data_root = args.data_root.resolve(strict=True)
    train_groups, validation_groups = _load_groups(args.sequence_manifest.resolve(strict=True))
    rows = collect_cvc_rows(data_root)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["source_group"], []).append(row)
    if not train_groups <= grouped.keys() or not validation_groups <= grouped.keys():
        missing = (train_groups | validation_groups) - grouped.keys()
        raise ValueError(f"Sequence manifest refers to missing CVC groups: {sorted(missing)}")
    train_sequences = [grouped[group] for group in sorted(train_groups)]
    validation_sequences = [grouped[group] for group in sorted(validation_groups)]
    if args.max_train_sequences is not None:
        train_sequences = train_sequences[:args.max_train_sequences]
    if args.max_validation_sequences is not None:
        validation_sequences = validation_sequences[:args.max_validation_sequences]
    if args.max_frames_per_sequence is not None:
        train_sequences = [sequence[:args.max_frames_per_sequence] for sequence in train_sequences]
        validation_sequences = [
            sequence[:args.max_frames_per_sequence] for sequence in validation_sequences
        ]
    if not train_sequences or not validation_sequences:
        raise ValueError("The selected CAFE training and validation windows must be non-empty")

    lean_sha = _sha256(args.lean_checkpoint.resolve(strict=True))
    predictor = build_lean_sam2_predictor(
        SimpleNamespace(method="lean", checkpoint=str(args.lean_checkpoint), device=device)
    )
    reader = LeanCMSAReader().to(device).train()
    if reader.load_upstream_checkpoint(args.cmsa_checkpoint) != "upstream_cmsa_attention":
        raise ValueError("The CMSA checkpoint did not load official attention weights")
    reader.freeze_attention()
    finetuned_from = None
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint.resolve(strict=True)
        reader.load_adapter_checkpoint_for_finetune(
            init_checkpoint,
            expected_backbone_sha256=lean_sha,
            expected_training_manifest_sha256=_sha256(
                args.sequence_manifest.resolve(strict=True)
            ),
        )
        finetuned_from = str(init_checkpoint)
    # The x2 projection is learned. The scale is a run-level setting, never a
    # per-frame confidence gate, and is recorded in the checkpoint contract.
    reader.update_scale = reader._validate_update_scale(args.update_scale)
    optimizer = torch.optim.AdamW(
        reader.trainable_adapter_parameters(), lr=args.learning_rate
    )
    lr_scheduler = _build_scheduler(
        optimizer,
        name=args.scheduler,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    history = []
    best_validation = None
    best_state = None
    for epoch in range(args.epochs):
        train_records = []
        for sequence in train_sequences:
            record = _run_sequence(
                predictor, reader, sequence, device=device,
                training=True, optimizer=optimizer,
                native_memory_slots=args.native_memory_slots,
                residual_loss_weight=args.residual_loss_weight,
                appearance_augmentation=args.appearance_augmentation,
                augmentation_seed=args.seed + epoch,
            )
            train_records.append(record)
        reader.eval()
        with torch.no_grad():
            validation_records = [
                _run_sequence(
                    predictor, reader, sequence, device=device,
                    training=False,
                    native_memory_slots=args.native_memory_slots,
                )
                for sequence in validation_sequences
            ]
        reader.train()
        reader.freeze_attention()
        train_loss = fmean(train_records)
        validation_loss = fmean(validation_records)
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if best_validation is None or validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in reader.state_dict().items()}
        if lr_scheduler is not None:
            lr_scheduler.step()
        print(json.dumps(history[-1]), flush=True)
    if best_state is None:
        raise RuntimeError("No CAFE checkpoint was selected")
    reader.load_state_dict(best_state, strict=True)
    payload = reader.checkpoint_payload(
        backbone_sha256=lean_sha,
        training_manifest_sha256=_sha256(args.sequence_manifest.resolve(strict=True)),
    )
    payload.update({
        "objective": "native_lean_sam2_downstream_mask_mps",
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "scheduler": args.scheduler,
        "training_prompt_protocol": "ground_truth_mask_seed_from_first_foreground_mask",
        "validation_prompt_protocol": "ground_truth_mask_seed_from_first_foreground_mask",
        "scoring_scope": "all_frames_after_mask_seed",
        "evaluation_prompt_protocol": "external_detector_prompt_modes",
        "supported_evaluation_prompt_modes": [
            "yolo",
            "capg",
            "yolo_capg",
        ],
        "ground_truth_used_for_initialization": True,
        "training_ground_truth_used_for_initialization": True,
        "validation_ground_truth_used_for_initialization": True,
        "ground_truth_used_for_loss": True,
        "native_memory_slots": args.native_memory_slots,
        "max_train_sequences": args.max_train_sequences,
        "max_validation_sequences": args.max_validation_sequences,
        "max_frames_per_sequence": args.max_frames_per_sequence,
        "history_representation": "enriched_fpn",
        "history_policy": CAFE_HISTORY_POLICY,
        "memory_management": False,
        "update_scale": reader.update_scale,
        "attention_frozen": True,
        "lean_source_revision": LEAN_AUTHOR_REVISION,
        "lean_checkpoint_sha256": lean_sha,
        "cmsa_checkpoint": str(args.cmsa_checkpoint.resolve()),
        "cmsa_checkpoint_sha256": _sha256(args.cmsa_checkpoint.resolve()),
        "validation_manifest_sha256": _sha256(
            args.sequence_manifest.resolve()
        ),
        "epoch_history": history,
        "best_validation_loss": best_validation,
        "training_contract": (
            "native_lean_sam2_memory_with_cafe_multiscale_enrichment_and"
            "detector_independent_mask_seed"
        ),
        "finetuned_from": finetuned_from,
        "residual_loss_weight": args.residual_loss_weight,
        "appearance_augmentation": args.appearance_augmentation,
        "augmentation_policy": (
            "sequence_consistent_brightness_contrast_color_blur"
            if args.appearance_augmentation else "disabled"
        ),
    })
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return payload


def main_mps(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/cvc")
    parser.add_argument("--sequence-manifest", type=Path, default=ROOT / "checkpoints/cafe_sequence_manifest.json")
    parser.add_argument("--cmsa-checkpoint", type=Path, default=ROOT / "checkpoints/ckpt_epoch_007.pth")
    parser.add_argument("--lean-checkpoint", type=Path, default=ROOT / "checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/cafe_adapter_mps_native_retrained.pt")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional compatible CAFE adapter used as a finetuning warm start",
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--update-scale", type=float, default=1.0,
        help=(
            "Scale for the learned additive x2 update. Use 1.0 for the main "
            "learned-update run, and smaller values only for an ablation."
        ),
    )
    parser.add_argument(
        "--scheduler",
        choices=("cosine", "constant"),
        default="cosine",
        help="Learning-rate schedule for adapter fine-tuning",
    )
    parser.add_argument("--native-memory-slots", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--residual-loss-weight", type=float, default=1e-3)
    parser.add_argument(
        "--appearance-augmentation", action=argparse.BooleanOptionalAction, default=True,
    )
    parser.add_argument("--max-train-sequences", type=int, default=None)
    parser.add_argument("--max-validation-sequences", type=int, default=None)
    parser.add_argument("--max-frames-per-sequence", type=int, default=None)
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or args.learning_rate <= 0
        or args.update_scale < 0
        or args.native_memory_slots < 0
        or args.residual_loss_weight < 0
        or any(
            value is not None and value < 1
            for value in (
                args.max_train_sequences,
                args.max_validation_sequences,
                args.max_frames_per_sequence,
            )
        )
    ):
        raise ValueError("epochs, learning rate, memory slots, or smoke limits are invalid")
    payload = train_mps(args)
    print(json.dumps({"output": str(args.output.resolve()), "best_validation_loss": payload["best_validation_loss"]}, indent=2))


if __name__ == "__main__":
    main_mps()
