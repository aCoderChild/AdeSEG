"""Train a CAPG acquisition head from frozen feature tensors.

The manifest points at tensors produced by a frozen Lean-SAM2 encoder.  Each
tensor file contains ``features`` and ``mask`` and may contain ``visible``.
This deliberately leaves image encoding and prompt decoding to their existing
entry points.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from modeling.device import resolve_device
from datasets.splits import read_manifest_rows, validate_manifest_partitions
from modeling.modules.CAPG.acquisition_head import (
    CAPG_FEATURE_CHANNELS,
    CAPG_IMAGE_PREPROCESSING,
    CAPG_SOURCE_COORDINATE_MAPPING,
    CAPG_TARGET_RESOLUTION,
    MultiScaleForegroundAcquisitionHead,
    acquisition_checkpoint,
    load_acquisition_checkpoint,
    point_heatmap_loss,
    point_heatmap_targets,
)


def _manifest_rows(path: Path) -> list[dict]:
    rows = read_manifest_rows(path)
    if any(not isinstance(row, dict)
           or not isinstance(row.get("tensor_file"), str)
           or not isinstance(row.get("source_group"), str)
           for row in rows):
        raise ValueError("Each CAPG row needs tensor_file and source_group")
    tensor_files = [row["tensor_file"] for row in rows]
    if len(tensor_files) != len(set(tensor_files)):
        raise ValueError("CAPG manifest contains duplicate tensor_file entries")
    return rows


def _manifest_metadata(path: Path) -> dict:
    """Read the encoder provenance shared by training and calibration."""
    document = json.loads(path.read_text(encoding="utf8"))
    keys = ("backbone_sha256", "lean_source_revision", "feature_channels", "image_preprocessing")
    if not isinstance(document, dict) or document.get("image_preprocessing") != CAPG_IMAGE_PREPROCESSING:
        raise ValueError(f"Re-extract CAPG tensors with current Lean-SAM2 preprocessing: {path}")
    if any(key not in document for key in keys):
        raise ValueError(f"CAPG manifest lacks encoder provenance: {path}")
    metadata = {key: document[key] for key in keys}
    if any(not isinstance(value, (str, int)) for value in metadata.values()):
        raise ValueError(f"CAPG manifest metadata has invalid values: {path}")
    return metadata


def _tensor_manifest_digest(path: Path, rows: list[dict]) -> str:
    """Return a stable tensor-set digest without rescanning Drive-backed files.

    The extractor records each tensor hash in the manifest.  Re-reading every
    multi-megabyte tensor here duplicates that work and is prohibitively slow
    for cloud-synchronised output directories.  Manifests from older runs
    without recorded hashes still fall back to an on-demand hash.
    """
    entries = []
    for row in rows:
        tensor_path = (path.parent / row["tensor_file"]).resolve(strict=True)
        recorded = row.get("tensor_sha256")
        actual = recorded
        if actual is None:
            actual = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
        if not isinstance(actual, str) or len(actual) != 64:
            raise ValueError(f"CAPG tensor hash is missing or invalid: {tensor_path}")
        entries.append((str(row["tensor_file"]), actual))
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf8")).hexdigest()


def _load_sample(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    sample = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sample, dict) or "features" not in sample or "mask" not in sample:
        raise ValueError(f"CAPG sample must contain features and mask: {path}")
    features = sample["features"]
    mask = sample["mask"]
    visible = sample.get("visible")
    if not isinstance(features, torch.Tensor) or not torch.is_floating_point(features):
        raise ValueError(f"CAPG features must be a floating point tensor: {path}")
    if features.ndim == 3:
        features = features.unsqueeze(0)
    if features.ndim != 4 or features.shape[0] != 1 or not torch.isfinite(features).all():
        raise ValueError(f"CAPG features must have finite shape [1,C,H,W]: {path}")
    if not isinstance(mask, torch.Tensor):
        mask = torch.as_tensor(mask)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2 or not torch.isfinite(mask.float()).all():
        raise ValueError(f"CAPG mask must be a finite [H,W] tensor: {path}")
    if visible is not None:
        visible = torch.as_tensor(visible)
        if visible.dtype != torch.bool:
            if visible.is_floating_point() and not torch.isfinite(visible).all():
                raise ValueError(f"CAPG visible field contains non-finite values: {path}")
            if not torch.all((visible == 0) | (visible == 1)):
                raise ValueError(f"CAPG visible field must contain only 0/1 values: {path}")
            visible = visible.to(dtype=torch.bool)
        if visible.shape != mask.shape:
            raise ValueError(f"CAPG visible field must match mask shape: {path}")
    # New extractions retain source-resolution supervision. Using it here
    # prevents a small object from disappearing before target construction.
    source_mask = sample.get("source_mask")
    source_visible = sample.get("source_visible")
    if source_mask is not None:
        source_mask = torch.as_tensor(source_mask)
        if source_mask.ndim != 2 or not torch.isfinite(source_mask.float()).all():
            raise ValueError(f"CAPG source_mask must be a finite [H,W] tensor: {path}")
        if source_visible is None:
            raise ValueError(f"CAPG source_visible is required with source_mask: {path}")
        source_visible = torch.as_tensor(source_visible)
        if source_visible.dtype != torch.bool:
            if source_visible.is_floating_point() and not torch.isfinite(source_visible).all():
                raise ValueError(f"CAPG source_visible contains non-finite values: {path}")
            if not torch.all((source_visible == 0) | (source_visible == 1)):
                raise ValueError(f"CAPG source_visible must contain only 0/1 values: {path}")
            source_visible = source_visible.to(dtype=torch.bool)
        if source_visible.shape != source_mask.shape:
            raise ValueError(f"CAPG source_visible must match source_mask: {path}")
        mask, visible = source_mask.float().clamp(0, 1), source_visible
    return features.float(), mask.float().clamp(0, 1), visible


def _load_batch(root: Path, rows: list[dict], *, workers: int = 1):
    """Load a batch without overloading cloud-synchronised storage."""
    paths = [(root / row["tensor_file"]).resolve(strict=True) for row in rows]
    if len(paths) < 2 or workers < 2:
        return [_load_sample(path) for path in paths]
    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        return list(pool.map(_load_sample, paths))


def _point_target(
    mask: torch.Tensor,
    visible: torch.Tensor | None,
    size: tuple[int, int],
    *,
    target_mode: str = "safe_center_v3",
):
    # Occupancy is intentionally > 0. A tiny object may occupy only a
    # fraction of a feature cell after extraction.
    truth = mask.cpu().numpy() > 0.0
    visible_np = (visible.cpu().numpy() if visible is not None
                  else np.ones_like(truth, dtype=bool))
    target = torch.from_numpy(
        point_heatmap_targets(truth, visible_np, mode=target_mode)
    ).unsqueeze(0)
    # A small object can occupy only part of a feature cell. Averaging the
    # positive channel can erase the click target, so preserve its strongest
    # interior response. The negative channel remains area-averaged to retain
    # the safe-background density used by the selector.
    positive = F.adaptive_max_pool2d(target[:, :1], size)
    negative = F.interpolate(target[:, 1:], size=size, mode="area")
    return torch.cat((positive, negative), dim=1)


def _valid_target(visible: torch.Tensor | None, size: tuple[int, int]) -> torch.Tensor:
    if visible is None:
        return torch.ones(size, dtype=torch.bool)
    values = visible.float().unsqueeze(0).unsqueeze(0)
    return F.interpolate(values, size=size, mode="area")[0, 0] > 0


@torch.no_grad()
def _evaluate(
    head,
    rows,
    manifest_path,
    device,
    channels,
    *,
    target_mode: str,
    loss_objective: str,
    point_budget: int,
    batch_size: int,
    workers: int,
):
    if not rows:
        raise ValueError("CAPG validation requires at least one manifest row")
    head.eval()
    losses = []
    for start in range(0, len(rows), batch_size):
        batch = _load_batch(
            manifest_path.parent, rows[start:start + batch_size], workers=workers
        )
        features = torch.cat([item[0] for item in batch], dim=0)
        if features.shape[1] != channels:
            raise ValueError("CAPG manifest contains inconsistent feature channels")
        output_values = head(features.to(device))
        target = torch.cat([
            _point_target(mask, visible, output_values["point_logits"].shape[-2:],
                          target_mode=target_mode)
            for _, mask, visible in batch
        ], dim=0)
        valid = torch.stack([
            _valid_target(visible, output_values["point_logits"].shape[-2:])
            for _, _, visible in batch
        ])
        loss = point_heatmap_loss(
            output_values["point_logits"], target.to(device),
            objective=loss_objective, point_budget=point_budget,
            valid_mask=valid.to(device),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("CAPG validation loss became non-finite")
        losses.append(float(loss.cpu()))
    return sum(losses) / len(losses)


def train_capg(
    manifest: str | Path,
    output: str | Path,
    *,
    validation_manifest: str | Path,
    epochs: int = 5,
    learning_rate: float = 1e-3,
    hidden_channels: int = 64,
    stage_width: int = 32,
    device: str = "auto",
    seed: int = 0,
    provenance: dict | None = None,
    init_checkpoint: str | Path | None = None,
    target_mode: str = "safe_center_v3",
    loss_objective: str = "point_rank_v3",
    point_budget: int = 5,
    batch_size: int = 8,
    workers: int = 4,
):
    """Fit the two CAPG point heatmaps from frozen feature tensors."""
    if (type(epochs) is not int or epochs < 1
            or isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not np.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("epochs must be positive and learning_rate must be positive")
    if target_mode != "safe_center_v3":
        raise ValueError("CAPG uses target mode safe_center_v3")
    if loss_objective != "point_rank_v3":
        raise ValueError("CAPG uses loss objective point_rank_v3")
    if type(point_budget) is not int or point_budget < 1:
        raise ValueError("point_budget must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if (type(hidden_channels) is not int or hidden_channels < 1
            or type(stage_width) is not int or stage_width < 1):
        raise ValueError("hidden_channels and stage_width must be positive integers")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    manifest_path = Path(manifest).resolve(strict=True)
    validation_path = Path(validation_manifest).resolve(strict=True)
    rows = _manifest_rows(manifest_path)
    validation_rows = _manifest_rows(validation_path)
    validate_manifest_partitions(rows, validation_rows)
    manifest_metadata = _manifest_metadata(manifest_path)
    validation_metadata = _manifest_metadata(validation_path)
    for key in manifest_metadata:
        if manifest_metadata[key] != validation_metadata[key]:
            raise ValueError(f"CAPG train and validation metadata differ for {key}")
    train_files = {
        (manifest_path.parent / row["tensor_file"]).resolve(strict=True)
        for row in rows
    }
    validation_files = {
        (validation_path.parent / row["tensor_file"]).resolve(strict=True)
        for row in validation_rows
    }
    overlap = train_files & validation_files
    if overlap:
        raise ValueError(
            f"CAPG train and validation manifests overlap: {sorted(overlap)[:3]}"
        )
    training_tensor_digest = _tensor_manifest_digest(manifest_path, rows)
    validation_tensor_digest = _tensor_manifest_digest(validation_path, validation_rows)
    root = manifest_path.parent
    device_name = resolve_device(device)
    first, _, _ = _load_sample((root / rows[0]["tensor_file"]).resolve(strict=True))
    if int(first.shape[1]) != CAPG_FEATURE_CHANNELS:
        raise ValueError("CAPG training requires the 352-channel multiscale contract")
    channels = CAPG_FEATURE_CHANNELS
    torch.manual_seed(seed)
    requested_provenance = dict(provenance or {})
    provenance = dict(manifest_metadata)
    for key, value in requested_provenance.items():
        if key in provenance and provenance[key] != value:
            raise ValueError(f"Caller provenance conflicts with manifest metadata for {key}")
        provenance[key] = value
    required_provenance = ("backbone_sha256", "lean_source_revision", "feature_channels")
    if any(key not in provenance for key in required_provenance):
        raise ValueError("CAPG feature manifest lacks required provenance metadata")
    if "feature_channels" in manifest_metadata and int(manifest_metadata["feature_channels"]) != channels:
        raise ValueError("CAPG feature_channels does not match the feature manifest")
    if init_checkpoint is not None:
        head, loaded_provenance = load_acquisition_checkpoint(
            Path(init_checkpoint).resolve(strict=True),
            backbone_sha256=provenance["backbone_sha256"],
            lean_source_revision=provenance["lean_source_revision"],
            device=device_name,
        )
        if head.in_channels != channels:
            raise ValueError(
                "CAPG initialization checkpoint feature channels do not match the manifest"
            )
        provenance = {**loaded_provenance, **provenance}
        head.requires_grad_(True)
    else:
        head = MultiScaleForegroundAcquisitionHead(hidden_channels, stage_width)
    head.to(device_name).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    losses = []
    epoch_history = []
    best_validation_loss = None
    best_state = None
    for epoch in range(epochs):
        head.train()
        epoch_losses = []
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch))
        shuffled = order.tolist()
        for start in range(0, len(shuffled), batch_size):
            batch = _load_batch(
                root, [rows[index] for index in shuffled[start:start + batch_size]],
                workers=workers,
            )
            features = torch.cat([item[0] for item in batch], dim=0)
            if features.shape[1] != channels:
                raise ValueError("CAPG manifest contains inconsistent feature channels")
            features = features.to(device_name)
            optimizer.zero_grad(set_to_none=True)
            output_values = head(features)
            target = torch.cat([
                _point_target(mask, visible, output_values["point_logits"].shape[-2:],
                              target_mode=target_mode)
                for _, mask, visible in batch
            ], dim=0)
            valid = torch.stack([
                _valid_target(visible, output_values["point_logits"].shape[-2:])
                for _, _, visible in batch
            ])
            loss = point_heatmap_loss(
                output_values["point_logits"],
                target.to(device_name),
                objective=loss_objective,
                point_budget=point_budget,
                valid_mask=valid.to(device_name),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("CAPG loss became non-finite")
            loss.backward()
            optimizer.step()
            value = float(loss.detach().cpu())
            losses.append(value)
            epoch_losses.append(value)
        validation_loss = _evaluate(
            head,
            validation_rows,
            validation_path,
            device_name,
            channels,
            target_mode=target_mode,
            loss_objective=loss_objective,
            point_budget=point_budget,
            batch_size=batch_size,
            workers=workers,
        )
        epoch_history.append({
            "epoch": epoch + 1,
            "train_loss": sum(epoch_losses) / len(epoch_losses),
            "validation_loss": validation_loss,
        })
        if best_validation_loss is None or validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            }
    if not losses:
        raise RuntimeError("CAPG training produced no steps")
    if best_state is None:
        raise RuntimeError("CAPG training did not produce a validation checkpoint")
    head.load_state_dict(best_state, strict=True)
    payload = acquisition_checkpoint(head, provenance)
    payload.update({
        "epochs": epochs,
        "training_steps": len(losses),
        "last_loss": losses[-1],
        "feature_channels": channels,
        "seed": seed,
        "learning_rate": learning_rate,
        "training_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "validation_manifest_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        "training_tensor_sha256": training_tensor_digest,
        "validation_tensor_sha256": validation_tensor_digest,
        "epoch_history": epoch_history,
        "checkpoint_selection": "best_validation",
        "target_mode": target_mode,
        "loss_objective": loss_objective,
        "point_budget": point_budget,
        "batch_size": batch_size,
        "workers": workers,
        "target_resolution": CAPG_TARGET_RESOLUTION,
        "calibration_resolution": "source_image",
        "source_coordinate_mapping": CAPG_SOURCE_COORDINATE_MAPPING,
        "best_validation_loss": best_validation_loss,
        "initialization_checkpoint": (
            str(Path(init_checkpoint).resolve()) if init_checkpoint is not None else None
        ),
    })
    destination = Path(output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    torch.save(payload, destination)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--stage-width", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Optional existing CAPG checkpoint to finetune")
    parser.add_argument("--target-mode", choices=("safe_center_v3",),
                        default="safe_center_v3")
    parser.add_argument("--loss-objective", choices=("point_rank_v3",),
                        default="point_rank_v3")
    parser.add_argument("--point-budget", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = train_capg(**vars(args))
    print(json.dumps({"output": str(args.output), "steps": result["training_steps"],
                      "last_loss": result["last_loss"]}, indent=2))


if __name__ == "__main__":
    main()
