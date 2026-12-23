"""Extract frozen Lean-SAM2 features for CAPG training.

The source manifests are image-level rows created by :mod:`datasets.public_polyp`.
This command runs the pinned, evaluation-mode Lean-SAM2 encoder once per image,
stores the canonical 352-channel early FPN features with their supervision
mask, and writes CAPG tensor manifests that preserve the source-group split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets.io import load_binary_mask
from modeling.backbones.lean_sam2_adapter import (
    LEAN_AUTHOR_REVISION,
    build_lean_sam2_predictor,
    verify_lean_sam2_repository,
)
from modeling.modules.CAPG.acquisition_head import (
    CAPG_FEATURE_CHANNELS,
    CAPG_IMAGE_MEAN,
    CAPG_IMAGE_STD,
    CAPG_IMAGE_PREPROCESSING,
    early_image_feature,
    visible_field_mask,
)
from datasets.splits import read_manifest_rows


def _image_tensor(path: Path, size: int, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    with Image.open(path) as source:
        image = source.convert("RGB")
    rgb = np.asarray(image)
    # Match Lean-SAM2's RGB JPEG loader and normalization.
    resized = image.resize((size, size), Image.Resampling.BICUBIC)
    array = np.array(resized) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).to(device=device, dtype=torch.float32)
    mean = tensor.new_tensor(CAPG_IMAGE_MEAN)[:, None, None]
    std = tensor.new_tensor(CAPG_IMAGE_STD)[:, None, None]
    return tensor.sub_(mean).div_(std).unsqueeze(0), rgb


def _sample_mask(row: dict, shape: tuple[int, int]) -> torch.Tensor:
    if row.get("background_only") or row.get("mask") is None:
        return torch.zeros(shape, dtype=torch.float32)
    mask = load_binary_mask(Path(row["mask"]))
    image = Image.fromarray(mask)
    resized = image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return torch.from_numpy((np.asarray(resized) > 0).astype(np.float32))


def _resize_field(field: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
    values = torch.as_tensor(np.asarray(field, dtype=np.float32))[None, None]
    # Area occupancy preserves a one-pixel source object whenever it overlaps
    # a feature cell. Nearest-neighbor can erase such objects completely.
    resized = torch.nn.functional.interpolate(values, size=shape, mode="area")[0, 0]
    return resized > 0


def _resolve_row_path(value: str | None, manifest: Path, *, required: bool) -> Path | None:
    if value is None:
        if required:
            raise ValueError(f"Manifest row lacks a required path: {manifest}")
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest.parent / path
    return path.resolve(strict=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_identity(row: dict) -> str:
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()


def _valid_cached_tensor(path: Path, *, row: dict, checkpoint_hash: str,
                         image_path: Path, mask_path: Path | None) -> bool:
    try:
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(sample, dict):
            return False
        features = sample["features"]
        if not isinstance(features, torch.Tensor):
            return False
        expected = {
            "source_row_sha256": _row_identity(row),
            "source_image_sha256": _sha256(image_path),
            "source_mask_sha256": _sha256(mask_path) if mask_path else None,
            "backbone_sha256": checkpoint_hash,
            "image_preprocessing": CAPG_IMAGE_PREPROCESSING,
        }
        return (sample.get("format") == "adeseg_capg_tensor_v2"
                and all(sample.get(key) == value for key, value in expected.items())
                and features.ndim == 4 and features.shape[0] == 1
                and features.shape[1] == CAPG_FEATURE_CHANNELS
                and sample.get("feature_shape") == list(features.shape)
                and isinstance(sample.get("source_mask"), torch.Tensor)
                and isinstance(sample.get("source_visible"), torch.Tensor)
                and torch.isfinite(features).all())
    except (OSError, KeyError, RuntimeError, TypeError, ValueError):
        return False


def _source_rows(path: Path) -> list[dict]:
    rows = read_manifest_rows(path)
    required = ("image", "source_group", "split")
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in required):
            raise ValueError(f"Source row lacks required fields: {path}")
        if "polypgen" in json.dumps(row, sort_keys=True).casefold():
            raise ValueError("PolypGen cannot be used for CAPG training")
    return rows


@torch.inference_mode()
def _extract_sample(predictor, row, image_path, mask_path, *, device,
                    storage_dtype, checkpoint_hash):
    image, rgb = _image_tensor(image_path, int(predictor.image_size), device)
    backbone = predictor.forward_image(image)
    features = early_image_feature(backbone).detach().cpu().to(storage_dtype)
    feature_hw = features.shape[-2:]
    source_hw = rgb.shape[:2]
    source_mask = _sample_mask(
        {**row, "mask": str(mask_path) if mask_path else None}, source_hw
    )
    source_visible = torch.from_numpy(visible_field_mask(rgb)).bool()
    return {
        "format": "adeseg_capg_tensor_v2",
        "features": features,
        "mask": _resize_field(source_mask.numpy(), feature_hw).float(),
        "visible": _resize_field(source_visible.numpy(), feature_hw),
        "source_mask": source_mask,
        "source_visible": source_visible,
        "source_hw": list(source_hw),
        "source_row_sha256": _row_identity(row),
        "source_image_sha256": _sha256(image_path),
        "source_mask_sha256": _sha256(mask_path) if mask_path else None,
        "backbone_sha256": checkpoint_hash,
        "image_preprocessing": CAPG_IMAGE_PREPROCESSING,
        "feature_shape": list(features.shape),
    }


def extract_capg_features(
    source_manifests: dict[str, str | Path],
    output_dir: str | Path,
    *,
    checkpoint: str | Path,
    device: str = "auto",
    repository: str | Path | None = None,
    limit: int | None = None,
    storage_dtype: str = "float16",
    resume: bool = False,
) -> dict[str, Path]:
    if storage_dtype not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_paths = {
        split: Path(path).expanduser().resolve(strict=True)
        for split, path in source_manifests.items()
    }
    rows_by_split = {split: _source_rows(path) for split, path in source_paths.items()}
    if set(rows_by_split) != {"train", "val", "test"}:
        raise ValueError("source_manifests must contain train, val, and test")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        rows_by_split = {
            split: rows[:limit] for split, rows in rows_by_split.items()
        }

    import types
    from modeling.device import resolve_device

    device_name = resolve_device(device)
    args = types.SimpleNamespace(
        method="lean",
        checkpoint=str(Path(checkpoint).expanduser().resolve(strict=True)),
        device=device_name,
    )
    predictor = build_lean_sam2_predictor(args, repository=repository)
    predictor.eval().requires_grad_(False)
    feature_device = torch.device(device_name)
    feature_dtype = torch.float16 if storage_dtype == "float16" else torch.float32
    checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    repo = verify_lean_sam2_repository(repository)
    manifests = {}
    seen_groups: dict[str, str] = {}
    with torch.inference_mode():
        for split, rows in rows_by_split.items():
            output_rows = []
            tensor_dir = output / "tensors" / split
            tensor_dir.mkdir(parents=True, exist_ok=True)
            for row_index, row in enumerate(rows):
                group = row["source_group"]
                previous = seen_groups.get(group)
                if previous is not None and previous != split:
                    raise ValueError(f"source group crosses partitions: {group}")
                seen_groups[group] = split
                name = f"{row_index:06d}_{Path(row['image']).stem}.pt"
                tensor_path = tensor_dir / name
                image_path = _resolve_row_path(row.get("image"), source_paths[split], required=True)
                mask_path = _resolve_row_path(row.get("mask"), source_paths[split], required=False)
                if resume and tensor_path.is_file() and _valid_cached_tensor(
                    tensor_path, row=row, checkpoint_hash=checkpoint_hash,
                    image_path=image_path, mask_path=mask_path,
                ):
                    output_rows.append({
                        **row,
                        "tensor_file": str(tensor_path.relative_to(output)),
                        "feature_channels": CAPG_FEATURE_CHANNELS,
                        "tensor_sha256": _sha256(tensor_path),
                    })
                    continue
                payload = _extract_sample(
                    predictor, row, image_path, mask_path, device=feature_device,
                    storage_dtype=feature_dtype, checkpoint_hash=checkpoint_hash,
                )
                temporary = tensor_path.with_suffix(tensor_path.suffix + ".tmp")
                torch.save(payload, temporary)
                temporary.replace(tensor_path)
                output_rows.append({
                    **row,
                    "tensor_file": str(tensor_path.relative_to(output)),
                    "feature_channels": CAPG_FEATURE_CHANNELS,
                    "tensor_sha256": _sha256(tensor_path),
                })
            manifest_path = output / f"{split}.json"
            manifest_path.write_text(json.dumps({
                "format": "adeseg_capg_tensor_manifest_v2",
                "split": split,
                "source_manifest": str(source_paths[split]),
                "source_manifest_sha256": _sha256(source_paths[split]),
                "backbone_sha256": checkpoint_hash,
                "lean_source_revision": LEAN_AUTHOR_REVISION,
                "image_preprocessing": CAPG_IMAGE_PREPROCESSING,
                "feature_channels": CAPG_FEATURE_CHANNELS,
                "storage_dtype": storage_dtype,
                "samples": output_rows,
            }, indent=2) + "\n", encoding="utf8")
            manifests[split] = manifest_path
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--storage-dtype", default="float16", choices=("float16", "float32"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    result = extract_capg_features(
        {"train": args.train_manifest, "val": args.val_manifest, "test": args.test_manifest},
        args.output_dir,
        checkpoint=args.checkpoint,
        device=args.device,
        repository=args.repository,
        limit=args.limit,
        storage_dtype=args.storage_dtype,
        resume=args.resume,
    )
    print(json.dumps({split: str(path) for split, path in result.items()}, indent=2))


if __name__ == "__main__":
    main()
