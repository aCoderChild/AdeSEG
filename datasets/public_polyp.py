"""Build group-aware source manifests for CAPG and CAFE training.

The manifests describe source images and masks.  Feature extraction can then
materialize the tensor files consumed by the CAPG and CAFE trainers while
preserving the exact source group in every row.
"""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
from typing import Iterable

from .splits import assign_group_splits, write_partitioned_manifests


CAPG_SOURCES = ("CVC-ClinicDB", "Kvasir-SEG", "Hyper-Kvasir")
CAFE_SOURCE = "CVC-ClinicDB"
POLYPGEN_EVAL_SEQUENCES = tuple(
    f"seq{index}" for index in range(2, 24) if index != 7
)


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve(strict=True)


def collect_kvasir_rows(root: str | Path) -> list[dict]:
    root = _path(root)
    images = root / "images"
    masks = root / "masks"
    rows = []
    for image in sorted(images.glob("*.jpg")):
        mask = masks / image.name
        if not mask.is_file():
            raise FileNotFoundError(f"Kvasir mask is missing for {image}")
        rows.append({
            "dataset": "Kvasir-SEG",
            "source_group": f"kvasir_{image.stem}",
            "image": str(image),
            "mask": str(mask),
            "image_id": image.stem,
        })
    if not rows:
        raise ValueError(f"No Kvasir-SEG JPEGs found under {images}")
    return rows


def collect_cvc_rows(root: str | Path) -> list[dict]:
    root = _path(root)
    metadata = root / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    grouped: dict[str, list[dict]] = {}
    with metadata.open(newline="", encoding="utf8") as stream:
        for record in csv.DictReader(stream):
            sequence = str(record["sequence_id"])
            image = _path(root / record["image_path"])
            mask = _path(root / record["mask_path"])
            grouped.setdefault(sequence, []).append({
                "dataset": "CVC-ClinicDB",
                "source_group": f"cvc_sequence_{int(sequence):02d}",
                "video_id": f"cvc_sequence_{int(sequence):02d}",
                "source_frame_id": int(record["frame_id"]),
                "image": str(image),
                "mask": str(mask),
                "image_id": f"cvc_{record['frame_id']}",
            })
    rows = []
    for sequence in sorted(grouped, key=int):
        sequence_rows = sorted(grouped[sequence], key=lambda row: row["source_frame_id"])
        for frame_index, row in enumerate(sequence_rows):
            row["frame_index"] = frame_index
            rows.append(row)
    if not rows:
        raise ValueError(f"No CVC rows found in {metadata}")
    return rows


def collect_hyperkvasir_background_rows(
    root: str | Path, *, categories: Iterable[str] = ("cecum", "retroflex-rectum")
) -> list[dict]:
    root = _path(root)
    rows = []
    for category in categories:
        directory = root / category
        images = sorted(directory.glob("*.jpg"))
        if not images:
            raise ValueError(f"No Hyper-Kvasir JPEGs found under {directory}")
        for image in images:
            rows.append({
                "dataset": "Hyper-Kvasir",
                "source_group": f"hyper_kvasir_{image.stem}",
                "image": str(image),
                "mask": None,
                "image_id": image.stem,
                "background_only": True,
                "category": category,
            })
    return rows


def build_public_source_rows(
    kvasir_root: str | Path, cvc_root: str | Path, hyperkvasir_root: str | Path
) -> tuple[list[dict], list[dict]]:
    """Return image-level CAPG rows and ordered CVC CAFE rows."""
    kvasir = collect_kvasir_rows(kvasir_root)
    cvc = collect_cvc_rows(cvc_root)
    background = collect_hyperkvasir_background_rows(hyperkvasir_root)
    capg = kvasir + cvc + background
    # CAFE needs temporal adjacency and therefore uses only the ordered CVC
    # sequence rows. Still-image datasets must not be fabricated into history.
    return capg, cvc


def write_public_manifests(
    kvasir_root: str | Path,
    cvc_root: str | Path,
    hyperkvasir_root: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 0,
    fractions=(0.8, 0.1, 0.1),
) -> dict[str, dict[str, str]]:
    """Write the source partitions consumed by feature extraction."""
    capg_rows, cafe_rows = build_public_source_rows(
        kvasir_root, cvc_root, hyperkvasir_root
    )
    output = Path(output_dir).expanduser().resolve()
    capg_partitions = assign_group_splits(
        capg_rows, seed=seed, fractions=fractions
    )
    capg_group_splits = {
        row["source_group"]: split
        for split, rows in capg_partitions.items()
        for row in rows
    }
    cafe_partitions = {split: [] for split in capg_partitions}
    for row in cafe_rows:
        cafe_partitions[capg_group_splits[row["source_group"]]].append(row)
    cafe_paths = write_partitioned_manifests(
        output / "cafe", cafe_partitions, prefix="cafe", seed=seed,
        fractions=fractions
    )
    capg_paths = write_partitioned_manifests(
        output / "capg", capg_partitions, prefix="capg", seed=seed,
        fractions=fractions
    )
    return {
        "capg": {name: str(path) for name, path in capg_paths.items()},
        "cafe": {name: str(path) for name, path in cafe_paths.items()},
    }


__all__ = [
    "CAFE_SOURCE", "CAPG_SOURCES", "POLYPGEN_EVAL_SEQUENCES",
    "build_public_source_rows", "collect_cvc_rows", "collect_hyperkvasir_background_rows",
    "collect_kvasir_rows", "write_public_manifests",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvasir-root", type=Path, required=True)
    parser.add_argument("--cvc-root", type=Path, required=True)
    parser.add_argument("--hyperkvasir-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = write_public_manifests(
        args.kvasir_root, args.cvc_root, args.hyperkvasir_root,
        args.output_dir, seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
