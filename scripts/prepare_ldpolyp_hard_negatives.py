"""Prepare auditable empty-frame negatives from LDPolypVideo.

LDPolypVideo supplies boxes rather than segmentation masks. This script uses
only annotations whose object count is zero and creates zero masks for them.
Positive box annotations are deliberately excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modeling.prompts.replay import file_sha256
from scripts.kvasir_memory_experiment import image_signature
from scripts.prepare_public_polyp_training import stable_split, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--base-split", type=Path, required=True)
    parser.add_argument("--evaluation-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-sequence", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.max_per_sequence < 1:
        raise ValueError("max-per-sequence must be positive")

    annotations = {}
    for path in sorted(args.annotations.glob("TrainValid/Annotations/*/*.txt")):
        lines = path.read_text().split()
        if not lines or not lines[0].isdecimal() or len(lines) != 1 + 4 * int(lines[0]):
            raise ValueError(f"Invalid LDPolypVideo annotation: {path}")
        sequence, frame = path.parent.name, path.stem
        annotations.setdefault(sequence, {})[frame] = int(lines[0])
    selected = {}
    for sequence, frames in sorted(annotations.items(), key=lambda item: int(item[0])):
        empty = [frame for frame, count in frames.items() if count == 0]
        if empty:
            indices = np.linspace(0, len(empty) - 1, min(len(empty), args.max_per_sequence), dtype=int)
            selected[sequence] = [empty[index] for index in indices]
    selected_count = sum(map(len, selected.values()))
    if not selected_count:
        raise ValueError("No empty LDPolypVideo annotations found")

    args.output.mkdir(parents=True)
    source_root = args.output / "source"
    mask_root = args.output / "masks"
    source_root.mkdir()
    mask_root.mkdir()
    include = [f"TrainValid/Images/{sequence}/{frame}.jpg"
               for sequence, frames in selected.items() for frame in frames]
    include_file = args.output / "archive_members.txt"
    include_file.write_text("\n".join(include) + "\n")
    subprocess.run(["bsdtar", "-x", "-f", str(args.archive), "-C", str(source_root),
                    "-T", str(include_file)],
                   check=True)

    base_rows = json.loads(args.base_manifest.read_text())
    split = json.loads(args.base_split.read_text())
    evaluation_rows = [json.loads(line) for line in args.evaluation_images.read_text().splitlines()
                       if line.strip()]
    if not evaluation_rows or any("mask" in row for row in evaluation_rows):
        raise ValueError("The overlap audit requires an image-only evaluation manifest")
    references = {"evaluation": [image_signature(args.evaluation_images.parent / row["image"])
                                 for row in evaluation_rows]}
    references.update({part: [image_signature(Path(row["image"])) for row in base_rows
                              if row["split"] == part] for part in ("train", "dev")})
    added = []
    excluded = []
    for sequence, frames in selected.items():
        part = stable_split(f"ldpolyp:{sequence}")
        group = f"ldpolyp_empty_seq_{int(sequence):03d}"
        for frame in frames:
            image = source_root / "TrainValid/Images" / sequence / f"{frame}.jpg"
            if not image.is_file():
                raise FileNotFoundError(image)
            signature = image_signature(image)
            opposite = "dev" if part == "train" else "train"
            if any(signature[0] == digest or (signature[1] ^ dhash).bit_count() <= 2
                   for pool in ("evaluation", opposite) for digest, dhash in references[pool]):
                excluded.append(f"{group}_{frame}")
                continue
            references[part].append(signature)
            with Image.open(image) as rgb:
                mask = np.zeros((rgb.height, rgb.width), dtype=np.uint8)
            mask_path = mask_root / group / f"{frame}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_path)
            added.append({
                "image": str(image.resolve()), "mask": str(mask_path.resolve()),
                "image_id": f"{group}_{frame}", "source_group": group, "video_id": group,
                "source_dataset": "ldpolypvideo", "frame_index": int(frame),
                "quality_negative_frame": True, "split": part, "image_sha256": file_sha256(image),
                "annotation_sha256": file_sha256(mask_path),
                "source_annotation_sha256": file_sha256(
                    args.annotations / "TrainValid/Annotations" / sequence / f"{frame}.txt"),
            })
    counts = Counter(row["split"] for row in added)
    if set(counts) != {"train", "dev"}:
        raise ValueError("LDPolypVideo must supply empty frames in both partitions")
    for part in counts:
        split[part] = sorted(set(split[part]) | {row["source_group"] for row in added
                                                if row["split"] == part})
    write_json(args.output / "fgpi_manifest.json", base_rows + added)
    write_json(args.output / "fgpi_split.json", split)
    write_json(args.output / "provenance.json", {
        "archive": str(args.archive.resolve()), "archive_sha256": file_sha256(args.archive),
        "annotation_root": str(args.annotations.resolve()),
        "base_manifest_sha256": file_sha256(args.base_manifest),
        "base_split_sha256": file_sha256(args.base_split),
        "evaluation_image_manifest_sha256": file_sha256(args.evaluation_images),
        "overlap_policy": "Decoded SHA-256 or dHash Hamming distance <= 2",
        "excluded_near_duplicate_frames": excluded,
        "selected_empty_frames": selected_count, "added_empty_frames": counts,
        "added_sequences": {part: len({row["video_id"] for row in added if row["split"] == part})
                            for part in counts},
        "positive_box_annotations_used": False, "mask_source": "generated_all_zero",
        "max_per_sequence": args.max_per_sequence,
    })
    print(json.dumps({"rows": len(base_rows) + len(added), "added_empty_frames": counts}), flush=True)


if __name__ == "__main__":
    main()
