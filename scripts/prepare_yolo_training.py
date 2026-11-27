"""Prepare single-target YOLO training data from annotated video partitions.

Empty masks become empty label files, so lesion-free frames contribute
negative examples. The held-out image manifest is used for the partition
audit only. Preparation does not start training or run inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

from datasets.io import load_label_mask
from datasets.video import load_manifest
from scripts.audit_source_partitions import audit_partition_integrity


def _label_line(frame):
    with Image.open(frame.image_path) as image:
        width, height = image.size
    mask = load_label_mask(frame.mask_path, [1])
    if mask.shape != (height, width):
        raise ValueError(f"Mask and image dimensions differ: {frame.image_path}")
    y, x = mask.nonzero()
    if not len(x):
        return ""
    left, right = int(x.min()), int(x.max()) + 1
    top, bottom = int(y.min()), int(y.max()) + 1
    box = (
        (left + right) / (2 * width),
        (top + bottom) / (2 * height),
        (right - left) / width,
        (bottom - top) / height,
    )
    return "0 " + " ".join(format(value, ".10g") for value in box) + "\n"


def prepare_yolo_training(train_manifest, dev_manifest, test_image_manifest,
                          split_file, group_map, output):
    """Export a YOLO dataset for videos annotated with one binary target."""
    train_manifest = Path(train_manifest).expanduser().resolve(strict=True)
    dev_manifest = Path(dev_manifest).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    audit = audit_partition_integrity(
        train_manifest, dev_manifest, test_image_manifest, split_file,
        group_map, require_dev_masks=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with TemporaryDirectory(dir=output.parent, prefix=".yolo_training_") as temporary:
        staged = Path(temporary) / "dataset"
        for split, manifest in (("train", train_manifest), ("dev", dev_manifest)):
            videos = load_manifest(
                manifest, split, require_contiguous=True, require_jpeg=True,
                safe_output_ids=True, require_masks=True)
            positives = negatives = 0
            for video, frames in sorted(videos.items()):
                image_dir = staged / "images" / split / video
                label_dir = staged / "labels" / split / video
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                for frame in frames:
                    label = _label_line(frame)
                    stem = f"{frame.frame_index:06d}"
                    shutil.copyfile(frame.image_path, image_dir / (stem + ".jpg"))
                    (label_dir / (stem + ".txt")).write_text(label, encoding="ascii")
                    positives += bool(label)
                    negatives += not label
            if not positives or (split == "train" and not negatives):
                raise ValueError(
                    f"{split} needs positive frames and TRAIN needs lesion-free frames")
            counts[split] = {"positive_frames": positives, "negative_frames": negatives}
        config = {
            "path": str(output.resolve()),
            "train": "images/train",
            "val": "images/dev",
            "names": {0: "polyp"},
        }
        (staged / "dataset.yaml").write_text(yaml.safe_dump(config), encoding="utf8")
        report = {"format": "adeseg_yolo_training_data_v1",
                  "frames": counts, "source_partition": audit}
        (staged / "receipt.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-manifest", "dev-manifest", "test-image-manifest",
                 "split-file", "group-map", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    result = prepare_yolo_training(
        args.train_manifest, args.dev_manifest, args.test_image_manifest,
        args.split_file, args.group_map, args.output)
    print(json.dumps(result["frames"], indent=2))


if __name__ == "__main__":
    main()
