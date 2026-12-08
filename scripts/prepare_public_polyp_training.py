"""Prepare public polyp data for FGPI and causal memory training.

The converter keeps PolypGen out of every training artifact. CVC frames are
grouped by the supplied sequence IDs and reindexed only inside each sequence,
because the public mirror's frame IDs are global rather than per-video.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.video import load_manifest
from modeling.prompts.replay import file_sha256
from scripts.kvasir_memory_experiment import duplicate_components, image_signature


POLYPGEN_EVAL_SEQUENCES = tuple(
    f"seq{index}" for index in range(2, 24) if index != 7
)


def stable_split(key: str) -> str:
    value = int.from_bytes(hashlib.sha256(key.encode("utf8")).digest()[:4], "big")
    return "dev" if value % 5 == 0 else "train"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                    encoding="utf8")


def collect_polypgen_eval_images(polypgen_root: Path, eval_manifest: Path,
                                ) -> tuple[list[Path], str, list[str]]:
    """Collect exactly the held-out 21-sequence image population.

    The audit is image-only. Sequence 1 and sequence 7 may exist in a larger
    local PolypGen checkout, but they are deliberately excluded from this
    protocol and are never used as public training inputs.
    """
    root = polypgen_root.resolve(strict=True)
    # The frozen benchmark uses the legacy manifest label "dev".
    videos = load_manifest(eval_manifest, "dev", require_masks=False, require_contiguous=True)
    if videos.keys() != set(POLYPGEN_EVAL_SEQUENCES):
        raise ValueError("PolypGen image manifest does not match the fixed evaluation sequences")
    images: list[Path] = []
    audit_rows = []
    missing = []
    for sequence in POLYPGEN_EVAL_SEQUENCES:
        image_dir = root / sequence / "images"
        files = list(image_dir.glob("*.jpg"))
        if not files:
            missing.append(sequence)
            continue
        if any(not path.stem.isdecimal() for path in files):
            raise ValueError(f"Non-numeric PolypGen frame name in {image_dir}")
        files.sort(key=lambda path: int(path.stem))
        discovered = [(int(path.stem), path.resolve(strict=True)) for path in files]
        expected = [(frame.frame_index, frame.image_path.resolve(strict=True))
                    for frame in videos[sequence]]
        if discovered != expected or discovered[0][0] != 0:
            raise ValueError(f"PolypGen frames do not match the evaluation manifest in {sequence}")
        for frame_index, path in enumerate(files):
            digest = file_sha256(path)
            images.append(path)
            audit_rows.append({"video_id": sequence, "frame_index": frame_index,
                               "image": str(path), "image_sha256": digest})
    if missing:
        raise ValueError(
            "PolypGen audit input is missing required evaluation sequences: "
            + ", ".join(missing))
    digest = hashlib.sha256(json.dumps(
        audit_rows, sort_keys=True, separators=(",", ":")
    ).encode("utf8")).hexdigest()
    extra = sorted(path.name for path in root.iterdir()
                   if path.is_dir() and path.name not in POLYPGEN_EVAL_SEQUENCES)
    return images, digest, extra


def prepare(kvasir_root: Path, cvc_root: Path, hyperkvasir_root: Path,
            polypgen_root: Path, output: Path, *, eval_manifest: Path) -> dict:
    kvasir_root = kvasir_root.resolve(strict=True)
    cvc_root = cvc_root.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    images_dir, masks_dir = kvasir_root / "images", kvasir_root / "masks"
    kvasir_images = sorted(images_dir.glob("*.jpg"))
    if len(kvasir_images) != 1000:
        raise ValueError(f"Expected 1000 Kvasir-SEG images, found {len(kvasir_images)}")
    if any(not (masks_dir / image.name).is_file() for image in kvasir_images):
        raise ValueError("Kvasir-SEG image/mask stems are not aligned")
    negatives = sorted(image for category in ("cecum", "retroflex-rectum")
                       for image in (hyperkvasir_root / category).glob("*.jpg"))
    if not negatives or len({p.parent.name for p in negatives}) != 2:
        raise ValueError("Supply HyperKvasir cecum and retroflex-rectum JPEGs")
    polypgen_images, polypgen_audit_sha256, excluded_polypgen_sequences = (
        collect_polypgen_eval_images(polypgen_root, eval_manifest)
    )

    metadata_path = cvc_root / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    grouped: dict[str, list[dict]] = {}
    with metadata_path.open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            sequence = str(row["sequence_id"])
            grouped.setdefault(sequence, []).append(row)
    if len(grouped) != 29 or sum(map(len, grouped.values())) != 612:
        raise ValueError("CVC metadata does not describe the expected 29 sequences and 612 frames")
    for sequence, rows in grouped.items():
        rows.sort(key=lambda row: int(row["frame_id"]))
        ids = [int(row["frame_id"]) for row in rows]
        if ids != list(range(ids[0], ids[0] + len(ids))):
            raise ValueError(f"Noncontiguous source frame IDs in CVC sequence {sequence}")

    signatures = [image_signature(p) for p in polypgen_images]
    still_images = kvasir_images + negatives
    still_signatures = [image_signature(p) for p in still_images]
    components = duplicate_components(still_signatures)

    def overlaps(signature):
        digest, dhash = signature
        return any(digest == other_digest or (dhash ^ other_hash).bit_count() <= 2
                   for other_digest, other_hash in signatures)

    excluded_stills = {component for signature, component in zip(still_signatures, components)
                       if overlaps(signature)}
    excluded_cvc = {sequence for sequence, rows in grouped.items()
                    if any(overlaps(image_signature(cvc_root / row["image_path"])) for row in rows)}
    cvc_split = {sequence: stable_split(f"cvc-sequence:{sequence}")
                 for sequence in grouped.keys() - excluded_cvc}
    if not set(cvc_split.values()) == {"train", "dev"}:
        raise ValueError("CVC split did not produce train and dev groups")

    output.mkdir(parents=True)
    causal_images, causal_labels, prompt_rows = [], [], []
    fgpi_rows = []
    for index, (image, component) in enumerate(zip(still_images, components)):
        if component in excluded_stills:
            continue
        group = f"public_still_{still_images[component].stem}"
        split = stable_split(group)
        if index < len(kvasir_images):
            mask = masks_dir / image.name
            image_id = f"kvasir_{image.stem}"
        else:
            image_id = f"hyperkvasir_{image.stem}"
            mask = output / "hyperkvasir_masks" / f"{image_id}.png"
            mask.parent.mkdir(exist_ok=True)
            with Image.open(image) as rgb:
                Image.new("L", rgb.size).save(mask)
        fgpi_rows.append({
            "image": str(image.resolve()), "mask": str(mask.resolve()),
            "image_id": image_id, "source_group": group,
            "split": split, "image_sha256": file_sha256(image),
            "annotation_sha256": file_sha256(mask),
        })

    for sequence in sorted(cvc_split, key=int):
        rows = grouped[sequence]
        split = cvc_split[sequence]
        group = f"cvc_seq_{int(sequence):02d}"
        for index, row in enumerate(rows):
            source_image = cvc_root / row["image_path"]
            source_mask = cvc_root / row["mask_path"]
            if not source_image.is_file() or not source_mask.is_file():
                raise FileNotFoundError(f"Missing CVC source for sequence {sequence}: {row}")
            image_target = output / "cvc" / "images" / group / f"{index:06d}.jpg"
            mask_target = output / "cvc" / "masks" / group / f"{index:06d}.png"
            prompt_target = output / "cvc" / "prompts" / group / f"{index:06d}.png"
            image_target.parent.mkdir(parents=True, exist_ok=True)
            mask_target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source_image) as image:
                image_size = image.size
                image.convert("RGB").save(image_target, quality=95, subsampling=0)
            with Image.open(source_mask) as mask:
                # CVC mirrors contain anti-aliased RGB masks. Store a strict
                # semantic 0/1 label mask and a separate 0/255 prompt mask.
                if mask.size != image_size:
                    raise ValueError(f"CVC image/mask geometry mismatch: {source_mask}")
                binary = (np.asarray(mask.convert("L")) > 127).astype(np.uint8)
                Image.fromarray(binary).save(mask_target)
            image_digest = file_sha256(image_target)
            mask_digest = file_sha256(mask_target)
            if index == 0 and split == "train":
                if not binary.any():
                    raise ValueError(f"Empty first-frame CVC training prompt: {group}")
                prompt_target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(binary * 255).save(prompt_target)
                prompt_rows.append({
                    "video_id": group, "frame_index": 0,
                    "mask_path": str(prompt_target.relative_to(output)),
                    "image_sha256": image_digest,
                    "mask_sha256": file_sha256(prompt_target),
                    "prompt_origin": "supervised_training_mask",
                })
            fgpi_rows.append({
                "image": str(image_target), "mask": str(mask_target),
                "image_id": f"{group}_{index:06d}", "source_group": group,
                "split": split, "image_sha256": image_digest,
                "annotation_sha256": mask_digest,
            })
            causal_images.append({
                "split": split, "video_id": group, "frame_index": index,
                "image": str(image_target.relative_to(output)),
                "original_frame_id": int(row["frame_id"]),
            })
            causal_labels.append({
                "split": split, "video_id": group, "frame_index": index,
                "image": str(image_target.relative_to(output)),
                "mask": str(mask_target.relative_to(output)),
                "original_frame_id": int(row["frame_id"]),
                "image_sha256": image_digest, "annotation_sha256": mask_digest,
            })

    split_file = {part: sorted({row["source_group"] for row in fgpi_rows if row["split"] == part})
                  for part in ("train", "dev")}
    split_file["test"] = []
    causal_split_file = {part: sorted({row["video_id"] for row in causal_images if row["split"] == part})
                         for part in ("train", "dev")}
    causal_split_file["test"] = []
    # The FGPI trainer's frozen partition loader consumes one JSON array,
    # while the video loaders consume JSONL manifests.
    write_json(output / "fgpi_manifest.json", fgpi_rows)
    write_json(output / "fgpi_split.json", split_file)
    write_json(output / "causal_split.json", causal_split_file)
    jsonl(output / "causal_images.jsonl", causal_images)
    jsonl(output / "causal_labels.jsonl", causal_labels)
    jsonl(output / "causal_prompts.jsonl", prompt_rows)
    write_json(output / "provenance.json", {
        "datasets": {
            "kvasir_seg": "https://datasets.simula.no/downloads/kvasir-seg.zip",
            "cvc_clinicdb_mirror": "https://huggingface.co/datasets/CristPasache/cvc-clinicdb/tree/102ac054f9d91ed7e6eb7e1288cb66b1681f2a4c",
            "hyperkvasir": "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-images.zip",
        },
        "kvasir_images": len(kvasir_images), "cvc_frames": 612,
        "cvc_sequences": 29, "fgpi_rows": len(fgpi_rows),
        "causal_rows": len(causal_images), "causal_prompt_rows": len(prompt_rows),
        "hyperkvasir_images": len(negatives),
        "polypgen_images_audited": len(polypgen_images),
        "polypgen_eval_sequences": list(POLYPGEN_EVAL_SEQUENCES),
        "polypgen_audit_sha256": polypgen_audit_sha256,
        "polypgen_eval_image_manifest_sha256": file_sha256(eval_manifest),
        "polypgen_excluded_sequence_dirs": excluded_polypgen_sequences,
        "excluded_still_images": sum(component in excluded_stills for component in components),
        "excluded_cvc_sequences": sorted(excluded_cvc, key=int),
        "overlap_audit": "decoded SHA-256 or 64-bit dHash Hamming distance <= 2",
        "evaluation_scope": "Public Kvasir-SEG, CVC-ClinicDB, and HyperKvasir only; PolypGen excluded",
        "cvc_temporal_reindex": "global frame_id sorted within sequence, then 0-based",
        "training_prompt_origin": "CVC first-frame ground-truth masks",
        "negative_examples": "HyperKvasir cecum and retroflex-rectum landmark labels",
    })
    return {"fgpi_rows": len(fgpi_rows), "causal_rows": len(causal_images),
            "train_sequences": len(causal_split_file["train"]),
            "dev_sequences": len(causal_split_file["dev"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvasir-root", type=Path, required=True)
    parser.add_argument("--cvc-root", type=Path, required=True)
    parser.add_argument("--hyperkvasir-root", type=Path, required=True)
    parser.add_argument("--polypgen-root", type=Path, required=True,
                        help="Image-only root containing the fixed 21-sequence evaluation set")
    parser.add_argument("--polypgen-eval-manifest", type=Path, required=True,
                        help="Canonical image-only manifest for the overlap audit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.kvasir_root, args.cvc_root, args.hyperkvasir_root,
                             args.polypgen_root, args.output,
                             eval_manifest=args.polypgen_eval_manifest), indent=2))


if __name__ == "__main__":
    main()
