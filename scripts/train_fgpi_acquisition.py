"""Train and calibrate the FGPI acquisition head on the frozen Kvasir-SEG split."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from adeseg.device import resolve_device
from adeseg.modules.fgpi.acquisition import (
    AcquisitionGate, ForegroundAcquisitionHead, acquisition_checkpoint,
    MultiScaleForegroundAcquisitionHead, acquisition_loss, early_image_feature,
    learned_candidate, load_acquisition_checkpoint,
)
from datasets.io import load_binary_mask
from scripts.run_author_baseline import build_author_predictor, source_identity
from scripts.run_lean_memory_fusion_ablation import file_sha256
from training.split_guard import contains_forbidden_source
from training.tracking import finalize_tracking, start_wandb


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
                "image_id", "image", "mask")):
            raise ValueError("PolypGen records are forbidden from public FGPI data")
        ids.add(row["image_id"])
        observed[split].add(row["source_group"])
        for path_key, digest_key in (("image", "image_sha256"), ("mask", "annotation_sha256")):
            digest = file_sha256(Path(row[path_key]))
            if digest != row[digest_key]:
                raise ValueError(f"{path_key} hash mismatch: {row[path_key]}")
            if path_key == "image" and digest_splits.setdefault(digest, split) != split:
                raise ValueError("Duplicate image across splits")
    if observed != {"train": train, "dev": dev}:
        raise ValueError("Source groups do not match the frozen split")
    return rows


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


def examples(rows, image_size, seed, *, full_frames=False):
    from sam2.utils.misc import _load_img_as_tensor

    rng = np.random.default_rng(seed)
    for row in rows:
        image, height, width = _load_img_as_tensor(row["image"], image_size)
        truth = load_binary_mask(row["mask"])
        present = bool(truth.any())
        if truth.shape != (height, width) or (not full_frames and not present):
            raise ValueError(f"Invalid mask for {row['image_id']}")
        yield image.float(), truth, row["split"], present
        if full_frames:
            continue
        with Image.open(row["image"]) as source:
            crop = background_crop(source.convert("RGB"), truth, rng)
        if crop is not None:
            # Match the native JPEG path's PIL RGB resize and /255 conversion.
            pixels = np.asarray(crop.resize((image_size, image_size)), dtype=np.float32)
            crop_tensor = torch.from_numpy(pixels).permute(2, 0, 1) / 255
            yield crop_tensor, np.zeros((crop.height, crop.width), dtype=bool), row["split"], False


def capture_features(predictor, rows, directory, device, batch_size, seed, *,
                     full_frames=False, channels=32):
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
            encoded = early_image_feature(
                predictor.forward_image((images - mean) / std), channels)
            encoded = encoded.to(device="cpu", dtype=torch.float16).numpy()
        if features is None:
            features = np.memmap(directory / "features.bin", mode="w+", dtype=np.float16,
                                 shape=(capacity, *encoded.shape[1:]))
            masks = np.empty((capacity, *encoded.shape[-2:]), dtype=np.uint8)
        start = len(metadata)
        features[start:start + len(batches)] = encoded
        size = encoded.shape[-2:]
        for offset, (_, truth, split, present) in enumerate(batches):
            target = F.interpolate(torch.from_numpy(truth).float()[None, None],
                                   size=size, mode="nearest-exact")[0, 0]
            masks[start + offset] = target.numpy()
            metadata.append((split, present))
        batches.clear()
        if len(metadata) // 64 != start // 64:
            print(f"Encoded {len(metadata)} examples", flush=True)

    for example in examples(rows, predictor.image_size, seed, full_frames=full_frames):
        batches.append(example)
        if len(batches) == batch_size:
            flush()
    if batches:
        flush()
    features.flush()
    return features, masks, metadata


def batches(features, masks, metadata, indices, batch_size, device):
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        yield (torch.from_numpy(features[ids]).to(device=device, dtype=torch.float32),
               torch.from_numpy(masks[ids]).to(device=device, dtype=torch.float32),
               torch.tensor([metadata[i][1] for i in ids], device=device, dtype=torch.float32))


@torch.no_grad()
def dev_predictions(head, features, masks, metadata, indices, batch_size, device):
    probabilities, objectness = [], []
    for encoded, _, _ in batches(features, masks, metadata, indices, batch_size, device):
        output = head(encoded)
        probabilities.append(output["foreground_logits"][:, 0].sigmoid().cpu().numpy())
        objectness.append(output["objectness_logits"].sigmoid().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(objectness)


def dev_dice(probabilities, truth):
    prediction = probabilities >= 0.5
    intersection = np.count_nonzero(prediction & truth.astype(bool), axis=(1, 2))
    total = prediction.sum(axis=(1, 2)) + truth.sum(axis=(1, 2))
    return float(np.mean(2 * intersection / np.maximum(total, 1)))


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
                prompt, details, _ = learned_candidate(
                    CachedHead(probabilities[j], objectness[j]), encoded, shape,
                    gate=gate, positives=2, negatives=2)
                if (details["largest_component_fraction"] < gate.min_area
                        or details["foreground_fraction"] > gate.max_area):
                    prompt = None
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
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    rows = load_partition(args.manifest, args.split_file)
    repo, revision = source_identity("lean")
    backbone_sha256 = file_sha256(args.backbone)
    initial_checkpoint = None
    channels = 352 if getattr(args, "multiscale", False) else 32
    if args.initialize_from is not None:
        initial_checkpoint = file_sha256(args.initialize_from)
        initial_head, _, _ = load_acquisition_checkpoint(
            args.initialize_from, backbone_sha256=backbone_sha256,
            lean_source_revision=revision, device="cpu")
        if initial_head.in_channels != channels:
            raise ValueError("The initialization checkpoint must use the requested FGPI scales")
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
                "encoder_batch_size": args.encoder_batch_size, "seed": args.seed,
                "multiscale": args.multiscale, "feature_channels": channels,
                "manifest": str(args.manifest), "split_file": str(args.split_file),
            },
            output_dir=args.output,
            tags=["fgpi", "lean-sam2", "multiscale" if args.multiscale else "single-scale"],
        )
    with tempfile.TemporaryDirectory(prefix="fgpi_features_", dir=args.output) as directory:
        features, masks, metadata = capture_features(
            predictor, rows, Path(directory), device, args.encoder_batch_size, args.seed,
            full_frames=args.full_frames, channels=channels)
        del predictor
        if device == "mps":
            torch.mps.empty_cache()
        counts = Counter(metadata)
        print(f"Encoded split counts: {dict(counts)}", flush=True)
        if any(counts[split, present] == 0 for split, present in product(("train", "dev"), (True, False))):
            raise ValueError("Both classes must have train and dev examples")
        train_indices = np.array([i for i, (split, _) in enumerate(metadata) if split == "train"])
        dev_indices = np.array([i for i, (split, _) in enumerate(metadata) if split == "dev"])
        dev_present = np.array([metadata[i][1] for i in dev_indices])
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        if initial_checkpoint is None:
            head = (MultiScaleForegroundAcquisitionHead()
                    if args.multiscale else ForegroundAcquisitionHead(channels))
        else:
            head = initial_head.requires_grad_(True)
        head.to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0002)
        best_score, best_state, history = -float("inf"), None, []
        for epoch in range(1, args.epochs + 1):
            head.train()
            losses = []
            for encoded, truth, presence in batches(
                    features, masks, metadata, rng.permutation(train_indices), args.batch_size, device):
                optimizer.zero_grad(set_to_none=True)
                loss = acquisition_loss(head(encoded), truth, objectness=presence)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            scheduler.step()
            head.eval()
            probabilities, objectness = dev_predictions(
                head, features, masks, metadata, dev_indices, args.batch_size, device)
            dice = dev_dice(probabilities[dev_present], masks[dev_indices[dev_present]])
            p = np.clip(objectness, 1e-7, 1 - 1e-7)
            presence_loss = float(-np.log(np.where(dev_present, p, 1 - p)).mean())
            score = dice - 0.2 * presence_loss
            row = dict(epoch=epoch, loss=float(np.mean(losses)), dev_dense_dice=dice,
                       dev_objectness_bce=presence_loss, selection_score=score)
            history.append(row)
            print(json.dumps(row), flush=True)
            if run is not None:
                run.log(row, step=epoch)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        head.load_state_dict(best_state)
        gate, metrics, trials = None, None, []
        if not getattr(args, "continuous_only", False):
            probabilities, objectness = dev_predictions(
                head, features, masks, metadata, dev_indices, args.batch_size, device)
            gate, metrics, trials = calibrate(
                head, features, masks, dev_indices, dev_present, probabilities, objectness, device)
    negative_examples = "empty_frames" if args.full_frames else "background_crops"
    provenance = {
        "backbone_sha256": backbone_sha256, "lean_source_revision": revision,
        "negative_examples": negative_examples,
        "continuous_only": gate is None,
        "early_fpn_channels": [32, 64, 256] if channels == 352 else [32],
        "split_sha256": file_sha256(args.split_file),
        "manifest_sha256": file_sha256(args.manifest),
        "trainer_source_sha256": file_sha256(Path(__file__)),
        "acquisition_source_sha256": file_sha256(Path(__file__).resolve().parents[1]
                                                 / "adeseg/modules/fgpi/acquisition.py"),
        "seed": args.seed, "selected_epoch": max(history, key=lambda r: r["selection_score"])["epoch"],
        "counts": {split: {"positive_images": counts[split, True],
                           negative_examples: counts[split, False]} for split in ("train", "dev")},
    }
    if not args.full_frames:
        provenance["kvasir_split_sha256"] = provenance["split_sha256"]
        provenance["kvasir_manifest_sha256"] = provenance["manifest_sha256"]
    if initial_checkpoint is not None:
        provenance["initial_checkpoint_sha256"] = initial_checkpoint
    torch.save(acquisition_checkpoint(head.cpu(), gate, provenance), args.output / "fgpi_acquisition.pt")
    report = dict(provenance=provenance, history=history, calibration=metrics, gate_trials=trials)
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
    if run is not None:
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
    parser.add_argument("--full-frames", action="store_true",
                        help="Train directly on labeled positive and empty frames")
    parser.add_argument("--multiscale", action="store_true",
                        help="Fuse the frozen 32-, 64-, and 256-channel FPN levels")
    parser.add_argument("--continuous-only", action="store_true",
                        help="Train foreground and presence logits without calibrating a prompt gate")
    parser.add_argument("--initialize-from", type=Path,
                        help="Continue training an FGPI head from the same backbone")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--encoder-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-base-url", default="https://forge.coreweave.com/api/wandb")
    parser.add_argument("--wandb-entity", default="adenoid-hypertrophy")
    parser.add_argument("--wandb-project", default="multi-scale")
    parser.add_argument("--wandb-name", default=None)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.encoder_batch_size) < 1:
        parser.error("Epoch and batch counts must be positive")
    train(args)


if __name__ == "__main__":
    main()
