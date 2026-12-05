"""Train the Lean memory adapter on short autoregressive video rollouts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from modeling.device import resolve_device
from modeling.inference.interactive_video import InteractiveLeanVideoSession
from modeling.inference.memory_fusion_runtime import route_memory_feature_fusion
from datasets.io import load_label_mask
from datasets.video import load_manifest
from modeling.memory.spatial_rope_mps import indexed_spatial_rope_mps
from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig, implementation_sha256,
)
from scripts.run_author_baseline import build_author_predictor, source_identity
from modeling.prompts.manifest import load_frozen_prompts
from modeling.training.split_guard import contains_forbidden_source, reject_forbidden_video_sources, sha256
from modeling.training.wandb_tracking import finalize_tracking, start_wandb


TRAINING_PROTOCOL = "interactive_causal_rollout_native_memory_v8"
FUSION_CONFIG = MemoryFeatureFusionConfig(early_channels=(32, 64, 256))


def next_frame_loss(logits, frame):
    if logits.ndim != 2 or logits.shape[0] < 2 or not torch.is_floating_point(logits):
        raise RuntimeError("Unexpected emitted mask logits in causal training")
    logits = logits[None, None].float()
    mask = torch.from_numpy(load_label_mask(frame.mask_path, [1]))
    present = bool(mask.any())
    target = mask[None, None].to(device=logits.device, dtype=logits.dtype)
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest-exact")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).sum()
    target_count = target.sum()
    dice = 1 - (2 * intersection + 1e-6) / (probability.sum() + target_count + 1e-6)
    return bce + dice * (target_count > 0), present


def sample_clip(frames, prompt_index, rng):
    """Keep the prompt and sample two later frames in chronological order."""
    position = next(i for i, frame in enumerate(frames) if frame.frame_index == prompt_index)
    later = range(position + 1, len(frames))
    if len(later) < 2:
        raise ValueError(f"Need two frames after the prompt in {frames[position].video_id}")
    # Mix adjacent and variable-gap transitions across clips.
    if rng.random() < 0.5:
        start = rng.randrange(later.start, later.stop - 1)
        return position, start, start + 1
    return position, *sorted(rng.sample(later, 2))


def train(args):
    device = resolve_device(args.device)
    if device != "mps":
        raise ValueError("This rollout uses the pinned Lean MPS indexed spatial RoPE path")
    if args.epochs < 1 or not 0 < args.lr < 1:
        raise ValueError("Invalid causal training hyperparameters")
    output = args.output.resolve()
    receipt_path = output.with_suffix(output.suffix + ".receipt.json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError(output)
    paths = {
        "image_manifest": args.image_manifest, "train_manifest": args.labeled_manifest,
        "prompt_manifest": args.prompt_manifest, "split_file": args.split_file,
        "backbone": args.backbone,
        "training_source": Path(__file__),
        "interactive_session": Path(__file__).resolve().parents[1]
        / "inference/interactive_video.py",
    }
    if args.dev_prompt_manifest is not None:
        paths["dev_prompt_manifest"] = args.dev_prompt_manifest
    if (args.dev_prompt_manifest is not None) != args.sample_three_frames:
        raise ValueError("Three-frame training requires a fixed DEV prompt manifest")
    hashes = {f"{key}_sha256": sha256(path) for key, path in paths.items()}
    implementation_hash = implementation_sha256()
    split = json.loads(args.split_file.read_text("utf8"))
    if (not isinstance(split, dict) or set(split) != {"train", "dev", "test"}
            or any(not isinstance(split[name], list)
                   or any(not isinstance(value, str) or not value.strip()
                          for value in split[name])
                   or len(split[name]) != len(set(split[name]))
                   for name in split)
            or any(contains_forbidden_source(value)
                   for values in split.values() for value in values)):
        raise ValueError("Causal split contains invalid or forbidden source groups")
    train_videos = set(split["train"])
    dev_videos, test_videos = set(split["dev"]), set(split["test"])
    if train_videos & (dev_videos | test_videos) or dev_videos & test_videos:
        raise ValueError("Causal training requires disjoint video partitions")
    images = load_manifest(args.image_manifest, "train", require_contiguous=True,
                           require_jpeg=True, require_masks=False)
    labels = load_manifest(args.labeled_manifest, "train", require_contiguous=True,
                           require_jpeg=True)
    if set(images) != set(labels) or set(images) != train_videos:
        raise ValueError("TRAIN manifests must cover the same sealed sequences")
    reject_forbidden_video_sources(images)
    reject_forbidden_video_sources(labels)
    for video, frames in images.items():
        if [(f.frame_index, f.image_path.resolve()) for f in frames] != [
                (f.frame_index, f.image_path.resolve()) for f in labels[video]]:
            raise ValueError(f"TRAIN image and label timelines differ for {video}")
    prompts = load_frozen_prompts(
        args.prompt_manifest, labels, defer_asset_checks=True,
        supervised_training=args.supervised_training_prompts)
    if prompts.keys() != images.keys():
        raise ValueError("Each TRAIN sequence requires a frozen prompt")
    if args.sample_three_frames:
        dev_images = load_manifest(args.image_manifest, "dev", require_contiguous=True,
                                   require_jpeg=True, require_masks=False)
        dev_labels = load_manifest(args.labeled_manifest, "dev", require_contiguous=True,
                                   require_jpeg=True)
        if set(dev_images) != dev_videos or set(dev_labels) != dev_videos:
            raise ValueError("DEV manifests must cover the sealed DEV sequences")
        reject_forbidden_video_sources(dev_images)
        reject_forbidden_video_sources(dev_labels)
        for video, frames in dev_images.items():
            if [(f.frame_index, f.image_path.resolve()) for f in frames] != [
                    (f.frame_index, f.image_path.resolve()) for f in dev_labels[video]]:
                raise ValueError(f"DEV image and label timelines differ for {video}")
        dev_prompts = load_frozen_prompts(args.dev_prompt_manifest, dev_labels)
        if dev_prompts.keys() != dev_images.keys():
            raise ValueError("Each DEV sequence requires a frozen prompt")

    torch.manual_seed(args.seed)
    repo, revision = source_identity("lean", args.lean_checkout)
    predictor = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=args.backbone.resolve(), device=device),
        repo).eval().requires_grad_(False)
    fusion = EarlyFeatureMemoryFusion(FUSION_CONFIG).to(device).train()
    run = None
    if args.wandb_mode != "disabled":
        run = start_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            mode=args.wandb_mode,
            base_url=args.wandb_base_url,
            config={
                "epochs": args.epochs, "lr": args.lr,
                "seed": args.seed, "fusion_input_mode": "full",
                "fpn_channels": list(FUSION_CONFIG.early_channels),
                "indexed_spatial_rope": True,
                "backbone": str(args.backbone),
                "sample_three_frames": args.sample_three_frames,
            },
            output_dir=output.parent,
            tags=["lean-sam2", "memory-fusion", "causal-rollout", "multiscale"],
        )
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=args.lr)
    telemetry = []

    @contextmanager
    def routing(model, _state):
        with ExitStack() as stack:
            stack.enter_context(indexed_spatial_rope_mps(model, []))
            stack.enter_context(route_memory_feature_fusion(
                model, fusion, training=True,
                telemetry=telemetry if fusion.training else None))
            yield

    def run_clip(frames, targets, prompt, indices, *, training):
        with InteractiveLeanVideoSession(
            lambda: predictor, gradient_mode=training,
            initialization_mode=args.initialization_mode, propagation_context=routing,
        ) as session:
            with torch.no_grad():
                session.step(replace(frames[indices[0]], frame_index=0),
                             frozen_prompt=dict(prompt, frame_index=0))
            session.step(replace(frames[indices[1]], frame_index=1))
            emitted = session.step(replace(frames[indices[2]], frame_index=2))["logits"]
            return next_frame_loss(emitted, targets[indices[2]])

    def update(loss):
        if not bool(loss.isfinite()):
            raise FloatingPointError("Future-frame loss is nonfinite")
        if not loss.requires_grad:
            raise RuntimeError("Rollout did not read differentiable fused memory")
        loss.backward()
        grads = [param.grad for param in fusion.parameters() if param.grad is not None]
        if not grads or not all(bool(grad.isfinite().all()) for grad in grads):
            raise FloatingPointError("Missing or nonfinite causal memory gradients")
        norm = float(fusion.output_projection.weight.grad.norm())
        optimizer.step()
        return norm

    stats = []
    steps = 0
    max_rollout_frames = 0
    rollout_seed_frames = 0
    epoch_history = []
    best_epoch = None
    best_train_loss = float("inf")
    best_selection = float("inf")
    best_state = None
    sampled_frames = []
    for epoch in range(args.epochs):
        fusion.train()
        epoch_start = len(stats)
        order = sorted(images)
        rng = random.Random(args.seed + epoch)
        rng.shuffle(order)
        for video in order:
            frames, targets, prompt = images[video], labels[video], prompts[video]
            if args.sample_three_frames:
                indices = sample_clip(frames, prompt["frame_index"], rng)
                optimizer.zero_grad(set_to_none=True)
                loss, present = run_clip(frames, targets, prompt, indices, training=True)
                norm = update(loss)
                stats.append((float(loss.detach()), norm, present))
                sampled_frames.append({"epoch": epoch + 1, "video": video,
                                       "frames": [frames[i].frame_index for i in indices]})
                steps += 1
                rollout_seed_frames += 1
                max_rollout_frames = 3
                print(f"epoch={epoch + 1} video={video} optimizer_steps={steps}", flush=True)
                continue
            prompt_position = next(i for i, f in enumerate(frames)
                                   if f.frame_index == prompt["frame_index"])
            with InteractiveLeanVideoSession(
                lambda: predictor, gradient_mode=True,
                initialization_mode=args.initialization_mode, propagation_context=routing,
            ) as session:
                with torch.no_grad():
                    for i in range(prompt_position + 1):
                        session.step(frames[i], frozen_prompt=prompt if i == prompt_position else None)
                start = prompt_position + 1
                while start + 1 < len(frames):
                    stop = min(start + 4, len(frames))
                    if len(frames) - stop == 1:
                        stop += 1
                    max_rollout_frames = max(max_rollout_frames, stop - start)
                    optimizer.zero_grad(set_to_none=True)
                    # Seed differentiable memory for the subsequent predictions.
                    session.step(frames[start])
                    rollout_seed_frames += 1
                    rollout_losses = []
                    rollout_presence = []
                    for index in range(start + 1, stop):
                        emitted = session.step(frames[index])["logits"]
                        loss, present = next_frame_loss(emitted, targets[index])
                        if not bool(loss.isfinite()):
                            raise FloatingPointError("Future-frame loss is nonfinite")
                        rollout_losses.append(loss)
                        rollout_presence.append(present)
                    start = stop
                    loss = torch.stack(rollout_losses).mean()
                    norm = update(loss)
                    session.detach_memory()
                    steps += 1
                    stats.extend((float(item.detach()), norm, present)
                                 for item, present in zip(rollout_losses, rollout_presence))
                if start < len(frames):
                    with torch.no_grad():
                        session.step(frames[start])
                    rollout_seed_frames += 1
            print(f"epoch={epoch + 1} video={video} optimizer_steps={steps}", flush=True)
        epoch_items = stats[epoch_start:]
        epoch_row = {
            "epoch": epoch + 1,
            "loss": sum(item[0] for item in epoch_items) / max(len(epoch_items), 1),
            "optimizer_steps": steps,
            "max_gradient_norm": max((item[1] for item in epoch_items), default=0.0),
        }
        if args.sample_three_frames:
            dev_losses = []
            dev_rng = random.Random(args.seed)
            fusion.eval()
            with torch.no_grad():
                for video in sorted(dev_images):
                    frames, prompt = dev_images[video], dev_prompts[video]
                    indices = sample_clip(frames, prompt["frame_index"], dev_rng)
                    loss, _ = run_clip(frames, dev_labels[video], prompt, indices, training=False)
                    if not bool(loss.isfinite()):
                        raise FloatingPointError("DEV loss is nonfinite")
                    dev_losses.append(float(loss))
            epoch_row["dev_loss"] = sum(dev_losses) / len(dev_losses)
        epoch_history.append(epoch_row)
        selection = epoch_row.get("dev_loss", epoch_row["loss"])
        print(json.dumps(epoch_row), flush=True)
        best_train_loss = min(best_train_loss, epoch_row["loss"])
        if selection < best_selection and not fusion.is_identity_initialized():
            best_selection = selection
            best_epoch = epoch_row["epoch"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in fusion.state_dict().items()
            }
        if run is not None:
            run.log(epoch_row, step=epoch + 1)
    if best_state is None or not any(norm > 0 for _, norm, _ in stats):
        raise RuntimeError("Causal training did not learn a memory residual")
    if (implementation_sha256() != implementation_hash
            or any(sha256(path) != hashes[f"{key}_sha256"] for key, path in paths.items())):
        raise RuntimeError("A causal training source changed during optimization")

    receipt = {
        **hashes, "lean_source_revision": revision, "implementation_sha256": implementation_hash,
        "training_protocol": TRAINING_PROTOCOL, "fusion_input_mode": "full",
        "objectness_conditioning": "sigmoid_broadcast_v1",
        "objectness_source": "native_lean_sam2",
        "training_initialization_mode": args.initialization_mode,
        "indexed_spatial_rope": True, "training_steps": steps,
        "max_rollout_frames": max_rollout_frames,
        "rollout_seed_frames": rollout_seed_frames,
        "source_groups": sorted(images), "epochs": args.epochs, "seed": args.seed, "lr": args.lr,
        "supervised_present_frames": sum(present for _, _, present in stats),
        "supervised_empty_frames": sum(not present for _, _, present in stats),
        "max_gradient_norm": max(norm for _, norm, _ in stats),
        "learned_memory_residual": True,
        "last_train_loss": stats[-1][0],
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "checkpoint_selection": "dev_rollout_loss" if args.sample_three_frames else "train_rollout_loss",
        "best_selection_loss": best_selection,
        "sampled_frames": sampled_frames,
        "epoch_history": epoch_history,
        "memory_writes_quantized_changed": sum(
            row["changed_elements_after_bf16"] > 0 for row in telemetry),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save({
            **receipt, "format": fusion.CHECKPOINT_FORMAT, "config": asdict(fusion.config),
            "model_state_dict": best_state,
        }, handle)
    receipt["checkpoint_sha256"] = sha256(output)
    with receipt_path.open("x", encoding="utf8") as handle:
        json.dump(receipt, handle, indent=2)
    history_path = output.with_suffix(output.suffix + ".training.json")
    history_path.write_text(
        json.dumps({"receipt": receipt, "history": epoch_history}, indent=2) + "\n",
        encoding="utf8",
    )
    if run is not None:
        finalize_tracking(
            run, output.parent,
            {"epochs": args.epochs, "training_steps": steps,
             "last_train_loss": stats[-1][0], "best_epoch": best_epoch,
             "best_selection_loss": best_selection},
            (output.name, receipt_path.name, history_path.name),
        )
        run.finish()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image-manifest", "labeled-manifest", "prompt-manifest", "split-file",
                 "backbone", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lean-checkout", type=Path)
    parser.add_argument("--supervised-training-prompts", action="store_true")
    parser.add_argument("--sample-three-frames", action="store_true")
    parser.add_argument("--dev-prompt-manifest", type=Path)
    parser.add_argument("--initialization-mode", choices=("mask_reprompt", "direct_prompt"),
                        default="mask_reprompt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-base-url", default="https://forge.coreweave.com/api/wandb")
    parser.add_argument("--wandb-entity", default="adenoid-hypertrophy")
    parser.add_argument("--wandb-project", default="multi-scale")
    parser.add_argument("--wandb-name", default=None)
    print(json.dumps(train(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
