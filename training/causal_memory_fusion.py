"""Train the Lean memory adapter on short autoregressive video rollouts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from itertools import cycle
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from adeseg.device import resolve_device
from adeseg.inference.fgpi_recovery import route_fgpi_memory
from adeseg.inference.interactive_video import InteractiveLeanVideoSession
from adeseg.inference.lean_memory_feature_fusion import route_memory_feature_fusion
from adeseg.modules.fgpi.acquisition import (
    acquisition_loss, early_image_feature, load_acquisition_checkpoint,
)
from datasets.io import load_label_mask
from datasets.video import IMAGE_MEAN, IMAGE_STD, load_manifest
from modeling.lean_indexed_spatial_rope_mps import indexed_spatial_rope_mps
from modeling.lean_memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig, implementation_sha256,
)
from scripts.run_author_baseline import build_author_predictor, source_identity
from scripts.run_lean_memory_fusion_ablation import load_frozen_prompts
from scripts.train_fgpi_acquisition import examples, load_partition
from training.split_guard import contains_forbidden_source, reject_forbidden_video_sources, sha256
from training.tracking import finalize_tracking, start_wandb


TRAINING_PROTOCOL = "interactive_causal_rollout_feedback_mask_v6"
DECODER_CORRECTION = "fgpi_presence_temporal_affine_v1"


def next_frame_loss(logits, frame):
    if logits.ndim != 2 or logits.shape[0] < 2 or not torch.is_floating_point(logits):
        raise RuntimeError("Unexpected emitted mask logits in causal training")
    logits = logits[None, None].float()
    mask = torch.from_numpy(load_label_mask(frame.mask_path, [1]))
    present = mask.any().float().reshape(1)
    return acquisition_loss(
        {"foreground_logits": logits}, mask[None, None]), bool(present.item())


def still_training_pairs(predictor, head, rows, device, seed, count):
    """Cache one balanced public still batch per selected TRAIN pair."""
    positives = sorted((r for r in rows if r["image_id"].startswith("kvasir_")),
                       key=lambda r: r["image_id"])
    negatives = sorted((r for r in rows if r["image_id"].startswith("hyperkvasir_")),
                       key=lambda r: r["image_id"])
    if count > min(len(positives), len(negatives)):
        raise ValueError("TRAIN partition lacks the requested public still pairs")
    rng = random.Random(seed)
    selected = zip(rng.sample(positives, count), rng.sample(negatives, count))
    batches = []
    for positive, negative in selected:
        pair = list(examples((positive, negative), predictor.image_size, seed, full_frames=True))
        if [item[3] for item in pair] != [True, False]:
            raise ValueError("Expected a positive Kvasir-SEG and empty HyperKvasir frame")
        with torch.no_grad():
            images = torch.stack([item[0] for item in pair]).to(device)
            mean = images.new_tensor(IMAGE_MEAN)[None, :, None, None]
            std = images.new_tensor(IMAGE_STD)[None, :, None, None]
            backbone = predictor.forward_image((images - mean) / std)
            evidence = head(early_image_feature(backbone, head.in_channels))
            size = evidence["foreground_logits"].shape[-2:]
            masks = torch.cat([
                F.interpolate(torch.from_numpy(item[1]).float()[None, None],
                              size=size, mode="nearest-exact") for item in pair
            ]).to(device)
        batches.append((evidence, masks))
    return batches


def train(args):
    device = resolve_device(args.device)
    if device != "mps":
        raise ValueError("This rollout uses the pinned Lean MPS indexed spatial RoPE path")
    if (args.epochs < 1 or args.still_pairs < 1
            or not 0 < args.lr < 1 or not 0 < args.decoder_lr < 1):
        raise ValueError("Invalid causal training hyperparameters")
    output = args.output.resolve()
    receipt_path = output.with_suffix(output.suffix + ".receipt.json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError(output)
    paths = {
        "image_manifest": args.image_manifest, "train_manifest": args.labeled_manifest,
        "prompt_manifest": args.prompt_manifest, "split_file": args.split_file,
        "fgpi_checkpoint": args.fgpi_checkpoint, "backbone": args.backbone,
        "still_manifest": args.still_manifest, "still_split": args.still_split,
        "training_source": Path(__file__),
        "interactive_session": Path(__file__).resolve().parents[1]
        / "adeseg/inference/interactive_video.py",
    }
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

    torch.manual_seed(args.seed)
    repo, revision = source_identity("lean", args.lean_checkout)
    predictor = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=args.backbone.resolve(), device=device),
        repo).eval().requires_grad_(False)
    head, _, provenance = load_acquisition_checkpoint(
        args.fgpi_checkpoint, backbone_sha256=hashes["backbone_sha256"],
        lean_source_revision=revision, device=device)
    if (head.in_channels != 352 or provenance.get("early_fpn_channels") != [32, 64, 256]
            or provenance.get("negative_examples") != "empty_frames"
            or provenance.get("manifest_sha256") != hashes["still_manifest_sha256"]
            or provenance.get("split_sha256") != hashes["still_split_sha256"]):
        raise ValueError("Causal fusion requires the authenticated multiscale public FGPI partition")
    still_rows = [row for row in load_partition(args.still_manifest, args.still_split)
                  if row["split"] == "train"]
    batches = still_training_pairs(predictor, head, still_rows, device, args.seed, args.still_pairs)
    print(f"Encoded {len(batches)} public TRAIN still pairs", flush=True)
    still_batches = cycle(batches)
    fusion = EarlyFeatureMemoryFusion(
        MemoryFeatureFusionConfig(decoder_correction=True)
    ).to(device).train()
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
                "decoder_lr": args.decoder_lr, "still_pairs": args.still_pairs,
                "seed": args.seed, "fusion_input_mode": "full",
                "indexed_spatial_rope": True,
                "fgpi_checkpoint": str(args.fgpi_checkpoint),
                "backbone": str(args.backbone),
            },
            output_dir=output.parent,
            tags=["lean-sam2", "memory-fusion", "causal-rollout", "multiscale"],
        )
    optimizer = torch.optim.AdamW([
        {"params": [param for name, param in fusion.named_parameters()
                    if not name.startswith("decoder.")]},
        {"params": fusion.decoder.parameters(), "lr": args.decoder_lr},
    ], lr=args.lr)
    telemetry = []
    fgpi_writes = []

    @contextmanager
    def routing(model, state):
        with ExitStack() as stack:
            stack.enter_context(indexed_spatial_rope_mps(model, []))
            condition_adapter = stack.enter_context(route_memory_feature_fusion(
                model, fusion, training=True, telemetry=telemetry))
            writes = stack.enter_context(route_fgpi_memory(
                model, state, head, condition_adapter=condition_adapter,
                decoder=fusion.decoder))
            yield
            fgpi_writes.extend(writes)

    stats = []
    steps = 0
    max_rollout_frames = 0
    rollout_seed_frames = 0
    still_supervised_present = 0
    still_supervised_empty = 0
    max_decoder_gradient_norm = 0.0
    epoch_history = []
    for epoch in range(args.epochs):
        epoch_start = len(stats)
        order = sorted(images)
        random.Random(args.seed + epoch).shuffle(order)
        for video in order:
            frames, targets, prompt = images[video], labels[video], prompts[video]
            prompt_position = next(i for i, f in enumerate(frames)
                                   if f.frame_index == prompt["frame_index"])
            with InteractiveLeanVideoSession(
                lambda: predictor, gradient_mode=True,
                initialization_mode=args.initialization_mode, propagation_context=routing,
            ) as session:
                with torch.no_grad():
                    for i in range(prompt_position + 1):
                        session.step(frames[i], frozen_prompt=prompt if i == prompt_position else None)
                # A decoder loss can update the adapter after a differentiable
                # memory write from an earlier frame in the same chunk.
                start = prompt_position + 1
                while start + 1 < len(frames):
                    stop = min(start + 4, len(frames))
                    if len(frames) - stop == 1:
                        stop += 1
                    max_rollout_frames = max(max_rollout_frames, stop - start)
                    optimizer.zero_grad(set_to_none=True)
                    rollout_seed_frames += 1
                    rollout_losses = []
                    rollout_presence = []
                    for index in range(start, stop):
                        emitted = session.step(frames[index])["logits"]
                        loss, present = next_frame_loss(emitted, targets[index])
                        if not loss.requires_grad or not bool(loss.isfinite()):
                            raise FloatingPointError("Future-frame loss is detached or nonfinite")
                        rollout_losses.append(loss)
                        rollout_presence.append(present)
                    start = stop
                    evidence, masks = next(still_batches)
                    still_present = masks.flatten(1).any(dim=1)
                    still_supervised_present += int(still_present.sum().item())
                    still_supervised_empty += int((~still_present).sum().item())
                    still_loss = acquisition_loss(
                        {"foreground_logits": fusion.decoder(evidence)}, masks)
                    loss = torch.stack(rollout_losses).mean() + still_loss
                    loss.backward()
                    grads = [param.grad for param in fusion.parameters() if param.grad is not None]
                    if not grads or not all(bool(grad.isfinite().all()) for grad in grads):
                        raise FloatingPointError("Missing or nonfinite causal memory gradients")
                    norm = float(fusion.output_projection.weight.grad.norm())
                    decoder_grad_norm = max(
                        float(param.grad.norm()) for param in fusion.decoder.parameters()
                        if param.grad is not None
                    )
                    max_decoder_gradient_norm = max(max_decoder_gradient_norm, decoder_grad_norm)
                    optimizer.step()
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
        epoch_history.append(epoch_row)
        if run is not None:
            run.log(epoch_row, step=epoch + 1)
    if (not stats or not any(norm > 0 for _, norm, _ in stats)
            or max_decoder_gradient_norm <= 0 or fusion.is_identity_initialized()):
        raise RuntimeError("Causal training did not learn a memory residual")
    if (implementation_sha256() != implementation_hash
            or any(sha256(path) != hashes[f"{key}_sha256"] for key, path in paths.items())):
        raise RuntimeError("A causal training source changed during optimization")

    receipt = {
        **hashes, "lean_source_revision": revision, "implementation_sha256": implementation_hash,
        "training_protocol": TRAINING_PROTOCOL, "fusion_input_mode": "full",
        "objectness_conditioning": "sigmoid_broadcast_v1",
        "decoder_correction": DECODER_CORRECTION,
        "objectness_source": "fgpi",
        "training_initialization_mode": args.initialization_mode,
        "indexed_spatial_rope": True, "training_steps": steps,
        "max_rollout_frames": max_rollout_frames,
        "rollout_seed_frames": rollout_seed_frames,
        "source_groups": sorted(images), "epochs": args.epochs, "seed": args.seed, "lr": args.lr,
        "decoder_lr": args.decoder_lr, "public_still_pairs": args.still_pairs,
        "supervised_present_frames": sum(present for _, _, present in stats),
        "supervised_empty_frames": sum(not present for _, _, present in stats),
        "still_supervised_present": still_supervised_present,
        "still_supervised_empty": still_supervised_empty,
        "max_gradient_norm": max(norm for _, norm, _ in stats),
        "max_decoder_gradient_norm": max_decoder_gradient_norm,
        "learned_memory_residual": not fusion.is_identity_initialized(),
        "last_train_loss": stats[-1][0], "fgpi_memory_writes": len(fgpi_writes),
        "epoch_history": epoch_history,
        "memory_writes_quantized_changed": sum(
            row["changed_elements_after_bf16"] > 0 for row in telemetry),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save({
            **receipt, "format": fusion.CHECKPOINT_FORMAT, "config": asdict(fusion.config),
            "model_state_dict": {k: v.detach().cpu() for k, v in fusion.state_dict().items()},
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
             "last_train_loss": stats[-1][0]},
            (output.name, receipt_path.name, history_path.name),
        )
        run.finish()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image-manifest", "labeled-manifest", "prompt-manifest", "split-file",
                 "fgpi-checkpoint", "still-manifest", "still-split", "backbone", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lean-checkout", type=Path)
    parser.add_argument("--supervised-training-prompts", action="store_true")
    parser.add_argument("--initialization-mode", choices=("mask_reprompt", "direct_prompt"),
                        default="mask_reprompt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=1e-2)
    parser.add_argument("--still-pairs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-base-url", default="https://forge.coreweave.com/api/wandb")
    parser.add_argument("--wandb-entity", default="adenoid-hypertrophy")
    parser.add_argument("--wandb-project", default="multi-scale")
    parser.add_argument("--wandb-name", default=None)
    print(json.dumps(train(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
