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
from modeling.inference.lean_encoder import use_dense_propagation_encoder
from modeling.inference.memory_fusion_runtime import route_memory_feature_fusion
from modeling.inference.temporal_edge_runtime import route_temporal_edge_memory
from datasets.io import load_label_mask
from datasets.video import load_manifest
from modeling.memory.spatial_rope_mps import indexed_spatial_rope_mps
from modeling.memory.meganet import (
    MEGANet, MEGANET_REVISION, implementation_sha256 as meganet_sha256,
)
from modeling.memory.memory_feature_fusion import (
    EarlyFeatureMemoryFusion, MemoryFeatureFusionConfig, implementation_sha256,
)
from modeling.memory.temporal_edge_memory import (
    TemporalEdgeMemory, implementation_sha256 as temporal_edge_sha256,
)
from scripts.run_author_baseline import build_author_predictor, source_identity
from modeling.prompts.manifest import load_frozen_prompts
from modeling.training.split_guard import contains_forbidden_source, reject_forbidden_video_sources, sha256
from modeling.training.wandb_tracking import finalize_tracking, start_wandb


TRAINING_PROTOCOL = "interactive_causal_rollout_context_v13"
TEMPORAL_EDGE_PROTOCOL = "interactive_causal_rollout_temporal_edge_v2"
MEGANET_PROTOCOL = "interactive_causal_rollout_meganet_v1"
FUSION_CONFIG = MemoryFeatureFusionConfig(early_channels=(32, 64, 256))
# The dense Lean-SAM2 FPN has strides 4, 8 and 16. Memory has stride 16.
FUSION_PATCH_SIZES = (4, 2, 1)


def next_frame_loss(logits, objectness, target):
    if logits.ndim != 2 or logits.shape[0] < 2 or not torch.is_floating_point(logits):
        raise RuntimeError("Unexpected emitted mask logits in causal training")
    if objectness.numel() != 1:
        raise RuntimeError("Expected one native object-presence logit")
    mask = None if type(target) is bool else torch.from_numpy(load_label_mask(target, [1]))
    present = target if mask is None else bool(mask.any())
    objectness = objectness.float().reshape(())
    presence_loss = F.binary_cross_entropy_with_logits(
        objectness, objectness.new_tensor(float(present)))
    if mask is None:
        if present:
            return presence_loss, present
        # An absence label specifies every mask pixel. Presence alone does not.
        logits = logits.float()
        mask_loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        return presence_loss + mask_loss, present
    logits = logits[None, None].float()
    target = mask[None, None].to(device=logits.device, dtype=logits.dtype)
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest-exact")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).sum()
    target_count = target.sum()
    dice = 1 - (2 * intersection + 1e-6) / (probability.sum() + target_count + 1e-6)
    return bce + dice * (target_count > 0) + presence_loss, present


def load_presence_targets(path, split):
    """Load audited per-frame presence labels for clips without dense masks."""
    targets = {}
    if path is None:
        return targets
    for line in path.read_text("utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] != split:
            continue
        video, index, present = row["video_id"], row["frame_index"], row["polyp_present"]
        key = (video, index)
        if (not isinstance(video, str) or not video or type(index) is not int
                or index < 0 or type(present) is not bool or key in targets):
            raise ValueError(f"Invalid or duplicate presence target: {key}")
        targets[key] = present
    return targets


def sample_clip(frames, prompt, rng):
    """Keep the seed image and sample two frames after its confirmation."""
    anchor = prompt["frame_index"]
    available = prompt.get("available_frame_index", anchor)
    position = next(i for i, frame in enumerate(frames) if frame.frame_index == anchor)
    confirmed = next(i for i in range(position, len(frames))
                     if frames[i].frame_index == available)
    later = range(confirmed + 1, len(frames))
    if len(later) < 2:
        raise ValueError(f"Need two frames after prompt confirmation in {frames[position].video_id}")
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
    meganet = getattr(args, "meganet", False)
    temporal_edge = getattr(args, "temporal_edge_memory", False)
    native_causal_adapter = meganet or temporal_edge
    if native_causal_adapter and (
            args.learned_patch_projection or args.sample_three_frames
            or args.supervised_training_prompts or args.dev_prompt_manifest is None):
        raise ValueError("Temporal edge memory requires chronological rollouts, "
                         "automatic prompts and a development manifest")
    if meganet:
        adapter_type, protocol, source_digest = (
            MEGANet, MEGANET_PROTOCOL, meganet_sha256)
    elif temporal_edge:
        adapter_type, protocol, source_digest = (
            TemporalEdgeMemory, TEMPORAL_EDGE_PROTOCOL, temporal_edge_sha256)
    else:
        protocol, source_digest = TRAINING_PROTOCOL, implementation_sha256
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
    if args.presence_manifest is not None:
        paths["presence_manifest"] = args.presence_manifest
    if args.sample_three_frames and args.dev_prompt_manifest is None:
        raise ValueError("Three-frame training requires a fixed DEV prompt manifest")
    if args.dense_propagation_encoder:
        paths["propagation_encoder_source"] = (
            Path(__file__).resolve().parents[1] / "inference/lean_encoder.py")
    hashes = {f"{key}_sha256": sha256(path) for key, path in paths.items()}
    implementation_hash = source_digest()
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
    def load_partition(name, expected, prompt_manifest, *, supervised=False):
        images = load_manifest(args.image_manifest, name, require_contiguous=True,
                               require_jpeg=True, require_masks=False)
        labels = load_manifest(args.labeled_manifest, name, require_contiguous=True,
                               require_jpeg=True)
        if set(images) != expected or not labels.keys() <= images.keys():
            raise ValueError(f"{name} manifests disagree with the sealed sequences")
        reject_forbidden_video_sources(images)
        reject_forbidden_video_sources(labels)
        for video, frames in labels.items():
            if [(f.frame_index, f.image_path.resolve()) for f in frames] != [
                    (f.frame_index, f.image_path.resolve()) for f in images[video]]:
                raise ValueError(f"{name} image and label timelines differ for {video}")
        presence = load_presence_targets(args.presence_manifest, name)
        if presence.keys() != {(video, frame.frame_index)
                               for video in images.keys() - labels.keys()
                               for frame in images[video]}:
            raise ValueError(f"{name} presence labels must cover every frame without a dense mask")
        targets = {
            video: [f.mask_path for f in labels[video]] if video in labels
            else [presence[video, f.frame_index] for f in frames]
            for video, frames in images.items()
        }
        prompts = load_frozen_prompts(
            prompt_manifest, {**images, **labels}, supervised_training=supervised)
        if prompts.keys() != images.keys():
            raise ValueError(f"Each {name} sequence requires a frozen prompt")
        return images, targets, prompts

    images, labels, prompts = load_partition(
        "train", train_videos, args.prompt_manifest, supervised=args.supervised_training_prompts)
    if args.dev_prompt_manifest is not None:
        dev_images, dev_labels, dev_prompts = load_partition(
            "dev", dev_videos, args.dev_prompt_manifest)

    torch.manual_seed(args.seed)
    repo, revision = source_identity("lean", args.lean_checkout)
    predictor = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=args.backbone.resolve(), device=device),
        repo).eval().requires_grad_(False)
    early_patch_sizes = (None if native_causal_adapter else
                         FUSION_PATCH_SIZES if args.learned_patch_projection else None)
    fusion = (adapter_type() if native_causal_adapter else EarlyFeatureMemoryFusion(
        FUSION_CONFIG, spatial_mask_gate=False, early_patch_sizes=early_patch_sizes,
    )).to(device).train()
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
                "early_patch_sizes": early_patch_sizes,
                "temporal_edge_memory": temporal_edge,
                "meganet": meganet,
                "spatial_mask_gate": False,
                "indexed_spatial_rope": True,
                "backbone": str(args.backbone),
                "sample_three_frames": args.sample_three_frames,
                "dense_propagation_encoder": args.dense_propagation_encoder,
                "native_presence_loss": True,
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
            if args.dense_propagation_encoder:
                stack.enter_context(use_dense_propagation_encoder(model))
            if temporal_edge:
                stack.enter_context(route_temporal_edge_memory(model, fusion, training=True))
            elif meganet:
                stack.enter_context(route_memory_feature_fusion(
                    model, fusion, training=True,
                    telemetry=telemetry if fusion.training else None))
            else:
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
                             frozen_prompt=dict(prompt, frame_index=0, available_frame_index=0))
            session.step(replace(frames[indices[1]], frame_index=1))
            emitted = session.step(replace(frames[indices[2]], frame_index=2))["logits"]
            return next_frame_loss(emitted, session.current_objectness_logit(), targets[indices[2]])

    def advance_to_supervision(session, frames, prompt):
        anchor = prompt["frame_index"]
        available = prompt.get("available_frame_index", anchor)
        # Replay the frozen anchor and intervening images in order, with no
        # supervision before confirmation, as in evaluation.
        with torch.no_grad():
            for i, frame in enumerate(frames):
                session.step(frame, frozen_prompt=(
                    dict(prompt, available_frame_index=anchor) if frame.frame_index == anchor else None))
                if frame.frame_index == available:
                    return i + 1
        raise RuntimeError("Prompt availability is outside the rollout")

    def backward(loss):
        if not bool(loss.isfinite()):
            raise FloatingPointError("Future-frame loss is nonfinite")
        if not loss.requires_grad:
            raise RuntimeError("The adapter received no segmentation gradient")
        loss.backward()

    def optimizer_step():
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
                indices = sample_clip(frames, prompt, rng)
                optimizer.zero_grad(set_to_none=True)
                loss, present = run_clip(frames, targets, prompt, indices, training=True)
                backward(loss)
                norm = optimizer_step()
                stats.append((float(loss.detach()), norm, present))
                sampled_frames.append({"epoch": epoch + 1, "video": video,
                                       "frames": [frames[i].frame_index for i in indices]})
                steps += 1
                rollout_seed_frames += 1
                max_rollout_frames = 3
                print(f"epoch={epoch + 1} video={video} optimizer_steps={steps}", flush=True)
                continue
            with InteractiveLeanVideoSession(
                lambda: predictor, gradient_mode=True,
                initialization_mode=args.initialization_mode, propagation_context=routing,
            ) as session:
                start = advance_to_supervision(session, frames, prompt)
                while start + 1 < len(frames):
                    stop = min(start + 4, len(frames))
                    if len(frames) - stop == 1:
                        stop += 1
                    max_rollout_frames = max(max_rollout_frames, stop - start)
                    optimizer.zero_grad(set_to_none=True)
                    if temporal_edge:
                        with torch.no_grad():
                            session.step(frames[start])
                    else:
                        session.step(frames[start])
                    rollout_seed_frames += 1
                    rollout_losses = []
                    rollout_presence = []
                    has_gradient = False
                    for index in range(start + 1, stop):
                        target = targets[index]
                        # A presence-only positive has no mask supervision, and
                        # the native presence head does not read the decoder skips.
                        with torch.set_grad_enabled(not (temporal_edge and target is True)):
                            emitted = session.step(frames[index])["logits"]
                        loss, present = next_frame_loss(
                            emitted, session.current_objectness_logit(), target)
                        if not bool(loss.isfinite()):
                            raise FloatingPointError("Future-frame loss is nonfinite")
                        if temporal_edge:
                            # The adapter refines the current decode. Keep its
                            # writes for later frames without retaining their graphs.
                            if target is not True:
                                backward(loss / (stop - start - 1))
                                has_gradient = True
                            session.detach_memory()
                            loss = loss.detach()
                        rollout_losses.append(loss)
                        rollout_presence.append(present)
                    start = stop
                    if not temporal_edge:
                        backward(torch.stack(rollout_losses).mean())
                        session.detach_memory()
                    if not temporal_edge or has_gradient:
                        norm = optimizer_step()
                        steps += 1
                    else:
                        norm = 0.0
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
        if args.dev_prompt_manifest is not None:
            dev_losses = []
            dev_rng = random.Random(args.seed)
            fusion.eval()
            with torch.no_grad():
                for video in sorted(dev_images):
                    frames, prompt = dev_images[video], dev_prompts[video]
                    if args.sample_three_frames:
                        indices = sample_clip(frames, prompt, dev_rng)
                        loss, _ = run_clip(frames, dev_labels[video], prompt, indices, training=False)
                        dev_losses.append(float(loss))
                        continue
                    losses = []
                    with InteractiveLeanVideoSession(
                        lambda: predictor, initialization_mode=args.initialization_mode,
                        propagation_context=routing,
                    ) as session:
                        start = advance_to_supervision(session, frames, prompt)
                        for index in range(start, len(frames)):
                            emitted = session.step(frames[index])["logits"]
                            if index == start:
                                continue
                            loss, _ = next_frame_loss(
                                emitted, session.current_objectness_logit(), dev_labels[video][index])
                            losses.append(float(loss))
                    if losses:
                        dev_losses.append(sum(losses) / len(losses))
            if not dev_losses or not all(float("-inf") < loss < float("inf") for loss in dev_losses):
                raise FloatingPointError("DEV rollout loss is missing or nonfinite")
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
    if (source_digest() != implementation_hash
            or any(sha256(path) != hashes[f"{key}_sha256"] for key, path in paths.items())):
        raise RuntimeError("A causal training source changed during optimization")

    receipt = {
        **hashes, "lean_source_revision": revision, "implementation_sha256": implementation_hash,
        "training_protocol": protocol,
        **({"meganet_source_revision": MEGANET_REVISION} if meganet else {}),
        **({"gradient_scope": "current_frame"} if temporal_edge else {}),
        "fusion_input_mode": "full",
        "spatial_mask_gate": False,
        "early_patch_sizes": early_patch_sizes,
        "objectness_conditioning": (
            "none" if native_causal_adapter else "sigmoid_broadcast_v1"
        ),
        "objectness_source": "native_lean_sam2",
        "training_initialization_mode": args.initialization_mode,
        "training_propagation_image_encoder": (
            "dense_hiera" if args.dense_propagation_encoder else "native_lean"),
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
        "checkpoint_selection": "dev_rollout_loss" if args.dev_prompt_manifest else "train_rollout_loss",
        "best_selection_loss": best_selection,
        "sampled_frames": sampled_frames,
        "epoch_history": epoch_history,
    }
    if not temporal_edge:
        receipt["memory_writes_quantized_changed"] = sum(
            row["changed_elements_after_bf16"] > 0 for row in telemetry)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save({
            **receipt, "format": fusion.CHECKPOINT_FORMAT,
            "config": asdict(fusion.config),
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
    parser.add_argument("--presence-manifest", type=Path)
    parser.add_argument("--dense-propagation-encoder", action="store_true")
    parser.add_argument("--learned-patch-projection", action="store_true")
    edge_adapter = parser.add_mutually_exclusive_group()
    edge_adapter.add_argument("--temporal-edge-memory", action="store_true")
    edge_adapter.add_argument("--meganet", action="store_true")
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
