"""Construct the pinned Lean-SAM2 Hiera-B+ predictor from the author checkout."""
from pathlib import Path
import subprocess

from modeling.backbones._external_sam2 import external_sam2
from modeling.memory.spatial_rope import indexed_spatial_rope
from modeling.memory.spatial_rope_mps import indexed_spatial_rope_mps
from modeling.memory.mps_pointer_position import blocking_mps_pointer_position

LEAN_AUTHOR_REVISION = "8d1cf2618519d291905d22fe859b8302476d7f50"
LEAN_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"


def verify_lean_sam2_repository(repository=None):
    """Return the pinned, clean Lean-SAM2 checkout used by the adapter."""
    root = Path(__file__).resolve().parents[2]
    repo = Path(repository) if repository is not None else root / "external/Lean-SAM2"
    repo = repo.expanduser().resolve(strict=True)
    if not (repo / ".git").exists():
        raise ValueError(f"Lean-SAM2 repository is not a Git checkout: {repo}")
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LEAN_AUTHOR_REVISION:
        raise ValueError(
            f"Lean-SAM2 revision mismatch: expected {LEAN_AUTHOR_REVISION}, got {revision}"
        )
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty:
        raise ValueError("Lean-SAM2 checkout has tracked modifications")
    required = (repo / "tools/lvos/runner.py", repo / "tools/lvos_inference.py")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"Lean-SAM2 checkout is incomplete: {missing}")
    return repo


def build_lean_sam2_predictor(args, repository=None):
    """Verify the checkout and use the author's official aligned entry point."""
    if getattr(args, "method", None) != "lean":
        raise ValueError("Expected method 'lean' for the Lean-SAM2 predictor")
    repo = verify_lean_sam2_repository(repository)
    import torch
    from modeling.device import resolve_device

    checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
    config = repo / "sam2" / LEAN_MODEL_CONFIG
    bypass = repo / "checkpoints" / "bypass_bottleneck_base.pth"
    runtime_config = repo / "configs/runtime/lvos.yaml"
    lean_config = repo / "configs/lean_sam2/lean_sam2.yaml"
    for path in (checkpoint, config, bypass, runtime_config, lean_config):
        if not path.is_file():
            raise FileNotFoundError(f"Lean-SAM2 asset is missing or is not a file: {path}")

    device = resolve_device(args.device)
    with external_sam2(repo, tools=True):
        from lvos.runner import parse_args, resolve_mode_config
        from lvos_inference import build_predictor_official_aligned

        torch.manual_seed(20261021)
        runtime = parse_args(
            [
                "--config", str(config),
                "--checkpoint", str(checkpoint),
                "--config_file", str(runtime_config),
                "--config_file", str(lean_config),
                "--bypass_ckpt", str(bypass),
                "--device", device,
                "--force_fp32",
            ]
        )
        model, _, bypass_info = build_predictor_official_aligned(
            runtime,
            resolve_mode_config(runtime),
            per_obj_png_file=False,
            apply_postprocessing=False,
            require_full_lean=True,
        )
    if not bypass_info:
        raise RuntimeError("Lean-SAM2 bypass was not loaded")
    model.eval().requires_grad_(False)
    if any(module.training for module in model.modules()):
        raise RuntimeError("Lean-SAM2 model left in training mode")
    return model


__all__ = [
    "LEAN_AUTHOR_REVISION",
    "verify_lean_sam2_repository",
    "build_lean_sam2_predictor",
    "indexed_spatial_rope",
    "indexed_spatial_rope_mps",
    "blocking_mps_pointer_position",
]
