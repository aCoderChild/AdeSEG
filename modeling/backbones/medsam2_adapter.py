"""Native MedSAM2 construction and checkpoint verification.

MedSAM2 vendors its own top-level ``sam2`` package.  This adapter checks that
the requested package is the one from ``external/MedSAM2`` before importing it.
"""
import hashlib
from pathlib import Path

from modeling.backbones._external_sam2 import external_sam2

MEDSAM2_LATEST_SHA256 = "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
_AUTHOR_ROOT = (Path(__file__).resolve().parents[2] / "external/MedSAM2").resolve()


def verify_medsam2_latest(checkpoint):
    """Reject missing or different MedSAM2-latest weights before construction."""
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MEDSAM2_LATEST_SHA256:
        raise ValueError(
            "Checkpoint mismatch: expected recorded MedSAM2_latest.pt SHA-256 "
            + MEDSAM2_LATEST_SHA256
        )
    return checkpoint


def _resolve_model_config(model_cfg):
    """Resolve a config name against the author's Hydra config directory."""
    if not isinstance(model_cfg, str) or not model_cfg.strip():
        raise ValueError("MedSAM2 model config must be a non-empty string")
    name = model_cfg.strip().replace("\\", "/")
    if not name.endswith(".yaml"):
        name += ".yaml"
    package_root = _AUTHOR_ROOT / "sam2"
    config_root = package_root / "configs"
    path = Path(name).expanduser()
    if not path.is_absolute():
        name = name.removeprefix("sam2/").removeprefix("configs/")
        path = config_root / name
    config_path = path.resolve()
    if not config_path.is_relative_to(config_root):
        raise ValueError(f"MedSAM2 config must be under {config_root}: {config_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"MedSAM2 model config does not exist: {config_path}")
    return config_path.relative_to(package_root).as_posix()


def build_video_predictor(model_cfg, checkpoint, device="auto", apply_postprocessing=True):
    """Build the vendored MedSAM2 video predictor with the selected config."""
    from modeling.device import resolve_device

    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MedSAM2 checkpoint is not a file: {checkpoint}")
    config = _resolve_model_config(model_cfg)
    with external_sam2(_AUTHOR_ROOT):
        from sam2.build_sam import build_sam2_video_predictor

        model = build_sam2_video_predictor(
            config,
            str(checkpoint),
            device=resolve_device(device),
            apply_postprocessing=apply_postprocessing,
        )
    # The optional C extension changes output behavior across machines.
    model.fill_hole_area = 0
    return model


def build_verified_medsam2_latest(
    checkpoint, *, model_cfg, device="auto", apply_postprocessing=False
):
    """Build MedSAM2 with the explicitly selected, verified Hiera-T config."""
    if not isinstance(model_cfg, str) or not model_cfg.strip():
        raise ValueError("Explicit MedSAM2 Hiera-T configuration is required")
    return build_video_predictor(
        model_cfg,
        verify_medsam2_latest(checkpoint),
        device=device,
        apply_postprocessing=apply_postprocessing,
    )


__all__ = [
    "MEDSAM2_LATEST_SHA256",
    "verify_medsam2_latest",
    "build_verified_medsam2_latest",
    "build_video_predictor",
]
