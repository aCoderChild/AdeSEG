"""Native-memory MEGANet adapter.

The upstream MEGANet EGA block is reused at Lean-SAM2's memory-write
boundary. Current-frame FPN levels are projected to the native memory grid,
fused into a multiscale edge cue, and passed through EGA with the native
mask-conditioned memory as its feature stream. Only a bounded residual is
written back; Lean-SAM2 retains ownership of memory positions, attention,
token pruning, and object pointers.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F


MEGANET_REVISION = "8ae378def060071c3bca5a3f85f22f58dd26559e"
MODULES_SHA256 = "d5b9a53bb748da66225fcd005da322fe0d2e9421cfd241d7f49f194c2ddef7c4"
MODULES = Path(__file__).resolve().parents[2] / "external/MEGANet/MEGANet-ResNet/lib/modules.py"


@dataclass(frozen=True)
class MEGANetConfig:
    """Fixed channel contract for the pinned Lean-SAM2 FPN."""

    early_channels: tuple[int, ...] = (32, 64, 256)
    memory_channels: int = 64
    max_relative_residual: float = 0.25
    preserve_native_no_object: bool = True

    def __post_init__(self):
        if (not isinstance(self.early_channels, tuple)
                or len(self.early_channels) != 3
                or any(type(x) is not int or x <= 0 for x in self.early_channels)
                or type(self.memory_channels) is not int or self.memory_channels <= 0
                or type(self.max_relative_residual) is not float
                or not 0.0 < self.max_relative_residual <= 1.0
                or type(self.preserve_native_no_object) is not bool):
            raise ValueError("Invalid MEGANet native-memory configuration")


def _upstream_source() -> bytes:
    source = MODULES.read_bytes() if MODULES.is_file() else b""
    if sha256(source).hexdigest() != MODULES_SHA256:
        raise ValueError(
            f"MEGANet EGA requires modules.py from {MEGANET_REVISION} at {MODULES}")
    return source


def _load_edge_guided_attention():
    """Load EGA without importing the upstream repository as a package."""
    module = ModuleType("adeseg_upstream_meganet_modules")
    exec(compile(_upstream_source(), str(MODULES), "exec"), vars(module))
    gauss_kernel, conv_gauss = module.gauss_kernel, module.conv_gauss
    module.gauss_kernel = lambda channels: gauss_kernel(channels, cuda=False)
    module.conv_gauss = lambda image, kernel: conv_gauss(image, kernel.to(image))
    return module.EGA


def implementation_sha256() -> str:
    """Hash the adapter, upstream EGA, and native-memory router."""
    router = Path(__file__).resolve().parents[1] / "inference" / "memory_fusion_runtime.py"
    digest = sha256(Path(__file__).read_bytes())
    digest.update(_upstream_source())
    digest.update(router.read_bytes())
    return digest.hexdigest()


class MEGANet(nn.Module):
    """Reuse MEGANet EGA to enrich one native Lean-SAM2 memory entry."""

    CHECKPOINT_FORMAT = "adeseg_meganet_native_memory_v2"
    INPUT_MODES = ("full",)

    def __init__(self, config: MEGANetConfig | None = None):
        super().__init__()
        self.config = config or MEGANetConfig()
        c = self.config
        self.level_projections = nn.ModuleList([
            nn.Conv2d(ch, c.memory_channels, 1, bias=False)
            for ch in c.early_channels
        ])
        self.multiscale_fusion = nn.Sequential(
            nn.Conv2d(c.memory_channels * len(c.early_channels), c.memory_channels, 1,
                      bias=False),
            nn.GELU(),
        )
        # This is the upstream MEGANet EGA block, used without a rewrite.
        self.edge_attention = _load_edge_guided_attention()(c.memory_channels)
        self.output_projection = nn.Conv2d(c.memory_channels, c.memory_channels, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self._trained_checkpoint_loaded = False

    def is_identity_initialized(self) -> bool:
        return bool(torch.count_nonzero(self.output_projection.weight).item() == 0
                    and torch.count_nonzero(self.output_projection.bias).item() == 0)

    def forward(self, early, native_memory, predicted_mask_logits,
                object_score_logits, *, input_mode: str = "full") -> torch.Tensor:
        if input_mode != "full":
            raise ValueError("MEGANet native-memory adapter has only the full input mode")
        c = self.config
        if (not isinstance(early, (tuple, list)) or len(early) != len(c.early_channels)
                or not isinstance(native_memory, torch.Tensor)
                or native_memory.ndim != 4
                or native_memory.shape[1] != c.memory_channels
                or not torch.is_floating_point(native_memory)):
            raise ValueError("Invalid MEGANet native-memory inputs")
        batch, _, height, width = native_memory.shape
        if (not isinstance(predicted_mask_logits, torch.Tensor)
                or predicted_mask_logits.shape[:2] != (batch, 1)
                or predicted_mask_logits.ndim != 4
                or not torch.is_floating_point(predicted_mask_logits)
                or not isinstance(object_score_logits, torch.Tensor)
                or object_score_logits.numel() != batch
                or not torch.is_floating_point(object_score_logits)):
            raise ValueError("Invalid native mask or objectness conditioning")
        device = self.output_projection.weight.device
        if any(x.device != device for x in
               (native_memory, predicted_mask_logits, object_score_logits)):
            raise ValueError("MEGANet inputs and parameters must share a device")
        if any((not isinstance(x, torch.Tensor) or x.ndim != 4
                or x.shape[0] != batch or x.shape[1] != ch
                or x.shape[-2] < height or x.shape[-1] < width
                or not torch.is_floating_point(x) or x.device != device)
               for x, ch in zip(early, c.early_channels)):
            raise ValueError("Invalid multiscale FPN levels")
        tensors = [native_memory, predicted_mask_logits, object_score_logits, *early]
        if not all(bool(torch.isfinite(x).all().item()) for x in tensors):
            raise ValueError("Non-finite MEGANet input")

        dtype = self.output_projection.weight.dtype
        projected = []
        for level, projection in zip(early, self.level_projections):
            level = F.interpolate(level.float(), size=(height, width), mode="area")
            projected.append(projection(level.to(dtype=dtype)))
        multiscale = self.multiscale_fusion(torch.cat(projected, dim=1))
        edge = multiscale - F.avg_pool2d(
            multiscale, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        base = native_memory.to(dtype=dtype)
        # Lean-SAM2's ``pred_masks_high_res`` is decoder-resolution output,
        # while EGA applies the mask elementwise to the native memory grid.
        # Align the conditioning mask here; the native memory tensor itself is
        # never resized or replaced.
        mask_logits = F.interpolate(
            predicted_mask_logits.float(), size=(height, width),
            mode="bilinear", align_corners=False,
        )
        # Upstream EGA uses a 5x5 reflection filter.  Very small native grids
        # (for example in unit tests or low-resolution inputs) cannot satisfy
        # that padding rule, so enlarge only the temporary EGA workspace and
        # crop its residual back to the native grid afterward.
        work_height, work_width = max(height, 3), max(width, 3)
        if (work_height, work_width) != (height, width):
            padding = (0, work_width - width, 0, work_height - height)
            ega_base = F.pad(base, padding, mode="replicate")
            ega_edge = F.pad(edge, padding, mode="replicate")
            ega_mask = F.pad(mask_logits, padding, mode="replicate")
        else:
            ega_base, ega_edge, ega_mask = base, edge, mask_logits
        refined = self.edge_attention(ega_edge, ega_base, ega_mask)
        residual = self.output_projection(refined - ega_base)
        residual = residual[..., :height, :width]
        scale = base.detach().float().std(dim=(1, 2, 3), unbiased=False,
                                          keepdim=True).clamp_min(1e-6)
        residual = c.max_relative_residual * scale.to(dtype) * torch.tanh(residual)
        enriched = (base + residual).to(dtype=native_memory.dtype)
        if c.preserve_native_no_object:
            present = object_score_logits.reshape(batch, 1, 1, 1) > 0
            enriched = torch.where(present, enriched, native_memory)
        if enriched.shape != native_memory.shape or not bool(torch.isfinite(enriched).all()):
            raise RuntimeError("MEGANet changed native memory geometry or finiteness")
        return enriched


__all__ = ["MEGANet", "MEGANetConfig", "MEGANET_REVISION", "implementation_sha256"]
