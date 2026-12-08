"""Budget-preserving, CMSA-inspired early-FPN enrichment of Lean-SAM2 memory.

This is a separately versioned experimental adapter, NOT the historical RMFA
logit refiner. The pretrained encoder runs first; its [B,Cm,Hm,Wm] memory is
then enriched with aligned early FPN features. Output has identical shape,
dtype and spatial coordinates. This module never creates extra bank tokens.

Untrained zero-residual identity is an engineering control, not an efficacy
claim. Eval integration requires a provenance-checked trained checkpoint, or
an explicitly named identity-control session.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


# Implementation used by existing checkpoints with a spatial mask gate.
MASK_GATED_IMPLEMENTATION_SHA256 = '4746fb75ec3878c81f0de6424af0524da860d661e6bbea4e7e762ea5c3fa5a52'
CONTEXT_POOLING_IMPLEMENTATION_SHA256 = '660c9bad7fbd9367e263bf03c62a8da33e13717d0c30cd9ffa8972402a9f6058'


@dataclass(frozen=True)
class MemoryFeatureFusionConfig:
    early_channels: tuple[int, ...] = (32, 64)
    memory_channels: int = 64
    hidden_channels: int = 64
    max_relative_residual: float = 0.25
    # Keep the native memory exactly when Lean-SAM2 marks the object absent.
    # The native encoder still writes its own no-object representation.
    preserve_native_no_object: bool = True

    def __post_init__(self):
        if (
            not isinstance(self.early_channels, tuple)
            or not 1 <= len(self.early_channels) <= 3
            or any(type(v) is not int or v <= 0 for v in self.early_channels)
            or type(self.memory_channels) is not int or self.memory_channels <= 0
            or type(self.hidden_channels) is not int or self.hidden_channels <= 0
            or type(self.max_relative_residual) is not float
            or not 0.0 < self.max_relative_residual <= 1.0
            or type(self.preserve_native_no_object) is not bool
        ):
            raise ValueError('Invalid memory feature fusion configuration')


def implementation_sha256() -> str:
    """Bind the checkpoint to the trainable module and memory routing."""
    own = Path(__file__).resolve()
    inference = own.parent.parent / 'inference'
    h = sha256()
    for path in (own, inference / 'memory_fusion_runtime.py'):
        if not path.is_file():
            raise FileNotFoundError(f'Missing memory fusion implementation: {path}')
        data = path.read_bytes()
        h.update(path.name.encode('utf8') + b'\0' + len(data).to_bytes(8, 'big') + data)
    return h.hexdigest()


class EarlyFeatureMemoryFusion(nn.Module):
    """Learned, region-aware residual into the native 64-channel memory space.

    Unlike CMSA-Net's temporal cross-attention, this is a lightweight
    architectural hypothesis: align earlier SAM2 FPN stages to the already
    mask-conditioned memory output, add a bounded residual, retain native
    positional encodings and let Lean TAMP perform its unchanged pruning.
    """

    CHECKPOINT_FORMAT = 'adeseg_lean_early_memory_fusion_v2'
    # Matched, separately trained attribution controls. Removing an input at
    # inference from a FULL checkpoint is a distribution-shift diagnostic only.
    INPUT_MODES = ('full', 'no_early', 'early0_only', 'early1_only', 'no_mask')

    def __init__(self, config: MemoryFeatureFusionConfig | None = None, *,
                 spatial_mask_gate: bool = True,
                 early_patch_sizes: tuple[int, ...] | None = None):
        super().__init__()
        self.config = config or MemoryFeatureFusionConfig()
        self.spatial_mask_gate = spatial_mask_gate
        self.early_patch_sizes = early_patch_sizes
        c = self.config
        if early_patch_sizes is not None and (
                not isinstance(early_patch_sizes, tuple)
                or len(early_patch_sizes) != len(c.early_channels)
                or any(type(size) is not int or size < 1 for size in early_patch_sizes)):
            raise ValueError('Expected one positive patch size per FPN level')
        self.early_projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, c.hidden_channels, 1, bias=False), nn.GELU())
            for ch in c.early_channels
        ])
        self.memory_projection = nn.Conv2d(c.memory_channels, c.hidden_channels, 1)
        # The predicted mask is an input feature, never a ground-truth input.
        # The final scalar channel is continuous objectness conditioning.
        mixed_channels = (len(c.early_channels) + 1) * c.hidden_channels + 2
        self.mixer = nn.Sequential(
            nn.Conv2d(mixed_channels, c.hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(c.hidden_channels, c.hidden_channels, 3,
                      padding=1, groups=c.hidden_channels),
            nn.GELU(),
        )
        self.output_projection = nn.Conv2d(c.hidden_channels, c.memory_channels, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        if early_patch_sizes is not None:
            for layer, size in zip(self.early_projections, early_patch_sizes):
                if size == 1:
                    continue
                pooled_projection = layer[0]
                patch_projection = nn.Conv2d(
                    pooled_projection.in_channels, c.hidden_channels, size,
                    stride=size, bias=False)
                # Start from average pooling followed by the same channel
                # projection. Training can assign each offset its own weight.
                with torch.no_grad():
                    patch_projection.weight.copy_(pooled_projection.weight / (size * size))
                layer[0] = patch_projection
        self._trained_checkpoint_loaded = False

    def is_identity_initialized(self) -> bool:
        """No trainable residual can leak into a zero-initialized smoke test."""
        return bool(torch.count_nonzero(self.output_projection.weight).item() == 0
                    and torch.count_nonzero(self.output_projection.bias).item() == 0)

    def forward(self, early: Sequence[torch.Tensor], native_memory: torch.Tensor,
                predicted_mask_logits: torch.Tensor,
                object_score_logits: torch.Tensor, *,
                input_mode: str = 'full') -> torch.Tensor:
        if input_mode not in self.INPUT_MODES:
            raise ValueError('Unknown memory-fusion input_mode')
        if input_mode == 'early1_only' and len(self.early_projections) < 2:
            raise ValueError('early1_only requires at least two early FPN levels')
        c = self.config
        if (not isinstance(early, (tuple, list))
                or len(early) != len(self.early_projections)):
            raise ValueError('Expected configured early FPN feature levels')
        if (not isinstance(native_memory, torch.Tensor) or native_memory.ndim != 4
                or native_memory.shape[1] != c.memory_channels
                or native_memory.shape[-2] < 1 or native_memory.shape[-1] < 1
                or not torch.is_floating_point(native_memory)):
            raise ValueError('Invalid native memory geometry')
        batch, _, height, width = native_memory.shape
        if (not isinstance(predicted_mask_logits, torch.Tensor)
                or predicted_mask_logits.ndim != 4
                or predicted_mask_logits.shape[:2] != (batch, 1)
                or not torch.is_floating_point(predicted_mask_logits)):
            raise ValueError('Expected one native predicted-mask logit map per object')
        if (not isinstance(object_score_logits, torch.Tensor)
                or object_score_logits.numel() != batch
                or not torch.is_floating_point(object_score_logits)):
            raise ValueError('Expected native object-presence logit for each object')
        model_device = self.output_projection.weight.device
        if (native_memory.device != model_device
                or predicted_mask_logits.device != model_device
                or object_score_logits.device != model_device):
            raise ValueError('Memory fusion features and parameters must share a device')
        for level, feature in enumerate(early):
            if (not isinstance(feature, torch.Tensor) or feature.ndim != 4
                    or feature.shape[0] != batch
                    or feature.shape[1] != c.early_channels[level]
                    or feature.shape[-2] < height or feature.shape[-1] < width
                    or not torch.is_floating_point(feature)
                    or feature.device != model_device):
                raise ValueError(f'Invalid early FPN level {level} geometry or device')
        all_inputs = [native_memory, predicted_mask_logits, object_score_logits, *early]
        if not all(bool(torch.isfinite(x).all().item()) for x in all_inputs):
            raise ValueError('Non-finite memory-fusion inputs')

        # Cast to the separately learned adapter precision, then restore
        # original memory precision exactly on return (mixed precision safe).
        compute_type = self.output_projection.weight.dtype
        target_hw = (height, width)
        if self.early_patch_sizes is None:
            # Pool in FP32 before adapter casting to match legacy captures.
            projections = [
                layer(F.interpolate(feat.float(), size=target_hw, mode='area')
                      .to(dtype=compute_type))
                for layer, feat in zip(self.early_projections, early)
            ]
        else:
            projections = []
            for layer, feature, size in zip(
                    self.early_projections, early, self.early_patch_sizes):
                if feature.shape[-2:] != (height * size, width * size):
                    raise ValueError('FPN patch projection requires a grid aligned to memory')
                projections.append(layer(feature.to(dtype=compute_type)))
        # Keep the exact channel contract in every control. Input modes are
        # chosen BEFORE training, never silently switched after checkpoint load.
        if input_mode == 'no_early':
            projections = [torch.zeros_like(x) for x in projections]
        elif input_mode == 'early0_only':
            projections = [x if i == 0 else torch.zeros_like(x)
                           for i, x in enumerate(projections)]
        elif input_mode == 'early1_only':
            projections = [x if i == 1 else torch.zeros_like(x)
                           for i, x in enumerate(projections)]
        base = native_memory.to(dtype=compute_type)
        projections.append(self.memory_projection(base))
        mask = torch.sigmoid(predicted_mask_logits.float())
        mask = F.interpolate(mask, size=target_hw, mode='area').to(dtype=compute_type)
        if input_mode == 'no_mask':
            mask = torch.zeros_like(mask)
        presence = torch.sigmoid(object_score_logits.float()).reshape(batch, 1, 1, 1)
        presence = presence.expand(batch, 1, height, width).to(dtype=compute_type)
        signal = self.mixer(torch.cat((*projections, mask, presence), dim=1))
        residual = self.output_projection(signal)

        # Relative bound is per memory entry. This limits amplification and
        # gives a well-defined ablation against output-only mask refinement.
        scale = base.detach().float().std(dim=(1, 2, 3), unbiased=False,
                                          keepdim=True).clamp_min(1e-6)
        residual = (c.max_relative_residual * scale.to(compute_type)) * torch.tanh(residual)
        if self.spatial_mask_gate and input_mode != 'no_mask':
            # Apply the spatial weight after tanh so it also bounds saturated writes.
            residual = residual * mask
        enriched = (base + residual).to(dtype=native_memory.dtype)
        if c.preserve_native_no_object and (not self.spatial_mask_gate or not self.training):
            # Match Lean-SAM2's native no-object convention, which uses a
            # non-positive presence logit before adding its no-object embedding.
            present = object_score_logits.reshape(batch, 1, 1, 1) > 0
            enriched = torch.where(present, enriched, native_memory)
        if enriched.shape != native_memory.shape or not torch.isfinite(enriched).all():
            raise RuntimeError('Memory fusion violated the native geometry/finiteness contract')
        return enriched

    def load_trained_state(self, payload: dict, *, backbone_sha256: str,
                           train_manifest_sha256: str) -> None:
        """Load a source-, model-, dataset- and config-bound trained state.

        The caller must authenticate input checkpoint bytes separately and
        must never read training labels during inference.
        """
        self._trained_checkpoint_loaded = False
        allowed_sources = {implementation_sha256()}
        if self.early_patch_sizes is None:
            if self.spatial_mask_gate:
                allowed_sources.add(MASK_GATED_IMPLEMENTATION_SHA256)
            else:
                allowed_sources.add(CONTEXT_POOLING_IMPLEMENTATION_SHA256)
        if (not isinstance(payload, dict)
                or payload.get('format') != self.CHECKPOINT_FORMAT
                or payload.get('config') != asdict(self.config)
                or payload.get('early_patch_sizes') != self.early_patch_sizes
                or payload.get('spatial_mask_gate', True) is not self.spatial_mask_gate
                or payload.get('implementation_sha256') not in allowed_sources
                or payload.get('backbone_sha256') != backbone_sha256
                or payload.get('train_manifest_sha256') != train_manifest_sha256
                or type(payload.get('training_steps')) is not int
                or payload['training_steps'] <= 0):
            raise ValueError('Memory fusion checkpoint provenance mismatch')
        provided = payload.get('model_state_dict')
        expected = self.state_dict()
        if (not isinstance(provided, dict) or set(provided) != set(expected)
                or any(not isinstance(provided[k], torch.Tensor)
                       or provided[k].shape != expected[k].shape
                       or provided[k].dtype != expected[k].dtype
                       or not torch.is_floating_point(provided[k])
                       or not bool(torch.isfinite(provided[k]).all().item())
                       for k in expected)):
            raise ValueError('Invalid trained memory fusion tensors')
        self.load_state_dict(provided, strict=True)
        if any(not bool(torch.isfinite(v).all().item()) for v in self.state_dict().values()):
            raise ValueError('Loaded memory fusion checkpoint contains nonfinite parameters')
        self._trained_checkpoint_loaded = True


__all__ = ['MemoryFeatureFusionConfig', 'EarlyFeatureMemoryFusion',
           'implementation_sha256']
