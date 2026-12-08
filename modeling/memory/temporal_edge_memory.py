"""Keep shallow detail from the previous frame for the native SAM decoder."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def implementation_sha256():
    source = Path(__file__)
    runtime = source.parent.parent / "inference" / "temporal_edge_runtime.py"
    digest = sha256(source.read_bytes())
    digest.update(runtime.read_bytes())
    return digest.hexdigest()


def high_pass(features):
    return features - F.avg_pool2d(features, 3, stride=1, padding=1, count_include_pad=False)


class TemporalEdgeMemory(nn.Module):
    """Align prior FPN detail coarsely and refine the stride-4 decoder skip."""

    CHECKPOINT_FORMAT = "adeseg_temporal_edge_memory_v1"

    def __init__(self):
        super().__init__()
        self.shallow = nn.Conv2d(32, 8, 1, bias=False)
        self.middle = nn.Conv2d(64, 8, 1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(43, 16, 1),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.GELU(),
        )
        self.output_projection = nn.Conv2d(16, 32, 1, bias=False)
        nn.init.zeros_(self.output_projection.weight)
        self._trained_checkpoint_loaded = False

    def is_identity_initialized(self):
        return not bool(torch.count_nonzero(self.output_projection.weight))

    @staticmethod
    def _alignment(current, previous, size):
        # Match on stride 32. Interpolating a displacement field preserves
        # subcell offsets when sampling the stride-4 and stride-8 values.
        current = F.avg_pool2d(current.float(), 2)
        previous = F.avg_pool2d(previous.float(), 2)
        h, w = current.shape[-2:]
        query = F.normalize(current.flatten(2).transpose(1, 2), dim=-1)
        key = F.normalize(previous.flatten(2), dim=1)
        confidence, match = (query @ key).max(dim=-1)
        index = torch.arange(h * w, device=current.device)
        dx = (match % w - index % w) * (2.0 / w)
        dy = (match // w - index // w) * (2.0 / h)
        displacement = torch.stack((dx, dy), dim=1).reshape(-1, 2, h, w)
        displacement = F.interpolate(displacement, size, mode="bilinear", align_corners=False)
        y = (torch.arange(size[0], device=current.device) + 0.5) * (2.0 / size[0]) - 1
        x = (torch.arange(size[1], device=current.device) + 0.5) * (2.0 / size[1]) - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1) + displacement.permute(0, 2, 3, 1)
        confidence = F.interpolate(confidence.reshape(-1, 1, h, w), size,
                                   mode="bilinear", align_corners=False)
        return grid, confidence

    def forward(self, current, current_key, previous):
        previous_shallow, previous_middle, previous_key, previous_mask = previous
        shallow, middle = current
        size = shallow.shape[-2:]
        grid, confidence = self._alignment(current_key, previous_key, size)

        def warp(feature):
            return F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros",
                                 align_corners=False)

        detail = self.shallow(shallow.float())
        context = F.interpolate(self.middle(middle.float()), size, mode="bilinear",
                                align_corners=False)
        past_detail = warp(self.shallow(previous_shallow.float()))
        past_context = warp(self.middle(previous_middle.float()))
        mask = warp(previous_mask.float())
        cues = torch.cat((detail, context, past_detail, past_context, high_pass(detail),
                          mask, high_pass(mask), confidence), dim=1)
        residual = self.output_projection(self.fuse(cues))
        return shallow + residual.to(shallow.dtype)
