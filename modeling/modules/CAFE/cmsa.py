"""CAFE's Lean-SAM2 adapter around the published CMSA-Net reader."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CMSA_PROJECT_ROOT = REPOSITORY_ROOT / "external/CMSA-Net/cmsa_project"
CMSA_SOURCE = CMSA_PROJECT_ROOT / "lib/model_arch/cmsa_net.py"
CMSA_CLASS = "X2RoleMultiScaleTemporalCrossAttn_AnchorsCausalVarT"
CMSA_PAPER_DIM = 32
CMSA_PAPER_NUM_HEADS = 4
CMSA_PAPER_FFN_RATIO = 4.0
CMSA_PAPER_NUM_REFS = 2
CMSA_PAPER_ATTN_DROPOUT = 0.0
CMSA_PAPER_PROJ_DROPOUT = 0.0
CMSA_PAPER_FFN_DROPOUT = 0.0
ADAPTER_FORMAT = "adeseg_lean_cmsa_adapter_v10"
CAFE_HISTORY_POLICY = "conditioned_and_latest"
CAFE_DEFAULT_UPDATE_SCALE = 1.0


def implementation_sha256() -> str:
    """Hash the local files that define the CAFE runtime contract."""
    files = (
        REPOSITORY_ROOT / "modeling/modules/CAFE/cmsa.py",
        REPOSITORY_ROOT / "modeling/modules/CAFE/memory_update.py",
    )
    digest = sha256()
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        name = path.relative_to(REPOSITORY_ROOT).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _load_class(source_path: Path, class_name: str, *, all_classes=False):
    """Load only the small upstream class definition without importing its app."""
    tree = ast.parse(source_path.read_text("utf8"), filename=str(source_path))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if not all_classes:
        nodes = [node for node in nodes if node.name == class_name]
    if not nodes:
        raise ImportError(f"{class_name} was not found in {source_path}")
    namespace = {"torch": torch, "nn": nn, "F": F}
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(source_path), "exec")
    exec(code, namespace)
    return namespace[class_name]


CMSAReader = _load_class(CMSA_SOURCE, CMSA_CLASS)
class LeanCMSAReader(nn.Module):
    """Use the pretrained CMSA reader to produce Lean-SAM2's x2 level."""

    def __init__(self, channels=(32, 64, 256), common_channels=CMSA_PAPER_DIM,
                 num_refs=CMSA_PAPER_NUM_REFS, max_history=2, attention_grid=16,
                 update_scale=CAFE_DEFAULT_UPDATE_SCALE):
        super().__init__()
        if len(channels) != 3 or common_channels <= 0:
            raise ValueError(
                "channels must contain three levels and common_channels must be positive"
            )
        if num_refs < 1 or max_history < num_refs or attention_grid < 1:
            raise ValueError("invalid CMSA history or attention-grid configuration")
        self.channels = tuple(channels)
        self.common_channels = int(common_channels)
        self.max_history = int(max_history)
        self.attention_grid = int(attention_grid)
        self.update_scale = self._validate_update_scale(update_scale)
        self.to_common = nn.ModuleList([
            nn.Conv2d(channels_in, self.common_channels, 1, bias=False)
            for channels_in in self.channels
        ])
        self.x2_projection = nn.Conv2d(
            self.common_channels, self.channels[2], 1, bias=False
        )
        # Normalize the multiscale CMSA update before projecting it into the
        # frozen Lean-SAM2 x2 feature space.  This has no trainable state and
        # preserves the spatial and channel structure of the update.
        self.update_norm = nn.GroupNorm(
            num_groups=1, num_channels=self.common_channels, affine=False
        )
        # Start as an exact identity on x2.  The CMSA branch is an additive
        # update, so a random projection can corrupt the frozen Lean-SAM2
        # features before the downstream adapter has learned its scale.
        nn.init.zeros_(self.x2_projection.weight)
        self.reader = CMSAReader(
            dim=self.common_channels,
            num_heads=CMSA_PAPER_NUM_HEADS,
            ffn_ratio=CMSA_PAPER_FFN_RATIO,
            attn_dropout=CMSA_PAPER_ATTN_DROPOUT,
            proj_dropout=CMSA_PAPER_PROJ_DROPOUT,
            ffn_dropout=CMSA_PAPER_FFN_DROPOUT,
            num_refs=num_refs,
        )
        self._last_diagnostics = None
        self._last_residual_penalty = None

    @property
    def adapter_parameters(self):
        return (
            tuple(self.to_common.parameters())
            + tuple(self.x2_projection.parameters())
        )

    @property
    def attention_parameters(self):
        return tuple(self.reader.parameters())

    def train(self, mode=True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.attention_parameters):
            self.reader.eval()
        return self

    def freeze_attention(self):
        for parameter in self.attention_parameters:
            parameter.requires_grad_(False)
        self.reader.eval()
        return self

    def unfreeze_attention(self):
        for parameter in self.attention_parameters:
            parameter.requires_grad_(True)
        self.reader.train(self.training)
        return self

    def trainable_adapter_parameters(self):
        return tuple(p for p in self.adapter_parameters if p.requires_grad)

    def diagnostics(self):
        return {} if self._last_diagnostics is None else dict(self._last_diagnostics)

    def residual_preservation_loss(self):
        """Penalize a large CAFE residual relative to native x2 features.

        The denominator is detached so this regularizer constrains the learned
        enrichment without creating a second gradient path through Lean-SAM2.
        """
        if self._last_residual_penalty is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self._last_residual_penalty

    # save checkpoint
    def checkpoint_payload(self, *, backbone_sha256=None,
                           training_manifest_sha256=None):
        return {
            "format": ADAPTER_FORMAT,
            "state_dict": {key: value.detach().cpu() for key, value in self.state_dict().items()},
            "channels": list(self.channels),
            "common_channels": self.common_channels,
            "max_history": self.max_history,
            "history_policy": CAFE_HISTORY_POLICY,
            "attention_grid": self.attention_grid,
            "update_level": "x2",
            "fusion": "native_x2_additive",
            "adapter_initialization": "zero_x2_projection",
            "update_normalization": "groupnorm_pre_x2_projection",
            "num_refs": self.reader.R,
            "cmsa_dim": self.reader.dim,
            "cmsa_num_heads": self.reader.num_heads,
            "cmsa_num_refs": self.reader.R,
            "cmsa_ffn_ratio": CMSA_PAPER_FFN_RATIO,
            "cmsa_attn_dropout": CMSA_PAPER_ATTN_DROPOUT,
            "cmsa_proj_dropout": CMSA_PAPER_PROJ_DROPOUT,
            "cmsa_ffn_dropout": CMSA_PAPER_FFN_DROPOUT,
            "update_scale": self.update_scale,
            "cmsa_source": str(CMSA_SOURCE),
            "cmsa_source_sha256": sha256(CMSA_SOURCE.read_bytes()).hexdigest(),
            "backbone_sha256": backbone_sha256,
            "training_manifest_sha256": training_manifest_sha256,
            "cmsa_implementation_sha256": implementation_sha256(),
        }

    def save_checkpoint(self, path, *, backbone_sha256=None,
                        training_manifest_sha256=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_payload(
            backbone_sha256=backbone_sha256,
            training_manifest_sha256=training_manifest_sha256,
        ), path)

    def load_adapter_checkpoint(self, path, *, expected_backbone_sha256=None,
                                expected_training_manifest_sha256=None,
                                expected_implementation_sha256=None,
                                strict=True):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("format"), str)
            and payload["format"].startswith("adeseg_lean_cmsa_adapter_")
            and payload["format"] != ADAPTER_FORMAT
        ):
            raise ValueError(
                "This CAFE adapter checkpoint uses the previous fusion contract; "
                "retrain the adapter with the current implementation"
            )
        self._validate_adapter_payload(
            payload, expected_backbone_sha256, expected_training_manifest_sha256,
            expected_implementation_sha256,
            strict=strict,
        )
        state = payload["state_dict"]
        self.load_state_dict(state, strict=strict)
        self.update_scale = self._payload_update_scale(payload)
        return "lean_cmsa_adapter"

    def load_adapter_checkpoint_for_finetune(
        self,
        path,
        *,
        expected_backbone_sha256=None,
        expected_training_manifest_sha256=None,
        strict=True,
    ):
        """Load compatible adapter weights before finetuning the current runtime.

        Runtime bookkeeping changes can make an older adapter implementation
        hash stale while leaving its tensor contract intact.  This explicit
        finetuning path still validates the CMSA source, backbone, manifest,
        architecture, and state shapes.  Normal inference loading remains
        strict about the implementation hash.
        """
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        self._validate_adapter_payload(
            payload,
            expected_backbone_sha256,
            expected_training_manifest_sha256,
            expected_implementation=None,
            strict=strict,
            check_implementation=False,
            allow_legacy_format=True,
            allow_legacy_history_policy=True,
        )
        state = payload["state_dict"]
        adapter_names = {
            name
            for name, parameter in self.named_parameters()
            if any(parameter is adapter for adapter in self.adapter_parameters)
        }
        for name in adapter_names:
            self.get_parameter(name).data.copy_(state[name].to(self.get_parameter(name)))
        self.update_scale = self._payload_update_scale(payload)
        return "lean_cmsa_adapter_finetune"

    @staticmethod
    def _validate_update_scale(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("CMSA update_scale must be a finite non-negative number")
        value = float(value)
        if not torch.isfinite(torch.tensor(value)) or value < 0:
            raise ValueError("CMSA update_scale must be a finite non-negative number")
        return value

    @classmethod
    def _payload_update_scale(cls, payload):
        # Older adapter checkpoints created before scale metadata use the
        # training default. Keep them usable through explicit finetuning.
        return cls._validate_update_scale(
            payload.get("update_scale", CAFE_DEFAULT_UPDATE_SCALE)
        )

    def _validate_adapter_payload(self, payload, expected_backbone,
                                  expected_manifest, expected_implementation,
                                  *, strict=True, check_implementation=True,
                                  allow_legacy_format=False,
                                  allow_legacy_history_policy=False):
        valid_format = (
            isinstance(payload, dict)
            and (
                payload.get("format") == ADAPTER_FORMAT
                or (
                    allow_legacy_format
                    and isinstance(payload.get("format"), str)
                    and payload["format"].startswith("adeseg_lean_cmsa_adapter_")
                )
            )
        )
        if not valid_format:
            raise ValueError("Expected an AdeSEG CMSA adapter checkpoint")
        if payload.get("cmsa_source_sha256") != sha256(CMSA_SOURCE.read_bytes()).hexdigest():
            raise ValueError("CMSA source hash mismatch")
        current_implementation = implementation_sha256()
        if (
            check_implementation
            and payload.get("cmsa_implementation_sha256") != current_implementation
        ):
            raise ValueError("CMSA adapter implementation hash mismatch")
        checks = (
            ("backbone_sha256", expected_backbone, payload.get("backbone_sha256"), "backbone"),
            ("training_manifest_sha256", expected_manifest,
             payload.get("training_manifest_sha256"), "training"),
        )
        if check_implementation:
            checks += (
                ("cmsa_implementation_sha256", expected_implementation,
                 payload.get("cmsa_implementation_sha256"), "implementation"),
            )
        for key, expected, actual, label in checks:
            if key not in payload:
                raise ValueError(f"CMSA adapter lacks {key} provenance")
            if expected is not None and actual != expected:
                raise ValueError(f"CMSA adapter {label} provenance mismatch")
        for key, expected in (
            ("max_history", self.max_history),
            ("attention_grid", self.attention_grid),
            ("common_channels", self.common_channels),
            ("num_refs", self.reader.R),
            ("cmsa_dim", self.reader.dim),
            ("cmsa_num_heads", self.reader.num_heads),
            ("cmsa_num_refs", self.reader.R),
            ("cmsa_ffn_ratio", CMSA_PAPER_FFN_RATIO),
            ("cmsa_attn_dropout", CMSA_PAPER_ATTN_DROPOUT),
            ("cmsa_proj_dropout", CMSA_PAPER_PROJ_DROPOUT),
            ("cmsa_ffn_dropout", CMSA_PAPER_FFN_DROPOUT),
        ):
            if key not in payload or payload[key] != expected:
                raise ValueError(f"CMSA adapter {key} does not match the reader")
        if (
            payload.get("history_policy") != CAFE_HISTORY_POLICY
            and not allow_legacy_history_policy
        ):
            raise ValueError("CMSA adapter history policy does not match the reader")
        if "channels" not in payload or payload["channels"] != list(self.channels):
            raise ValueError("CMSA adapter channels do not match the reader")
        if payload.get("update_level") != "x2":
            raise ValueError("CMSA adapter update level does not match the reader")
        if payload.get("fusion") != "native_x2_additive":
            raise ValueError("CMSA adapter fusion does not match the reader")
        if (
            check_implementation
            and payload.get("update_normalization")
            != "groupnorm_pre_x2_projection"
        ):
            raise ValueError("CMSA adapter update normalization does not match the reader")
        self._payload_update_scale(payload)
        state = payload.get("state_dict")
        if not isinstance(state, dict):
            raise ValueError("CMSA adapter checkpoint lacks state_dict")
        current = self.state_dict()
        missing = set(current) - set(state)
        unexpected = set(state) - set(current)
        if strict and (missing or unexpected):
            raise ValueError(
                "CMSA adapter state_dict keys do not match the reader: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        for key, value in state.items():
            if key not in current:
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"CMSA adapter state {key} is not a tensor")
            if value.shape != current[key].shape:
                raise ValueError(
                    f"CMSA adapter state shape mismatch for {key}: "
                    f"got {tuple(value.shape)}, expected {tuple(current[key].shape)}"
                )

    def forward(self, current, history, *, update_scale=None):
        if update_scale is None:
            update_scale = self.update_scale
        else:
            update_scale = self._validate_update_scale(update_scale)
        if not isinstance(history, (list, tuple)):
            raise TypeError("CMSA history must be a list or tuple")
        if len(history) > self.max_history:
            raise ValueError(
                f"CMSA history has {len(history)} frames, maximum is {self.max_history}"
            )
        self._validate_features(current, current, "current", self.channels)
        for index, frame in enumerate(history):
            self._validate_features(frame, current, f"history frame {index}", self.channels)

        if not history:
            self._last_residual_penalty = current[2].sum() * 0.0
            self._last_diagnostics = {
                "history_count": 0,
                "fusion": "identity_without_history",
                "finite": True,
            }
            return list(current)

        common = self.cmsa_output(current, history)
        common = self.update_norm(common)
        cmsa_delta = self.x2_projection(self._resize_update(common, current[2]))
        cmsa_delta = cmsa_delta * update_scale
        x2_output = current[2] + cmsa_delta
        native_energy = current[2].detach().pow(2).mean().clamp_min(1e-6)
        self._last_residual_penalty = cmsa_delta.pow(2).mean() / native_energy
        enriched = [current[0], current[1], x2_output]

        if any(not bool(torch.isfinite(value).all()) for value in enriched):
            raise FloatingPointError("CMSA enriched FPN levels are nonfinite")
        self._last_diagnostics = {
            "history_count": len(history),
            "cmsa_output_norm": float(common.detach().float().norm()),
            "current_token_norm": self._total_norm(current),
            "history_token_norm": self._total_norm(value for frame in history for value in frame),
            "cmsa_delta_norm": float(cmsa_delta.detach().float().norm()),
            "x2_output_norm": float(x2_output.detach().float().norm()),
            "update_scale": update_scale,
            "fusion": "native_x2_additive",
            "finite": True,
        }
        return enriched

    @staticmethod
    def _total_norm(values):
        values = tuple(values)
        if not values:
            return 0.0
        return float(torch.sqrt(sum(value.detach().float().pow(2).sum() for value in values)))

    @staticmethod
    def _validate_features(features, reference, label, channels):
        if (
            not isinstance(features, (list, tuple))
            or len(features) != 3
            or any(
                not isinstance(value, torch.Tensor) or value.ndim != 4
                for value in features
            )
        ):
            raise ValueError(f"CMSA {label} must contain three BCHW levels")
        LeanCMSAReader._validate_batch_consistency(features, label)
        devices = {value.device for value in features}
        dtypes = {value.dtype for value in features}
        if len(devices) != 1 or len(dtypes) != 1:
            raise ValueError(
                f"CMSA {label} levels must share device and dtype, got "
                f"devices={sorted(str(device) for device in devices)}, "
                f"dtypes={sorted(str(dtype) for dtype in dtypes)}"
            )
        reference_devices = {value.device for value in reference}
        reference_dtypes = {value.dtype for value in reference}
        if len(reference_devices) != 1 or len(reference_dtypes) != 1:
            raise ValueError("CMSA reference levels must share device and dtype")
        if devices != reference_devices or dtypes != reference_dtypes:
            raise ValueError(
                f"CMSA {label} levels must match the reference device and dtype: "
                f"got devices={sorted(str(device) for device in devices)}, "
                f"dtypes={sorted(str(dtype) for dtype in dtypes)}, "
                f"expected devices={sorted(str(device) for device in reference_devices)}, "
                f"dtypes={sorted(str(dtype) for dtype in reference_dtypes)}"
            )
        for level, (value, expected) in enumerate(zip(features, reference)):
            if (value.shape[0] != expected.shape[0]
                    or value.shape[1] != channels[level]
                    or value.shape[-2:] != expected.shape[-2:]):
                raise ValueError(
                    f"CMSA {label} shape mismatch at x{level}: "
                    f"{tuple(value.shape)} expected batch={expected.shape[0]}, "
                    f"channels={channels[level]} "
                    f"and spatial={tuple(expected.shape[-2:])}"
                )
            if not torch.is_floating_point(value):
                raise TypeError(f"CMSA {label} x{level} must be floating point")

    @staticmethod
    def _validate_batch_consistency(features, label):
        batch_sizes = {value.shape[0] for value in features}
        if len(batch_sizes) != 1:
            raise ValueError(
                f"CMSA {label} levels must share a batch size, got "
                f"{sorted(batch_sizes)}"
            )

    @staticmethod
    def _resize_update(update, feature):
        if update.shape[-2:] != feature.shape[-2:]:
            return F.interpolate(
                update, size=feature.shape[-2:], mode="bilinear", align_corners=False
            )
        return update

    def cmsa_output(self, current, history=(), *, frames=None):
        self._validate_features(current, current, "current", self.channels)
        if frames is None:
            if not isinstance(history, (list, tuple)):
                raise TypeError("CMSA history must be a list or tuple")
            if len(history) > self.max_history:
                raise ValueError(
                    f"CMSA history has {len(history)} frames, maximum is {self.max_history}"
                )
            for index, frame in enumerate(history):
                self._validate_features(frame, current, f"history frame {index}", self.channels)
        else:
            if not isinstance(frames, (list, tuple)):
                raise TypeError("CMSA frames must be a list or tuple")
            if len(frames) < self.reader.R + 1:
                raise ValueError(
                    f"CMSA frames require at least {self.reader.R + 1} entries"
                )
            if len(frames) > self.max_history + 1:
                raise ValueError(
                    f"CMSA frames have {len(frames)} entries, maximum is "
                    f"{self.max_history + 1}"
                )
            for index, frame in enumerate(frames):
                self._validate_features(frame, current, f"frame {index}", self.channels)
        if frames is None:
            frames = self._causal_frames(current, history)
        if frames is None:
            raise ValueError("CMSA output requires at least one history frame")
        projected_frames = self._project_frames(frames)
        # The upstream reader reshapes flattened features into [B, T, C, H, W].
        projected = [
            torch.stack(level, dim=1).flatten(0, 1)
            for level in zip(*projected_frames)
        ]
        batch_size = current[0].shape[0]
        if any(value.shape[0] != batch_size * len(frames) for value in projected):
            raise ValueError("CMSA feature levels have inconsistent batch/time layout")
        if self.training and torch.is_grad_enabled():
            updated = checkpoint(
                lambda x0, x1, x2: self.reader(x0, x1, x2, B=batch_size, T=len(frames)),
                *projected, use_reentrant=False, preserve_rng_state=False,
            )
        else:
            updated = self.reader(*projected, B=batch_size, T=len(frames))
        return updated.unflatten(0, (batch_size, len(frames)))[:, -1]

    def _causal_frames(self, current, history):
        prior = list(history[-self.max_history:])
        if not prior:
            return None
        if len(prior) < self.reader.R:
            prior = [prior[0]] * (self.reader.R - len(prior)) + prior
        return [*prior[:self.reader.R], *prior[self.reader.R:], current]

    def _pool_for_attention(self, feature):
        if max(feature.shape[-2:]) <= self.attention_grid:
            return feature
        return F.adaptive_avg_pool2d(
            feature, (min(feature.shape[-2], self.attention_grid),
                      min(feature.shape[-1], self.attention_grid)),
        )

    def _project_frames(self, frames):
        projected = []
        cache = {}
        for frame in frames:
            key = id(frame)
            if key not in cache:
                cache[key] = [
                    self._project_for_attention(
                        projection, self._pool_for_attention(frame[level])
                    )
                    for level, projection in enumerate(self.to_common)
                ]
            projected.append(cache[key])
        return projected

    @staticmethod
    def _project_for_attention(projection, feature):
        if projection.training and torch.is_grad_enabled():
            return checkpoint(projection, feature, use_reentrant=False, preserve_rng_state=False)
        return projection(feature)

    def load_checkpoint(self, path, *, strict_adapter=True):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("format"), str)
            and payload["format"].startswith("adeseg_lean_cmsa_adapter_")
            and payload["format"] != ADAPTER_FORMAT
        ):
            raise ValueError(
                "This CAFE adapter checkpoint uses the previous fusion contract; "
                "retrain the adapter with the current implementation"
            )
        if isinstance(payload, dict) and payload.get("format") == ADAPTER_FORMAT:
            return self.load_adapter_checkpoint(path, strict=strict_adapter)
        return self.load_upstream_checkpoint_payload(payload)

    def load_upstream_checkpoint(self, path):
        return self.load_upstream_checkpoint_payload(
            torch.load(Path(path), map_location="cpu", weights_only=True)
        )

    def load_upstream_checkpoint_payload(self, payload):
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("format"), str)
            and payload["format"].startswith("adeseg_lean_cmsa_adapter_")
        ):
            raise ValueError(
                "Expected the official CMSA attention checkpoint, not an AdeSEG adapter"
            )
        state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError("CMSA checkpoint must contain a state dictionary")
        state = {
            key[len("x2_ms_tca."):]: value
            for key, value in state.items()
            if key.startswith("x2_ms_tca.")
        }
        target = self.reader.state_dict()
        filtered = {
            key: value for key, value in state.items()
            if key in target
            and isinstance(value, torch.Tensor)
            and value.shape == target[key].shape
        }
        if not filtered or set(target) - set(filtered):
            raise ValueError("Upstream CMSA checkpoint lacks compatible attention weights")
        self.reader.load_state_dict(filtered, strict=False)
        return "upstream_cmsa_attention"


__all__ = [
    "ADAPTER_FORMAT",
    "CAFE_HISTORY_POLICY",
    "LeanCMSAReader",
    "CMSA_SOURCE",
    "CMSA_PAPER_DIM",
    "CMSA_PAPER_NUM_HEADS",
    "CMSA_PAPER_FFN_RATIO",
    "CMSA_PAPER_NUM_REFS",
    "CMSA_PAPER_ATTN_DROPOUT",
    "CMSA_PAPER_PROJ_DROPOUT",
    "CMSA_PAPER_FFN_DROPOUT",
    "implementation_sha256",
]
