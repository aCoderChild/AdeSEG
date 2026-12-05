# Modeling

| Directory | Role |
|---|---|
| `backbones/` | `lean_sam2_adapter.py` and `medsam2_adapter.py` load the corresponding external models |
| `modules/fgpi/` | `acquisition_head.py` scores foreground and selects points. `prompt_generation.py` applies them to Lean-SAM2 |
| `inference/` | `fgpi_recovery.py` checks and applies causal corrections. `memory_fusion_runtime.py` enriches memory writes. `prompt_anchor_runtime.py` supports direct-prompt TAMP initialization |
| `training/` | `causal_rollout_trainer.py` trains from labeled videos. `memory_fusion_trainer.py` trains from sealed captures. `wandb_tracking.py` handles run logging |
| `evaluation/` | `segmentation_metrics.py` computes mask scores. `temporal_metrics.py` scores sequences. `statistical_tests.py` compares paired results |
| `memory/` | `memory_feature_fusion.py` implements the trainable adapter. `spatial_rope.py` and `memory_position_lookup.py` handle retained spatial positions |
| `prompts/` | Saved prompt validation and replay |
| `losses/` | Segmentation and preservation objectives |
| `research/` | Dataset validation, experiment protocols, and ablation utilities |

The [current architecture](../docs/methodology/ARCHITECTURE_PIPELINE.md)
uses FGPI and optional YOLO proposals to acquire a frozen mask, then
replays that mask as native conditioning. Later frames use Lean-SAM2
propagation. Causal FGPI recovery may replace the current prediction
before the native memory encoder runs. The fusion adapter enriches the
resulting memory features for future frames.

The causal trainer replays a saved initial prompt and trains the memory
adapter with later-frame segmentation loss. FGPI has a separate training
command. See the [experiment commands](../scripts/README.md).
