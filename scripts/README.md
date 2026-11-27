# Experiment commands

This directory holds executable research entrypoints. The **method** is described under [docs/methodology](../docs/methodology/OVERVIEW.md), while commands, data and checkpoints are deliberately kept independent.

## FGPI and modified-TAMP video evaluation

`python -m scripts.evaluate_fgpi_tamp_video` runs the 21-sequence PolypGen
cohort and freezes the first admitted box-free FGPI mask per sequence.
Optional YOLO output contributes to the soft admission score. Lean-SAM2
derives TAMP anchors from the frozen mask and uses its native fixed-budget
retention. A fusion checkpoint optionally enriches memory writes with early
features. On MPS the runner uses indexed spatial RoPE.

Pass separate image-only and scoring manifests. The full-timeline metric
counts frames without a propagated prediction as empty. The summary also
reports Dice on the initialization frame and on subsequent present frames.
See `--help` for checkpoint, hash, output, and detector arguments.

## Active Lean-SAM2 multiscale memory-write experiment

The memory-fusion ablation begins from an externally frozen automatic
prompt and uses native Lean token selection.

| Command | Purpose |
|---|---|
| `python -m scripts.audit_source_partitions` | Audit declared TRAIN/DEV/TEST groups and cross-group duplicate image bytes |
| `python -m scripts.export_yolo_detections --image-only-manifest` | Freeze YOLO detector boxes from GT-free frames |
| `python -m scripts.export_lean_fgpi_prompts --acquisition-checkpoint ...` | Generate authenticated same-backbone Lean-SAM2 initial masks |
| `python -m scripts.smoke_lean_memory_fusion` | Short real-video native/identity/learned propagation contract test |
| `python -m scripts.freeze_lean_test_protocol` | Bind chosen DEV model to immutable held-out TEST protocol |
| `python -m scripts.capture_lean_memory_train` | TRAIN-only predicted/native versus GT-conditioned teacher-memory pairs; GT never written into inference bank |
| `python -m training.lean_memory_fusion --input-mode full` | Train bounded residual memory fusion from sealed captures |
| `python -m scripts.run_lean_memory_fusion_ablation --arm native` | Native Lean baseline from frozen automatic masks |
| `python -m scripts.run_lean_memory_fusion_ablation --arm identity` | Zero-residual routing parity control |
| `python -m scripts.run_lean_memory_fusion_ablation --arm fusion` | Trained full or separately trained input-mode controls |
| `python -m scripts.score_lean_memory_ablations` | Independent paired video-level Dice/IoU, false alarms and memory telemetry |
| `python -m scripts.compare_native_tamp_indices` | Strict paired native TAMP retained-index overlap from opt-in dumps |

**Run with identical source commit, model checkpoint and frozen prompts.**
TAMP overlap analysis rejects no matches and incomplete event coverage
unless `--allow-incomplete-events` explicitly opts into an **exploratory**
partial comparison. It does not measure segmentation accuracy.

Use the exact commands and provenance requirements in the
[Lean memory-fusion experiment preflight](../docs/experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md).
A trained checkpoint is not evidence of improved future-frame Dice.
The default oracle-memory trainer now projects teacher corrections into the
bounded residual range; the raw target remains an explicit control. Real-video
DEV smoke tests, image-only prompt-source verification, and the TEST lock
are separate preflight steps, not optional performance results.

## FGPI - automatic initialization

| Step | Command | Output |
|---|---|---|
| 1 | `python -m scripts.export_yolo_detections` | Optional authenticated detector evidence |
| 2 | `python -m scripts.train_fgpi_acquisition` | Lean-feature acquisition checkpoint |
| 3 | `python -m scripts.export_lean_fgpi_prompts --acquisition-checkpoint ...` | Frozen box-free points, masks and receipts |
| 4 | `python -m scripts.evaluate_fgpi_tamp_video --acquisition-checkpoint ...` | Integrated FGPI and TAMP evaluation |

FGPI always calls the native decoder with `box=None`. The exporter and evaluator
validate prompt provenance, source hashes and acquisition-checkpoint identity.

## Baseline, reproducibility, and supplementary utilities

| Command | Role |
|---|---|
| `python -m scripts.compare_models` | Author SAM2, Lean-SAM2, SAM2Long and SAMURAI comparisons |
| `python -m scripts.evaluate_lean` | Oracle-GT-initialized author Lean comparison; not automatic FGPI |
| `python -m scripts.evaluate_cmsa` | CMSA-Net image-only evaluation |
| `python -m scripts.infer_med_video` | Native MedSAM2 oracle-first-mask inference |
| `python -m scripts.evaluate_med_video` | Its strict video scorer |
| `python -m scripts.prepare_med_video_protocol` | Sealed oracle-video protocol |
| `python -m scripts.research` | Six-stage research workflow and receipt checks |
| `python -m scripts.validate_results` | Independent saved-prediction scoring |

The historical experiment details are on the [backup branch](https://github.com/aCoderChild/AdeSEG/tree/backup/experiment-full-20261118/reports). See [experiment preflight and controls](../docs/experiments/PLAN.md).
