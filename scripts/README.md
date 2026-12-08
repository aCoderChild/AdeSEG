# Experiment commands

See [modeling](../modeling/README.md) for the implementation behind these commands.

## FGPI and modified-TAMP video evaluation

`python -m scripts.evaluate_fgpi_tamp_video` runs the 21-sequence PolypGen
cohort or a development cohort. It freezes an admitted automatic mask per
initializable sequence from point, box and combined candidates. In the
current runs, Lean-SAM2 replays that mask as its conditioning input and
propagates with native mask predictions. A fusion checkpoint enriches
memory writes with FPN features. The current MPS runs use indexed spatial RoPE.
See the [verified pipeline](../docs/methodology/ARCHITECTURE_PIPELINE.md).

Pass separate image-only and scoring manifests. The full-timeline metric
counts frames without a propagated prediction as empty. The summary also
reports Dice on the initialization frame and on subsequent present frames.
See `--help` for checkpoint, hash, output, and detector arguments.

## Active Lean-SAM2 multiscale memory-write experiment

The causal memory-fusion trainer consumes labeled TRAIN videos and one
frozen initial prompt per sequence. It optimizes the memory adapter through
later-frame predictions. Match the training initialization mode to the evaluation.
The current causal runs use `--initialization-mode mask_reprompt`.
The [project structure](../modeling/README.md) describes this path and the
separate capture-based ablation.

| Command | Purpose |
|---|---|
| `python -m scripts.audit_source_partitions` | Audit declared TRAIN/DEV/TEST groups and cross-group duplicate image bytes |
| `python -m modeling.training.causal_rollout_trainer` | Train three-scale fusion on sequential TRAIN frames |
| `python -m scripts.evaluate_lean_fusion_video infer` | Save fusion or native predictions with precomputed prompts |
| `python -m scripts.evaluate_lean_fusion_video score` | Score saved predictions against the labeled manifest |
| `python -m scripts.export_yolo_detections --image-only-manifest` | Freeze YOLO detector boxes from GT-free frames |
| `python -m scripts.export_lean_fgpi_prompts --acquisition-checkpoint ...` | Generate authenticated same-backbone Lean-SAM2 initial masks |
| `python -m scripts.smoke_lean_memory_fusion` | Short real-video native/identity/learned propagation contract test |
| `python -m scripts.freeze_lean_test_protocol` | Bind chosen DEV model to immutable held-out TEST protocol |
| `python -m scripts.capture_lean_memory_train` | TRAIN-only predicted/native versus GT-conditioned teacher-memory pairs; GT never written into inference bank |
| `python -m modeling.training.memory_fusion_trainer --input-mode full` | Train bounded residual memory fusion from sealed captures |
| `python -m scripts.run_lean_memory_fusion_ablation --arm native` | Native Lean baseline from frozen automatic masks |
| `python -m scripts.run_lean_memory_fusion_ablation --arm identity` | Zero-residual routing parity control |
| `python -m scripts.run_lean_memory_fusion_ablation --arm fusion` | Trained full or separately trained input-mode controls |
| `python -m scripts.score_lean_memory_ablations` | Independent paired video-level Dice/IoU, false alarms and memory telemetry |
| `python -m scripts.compare_native_tamp_indices` | Strict paired native TAMP retained-index overlap from opt-in dumps |

**Run with identical source commit, model checkpoint and frozen prompts.**
TAMP overlap analysis rejects no matches and incomplete event coverage
unless `--allow-incomplete-events` explicitly opts into an **exploratory**
partial comparison. It does not measure segmentation accuracy.

The oracle-memory trainer projects teacher corrections into the bounded
residual range by default. The raw target is available as a control.

### MEGANet

From the AdeSEG root, set up the separate upstream checkout:

```sh
git clone https://github.com/UARK-AICV/MEGANet.git external/MEGANet
git -C external/MEGANet checkout --detach 8ae378def060071c3bca5a3f85f22f58dd26559e
```

Add `--meganet` to the causal trainer with chronological rollouts,
automatic prompts, and `--dev-prompt-manifest`. The adapter calls upstream EGA
on one stride-4 skip using current stride-4/8 features, warped previous-frame
edges, and the warped previous prediction. The first propagated frame fills
the temporal cache. On later frames Lean-SAM2 segments with the refined skip
and encodes the prediction through its native memory path. Pass the trained
adapter as the fusion checkpoint to `scripts.evaluate_lean_fusion_video infer` with the same
initialization mode and propagation encoder, `--indexed-spatial-rope`, and
`--causal-pointer-prefix`. The checkpoint receipt identifies the MEGANet
revision and verifies the upstream source alongside the local adapter.

## FGPI - automatic initialization

| Step | Command | Output |
|---|---|---|
| 1 | `python -m scripts.export_yolo_detections` | Optional authenticated detector evidence |
| 2 | `python -m scripts.train_fgpi_acquisition` | Lean-feature acquisition checkpoint |
| 3 | `python -m scripts.export_lean_fgpi_prompts --acquisition-checkpoint ...` | Frozen automatic masks, prompt metadata and receipts |
| 4 | `python -m scripts.evaluate_fgpi_tamp_video --acquisition-checkpoint ...` | Integrated Lean-SAM2 video evaluation |

FGPI generates points independently of YOLO. The exporter passes the available
prompt types to the native decoder and validates prompt provenance, source hashes
and checkpoint identity before replay.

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

Historical experiment details are on the [backup branch](https://github.com/aCoderChild/AdeSEG/tree/backup/experiment-full-20261118/reports).
