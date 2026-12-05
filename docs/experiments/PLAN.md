# Experimental methodology and preflight

**Current priority:** multiscale enrichment of native Lean-SAM2
mask-conditioned memory, with its original TAMP/TCIM/TARR preserved.
For commands, strict frozen-input controls, model checkpoints and
independent scoring, use the
[active memory-fusion protocol](LEAN_MEMORY_FUSION_PREFLIGHT.md).

The capture-based memory study uses frozen automatic prompts for matched
comparisons. The [December architecture and results](../methodology/ARCHITECTURE_PIPELINE.md)
cover the integrated acquisition and causal recovery experiments.

## Study design

Use a frozen dataset manifest, pinned detector and SAM2/Lean-SAM2 checkpoints, fixed initial prompt policy, and matched per-sequence evaluation. Patient/source-level partitions should be disjoint across TRAIN, DEV and TEST; use DEV for hyperparameter selection and freeze before TEST.

## Active multiscale-memory experiment

| Arm | Method | Specific question |
|---|---|---|
| M0 | Frozen automatic prompt + native Lean-SAM2 | Video propagation baseline |
| M1 | M0 + zero-initialized identity memory fusion | Prove routing/bitwise prediction parity |
| M2 | M0 + trained full early-FPN memory fusion | Does memory enrichment help future-frame segmentation? |
| M3 | M0 + separately trained no-early-feature memory adapter | Are earlier feature levels actually responsible? |
| M4 | M0 + separately trained one-level controls | Is each early spatial scale useful? |
| M5 | M0 + separately trained no-additional-mask control | Does second mask conditioning help or reinforce errors? |

All M2–M5 arms must be trained on the **same sealed TRAIN capture
cohort**, use fixed image-only inference inputs, and be paired at the
video/source-group level for this capture-based experiment. The causal
rollout trainer separately supports a later-frame segmentation loss.

Before claiming any benefit, verify BF16-effective writes that precede
subsequent evaluated frames, TAMP anchor availability, native/identity
bitwise parity, and an improvement over M3 (not only M0). TAMP retained
indices are compared using a **complete matched event set** by default;
partial comparisons are explicitly exploratory.

## FGPI and modified-TAMP evaluation

Measure how well independent FGPI points and YOLO boxes acquire the target
and how well Lean-SAM2 propagates the selected initialization. Record the
checkpoint, selected prompt mode, initialization mode and memory-fusion
setting. The December runs use frozen-mask replay with the explicit TAMP
anchor hook disabled.

## Primary outcomes

**FGPI** measures initialization-frame Dice/IoU, acquisition coverage and invalid-initialization rate. The modified-TAMP route measures late-frame Dice, temporal IoU, propagation failures and cost (retained tokens, inference time and memory use).

Report both frame-weighted and equal-video means, including exclusions and the distribution of per-video effects. For uncertainty, resample verified independent source groups instead of correlated frames.

## Legacy-track preflight (historical notes)

1. Check Git revision, all submodule revisions, exact model config and checkpoint hashes.
2. Validate the contiguous video manifest and label-mask geometry.
3. If detector evidence is used, export it once and freeze it as an independent score input.
4. Run the prompt-export, prompt-provenance and TAMP-anchor tests in `tests/`.
5. Verify a single first frame: valid early-feature channels, positive/negative point locations, box-free decoder invocation, and initial mask-logit geometry.
6. Complete a short DEV sequence before attempting a 21-sequence run. Verify the anchor status and inspect the propagation trajectory.

The historical note about a GitHub Actions runner lock is no longer
current. Check the status of the **specific final commit's** CI workflows
before relying on them. CPU CI passing is not a substitute for CUDA
video-propagation smoke tests and paired DEV results.
