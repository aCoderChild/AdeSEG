# AdeSEG research architecture: automatic video polyp segmentation

PolypGen provides colonoscopy video for research on automatic video polyp
segmentation. The [current architecture diagram and results](ARCHITECTURE_PIPELINE.md)
show the frozen-mask replay protocol used in the December causal experiments.

## 1. Active question and intended processing order

Let \(\{I_t\}_{t=0}^{T-1}\) be a video, and let \(Y_t\) denote a reference
mask available **only for training and offline evaluation**.

**RQ1 — Initialization.** Multiscale feature-guided prompt initialization (FGPI)
generates positive and negative points from frozen Lean-SAM2 FPN features.
YOLO can independently provide a box. The
[automatic mask exporter](../../scripts/export_lean_fgpi_prompts.py)
decodes available prompt configurations with the native heads and freezes
one admitted mask for conditioning. Point-only initialization is available
when detector evidence is missing.

**RQ2 — Multiscale temporal-memory representation.** After a current
frame has been segmented by native Lean-SAM2, a small trainable adapter
combines earlier image-encoder-derived/FPN levels with the **native
mask-conditioned memory encoder output**, and returns an identically
shaped residual-enriched memory feature map.

**RQ3 — Efficient temporal memory.** The enriched memory is written to
Lean-SAM2's **existing** temporal memory bank. Native TAMP/TCIM/TARR,
token pruning, positional encodings and token budgets are not replaced
by a new selector. RQ3 evaluates robustness and selection behavior under
the native memory-management policy.

## 2. Causal frame pipeline

For non-conditioning frame \(t\) in propagation, let
\(F_t^{(0)}\), \(F_t^{(1)}\), \(D_t\) denote the early
SAM2 image-encoder/FPN levels and deepest image feature. In the pinned
Hiera-B+ Lean build, the runtime early maps are projected to **32/64
channels by SAM2's existing decoder feature projections**; the native
memory encoder output has **64 channels**. These are *not* intermediate
activations of the memory encoder.

\[
\begin{aligned}
(F_t^{(0)},F_t^{(1)},D_t)&=\operatorname{ImageFPN}(I_t),\\
H_t&=\operatorname{MemoryAttention}(D_t,\mathcal B_{<t}),\\
\widehat Y_t&=\operatorname{MaskDecoder}
 (H_t,F_t^{(0)},F_t^{(1)},P_t),\\
M_t&=\operatorname{NativeMemoryEncoder}(D_t,\widehat Y_t),\\
\widetilde M_t&=
 M_t+\Delta_\theta(F_t^{(0)},F_t^{(1)},D_t,M_t,\widehat Y_t,s_t).
\end{aligned}
\]

Here \(\widehat Y_t\) is the selected mask and \(s_t\) is its presence
logit. When recovery is enabled, the geometric and temporal acceptance
checks select between the native decoder result and a current-frame FGPI
candidate before the memory encoder runs. The adapter aligns and projects
all configured FPN maps on the native memory grid and applies a bounded
residual. Subsequent frames attend to the enriched memory using the
native memory geometry.

By default the initial conditioning frame's memory and initial target
anchors remain native; the first later non-conditioning memory write
can be enriched. Lean's target-anchor scoring and memory pruning
occur when historical memories are **read**, not as a new fusion step
during the same write.

## 3. Mathematical and software invariants

| Quantity | Native shape | Fusion contract |
|---|---|---|
| Early FPN levels | \(B \times 32 \times H_0 \times W_0\), \(B \times 64 \times H_1 \times W_1\) | Pooled/projected at memory grid; original inputs preserved |
| Deep image feature | \(B \times 256 \times H_2 \times W_2\) | Used by native SAM2 memory attention and memory encoder and by three-level fusion |
| Native memory | \(B \times 64 \times H_m \times W_m\) | The residual has precisely this shape |
| Enriched memory | \(B \times 64 \times H_m \times W_m\) | Same channel/grid/token count and original positional encoding |
| Target anchor | \(K \times 64\) | Native initial-memory reference; similarity is measured, not assumed invariant |
| Predicted mask | \(B \times 1 \times H \times W\) | Inference prediction only; **never** target \(Y_t\) |

In the default configuration, each residual element is bounded by
\(\alpha\max(\operatorname{Std}(M_t),10^{-6})\) with \(\alpha=0.25\).
The no-object gate exactly preserves native memory on predicted absence.
These invariants support **shape compatibility and causal operation**;
they do **not** establish better Dice, higher retention quality or the
same resident token count over an entire video.

For proofs with assumptions, pinned source-level evidence and remaining
risks, see [the memory-enrichment architecture audit](LEAN_MEMORY_ENRICHMENT_AUDIT.md).

## 4. Implemented training and evaluation boundaries

- **Training:** the causal rollout trainer uses labeled training frames
  and later-frame segmentation loss to train the memory adapter. The
  capture-based trainer studies a separate teacher-memory objective with
  TRAIN GT-conditioned targets and native-memory preservation.
- **Inference:** the runner uses a precomputed frozen automatic mask and
  the original RGB video. Optional causal recovery uses current-frame FGPI
  points and overlap checks against earlier model predictions.
- **Evaluation:** independent offline post-prompt Dice/IoU scoring from
  frozen PNGs, plus GT-empty false-alarm reporting, paired video-level
  comparisons, memory-write telemetry, storage counts and optional
  native TAMP retained-index overlap. Unpromptable videos and GT-positive
  frames without predictions are explicitly counted, and all-negative
  cohorts report false alarms with positive Dice marked **undefined**.
  Source-split auditing, real DEV GPU smoke and frozen TEST selection
  are separate, mandatory validation stages before paper claims.
- **Attribution:** controls \`full\`, \`no_early\`, \`early0_only\`,
  \`early1_only\`, \`no_mask\` are trained **separately** and evaluated
  with identical backbones and frozen prompts.
- **Limitations:** the GT-conditioned teacher is a surrogate target;
  early spatial detail is downsampled; a native-conditioning anchor may
  compare differently with enriched memory; and the source-group split
  must be reviewed for patient/source independence.

Primary runnable protocol:
[Lean memory-fusion experiment preflight](../experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md).

## 5. Integrated video evaluation

The PolypGen entry point `scripts.evaluate_fgpi_tamp_video` passes the
admitted mask to `scripts.evaluate_lean_fusion_video`. The December causal
runs replay the mask into native conditioning. The explicit
[project TAMP anchor hook](TAMP.md) is used by the direct-prompt configuration.
The [run diagram](ARCHITECTURE_PIPELINE.md) specifies recovery, memory
writeback and scoring for the completed runs.

## 6. Literature and related methods

- [SAM 2](https://arxiv.org/abs/2408.00714): native streaming
  memory-conditioned video segmentation.
- [CMSA-Net](https://github.com/wangtong627/CMSA-Net): motivates
  complementary spatial scales but uses **causal cross-frame multi-scale
  attention**. The active adapter borrows the *spatial multiscale idea*,
  not the paper's aggregation operator.
- [Lean-SAM2](https://arxiv.org/abs/2607.19811): native TAMP/TCIM/TARR
  reference implementation. This study preserves their mechanisms.

**Claims that still require GPU/video data:** improved propagation,
actual target discrimination, improved TAMP selection, reliable
YOLO/FGPI-to-Lean compatibility, latency/VRAM trade-offs, and
generalization to actual adenoid imagery.
