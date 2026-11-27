# Research contributions and evidence status

**Active experimental track:** automatic video-polyp segmentation using
box-free FGPI initialization, **same-frame multiscale
enrichment of SAM2's mask-conditioned temporal memory**, and evaluation
under **native Lean-SAM2** TAMP/TCIM/TARR. PolypGen is a colonoscopy proxy:
this is not clinical adenoid-segmentation validation.

| RQ | Current intended contribution | Status and comparison |
|---|---|---|
| **RQ1 — Target initialization (FGPI)** | Select box-free positive and negative points from early features | The Lean-SAM2 Hiera-B+ exporter writes a sealed initial mask and its soft admission receipt. Optional YOLO output contributes to admission scoring. Report acquisition coverage and initial-mask quality. |
| **RQ2 — Multiscale temporal-memory enrichment** | Pool/project early SAM2 image/FPN levels and add a learned, bounded same-shape residual **after native mask-conditioned memory encoding** | Adapter, training captures, model checkpoint authentication, live write hook and matched ablations exist; **held-out temporal gains remain unproven**. Compare native, identity, full fusion, no-early, both single-scale and no-extra-mask controls. |
| **RQ3 — Efficient native temporal-memory management** | Test enriched memory under the **existing** Lean-SAM2 TAMP/TCIM/TARR selection and storage constraints | Native token selector is **unchanged**. Measure causal BF16 memory writes, per-frame retention, anchor cosine drift, native TAMP retained-index overlap, Dice and runtime. Do **not** claim a new TAMP selector is contributed. |

## What is not yet established

- A validated end-to-end **FGPI → Lean-SAM2 memory-write enrichment**
  pipeline on the same model weights and feature representation.
- An adapter trained by future-frame segmentation loss or unrolled video
  backpropagation. The current trainer uses **TRAIN-only same-frame
  oracle-memory distillation** as a surrogate objective.
- Better segmentation accuracy, better TAMP anchor selection, lower peak
  GPU memory or clinically meaningful adenoid segmentation.

These are research questions, not verified benefits. The source-specified
math is in [the active architecture](OVERVIEW.md) and
[the mathematical/code audit](LEAN_MEMORY_ENRICHMENT_AUDIT.md).
For run commands and strict controls, consult
[the Lean memory-fusion preflight](../experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md).

## Integrated video evaluation

The memory-fusion experiment consumes frozen automatic initial-mask prompts.
`scripts.evaluate_fgpi_tamp_video` runs [FGPI](FGPI.md) acquisition and
[TAMP](TAMP.md) propagation together.
