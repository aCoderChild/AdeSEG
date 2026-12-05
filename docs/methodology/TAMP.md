# TAMP in the integrated video pipeline

Lean-SAM2's native TAMP manages spatial token retention during memory reads.
The project also supports a direct-prompt configuration in which the
native decoder receives frozen point metadata and a project hook uses the
frozen automatic mask to identify target locations in conditioning memory.

The [December causal FGPI runs](ARCHITECTURE_PIPELINE.md) use the frozen
mask itself as the conditioning input. Their receipts record
`automatic_tamp_anchor_source: null`.

Lean-SAM2 scores historical spatial tokens with its native usage and anchor
signals, then retains tokens within its fixed budget. TCIM condenses temporal
memory and retains selected insurance entries. TARR routes encoder
computation in the native sparse encoder path. The December causal
runs use dense propagation encoding. An optional early-feature fusion checkpoint enriches the memory
features when they are written.

- [TAMP anchor initialization](../../modeling/inference/prompt_anchor_runtime.py)
- [Integrated video evaluator](../../scripts/evaluate_fgpi_tamp_video.py)
- [Video evaluation command](../../scripts/README.md#fgpi-and-modified-tamp-video-evaluation)
