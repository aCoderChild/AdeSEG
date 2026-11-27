# Internal model implementations

The **public research API is `adeseg/`**. The `modeling/` directory
is its internal implementation layer, **not a second framework or a separate
collection of proposed contributions**.

## Where to work

| Scientific concern | Public entrypoint | Required implementation |
|---|---|---|
| FGPI | `adeseg.modules.FGPI` | `adeseg/prompts/` |
| TAMP anchor initialization | `adeseg.inference.lean_prompt_anchor` | Lean-SAM2 memory policy |
| Native MedSAM2 | `adeseg.backbones.medsam2` | `modeling/medsam2.py`, `modeling/medsam2_latest.py` |
| Lean memory enrichment | `adeseg.inference.lean_memory_feature_fusion` | `modeling/lean_memory_feature_fusion.py` and Lean author package |

## Why not physically merge these files into `adeseg/`?

Existing training artifacts verify implementation bytes. Specifically:

- `modeling/lean_memory_feature_fusion.py` authenticates the fusion adapter
  and its runtime hook.
- Tests and author-model runner imports still refer to several `modeling.*`
  paths. A filesystem move without compatibility shims breaks these users.

Thus, the two directories are integrated at the Python API level:
`adeseg` names and owns the scientific components, and `modeling` retains
the exact source/checkpoint-compatible parameter implementation. No model
weights are duplicated.

A future physical consolidation is a *separately versioned checkpoint
migration* requiring re-sealed checkpoints and exact forward/gradient parity;
it should not be mixed into an imminent experimental run.

The old `legacy/` directory contained only a historical file-location
index, with no executable code. The archive branch already preserves the
historical experiments, so its redundant index has been removed from `main`.
