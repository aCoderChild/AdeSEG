# Internal model implementations

The **public research API is `adeseg/`**. The `modeling/` directory contains
only source-bound integrations and compatibility imports for historical
experiment paths. It is not a second framework or a separate collection of
proposed contributions.

## Where to work

| Scientific concern | Public entrypoint | Required implementation |
|---|---|---|
| FGPI | `adeseg.modules.fgpi` | `adeseg/modules/fgpi/` |
| TAMP anchor initialization | `adeseg.inference.lean_prompt_anchor` | Lean-SAM2 memory policy |
| Native MedSAM2 | `adeseg.backbones.medsam2` | `modeling/medsam2.py`, `modeling/medsam2_latest.py` |
| Lean memory enrichment | `adeseg.lean_memory_feature_fusion` | `adeseg/lean_memory_feature_fusion.py` and `adeseg/inference/lean_memory_feature_fusion.py` |
| Training losses | `adeseg.losses` | `adeseg/losses/*.py` |

## Why not physically merge these files into `adeseg/`?

Existing training artifacts verify implementation bytes. Specifically:

- `adeseg/lean_memory_feature_fusion.py` owns the trainable fusion adapter.
  `adeseg/inference/lean_memory_feature_fusion.py` owns its runtime hook.
  `modeling/lean_memory_feature_fusion.py` is an import-only compatibility
  alias and remains available for sealed experiment scripts.
- Tests and author-model runner imports still refer to several `modeling.*`
  paths. A filesystem move without compatibility shims breaks these users.

Thus, the two directories are integrated at the Python API level. `adeseg`
owns project losses and active scientific components. `modeling` retains only
source-bound model integrations and import-only compatibility aliases. No
model weights, adapters, or loss implementations are duplicated.

The old `legacy/` directory contained only a historical file-location index,
with no executable code. The archive branch preserves the historical
experiments, so its redundant index has been removed from `main`.
