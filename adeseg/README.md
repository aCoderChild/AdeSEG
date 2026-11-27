# AdeSEG research package

`adeseg/` is the public scientific namespace. FGPI is available from
`adeseg.modules`.

```python
from adeseg.modules import FGPI, FGPIConfig
```

| Module | Interface | Computational ownership |
|---|---|---|
| **FGPI** | `FGPI().construct_box_free(early_features, image_hw, head, gate)` | Learned box-free acquisition from early Lean-SAM2 features |

FGPI prompt application is implemented in `adeseg/modules/fgpi/prompts.py`.
`adeseg/inference/lean_prompt_anchor.py` seeds TAMP anchors from the frozen
mask. Lean-SAM2 provides TAMP, TCIM and TARR during propagation.

The complete architecture is in
[docs/methodology/OVERVIEW.md](../docs/methodology/OVERVIEW.md).
