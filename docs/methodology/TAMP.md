# TAMP in the integrated video pipeline

FGPI selects positive and negative points from early Lean-SAM2 features.
The SAM2 prompt encoder embeds the points for the mask decoder. Once FGPI
admits a candidate, the evaluator freezes its mask and uses it to identify
target locations in the conditioning memory.

```mermaid
flowchart TD
    P[FGPI points] --> E[SAM2 prompt encoder] --> D[SAM2 mask decoder]
    D --> M[Frozen mask] --> A[TAMP target anchors]
    H[Historical memory and attention usage] --> R[Native TAMP scoring and retention]
    A --> R --> S[SAM2 memory attention]
```

Lean-SAM2 scores historical spatial tokens with its native usage and anchor
signals, then retains tokens within its fixed budget. TCIM condenses temporal
memory and retains selected insurance entries. TARR routes encoder
computation. An optional early-feature fusion checkpoint enriches the memory
features when they are written.

- [TAMP anchor initialization](../../adeseg/inference/lean_prompt_anchor.py)
- [Integrated video evaluator](../../scripts/evaluate_fgpi_tamp_video.py)
- [Video evaluation command](../../scripts/README.md#fgpi-and-modified-tamp-video-evaluation)
