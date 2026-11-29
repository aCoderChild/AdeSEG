# AdeSEG

**Research-stage automatic video polyp segmentation using SAM 2 / Lean-SAM2.**

AdeSEG contains two distinct methodological tracks. The **current multiscale
temporal-memory experiment** enriches the final mask-conditioned SAM2 memory
representation using two earlier image/FPN feature levels, preserving the
native memory-grid shape and retaining native Lean-SAM2 TAMP/TCIM/TARR.
The current experiment starts from GT-free **frozen box-free FGPI prompts**.
The [same-backbone Lean FGPI exporter](scripts/export_lean_fgpi_prompts.py)
freezes learned positive and negative points, the first-frame mask, and the
soft admission receipt. The primary `--initialization-mode direct_prompt`
replays the native point-prompt decoder path into a fresh video session. TRAIN capture and evaluation
must use the same mode. This is a staged code path, **not yet GPU-validated
end-to-end performance**. Segmentation improvements
and clinical adenoid applicability have not been established.

**Source-grounded corrections:** See the
[literature-guided review and equations](docs/methodology/LITERATURE_GUIDED_CORRECTIONS.md)
for SAM 2, Lean-SAM2, and relevant memory-design literature,
GT-consistent teacher presence, direct prompting, and a separate clean
CUDA profiling protocol.

The experiment suite now also includes a
[source/patient-group leakage audit](scripts/audit_source_partitions.py),
[real-video smoke runner](scripts/smoke_lean_memory_fusion.py), and
[frozen held-out TEST protocol](scripts/freeze_lean_test_protocol.py).
These are research safeguards, not empirical performance results.

Read the **[current methodology](docs/methodology/OVERVIEW.md)** and
**[runnable memory experiment](docs/experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md)**
before interpreting results or adapting existing experiments.

## Active Lean-SAM2 memory-write pipeline

The standalone memory-fusion experiment uses frozen automatic FGPI prompts
prepared by the acquisition exporter.

```mermaid
flowchart TD
    I["Current propagation frame t"] --> E["SAM2 image encoder + FPN"]
    E --> S["Earlier FPN feature maps (32/64 channels)"]
    E --> D["Deep image feature (256 channels)"]
    PAST["Historical memory from frames < t"] --> A["Native Lean-SAM2 memory attention"]
    D --> A
    A --> DEC["Native mask decoder"]
    S --> DEC
    DEC --> MASK["Predicted current-frame mask"]
    D --> ME["Native mask-conditioned memory encoder"]
    MASK --> ME
    ME --> F["Learned same-shape residual memory enrichment"]
    S --> F
    MASK --> F
    F --> B["Enriched memory stored at frame t"]
    B --> FUT["Read by subsequent frames using native TAMP/TCIM/TARR"]
```

The adapter changes **future historical memory**, not the already
predicted current-frame mask. The initial conditioning frame is native
by default. Its output memory channels and positional encoding are
unchanged, although subsequent attention and native retention
decisions can change. See [the method](docs/methodology/OVERVIEW.md).

### Integrated FGPI and modified-TAMP evaluation

The PolypGen runner freezes the first admitted mask from box-free FGPI
points. Optional YOLO output contributes independent soft-admission evidence.
The frozen mask seeds TAMP anchors. Lean-SAM2 Hiera-B+ propagates with
TAMP/TCIM/TARR and a single fixed-budget retention step. An optional fusion
checkpoint enriches memory writes. See the [video evaluation command](scripts/README.md#fgpi-and-modified-tamp-video-evaluation).

## Repository organization

```text
AdeSEG/
├── adeseg/
│   ├── modules/           # Research modules
│   │   └── fgpi/          # box-free point acquisition and prompt bridge
│   ├── memory/            # spatial RoPE and Lean memory utilities
│   ├── backbones/         # Lean-SAM2 / MedSAM2 model interfaces
│   ├── inference/         # mask and memory routing integrations
│   ├── losses/            # supervised and preservation objectives
│   ├── evaluation/        # metric exports
│   └── research/          # dataset and experiment contracts
├── docs/
│   ├── methodology/       # architectural formulation and contributions
│   └── experiments/       # protocol and ablation design
├── datasets/              # frame/annotation manifest loading
├── evaluation/            # evaluation implementations
├── training/              # training and checkpoint control
├── scripts/               # executable experiment commands
├── modeling/              # source-bound integrations and compatibility imports
├── experiments/           # reference model utilities and study tracks
├── tests/                 # CPU and integration regressions
└── external/              # pinned author implementations
```

The source-bound files under `modeling/` retain their historical paths because
author integrations, imports, and experiment receipts depend on their
interfaces. Project-owned losses live once under `adeseg/losses`, and the
trainable memory adapter lives once under `adeseg/lean_memory_feature_fusion.py`.
The matching historical `modeling/` paths are compatibility imports only.

## Start here

[**Current architecture and scope**](docs/methodology/OVERVIEW.md) ·
[**Memory-fusion experiment commands**](docs/experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md) ·
[FGPI](docs/methodology/FGPI.md) ·
[TAMP](docs/methodology/TAMP.md) ·
[Experiment strategy](docs/experiments/PLAN.md)

```bash
git clone --recurse-submodules https://github.com/aCoderChild/AdeSEG.git
cd AdeSEG
python -m pip install -r requirements.txt

python -m pytest -q tests
python -m scripts.export_yolo_detections --help
python -m scripts.evaluate_fgpi_tamp_video --help
```

[CLI and reproduction guide](scripts/README.md) · [Validation and infrastructure](docs/VERIFICATION.md)

### Apple Silicon device selection

General inference and training entrypoints accept `--device auto` (the
default), which selects CUDA when available, then Apple MPS, then CPU. On a
Mac with MPS, the resolved device is recorded as `mps`; `--device mps` remains
available when an explicit accelerator declaration is required. CUDA-only
profiling and GPU preflight tools intentionally keep their CUDA requirement.

## Experimental multiscale memory enrichment (separate study track)

The repository also contains an experimental **early-FPN to mask-conditioned
temporal-memory adapter** for Lean-SAM2. It enriches memory on write, retains
native memory tensor geometry, and uses native TAMP pruning on later reads.
Held-out improvements remain unverified.

For reproducible matched ablations, source provenance, and GPU/DEV preflight,
see [Lean memory-fusion experiment protocol](docs/experiments/LEAN_MEMORY_FUSION_PREFLIGHT.md)
and [the source-level mathematical audit](docs/methodology/LEAN_MEMORY_ENRICHMENT_AUDIT.md).

## Research and history

The primary research task is video **polyp** segmentation. PolypGen colonoscopy data does not alone validate adenoid segmentation. Historical baseline results and early methodology drafts are preserved separately on the [backup branch](https://github.com/aCoderChild/AdeSEG/tree/backup/experiment-full-20261118/reports). Current methodology descriptions are separated from numerical results.
