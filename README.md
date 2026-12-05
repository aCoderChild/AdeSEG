# AdeSEG

**Research-stage automatic video polyp segmentation using SAM 2 / Lean-SAM2.**

AdeSEG combines multiscale FGPI point prompts, optional YOLO boxes for
automatic initialization, and Lean-SAM2 temporal propagation. The current
causal experiments replay one frozen initialization mask and test FGPI
recovery with and without writing accepted corrections into temporal memory.

See the [architecture diagram and verified runs](docs/methodology/ARCHITECTURE_PIPELINE.md)
for the exact prompt, memory and scoring paths.

## Repository organization

```text
AdeSEG/
├── modeling/
│   ├── modules/           # Research modules
│   │   └── fgpi/          # multiscale point generation
│   ├── memory/            # feature fusion, spatial RoPE, and memory positions
│   ├── backbones/         # Lean-SAM2 / MedSAM2 model interfaces
│   ├── inference/         # mask and memory routing integrations
│   ├── prompts/           # saved prompt validation and replay
│   ├── losses/            # supervised and preservation objectives
│   ├── training/          # trainers, split validation, and run tracking
│   ├── evaluation/        # segmentation and temporal metrics
│   └── research/          # dataset and experiment contracts
├── datasets/              # frame/annotation manifest loading
├── scripts/               # executable experiment commands
├── tests/                 # CPU and integration regressions
└── external/              # pinned author implementations
```

The trainable memory adapter lives in `modeling/memory/memory_feature_fusion.py`.
See the [project structure guide](modeling/README.md) for the
training, inference, and FGPI experiment paths.

## Start here

[Experiment commands](scripts/README.md)

```bash
git clone --recurse-submodules https://github.com/aCoderChild/AdeSEG.git
cd AdeSEG
python -m pip install -r requirements.txt

python -m pytest -q tests
python -m scripts.export_yolo_detections --help
python -m scripts.evaluate_fgpi_tamp_video --help
```

### Apple Silicon device selection

General inference and training entrypoints accept `--device auto` (the
default), which selects CUDA when available, then Apple MPS, then CPU. On a
Mac with MPS, the resolved device is recorded as `mps`; `--device mps` remains
available when an explicit accelerator declaration is required. CUDA-only
profiling and GPU preflight tools intentionally keep their CUDA requirement.

## Research and history

The primary research task is video **polyp** segmentation. PolypGen colonoscopy data does not alone validate adenoid segmentation. Historical baseline results and early methodology drafts are preserved separately on the [backup branch](https://github.com/aCoderChild/AdeSEG/tree/backup/experiment-full-20261118/reports). Current methodology descriptions are separated from numerical results.
