# Feature-Guided Prompt Initialization (FGPI)

The December configuration aligns the 32-, 64- and 256-channel Lean-SAM2
FPN maps on the middle grid. A learned head predicts positive and negative
heatmaps and selects spatially separated points within the visible image.
YOLO independently supplies an optional box.

At initialization, the exporter decodes each available point-only, box-only
and point-plus-box proposal through the native prompt encoder and mask
decoder, with a fresh predictor state for each candidate. Admission uses
image-derived evidence and the candidate's own decoder outputs. It freezes
one admitted mask and records the source and availability frames. If no
candidate is admitted, the runner abstains for the sequence.

FGPI and YOLO supply prompts during initialization. Lean-SAM2 propagates
the accepted seed through the sequence using temporal memory.
[Architecture and results](ARCHITECTURE_PIPELINE.md)

## Implementation

- Point heatmaps, quality head and point selection [acquisition_head.py](../../modeling/modules/fgpi/acquisition_head.py)
- Isolated candidate decoding, admission and provenance [export_lean_fgpi_prompts.py](../../scripts/export_lean_fgpi_prompts.py)
- Heatmap training and quality supervision [train_fgpi_acquisition.py](../../scripts/train_fgpi_acquisition.py)
