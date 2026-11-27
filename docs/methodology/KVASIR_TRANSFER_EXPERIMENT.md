# Kvasir-only memory fusion transfer experiment

## Frozen stages

1. Download official Kvasir-SEG archive into the Drive experiment directory.
2. Audit decoded image hashes and close dHash matches against available
   PolypGen images. Keep near-duplicate Kvasir components in one partition.
   Freeze deterministic 799-image TRAIN and 201-image DEV partitions.
3. Freeze SAM2.1 Hiera-B+ and author Lean-SAM2 bypass. Capture independent
   box-prompted Kvasir images; generate native predicted-mask memory and a
   separate GT-mask-conditioned teacher. Reset native SWR runtime before
   every image, and require captured tensors to match fresh-runtime recapture.
   Never feed teacher memory back.
4. Train a fresh early-feature memory fusion adapter for five epochs. Use
   the representable clipped teacher target and native-memory preservation.
   Static images provide memory distillation, not temporal training.
5. Select output projection scale from 0.25, 0.5, and 1.0 using Kvasir DEV
   reconstruction loss only. Compare against the zero-residual control.
   Freeze the selected checkpoint before PolypGen inference or scoring.
6. Recover original PolypGen files and require byte hashes to match stored
   historical input receipts. Repeat image overlap audit on original images;
   any detected cross-dataset match blocks evaluation and requires retraining.
7. Run native/identity smoke checks, then trained fusion on all original 21
   eligible sequences. Preserve original timeline and initial GT mask. Run
   matched native Lean B+ control and score saved binary masks independently.

## Interpretation

Historical 0.710224 Dice uses official SAM2.1 Hiera-Tiny, CPU FP32, and an
initial GT mask. Current architecture uses Hiera-B+ and Lean-SAM2. Comparison
against Tiny measures whole-system differences; matched Lean B+ isolates
the fusion intervention. Report device/runtime differences explicitly.

Primary endpoint is equal-sequence mean Dice over GT-present post-prompt
frames. Report frame-weighted Dice separately and false alarms on empty
frames. Do not pool empty-frame perfect scores into present-frame Dice.

GT initial masks reproduce an oracle-prompt benchmark, not an automatic
YOLO/FGPI prompt benchmark. No GT labels are read during propagation after
the frozen initial mask. Annotation-bearing manifests belong to preparation
and independent scoring only.

Previously inspected PolypGen is an external evaluation cohort, not a
retrospectively untouched test set. Image similarity checks cannot establish
patient independence. Frozen author bypass training provenance is inherited
from the author release; only the new fusion adapter is trained here.

Kvasir DEV memory reconstruction improvement does not establish temporal
segmentation or Dice improvement. Report observed results, including losses
or failed checks; do not select another checkpoint using PolypGen outcomes.

## Commands

Run from a frozen source checkout. Set `OUT` to the Drive experiment
directory, `BACKBONE` to the SAM2.1 B+ checkpoint, and `ORIGINAL` to the
recovered original `PolypGen2021_MultiCenterData_v3` directory.

```sh
python -m scripts.kvasir_memory_experiment prepare --output "$OUT" --polypgen data/positive_cropped
python -m scripts.kvasir_memory_experiment capture --output "$OUT" --checkpoint "$BACKBONE" --device mps
python -m scripts.kvasir_memory_experiment fit --output "$OUT" --checkpoint "$BACKBONE" --device mps --epochs 5
python -m scripts.kvasir_memory_experiment validate --output "$OUT" --device mps
python -m scripts.evaluate_kvasir_transfer prepare --output "$OUT" --data "$ORIGINAL"
python -m scripts.evaluate_kvasir_transfer evaluate --output "$OUT" --checkpoint "$BACKBONE" --arm native --smoke
python -m scripts.evaluate_kvasir_transfer evaluate --output "$OUT" --checkpoint "$BACKBONE" --arm identity --smoke
python -m scripts.evaluate_kvasir_transfer evaluate --output "$OUT" --checkpoint "$BACKBONE" --arm fusion --smoke
python -m scripts.evaluate_kvasir_transfer evaluate --output "$OUT" --checkpoint "$BACKBONE" --arm fusion
python -m scripts.evaluate_kvasir_transfer evaluate --output "$OUT" --checkpoint "$BACKBONE" --arm native
```

Outputs refuse overwrites. Failed attempts must retain their receipts and
logs; use a new explicitly identified attempt directory when rerunning.
