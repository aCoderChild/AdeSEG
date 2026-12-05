# Historical FGPI implementation notes

These notes describe an earlier point-only acquisition policy. See the
[current FGPI implementation](FGPI.md) for the December experiment.

The experiment used a box-free acquisition path. The earlier detector-conditioned
pseudo-anchor design is retained only as historical context in
`FGPI_TTMR_YOLO_FAILURE_HANDOFF_20261125.md`.

## Acquisition contract

FGPI reads the pinned Lean-SAM2 early image features and predicts a dense
foreground/objectness map. It selects a fixed budget of positive and negative
pixel points directly from those features. It does not receive a detector box
and does not construct box-derived anchors.

The native decoder is called with the selected points and `box=None`. The
resulting candidate mask is scored using the learned objectness and dense
foreground support. Optional YOLO output may contribute independent detector
support to the score. It is never passed to the decoder and cannot create a
prompt by itself.

The admission probability is a temperature-scaled sigmoid

```text
score = objectness * soft_foreground_iou + 0.10 * detector_support
p_admit = sigmoid((score - 0.50) / 0.07)
```

A reproducible per-sequence draw admits or defers the candidate. Deferred
frames are retried until a candidate is admitted or the source sequence is
exhausted. The exporter freezes the selected points, mask, source-image hash,
checkpoint hashes and admission receipt.

The checkpoint retains the objectness and area cutoffs from acquisition-head
calibration. Runtime uses the checkpoint's foreground and background cutoffs
for point eligibility and the score above for mask admission.

## Provenance and boundaries

- Prompt mode is `box_free` and the prompt has no `box_xyxy` value.
- Ground-truth masks are excluded from acquisition manifests.
- Native TAMP prunes memory using target evidence, while TCIM condenses
  temporal memory and retains insurance entries, and TARR routes encoder
  computation. The frozen initial mask seeds TAMP anchors for the native
  retention pass.
- Memory fusion enriches later native memory writes with a bounded,
  same-shape residual. It does not alter the initial decoder output.

## Evaluation

`scripts/evaluate_fgpi_tamp_video.py` freezes acquisition and evaluates one
integrated FGPI and TAMP run. Report acquisition coverage, initial-mask
quality, propagated metrics and deferred frames.
