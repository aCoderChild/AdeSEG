# FGPI - Feature-Guided Prompt Initialization

## Objective

FGPI acquires an initial SAM 2 prompt from early Lean-SAM2 image features
without using a detector box as a decoder prompt. It is the cold-start stage
for videos whose first usable target frame must be found automatically.

## Acquisition

A learned acquisition head consumes the frozen early FPN feature map. It
predicts a dense foreground probability map and frame-level objectness. FGPI
selects a small, spatially separated set of positive and negative points from
those predictions. The prompt is therefore

\[
\mathcal P_0 = \{P^+, P^-\}, \qquad b_0 = \varnothing.
\]

The native Lean-SAM2 decoder receives only these points. The dense foreground
map evaluates the extent of the decoded mask across the image. The map and
points share an acquisition head, so their errors can be correlated.

The acquisition head is trained with foreground masks and frame-presence
labels. At inference it returns objectness, foreground support, selected point
coordinates, and provenance. If it cannot produce the configured positive and
negative point budget, the frame is deferred.

## Soft admission

The decoded candidate receives a continuous score

\[
s = o\,\operatorname{softIoU}(F, M) + 0.10d,
\qquad p_{\mathrm{admit}}=\sigma\left(\frac{s-0.50}{0.07}\right),
\]

where \(o\) is FGPI objectness, \(F\) is the dense foreground probability,
\(M\) is the decoded mask, and \(d\) is optional independent detector
support. Multiplication limits the score when either presence or mask support
is weak. The sigmoid gives an uncalibrated admission probability. Each video
uses one reproducible draw for all its acquisition attempts.

An accepted candidate initializes Lean-SAM2 memory. A deferred candidate is
retried on the next frame. Detector evidence can change the score, but it
never supplies a box to the decoder and cannot initialize a video by itself.

## Temporal handoff

After admission, Lean-SAM2 propagates the initialized object. TAMP performs
target-aware memory pruning, TCIM condenses temporal memory and retains
selected insurance entries, and TARR routes encoder computation. The frozen
mask seeds [TAMP anchors](TAMP.md) for Lean-SAM2's fixed-budget retention.

## Software interfaces

- `adeseg/modules/fgpi/acquisition.py` contains the acquisition head, gate,
  point selection and soft-candidate construction.
- `adeseg/modules/fgpi/__init__.py` exposes `FGPI.construct_box_free(...)`.
- `adeseg/modules/fgpi/prompts.py` validates box-free provenance and calls the
  native decoder with `box=None`.
- `scripts/export_lean_fgpi_prompts.py` freezes prompts and masks with source
  and checkpoint provenance.
- `scripts/evaluate_fgpi_tamp_video.py` evaluates the integrated FGPI and
  TAMP pipeline.

References: [SAM 2](https://arxiv.org/abs/2408.00714),
[Lean-SAM2](https://arxiv.org/abs/2607.19811).
