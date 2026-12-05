# FGPI + TTMR handoff for YOLO failures

Historical handoff updated 2026-11-26. The [December pipeline](ARCHITECTURE_PIPELINE.md)
documents the current run configuration.

## Current review state for continuation

The implementation is currently **box-free FGPI acquisition followed by one
SAM 2 prompt and causal Lean-SAM2 propagation**. YOLO is optional evidence in
the acquisition score. It does not condition FGPI points or the decoder path.

### Problems found

1. **Acquisition is the first failure.** The v6 runner admitted frame index 1
   in both evaluation sequences. Sequence 11 had no annotated target on that
   frame. Sequence 23 had an annotated target, but initialization Dice and IoU
   were zero. The admission weights were 0.6394 and 0.4231 respectively.
2. **The admission policy now accumulates evidence across frames.** Each
   decoded candidate produces an uncalibrated admission weight. The runner
   updates a bounded evidence state with decay `0.30` and admits the first
   frame whose state reaches the fixed threshold `0.65`. There is no
   sequence-specific random draw.
3. **The evidence is partly correlated.** FGPI objectness, dense foreground
   support, and the selected points come from the same frozen-feature head.
   Diffuse foreground responses can therefore support an oversized decoded
   mask. The extent term is a soft preference, not an independent validator.
4. **Propagation inherits the initial error.** After admission, the runner
   has no later reacquisition or correction loop. Lean-SAM2 replays
   the selected points through `direct_prompt` and stores the resulting
   prediction in conditioning memory. v6 produced 91/92 empty-frame false
   alarms on Sequence 11 and 19/20 on Sequence 23.
5. **TTMR cannot repair a wrong cold start by itself.** The matched same-prompt
   TTMR comparison was effectively flat at weighted present-frame Dice
   (0.1034163 with TTMR versus 0.1034229 without it). TTMR changed history
   selection, but it did not change the initial prompt.
6. **The written formula had drifted from the code.** The current runner uses
   multiplicative objectness, soft foreground-map IoU, and extent support,
   followed by a YOLO containment logit shift. Its documented center is 0.20
   and temperature is 0.12. The previous 0.50/0.07 formula was stale.

### Module map

| Stage | Attached modules and entry points | Role |
| --- | --- | --- |
| Early evidence | `modeling/modules/fgpi/acquisition_head.py`, `modeling/modules/fgpi/__init__.py` | Predict objectness and dense foreground support, then select box-free positive/negative points. |
| Candidate decoding | `scripts/export_lean_fgpi_prompts.py`, native SAM 2 decoder | Decode one point-prompted candidate mask and compute the continuous acquisition score. |
| Optional detector evidence | YOLO records consumed by `score_acquisition()` | Use only the first successful box as evidence on its source frame, in both live and replay modes. |
| Prompt handoff | `scripts/export_lean_fgpi_prompts.py`, Lean-SAM2 `direct_prompt` path | Encode the admitted mask and points into the initial conditioning memory. |
| Propagation | native Lean-SAM2 encoder/decoder and `TARR` routing | Propagate the initialized object causally across frames. |
| Memory management | Native `TAMP`, `TCIM`, and insurance path in `external/Lean-SAM2/sam2/modeling/sam2_base.py` | Prune, condense, and retain temporal context after acquisition. |
| TAMP anchor initialization | `modeling/inference/prompt_anchor_runtime.py` | Use the frozen FGPI mask to seed native TAMP anchors. |
| Evaluation | `scripts/evaluate_fgpi_tamp_video.py` | Measure acquisition, propagation, and false alarms in one run. Earlier comparisons are recorded in the Drive receipts. |

### Implemented repair boundary

The active route uses native TAMP, TCIM, and TARR with a single fixed-budget
retention step. The box-free FGPI candidate path uses an uncalibrated
continuous admission weight and a bounded running evidence state before
selecting the initialization frame. The historical matched evaluation is
recorded below. Predicted-to-annotated area ratio and centroid drift are
unavailable in that evaluation output.

## Implemented architecture

```mermaid
flowchart LR
    A[Current frame] --> B[Box-free FGPI on early features]
    A --> C[Optional YOLO until first box]
    B --> D[SAM 2 decodes one point-prompted mask]
    B --> E[Soft acquisition score]
    C --> E
    D --> E
    E --> F{Admit candidate?}
    F -->|Defer| G[Try next frame]
    F -->|Admit| H[Condition Lean-SAM2 memory]
    H --> I[Causal Lean-SAM2 propagation]
    K["Memory: modified TAMP score + native retention, TCIM and insurance"] --> I
    N[TARR encoder routing] --> I
```

FGPI predicts frame objectness $o$ and dense foreground probabilities $F$ from
frozen early Lean-SAM2 features. It selects positive and negative points
independently of YOLO. The decoder receives those points and yields one candidate
mask $M$. The dense map checks foreground extent beyond the sparse prompts. It
shares the acquisition head with point selection, so correlated errors remain
possible. The score uses no point-to-mask check.

For a usable candidate at frame $t$, the runner applies a sigmoid to obtain
the uncalibrated admission weight $w_t$.

$$
\begin{aligned}
s &= o\,\mathrm{sIoU}(F,M)\,e,\\
e &= \left(\min\left(1,\frac{\operatorname{mean}(F)}
    {\operatorname{mean}(M)}\right)\right)^{0.5},\\
w_t &= \sigma\!\left(\frac{s-0.20}{0.12}
    +1.5c_{\mathrm{YOLO}}(2q-1)\right).
\end{aligned}
$$

Here $M$ and the YOLO box $B$ are expressed as coverage on the foreground
map grid, $q$ is decoded-mask containment inside the box, and the YOLO term is
zero when no detection is available. Detector agreement adds evidence
continuously. The same decoder path handles every frame. A missing prompt or
empty mask defers acquisition.

The runner accumulates the uncalibrated admission weight $w_t$ with decay
$d=0.30$:

$$
E_t = dE_{t-1} + (1-d)w_t,
\qquad E_0=0.
$$

It admits the first candidate whose evidence state reaches the fixed threshold
$0.65$. The evidence state is a selection heuristic, not a calibrated
probability.

The first successful live YOLO box ends detector calls. FGPI acquisition can
continue on later frames without reusing that box. Admission then freezes the
selected points and mask, replays the prompt to condition memory, and lets
Lean-SAM2 propagate forward. Acquisition scoring ends at this handoff.

- **TAMP** uses frozen-mask foreground anchors and native attention for
  target-aware memory pruning.
- **TCIM** condenses temporal context using visibility and retains selected
  high-confidence entries in its insurance bank.
- **TARR** routes encoder computation. The active route uses native
  conditioning, object pointers, and a single fixed-budget retention step.

`scripts/evaluate_fgpi_tamp_video.py` uses box-free FGPI acquisition and
evaluates one propagation path. Optional detector inputs supply evidence
to the admission score. Labels enter after inference for evaluation.

## November 26 bounded-evidence evaluation

The v7 matched run used protocol
`adeseg_lean_acquisition_fgpi_frozen_initial_mask_v6` with the native Lean-SAM2
backbone and fixed TAMP, TCIM, TTMR, and TARR settings. The output is preserved
under `outputs/experiment/fgpi_seq11_seq23_native_20261126_v7_bounded_evidence`.

| Sequence | Acquisition result | Evidence | Weight | Initialization Dice | Initialization IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| 11 | frame 7 admitted | 0.7021 | 0.7576 | 0.2660 | 0.1534 |
| 23 | learned abstention | 0.0986 | — | — | — |

The full TTMR arm reached present-frame weighted Dice/IoU of 0.06164/0.03377
with 90 empty-frame false alarms. The matched no-TTMR arm reached
0.06164/0.03377 with the same 90 empty-frame false alarms. Sequence 11
present-frame Dice/IoU was 0.07796/0.04271 with TTMR and
0.07796/0.04271 without TTMR. Sequence 23 had no initialized prediction, so
its present-frame Dice/IoU was 0/0 in both arms. The receipts record native
TTMR as live with zero fallback events. Predicted-to-annotated area ratio and
centroid drift are unavailable in this evaluator output.

## November 26 visible-field repair and matched point-count controls

The implemented repair computes a visible-field eligibility mask from each
source RGB frame and restricts automatically selected positive and negative
FGPI points to that field. It does not alter image pixels or the SAM 2
decoder. The four matched output roots are:

- `outputs/experiment/fgpi_seq11_seq23_native_20261126_v8_unrestricted`
- `outputs/experiment/fgpi_seq11_seq23_native_20261126_v8_visible_field`
- `outputs/experiment/fgpi_seq11_seq23_native_20261126_v8_unrestricted_3plus3`
- `outputs/experiment/fgpi_seq11_seq23_native_20261126_v8_visible_field_3plus3`

| Run | Seq. 11 acquisition | Init. Dice / IoU | Seq. 11 propagated Dice / IoU | Equal-sequence present Dice / IoU | Empty-frame false alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| unrestricted 1+1 | frame 7 | 0.2660 / 0.1534 | 0.0795 / 0.0435 | 0.0390 / 0.0214 | 90 |
| visible-field 1+1 | frame 13 | 0.1770 / 0.0971 | 0.0741 / 0.0405 | 0.0344 / 0.0188 | 90 |
| unrestricted 3+3 | frame 2 | 0.4558 / 0.2952 | 0.0930 / 0.0525 | 0.0478 / 0.0271 | 90 |
| visible-field 3+3 | frame 2 | 0.3546 / 0.2155 | 0.0077 / 0.0053 | 0.0051 / 0.0034 | 0 |

Sequence 23 learned abstention in all four runs. TTMR and the matched
no-TTMR arm were effectively identical in each run. The visible-field filter
removes border candidates, but it does not improve end-to-end Dice under this
protocol. In the 3+3 control, unrestricted background points provided useful
suppression despite including border locations, while visible-field background
points produced zero empty-frame false alarms but allowed severe target loss
during propagation. The remaining limiting factor is automatic positive-point
placement and prompt-to-mask propagation, not the absence of a background
token path.

## Earlier cropped Sequence 23 run (November 26, additive score)

The cropped Sequence 23 hybrid run processed YOLO frames 0–14 and admitted
the box-free prompt at frame 14 with an admission weight of 0.6845. It emitted
41 post-initialization masks. Initialization Dice was 0.0000, propagated
present-frame Dice was 0.1003, full present-frame Dice was 0.0836, and 11 of
20 empty frames had false alarms. This verifies the routing and shows that
the score admitted a spatially wrong mask. The run recovered from a short-name
Hydra config warning through the explicit config directory.

Inputs were the Sequence 23 `runs/fgpi_seq23_crop430_20261126/`
image and label manifests, the PolypGen YOLOv8n checkpoint, the Lean-SAM2
Hiera-B+ checkpoint, and the `runs/fgpi_acquisition_20261125/fgpi_acquisition.pt`
checkpoint. The manifests cover frames 0–55 and already use the
`[430, 0, 1280, 720]` crop that removes the inset.

Sequence 11 over-segmentation remains unresolved. Dense foreground overlap
can penalize spill at acquisition when FGPI localizes the target. The earlier
run also shows spill during propagation, where the acquisition score is no
longer applied. The earlier TTMR route could change which history was
retained, and its anchors could inherit a poor initialization.

## Literature

Lean-SAM2 defines the native roles of TAMP, TCIM, and TARR. DEVA supports the
separation of image-level discovery from video propagation, and SAM 2 provides
the prompted streaming-memory backbone. PolypGen combines multi-centre still
images and annotated sequences, which makes sequence-level, held-out
evaluation appropriate for transfer from a still-image-trained FGPI head.
These sources motivate the architecture. The acquisition weights and extent
of drift reduction require separate validation.
[Lean-SAM2](https://arxiv.org/abs/2607.19811) ·
[DEVA](https://openaccess.thecvf.com/content/ICCV2023/html/Cheng_Tracking_Anything_with_Decoupled_Video_Segmentation_ICCV_2023_paper.html) ·
[SAM 2](https://arxiv.org/abs/2408.00714) ·
[PolypGen](https://www.nature.com/articles/s41597-023-01981-y)

## November 27 implementation and verification

The evaluator now supports an optional frozen logistic admission calibration
trained from candidate quality features. It is provenance-checked and remains
optional because its replay rejected Sequence 23 and delayed Sequence 11 until
frame 165, where the ground truth was empty. The opt-in recovery path checks propagated
masks before the native memory encoder, masks out the invalid endoscope border,
and either re-runs clustered FGPI prompts or skips the spatial memory write.

The matched replay used the same frozen automatic prompts in both arms.
Recovery used the Kvasir-trained FGPI head. Empty prediction and empty
ground truth contribute Dice 1 to the full-timeline mean.

| Run | Sequence | Present-frame Dice | Full-timeline Dice | Empty-frame false alarms |
| --- | --- | ---: | ---: | ---: |
| Automatic baseline | 11 | 0.0103 | 0.4096 | 0 / 92 |
| Automatic baseline | 23 | 0.0595 | 0.3596 | 2 / 20 |
| Pre-write FGPI recovery | 11 | 0.0794 | 0.0561 | 90 / 92 |
| Pre-write FGPI recovery | 23 | 0.1609 | 0.1213 | 19 / 20 |

Recovery improved overlap on polyp-present frames and substantially increased
false alarms. The automatic baseline exceeds both recovery runs on full-timeline
Dice. The two sequences have already been inspected, so these comparisons are
diagnostic. The automatic pipeline lacks a validated gain.

## November 25 Experiment Notes

### Research question

The intended use of FGPI is to recover a polyp when YOLO fails to produce a
usable box. The design constraints are causal propagation, no re-prompting,
no explicit binary validity gate, and no restoration of the removed RMFA
module. TTMR should preserve and refine the target representation after it has
been acquired.

### Original implementation boundary

The original FGPI implementation was **box-conditioned**. `FGPI.construct(...)`
requires `box_xyxy`, and its positive and negative points are selected from
box-derived geometric regions and frozen early features. It cannot construct a
prompt when YOLO produces no box. A wrong box can also place the positive
anchor on background.

The earlier TTMR implementation ranked historical Lean-SAM2 memory tokens
after initialization. Acquisition was responsible for discovering the object.

At the time, the proposed repair was box-free acquisition followed by
propagation through the earlier memory route.

### Evidence from the inspected run

Source run:

`/Users/maianhpham/Library/CloudStorage/GoogleDrive-phammaianh11102005@gmail.com/My Drive/AdeSEG/outputs/experiment/polypgen21_fgpi_ttmr_ablation_rmfa_free_20261124_v1`

Matched present-frame Dice and empty-frame false alarms were:

| Arm | Seq. 11 Dice | Seq. 23 Dice | Seq. 11 empty false alarms | Seq. 23 empty false alarms |
| --- | ---: | ---: | ---: | ---: |
| FGPI + TTMR | 0.3184 | 0.2950 | 91 | 19 |
| TTMR only | 0.2322 | 0.2963 | 91 | 19 |
| FGPI only | 0.2074 | 0.1061 | 91 | 19 |
| Neither | 0.2124 | 0.0924 | 91 | 19 |

Seq. 11 shows a useful interaction between FGPI and TTMR. The earlier soft
FGPI trace also showed progressive over-segmentation: at frame 60 the soft
prediction covered 88,792 pixels versus 8,455 annotated pixels, with its
centroid about 185 pixels to the right of the target. At frame 100 it still
covered 46,024 pixels versus 2,057 annotated pixels.

Seq. 23 shows a strong TTMR effect, but this run does **not** test a missing
initial YOLO box. Its receipt records an automatic prompt at frame 0 and a
successful native TAMP initialization. The observed result supports
propagation after acquisition, not box-free acquisition.

### Earlier learned acquisition integration

The earlier integration kept box-conditioned FGPI when YOLO returned a box.
When YOLO has no box, or a box-conditioned decode is empty, a trained
acquisition head predicts foreground logits and frame-level objectness from
the frozen Lean-SAM2 image features. Kvasir-SEG masks supervise the spatial
head, and background crops supervise the no-object case. FGPI selects diverse
positive and negative points from thresholded candidates and initializes the
native SAM 2 prompt once. TTMR then propagates the accepted initialization.

The objectness and spatial confidence gates are applied before point
selection. No externally supplied foreground-score map is consumed at runtime.

### Earlier experiment proposals

1. **Cold start:** remove the first valid YOLO box for seq. 11 and seq. 23.
   Run box-free FGPI, then TTMR after the first acquired mask.
2. **Detector dropout:** initialize normally, then hide YOLO boxes after
   acquisition to measure propagation independently.
3. **Controls:** current box-conditioned FGPI + TTMR, box-free foreground
   acquisition alone, and box-free acquisition + TTMR. Keep native SAM 2,
   token budget, image resolution, and post-processing fixed.
4. **Metrics:** first-target acquisition delay, target overlap at acquisition,
   present-frame Dice, false alarms on empty frames, predicted/annotated area
   ratio, centroid drift, retained-token count, and latency.
5. **Interpretation:** report oracle initialization separately from detector
   initialization. A result from the current frame-0 prompt experiment cannot
   be used as evidence that FGPI recovers a missing YOLO box.

### Literature position

SAM 2 supports prompted streaming memory, STCN and CFBI support
correspondence-weighted foreground/background memory matching, Accel supports
current-frame correction of accumulated temporal error, and DEVA supports
combining propagation with image-based discovery. These papers motivate the
two-stage design, but none validates this exact FGPI score or proves recovery
on AdeSEG/PolypGen. The box-free FGPI extension requires its own ablation.

### Implementation files

- `docs/methodology/FGPI.md` documents box-free prompt acquisition.
- `scripts/evaluate_fgpi_tamp_video.py` runs acquisition, propagation, and scoring.
- `modeling/modules/fgpi/acquisition_head.py` defines the FGPI head, point selection,
  and admission score.
- `modeling/inference/prompt_anchor_runtime.py` seeds TAMP anchors from the frozen mask.
- `docs/methodology/TAMP.md` documents the integrated memory path.
