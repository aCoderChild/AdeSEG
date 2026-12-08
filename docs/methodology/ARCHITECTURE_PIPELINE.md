# AdeSEG automatic video segmentation pipeline

## Current Chapter 3 pipeline

Multiscale CAPG (FGPI) points and a YOLO box supply independent inputs during
automatic initialization. Lean-SAM2 replays the accepted seed mask and
propagates forward using native memory attention and mask decoding. CAMU
enriches the native memory features written during propagation.

For the Chapter 3 configuration, supply the CAMU checkpoint and replay the
frozen automatic mask with `--automatic-mask-reprompt` in
`python -m scripts.evaluate_lean_fusion_video infer`.

```mermaid
flowchart TD
    I["Sequence frames in order"] --> P["Multiscale CAPG points and optional YOLO box"]
    P --> S["Decode, admit and freeze an automatic seed mask"]
    S --> M["Lean-SAM2 temporal memory"]
    F["Current frame features"] --> D["Native memory attention and mask decoder"]
    M --> D
    D --> W["Native memory encoder"]
    W --> C["CAMU memory feature fusion"]
    F --> C
    C -->|Next frame| M
    S --> O["Exported masks"]
    D --> O
    O --> E["Offline scoring across the full timeline"]
    G["Reference masks"] --> E
```

On the matched 21-sequence PolypGen comparison, disabling recovery raised
full-timeline mean Dice from 0.65592 to 0.66172 and reduced polyp-present mean
Dice from 0.61384 to 0.59954. Both runs initialized 20 sequences. This
comparison used the recovery-off setting before the branch was removed.
[Run summary](../../runs/chapter3_recovery_off_7Nhl50/summary.json)

## Historical learned recovery pipeline

This diagram follows multistage FGPI point prompting and the shared linear
quality scorer in `polypgen21_yolo_shared_linear` and its matched CVC and
LDPolyp development runs. Their frozen acquisition receipts use the previous
frame's ranked winner for temporal confirmation. The current exporter also
keeps each eligible prompt type's preceding candidate, allowing a point-only
proposal to confirm even when the previous frame ranked a box first.

```mermaid
flowchart TD
    subgraph Init["Automatic acquisition until a seed is confirmed"]
        I["Image-only frames in sequence order"] --> E0["Frozen Hiera-B+ image encoder and FPN"]
        I --> Y["YOLOv8n box"]
        E0 --> F0["Multiscale FGPI<br/>32-, 64-, 256-channel FPN maps to foreground and background points"]
        F0 --> P["Build point-only, box-only and joint proposals when available"]
        Y --> P
        P --> D0["Native prompt encoder and mask decoder<br/>Isolated state per proposal"]
        D0 --> A{"Decoded seed passes quality and temporal checks?"}
        A -->|No| Scan["Advance to the next image, if available"]
        Scan -->|Next frame| I
        A -->|Yes| S["Freeze mask and availability frame"]
        S --> M0["Replay mask as native conditioning"]
    end

    subgraph Track["Causal propagation at frame t"]
        It["Current image"] --> E["Frozen Hiera-B+ image encoder and FPN"]
        H["Retained memory from earlier frames"] --> R["Native memory attention"]
        E --> R
        R --> N["Native propagated mask, presence and pointer"]
        E --> F["Multiscale FGPI points and quality"]
        F --> C["Decode point candidates with native SAM heads<br/>One memory-conditioned decode and one image-only decode"]
        R --> C
        E --> C
        N --> V["Expected Dice gain over native<br/>Learned presence and shared mask-quality scores"]
        F --> V
        C --> V
        X["Empty option when native mask has foreground"] --> V
        Ht["Previous frame's empty vote"] --> O
        V --> O["Select native, point correction or empty<br/>Gain margin and two-frame confirmation for empty"]
        O --> W["Native memory encoder<br/>Current image features, selected mask and presence"]
        E --> W
        W --> M["Store current memory features and positions"]
        O -->|Selected object pointer| M
        M -->|For the next frame| H
    end

    M0 --> H
    M0 --> Png["Saved predictions at and after availability"]
    O --> Png
    Png --> Sc["Offline full-timeline scoring"]
    Scan -->|Sequence ends without a seed| Sc
    GT["Reference masks"] --> Sc
```

- **Multistage FGPI point generation.** The frozen encoder provides three FPN
  maps with 32, 64 and 256 channels. FGPI aligns them on the middle grid,
  projects each stage to 32 channels with a 1x1 convolution, and concatenates
  the projections. A convolutional head predicts foreground and background
  heatmaps. FGPI selects spatially separated points from these maps and sends
  them to the native prompt encoder during acquisition and recovery. The point
  generator takes only FPN features and the visible-field mask. YOLO supplies
  a separate box input during acquisition.
- **Acquisition.** FGPI and YOLO supply independent image-derived inputs.
  The exporter decodes available point-only, box-only and joint candidates
  in isolated states and ranks them using candidate-specific decoder
  outputs. Confirmation can delay the availability of the frozen seed.
  The scorer treats missing predictions as empty, including every frame
  when acquisition fails.
- **Learned recovery.** The native prediction is the default. When FGPI
  supplies points, the learned path evaluates both prompted decodes in the
  same frame. The scorer combines estimated presence with a shared linear
  quality score of each mask. The quality score uses decoder IoU,
  object-presence logit, and agreement with the foreground and background
  points. An alternative must clear the frozen expected Dice margin of 0.44.
  A winning empty option requires two consecutive votes. YOLO serves
  acquisition only.
- **Memory update.** The same selected mask, presence and object pointer
  determine the exported prediction and current tracker state. The native
  memory encoder receives image features, the selected mask and presence.
  Lean-SAM2 stores the matching pointer and manages earlier entries through
  its existing retention policy. The optional multiscale residual memory
  fusion adapter was disabled for this run.
- **Inference boundary.** The run receipt records
  `labels_read_during_inference: false`. Reference masks enter the offline
  scorer after prediction. Establishing independence of the reused YOLO
  checkpoint from the evaluation sequences requires its training provenance.

## Historical learned PolypGen runs

| PolypGen run | Full-timeline Dice | Present-frame Dice | Initialized | Empty-frame false alarms |
| --- | ---: | ---: | ---: | ---: |
| Shared linear scorer and multistage FGPI (diagram above) | 0.65225 | 0.60810 | 20/21 | 178/431 |
| Eight-unit quality head with confirmed release | 0.62373 | 0.54097 | 18/21 | 89/431 |
| Earlier learned recovery with the same frozen seeds | 0.63629 | 0.55823 | 18/21 | 93/431 |
| Best verified causal reference, sparse guarded FGPI | 0.71394 | 0.69846 | 21/21 | 171/431 |

- **Seed admission.** The shared linear run never confirmed a seed for seq10.
  It scored 0.72000 on the full timeline from 18 correctly empty predictions
  in 25 frames, with zero Dice across seven polyp-present frames. Seq6
  initialized on a labeled-empty frame and scored 0.08149 full-timeline Dice.
- **Correction reliability.** The shared linear run accepted 15
  memory-conditioned FGPI corrections, two image-only corrections, and 44
  empty writes. Ten of the 17 point corrections produced false alarms. Seq13
  used the same seed as the stronger guarded run and fell from 0.57648 to
  0.18466 full-timeline Dice. Its first accepted FGPI correction occurred on
  a labeled-empty frame.
- **Evidence for point prompts.** On four CVC development clips with matched
  seeds, two accepted current-frame FGPI writes on one clip raised mean Dice
  from 0.73536 to 0.76126. Dice on the frame following the second write rose
  from 0 to 0.80761 in the matched comparison. This shows that FGPI can help
  the temporal trajectory on these clips. The incremental effect of adding
  the extra FPN stages remains unmeasured.

[Shared linear initialization](../../runs/holdout_recovery_20261206/independent_yolo/polypgen21_yolo_shared_linear_initialization/receipt.json) ·
[Shared linear scores](../../runs/holdout_recovery_20261206/independent_yolo/polypgen21_yolo_shared_linear_scores/scores.json) ·
[CVC development rollout](../../runs/holdout_recovery_20261206/independent_yolo/development_shared_linear.json)

## Historical development recovery ablation

All four arms hold initialization and the three-scale fusion checkpoint fixed.
Five of 16 sequences initialized. The cohort contains 96 present and 138 empty
frames. The `frame_only` arm exports accepted masks while the memory encoder
still uses the native prediction. The `memory` arm also encodes accepted
corrections. The `blend` arm interpolates native and candidate mask logits
after acceptance, subject to point support and overlap with the candidate.

| Recovery mode | Full-timeline Dice | Present-frame Dice | Empty-frame false alarms |
| --- | ---: | ---: | ---: |
| Off | 0.84047 | 0.57022 | 10 |
| Frame only | 0.87694 | 0.71609 | 10 |
| Memory | 0.88469 | 0.74711 | 10 |
| Blend | 0.88469 | 0.74711 | 10 |

Memory writeback adds 0.00775 full-timeline Dice over frame-only recovery
on this cohort. These are development results with the FPN scales and
fusion checkpoint held fixed. [Matched development run](https://wandb.ai/adenoid-hypertrophy/multi-scale/runs/6fzh1pwp)

## Earlier PolypGen recovery ablations

### Historical v23 mapping

The historical run reached 0.75922 full-timeline Dice with the same backbone,
dense propagation and Lean-SAM2 memory stages. After initialization,
YOLO-assisted recovery replaced exported masks. Memory continued to use native
propagation predictions with learned multiscale fusion. In the writeback path
above, accepted FGPI corrections supply both the exported mask and the state
written to memory. The historical score compares complete systems with
different prompting and memory policies.

Both Dice columns weight sequences equally. The three causal variants use
identical frozen initial masks, the same FGPI and fusion checkpoints and the
same PolypGen YOLOv8n checkpoint (`858dfcffa134`). The development runs use
detector checkpoint `32a6c3acf789`.

| Protocol | Full-timeline Dice | Present-frame Dice | Empty-frame false alarms |
| --- | ---: | ---: | ---: |
| [FGPI memory, fixed points](https://wandb.ai/adenoid-hypertrophy/multi-scale/runs/n77twag5) | 0.70787 | 0.68927 | 170 |
| [FGPI memory, variable points](https://wandb.ai/adenoid-hypertrophy/multi-scale/runs/fcmm40oc) | 0.70787 | 0.68927 | 170 |
| [FGPI memory, blend](https://wandb.ai/adenoid-hypertrophy/multi-scale/runs/qiiyvhab) | 0.70791 | 0.68932 | 170 |
| Historical v23 output recovery | 0.75922 | 0.73483 | 141 |

- **Variable point budgets** reduced insufficient-token rejections from 362
  to 145. The same 24 corrections were accepted and all 2,012 saved
  predictions were byte-identical.
- **Blending** applied twice and added 0.000043 full-timeline Dice. Selective
  replacement is the simpler main result.
- **Seq10** scored 0.57585 full-timeline Dice and 0.48517 present-frame Dice,
  with seven empty-frame false alarms and zero accepted FGPI corrections.
  This sequence gives no evidence of a writeback effect because no correction
  reached the memory encoder.
- **Comparison and attribution.** Historical v23 uses post-initialization YOLO
  evidence to select replacement output masks. Its score compares whole
  recovery strategies.
  Isolating the contribution of multiscale points requires matched single-
  and multiscale FGPI controls with the same detector, candidate policy and
  propagation. External generalization remains untested by these runs.
