# AdeSEG automatic video segmentation pipeline

This diagram follows the completed December 5 causal FGPI runs on PolypGen
and the development cohort. The runs use the pinned Lean-SAM2 Hiera-B+
backbone with the dense image encoder during propagation.

```mermaid
flowchart TD
    subgraph Init["1. Automatic initialization"]
        I["Image-only frames in sequence order"] --> E0["Frozen Lean-SAM2 image encoder and FPN"]
        I --> Y["YOLO box detector"]
        E0 --> F0["Multiscale FGPI positive and negative points"]
        F0 --> P["Point-only candidate"]
        Y --> B["Box-only candidate"]
        F0 --> C["Points plus box candidate"]
        Y --> C
        P --> D0["Native prompt encoder and mask decoder<br/>Isolated state for each available candidate"]
        B --> D0
        C --> D0
        D0 --> A["Rank decoded masks and confirm admission"]
        Y --> A
        A --> S["Freeze one automatic mask and its availability frame"]
        S --> M0["Replay frozen mask into native conditioning memory"]
    end

    subgraph Track["2. Forward propagation at frame t with causal FGPI writeback"]
        It["Current image"] --> E["Frozen dense image encoder and FPN"]
        H["Lean-SAM2 temporal memory from earlier frames"] --> R["Native memory selection and attention"]
        E --> R
        R --> D["Native mask decoder"]
        D --> N["Propagated mask, presence logit, object pointer"]
        E --> F["Current-frame multiscale FGPI points and quality"]
        N --> G{"Qualified points missing from propagated mask?"}
        F --> G
        G -->|Yes| Dc["Native prompt encoder and decoder<br/>Current image features and no-memory embedding"]
        E --> Dc
        Dc --> V{"Decoder quality, point support,<br/>presence and temporal confirmation pass?"}
        N --> V
        prev["Previous emitted mask and pending candidate"] --> V
        V -->|Yes| T["Use candidate mask, presence logit and pointer"]
        V -->|No| K["Keep propagated outputs"]
        G -->|No| K
        T --> O["Selected current-frame outputs"]
        K --> O
        O --> W["Native memory encoder<br/>Current image features, mask and presence"]
        E --> W
        W --> Fm["Three-scale residual memory fusion"]
        E --> Fm
        O -->|Mask and presence| Fm
        Fm --> M["Store current memory features and positions"]
        O -->|Object pointer| M
        M -->|Read on subsequent frames| H
    end

    M0 --> H
    M0 --> S0["Save conditioning prediction when available"]
    O --> PNG["Save thresholded prediction and run receipt"]
    S0 --> Sc["Offline scoring on full source timeline"]
    PNG --> Sc
    GT["Reference masks"] --> Sc
```

- **Initialization.** FGPI and YOLO generate independent inputs to the same
  native prompt encoder. The evaluated configuration decodes the available
  point-only, box-only and combined proposals independently, then ranks and
  confirms candidates using their decoded outputs and image-derived evidence.
  Confirmation can make a frozen mask available after its source frame. The
  runner withholds saved predictions until that availability frame. PolypGen
  initialized 21 of 21 sequences, with 18 box-only and three point-only
  masks selected. The optional `--unified-prompts` path selects prompt inputs
  before a single decode and was disabled in these runs.
- **Frozen mask replay.** The receipts record `mask_reprompt` and
  `automatic_tamp_anchor_source: null`. The frozen mask enters native
  conditioning. Native Lean-SAM2 manages memory on subsequent reads. The
  explicit project hook for seeding TAMP from the frozen mask belongs to
  `direct_prompt`. The receipt's `initialization_only` field covers frozen
  prompt replay. YOLO stops at initialization and FGPI can still prompt a
  recovery candidate later.
- **Point features.** The 352-channel FGPI checkpoint uses the 32-, 64-
  and 256-channel FPN maps aligned to the middle grid. The head projects
  the three maps and predicts positive and negative heatmaps for diverse
  point selection in the visible image field.
- **Recovery and writeback.** A separate point decode runs when a qualified
  proposal has weak support in the native temporal prediction. Acceptance uses
  candidate presence, decoder confidence, positive-point coverage and overlap
  with the previous emitted mask or consecutive candidates. In `memory`
  mode the candidate replaces the current mask, presence and pointer before
  native memory encoding. The correction re-encodes only the current frame.
  Older entries remain subject to Lean-SAM2's native retention policy.
- **Memory features.** On later frames, fusion applies a bounded learned
  residual to the native memory encoder's 64-channel feature map using all
  three FPN levels, selected mask logits and presence. Conditioning memory
  uses the native path. The adapter preserves memory grid geometry and
  positional encodings. Native attention may retain different tokens once
  the features change.
- **Scoring.** The image-only manifest drives inference. The scorer reads
  reference masks after predictions are saved and scores frames without a
  prediction as empty. Detector training-set independence requires separate
  provenance from the inference receipt.

Code references for [initialization](../../scripts/export_lean_fgpi_prompts.py),
[frozen mask replay](../../modeling/prompts/replay.py),
[propagation and scoring](../../scripts/evaluate_lean_fusion_video.py),
[recovery](../../modeling/inference/fgpi_recovery.py),
[FPN alignment](../../modeling/modules/fgpi/acquisition_head.py), and
[memory fusion](../../modeling/inference/memory_fusion_runtime.py).

## Development recovery ablation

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

## PolypGen results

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
- **Comparison and attribution.** The causal result is 0.04213 short of the
  0.75 target. Historical v23 uses post-initialization YOLO evidence to select
  replacement output masks. Its score compares whole recovery strategies.
  Isolating the contribution of multiscale points requires matched single-
  and multiscale FGPI controls with the same detector, candidate policy and
  propagation. External generalization remains untested by these runs.
