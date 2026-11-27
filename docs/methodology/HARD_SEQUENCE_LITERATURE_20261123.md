# Hard-sequence evidence and research directions

This is an exploratory investigation. PolypGen has already been inspected and
is not an untouched test set. All three sequences use the same oracle initial
mask and post-prompt source frames in the saved Lean B+ comparisons. The
sequence-level endpoint averages Dice on ground-truth-present frames; empty
frames are reported separately.

| Sequence | Native Lean Dice | Trained ungated memory fusion Dice | Empty-frame false alarms, fusion |
| --- | ---: | ---: | ---: |
| 11 | 0.2864 | 0.2913 | 90/90 |
| 20 | 0.0000 | 0.0000 | 0/5 |
| 23 | 0.1156 | 0.1157 | 1/14 |

Sequence 11's false alarms and sequence 20's missing masks are different
failure modes. Improving one by always emitting or suppressing foreground is
not adequate. Seq20 decoder tracing found negative object-presence logits and
native suppression of all 35 post-prompt masks. Its 0.342 SAMURAI result uses
the same source prompt and targets, but a different tracker and trimmed local
timeline. Reindexing the fusion run alone reproduced all 35 original masks
and logits. The raw candidates are not proven to recover the object.

Source-timeline fusion replays were verified against saved logits. On seq11,
all 135 present and all 90 empty target frames had positive object-presence
logits and nonempty predicted masks. On seq23, 27/35 present frames had
negative presence logits; 13/14 empty frames had negative logits. These
observations describe model behavior, not proof of the cause of each error.
The seq23 raw-input observer produced 49 records and preserved all saved output
logit hashes; input shapes were early [1,32,256,256], deep [1,256,64,64], and
raw candidates [1,3,256,256].

## Primary literature

1. [SAM 2](https://arxiv.org/abs/2408.00714) supplies the prompted, streaming
   memory architecture and is the common starting point. Boxes plus points are
   supported already; that combination alone is not the FGPI contribution.
2. [PerSAM](https://arxiv.org/abs/2305.03048) uses reference-conditioned
   representations and prompting. FGPI instead forms provisional anchors from
   a detector box; it lacks PerSAM's annotated target reference. Compare FGPI
   against equal-budget geometric and random prompts on the same boxes.
3. [SAMURAI](https://arxiv.org/abs/2411.11922) augments SAM 2 tracking with
   motion and memory selection. Its implementation includes threshold-based
   logic and cannot be represented as the requested threshold-free addition.
   Its result here is a system-level diagnostic, not evidence for an FGPI or TTMR gain.
4. [SAM2Long](https://openaccess.thecvf.com/content/ICCV2025/html/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.html)
   studies accumulation of greedy mask errors using multiple memory pathways.
   Its method and cost differ from TTMR; its benchmark results do not prove
   PolypGen improvement. Its uncertainty selection uses a threshold and is
   not copied here.
5. [Cutie](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html)
   studies object-level memory readout to improve target representation;
   feature-space identity and sequence tracking need independent validation.
6. [CMSA-Net](https://arxiv.org/abs/2602.22821) applies causal multiscale
   aggregation to video polyp segmentation. Its learned temporal aggregation
   and confidence-based reference policy are not the same as this project's
   memory-write adapter or offline TTMR. Its SUN-SEG results do not establish
   transfer to these videos.
7. [SALI](https://papers.miccai.org/miccai-2024/665-Paper2092.html) studies
   short-term alignment and long-term interaction for video polyp segmentation.
   This motivates independent temporal experiments; the implementation here
   is not a reproduction of SALI.

## Module-specific caveats

- FGPI changes the initial detector-based prompt, while the saved 21-sequence
  benchmark starts from an oracle mask. A detector+FGPI run requires its own
  matched detector-box control and cannot be substituted into the oracle result.
- Historical TTMR results require a receipt reporting `integration: live`
  for attribution. The current [TAMP pipeline](TAMP.md) uses Lean-SAM2
  retention with mask-seeded anchors.

Include positive and absent-object examples, freeze selection on held-out DEV,
then evaluate all 21 sequences and independent videos. Report sequence-macro
Dice, empty-frame false alarms, prompt coverage, latency, and memory costs.
No tested method here establishes a 0.77 score.
