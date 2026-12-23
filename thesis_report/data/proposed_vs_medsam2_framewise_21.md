# Proposed versus frame-wise MedSAM2 on the common 21-sequence cohort

Sources are the v23 `capg_only/modified_tamp_scores/scores.json` run and `MedSAM2_frame/MedSAM2_frame_yolov8_boxes/evaluation/metrics_per_sequence.csv`. Sequence `seq1` and `seq7` are excluded because the proposed v23 cohort contains 21 sequences and does not include them. The common cohort has 2,141 frames and identical frame counts per sequence in both sources.

| Sequence | Proposed full-timeline Dice | Frame-wise MedSAM2 Dice | Proposed minus MedSAM2 (pp) |
|---|---:|---:|---:|
| seq2 | 86.12% | 91.46% | -5.35 |
| seq3 | 61.31% | 6.14% | +55.17 |
| seq4 | 73.73% | 16.73% | +57.00 |
| seq5 | 89.66% | 93.02% | -3.36 |
| seq6 | 86.18% | 94.51% | -8.34 |
| seq8 | 64.83% | 88.75% | -23.92 |
| seq9 | 83.28% | 34.01% | +49.27 |
| seq10 | 85.59% | 95.28% | -9.70 |
| seq11 | 35.15% | 85.53% | -50.37 |
| seq12 | 93.43% | 93.69% | -0.26 |
| seq13 | 72.01% | 84.36% | -12.35 |
| seq14 | 83.36% | 82.39% | +0.97 |
| seq15 | 90.56% | 82.68% | +7.89 |
| seq16 | 87.94% | 95.46% | -7.52 |
| seq17 | 82.45% | 94.71% | -12.26 |
| seq18 | 44.49% | 28.84% | +15.65 |
| seq19 | 79.17% | 88.30% | -9.13 |
| seq20 | 59.58% | 54.51% | +5.07 |
| seq21 | 89.31% | 93.78% | -4.47 |
| seq22 | 83.91% | 92.73% | -8.81 |
| seq23 | 62.10% | 74.12% | -12.02 |

Mean across sequences: proposed 75.91%, MedSAM2 74.81%, difference +1.10 percentage points.
Population SD across sequences: proposed 15.47 percentage points, MedSAM2 27.82 percentage points.
