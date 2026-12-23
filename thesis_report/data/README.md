# Saved-result evidence for the extended comparison

`comparator_evidence.json` records the exact source paths, hashes, cohort definitions and score aggregates read from the synced Google Drive AdeSEG output folders. No inference or reference-mask scoring was run for this report update.

`present_frame_comparison.csv` joins labelled-present frames using sequence identity and exact source filename. A cohort indicator is retained for auditability. Scores are stored on the 0–1 scale in this evidence CSV and displayed as percentages in the report. Historical comparator values are retained as source data, and the report labels any combined aggregate explicitly.

The 74.21% Lean-SAM2 result is the released-architecture configuration. Completed project token-window and pooled-multiscale-anchor results use separate subsets. SAM2Long is offline; CMSA-Net is unprompted; frame-wise MedSAM2 uses YOLO per image. The inspected Efficient-SAM2 SMR validation attempts stopped with repeatability errors and supply no cohort mean. Manual-box frame-wise CSVs were present in the synced directory but could not be read because of provider timeouts; no values are inferred for them.

`ablation_evidence.json` records the historical prompt-point, pooled-anchor, read-content and retention controls with source hashes. `qualitative_evidence.json` records four selected source images and masks, exact Dice recomputation checks and the illustration-selection rules. The figure PNGs use green reference boundaries and magenta saved predictions.


Local token-reduction comparison
-------------------------------
`token_reduction_evidence.json` records the fixed-50%-merge generic ToMe control
from the completed `158_soft_mask_aware_tome_polypgen_v1/full` run, its matched
SAM2.1-Tiny baseline, exact source hashes and unavailable comparator status.
`local_tome_present_frames.csv` contains all 1,689 paired present target records.
These historical Tiny records are distinct from the primary 1,683-frame Base+
cohort. ALGM has no completed local result in the inspected records; Efficient-SAM2
SMR validation is incomplete. No published benchmark numbers are used.
Regenerate with `.venv/bin/python thesis_report/data/scripts/build_token_reduction_evidence.py`
from the AdeSEG root.


Prompt comparisons: `prompt_comparison_evidence.json` verifies saved result
hashes and reaggregates YOLO box-only, early-feature and historical GT-prompt
records. Initial-frame, video-tracking and GT-box image diagnostics are separate
endpoints. Reproduce with `data/scripts/build_prompt_comparison_evidence.py`
using the project Python environment. No inference is performed.


`early_contrast_score_evidence.json` records source hashes and the completed
four-sequence early-FPN token-ranking control. Its fixed 50/50 score blend is
separate from the pooled-only multiscale score and the initial point selector.
All 386 matched token selections differ; historical-target mean Dice changes
from 32.9803% to 32.9810%, which does not establish a practical accuracy gain.


`published_polypgen_evidence.json` records primary-source TransNetR/FreeVPS
tables, downloaded-PDF hashes and the rechecked Efficient-SAM2 local error
receipts. Paper metrics are contextual literature results, not matched local
predictions. Complete local comparator results, including SAMURAI, are retained
in Appendix D and the original comparator evidence files.


`consolidated_comparison_evidence.json` retains the earlier comparison panels
from the original comparator, local ToMe and early-feature scoring evidence. It
contains 18 completed rows and two availability statuses. Early-feature frame
Dice is the historical-present-count-weighted mean of the saved sequence means
on 253 frames; it is not a re-run or an extension of the primary cohort.


Current Table 4.2 uses the full evaluation cohort and aligned present target-frame
identities. Archived comparator panels remain available in Appendix D and the
evidence files for audit purposes.

`primary_21_comparison_audit.json` records the source-bound 21-sequence
reaggregation and the historical 21-sequence all-frame MedSAM2 reference.
Reproduce it with `.venv/bin/python thesis_report/data/scripts/build_primary_21_comparison_audit.py`.

`capg_heatmap_failure_comparison.json` contains the saved seq8 frame-2 heatmap comparison and the targeted recheck of the 11 training and two validation images whose five selected positives all missed in the coverage audit. It records source-mask mapping, visibility-aware eligibility, agreement peaks, and selected-point correctness. It is diagnostic evidence, not a new training or evaluation run.
