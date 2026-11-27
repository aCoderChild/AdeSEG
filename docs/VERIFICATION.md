# AdeSEG verification gates

This file distinguishes **test code in GitHub** from **tests that actually ran**.
Never mark a gate green until a successful run or receipt exists.

## Gate 1: full CPU suite on GitHub Actions

- Workflow: [Verify AdeSEG research core](../.github/workflows/verify.yml)
- Runs `python -m compileall` and `python -m pytest -q tests` under Python 3.11.
- Exports JUnit XML and checks five pinned reference gitlinks.
- Contract workflow: [Research lifecycle contracts](../.github/workflows/research-contracts.yml).
- Independent diagnostic: [Runner availability check](../.github/workflows/runner_probe.yml).

**Current blocker (2026-11-19):** recent GitHub Actions jobs finish as failed with
zero executed steps (no runner assigned). Retrying one CPU job did not resolve
this. There is no evidence that the Python test commands were executed.
The repository alone cannot resolve account-level Actions settings,
hosted-runner eligibility, quota or billing restrictions. Repository owners
should inspect Settings → Actions → General, the Actions usage/billing
information, and the failed run's annotation; run the minimal diagnostic
workflow manually. Do not call this a code regression without test logs.

## Gate 2: real MedSAM2 checkpoint smoke

Workflow: [MedSAM2 GPU smoke](../.github/workflows/gpu-smoke.yml).

**Manual only.** This workflow requires:
1. A trusted Linux x64 **self-hosted CUDA GPU runner** labeled `adeseg-gpu`
   with Python, PyTorch/CUDA, NumPy, SciPy, Pillow, OpenCV, pytest, Hydra,
   iopath and the vendored MedSAM2 dependencies installed.
2. The authorized SHA256-pinned MedSAM2 pretrained checkpoint and a curated
   **one-video DEV-only** JPEG/mask JSONL dataset on the trusted runner.
3. Generate a sealed contract using
   `python -m scripts.prepare_med_video_protocol --manifest /path/to/dev.jsonl
   --checkpoint /path/to/MedSAM2_latest.pt --output /path/to/med_contract
   --split dev --label-id 1`. It creates an authenticated
   `protocol.json` and frozen `prompt_frames.jsonl`.
4. Set GitHub Actions variables (Settings → Secrets and variables → Actions):
   
   | Variable | Meaning |
   |---|---|
   | `ADESEG_MED_PROTOCOL` | Absolute path to the sealed `protocol.json` on the trusted GPU runner |

Only enable the job using Actions → "MedSAM2 GPU smoke" →
Run workflow → select `RUN_GPU`. `DISABLED` is the default.
No external checkpoint or dataset is automatically downloaded. Do **not**
attach private patient data to a public Git repository or unrestricted
runner. The workflow uploads metrics-only JSON, not video, masks or prompts.
Use a trusted runner and review your organization's security policy.

The preflight rejects missing CUDA, incorrect checkpoint digest, wrong
configuration, non-DEV manifest, multiple videos, too many frames or missing
valid prompt/target frames.

## Gate 3: full benchmark reproduction

**Not automatically enabled.** Only proceed after the previous gates pass:

- Freeze and independently audit patient/source splits and the exact
  benchmark manifest.
- Run native MedSAM2 on the same frozen split, prompt positions, model config,
  checkpoint, postprocessing, hardware settings, frames and annotation hashes.
- Score separately: GT-present frame Dice, equal-sequence Dice,
  empty-frame false alarms and temporal consistency.
- Keep the provenance `run.json`, evaluation outputs, environment lockfile,
  checkpoint digests, git revision and all failure records.
- Report confidence intervals over independent source/patient groups, not
  treating individual video frames as independent samples.

`scripts.infer_med_video` and `scripts.evaluate_med_video` support this
controlled workflow when real assets are available. The runner uses **first
GT-mask initialization**, not automatic detection.

## CPU-only local checks

```bash
python -m compileall -q adeseg datasets evaluation modeling scripts training tests
python -m pytest -q tests
python -m scripts.infer_med_video --help
python -m scripts.evaluate_med_video --help
```

## Strict shape and implementation-source contracts (2026-11-19)

The vendored MedSAM2 checkpoint loader now **rejects any mismatched tensor
shape** before modifying the target model. It uses explicit shape
`assert` statements for auditable invariants, backed by unconditional
`RuntimeError` checks (so `python -O` cannot disable the protection).
The sole exception is the unused, zero-sized `maskmem_tpos_enc` tensor
when `num_maskmem == 0`. State-dict keys must match exactly.

The GPU-smoke preflight now verifies **GT-positive frames after the actual
first-positive prompt**, one DEV-only short video, safe source IDs, contiguous
source frame indexes and JPEG frame encoding. The video runner uses the
same strict continuity and ID checks.

For 0/255 binary or already-indexed anatomical masks, use the new
non-destructive converter:

```bash
python -m scripts.build_mask_manifest --manifest /path/to/input.jsonl \
  --output /path/to/converted --kind binary
# Or preserve anatomical labels 0=background, 1=adenoid, 2=airway:
python -m scripts.build_mask_manifest --manifest /path/to/input.jsonl \
  --output /path/to/converted --kind semantic --labels 0,1,2
```

RGB color-coded semantic masks are rejected until a reviewed explicit color
palette is supplied. This tool creates indexed PNGs and a new JSONL manifest;
it never overwrites the original annotations.

## Source-of-truth rule

The MedSAM2 oracle-video commands `scripts.infer_med_video`,
`scripts.evaluate_med_video`, and `scripts.check_med_gpu_smoke` all require **one** `--protocol` file.
The contract authenticates original image/mask prompt selections, file SHA256,
512×512 backbone configuration, the 0.5 sigmoid mask threshold, no model
postprocessing, post-prompt present-frame Dice, and equal-sequence averaging.
These are fixed for the controlled research path, not inferred from CLI flags.
The legacy generic research lifecycle schema remains available for other tracks.

## Sealed evaluation

The GPU workflow uploads only the evaluation `summary.json`.
All three descriptive temporal measures (adjacent mask IoU, relative area
change and normalized centroid displacement) are reported separately from
foreground-present Dice and empty-frame false alarms.

`adeseg.research.lifecycle` accepts a new six-stage schema version 2; schema
version 1 remains compatible with its original four stages. Any missing stage
is explicitly incomplete and therefore cannot be reported as reproduced.
