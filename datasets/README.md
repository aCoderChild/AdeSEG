# Training source manifests

Generate group-disjoint source partitions before extracting frozen encoder
features:

```bash
python -m datasets.public_polyp \
  --kvasir-root data/Kvasir-SEG \
  --cvc-root data/cvc \
  --hyperkvasir-root data/hyper-kvasir \
  --output-dir artifacts/public_splits
```

The command writes `capg/capg_{train,val,test}.json` and
`cafe/cafe_{train,val,test}.json`, plus split receipts. CVC rows are grouped by
`sequence_id`, which keeps adjacent video frames in one partition. Kvasir-SEG
images are individual still-image groups. Hyper-Kvasir rows are explicit
background-only examples and need a background mask materialized by the
feature-extraction step before CAPG training because CAPG supervision requires
`features` and `mask` tensors.

CAFE uses CVC sequence rows only. Still images cannot provide temporal history
and are not converted into synthetic CAFE sequences.

PolypGen is deliberately absent from these manifests. The fixed evaluation
population is `seq2` through `seq23`, excluding `seq7`, which is 21 sequences.
Keep its image-only manifest separate and use it only for final evaluation.

CAPG training consumes the generated tensor manifests as follows:

```bash
python -m datasets.capg_features \
  --train-manifest artifacts/public_splits/capg/capg_train.json \
  --val-manifest artifacts/public_splits/capg/capg_val.json \
  --test-manifest artifacts/public_splits/capg/capg_test.json \
  --output-dir artifacts/capg_tensors \
  --checkpoint checkpoints/sam2.1_hiera_base_plus.pt \
  --repository external/Lean-SAM2

python -m modeling.training.capg_trainer \
  --manifest artifacts/capg_tensors/train.json \
  --validation-manifest artifacts/capg_tensors/val.json \
  --output checkpoints/capg_heatmaps_multiscale_352_v1.pt
```

The extractor writes the fixed 352-channel CAPG contract by aligning the
32-, 64-, and 256-channel Lean-SAM2 FPN levels on the coarse grid. Older
Previously generated reduced-channel tensor directories are not compatible
with the trainer and should be regenerated with this command.

CAFE similarly receives separate CVC train and validation tensor manifests.
Both trainers reject a shared tensor file, overlapping source groups, or rows
whose source fields identify PolypGen.
