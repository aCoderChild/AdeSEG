# Training

The active trainer fits the Lean-SAM2 memory fusion adapter from frozen
captures. See the [training and evaluation guide](../docs/methodology/LEAN_MEMORY_TRAINING.md).

## Sealed MedSAM2 oracle-video evaluation

Generate a protocol from a curated manifest and the SHA256-pinned checkpoint:

```bash
python -m scripts.prepare_med_video_protocol \
  --manifest /path/to/frames.jsonl \
  --checkpoint /path/to/MedSAM2_latest.pt \
  --output /path/to/experiment_protocol \
  --split dev --label-id 1
```

This produces `protocol.json` and `prompt_frames.jsonl` with authenticated
first-GT-positive oracle prompt positions and original image/mask hashes.
Every controlled runner must use the **same** sealed protocol:

```bash
python -m scripts.infer_med_video --protocol /path/to/experiment_protocol/protocol.json --device cuda --output /path/to/native
python -m scripts.evaluate_med_video --protocol /path/to/experiment_protocol/protocol.json --run /path/to/native --output /path/to/eval_native
```

This protocol initializes each sequence with its first foreground ground-truth
mask. Evaluation reports Dice on later foreground frames and false alarms on
later empty frames.
