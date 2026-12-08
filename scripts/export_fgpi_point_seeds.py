"""Export causal FGPI seeds ahead of a frozen automatic initialization."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from datasets.video import load_manifest
from modeling.modules.fgpi.acquisition_head import load_acquisition_checkpoint
from modeling.prompts.point_seed_admission import admit_point_seeds, load_admission_score
from modeling.prompts.replay import file_sha256
from modeling.training.wandb_tracking import finalize_tracking, start_wandb
from scripts.run_author_baseline import build_author_predictor, source_identity


def export_point_seeds(*, images, split, initialization, detector, backbone,
                       fgpi, admission, output):
    """Authenticate the baseline and export one automatic mask per initialized video."""
    baseline = initialization / "frozen_prompts.jsonl"
    receipt_path = initialization / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    repository, revision = source_identity("lean")
    expected = {
        "split": split,
        "image_only_manifest_sha256": file_sha256(images),
        "frozen_prompt_manifest_sha256": file_sha256(baseline),
        "detector_checkpoint_sha256": file_sha256(detector),
        "lean_checkpoint_sha256": file_sha256(backbone),
        "lean_source_revision": revision,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Baseline initialization receipt differs from the supplied inputs")
    videos = load_manifest(images, split, require_contiguous=True, require_jpeg=True,
                           safe_output_ids=True, require_masks=False)
    fgpi_digest = file_sha256(fgpi)
    score = load_admission_score(admission, fgpi_digest)
    head, gate, _ = load_acquisition_checkpoint(
        fgpi, backbone_sha256=expected["lean_checkpoint_sha256"],
        lean_source_revision=revision, device="mps")
    predictor = build_author_predictor(
        SimpleNamespace(method="lean", checkpoint=backbone, device="mps"), repository)
    try:
        manifest, changes = admit_point_seeds(videos, baseline, output, predictor, head, gate, score)
    finally:
        del predictor, head
        torch.mps.empty_cache()
    record = {
        **expected,
        "protocol": "causal_fgpi_point_admission_v1",
        "baseline_initialization_receipt_sha256": file_sha256(receipt_path),
        "baseline_prompt_manifest_sha256": expected["frozen_prompt_manifest_sha256"],
        "frozen_prompt_manifest_sha256": file_sha256(manifest),
        "admission_sha256": file_sha256(admission),
        "fgpi_sha256": fgpi_digest,
        "implementation_sha256": file_sha256(Path(admit_point_seeds.__code__.co_filename)),
        "labels_read_during_inference": False,
        "yolo_prompt_schedule": "frozen_initialization_only",
        "new_yolo_calls": 0,
        "source_video_count": len(videos),
        "early_point_seeds": changes,
    }
    (output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return manifest, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "initialization", "detector", "backbone", "fgpi", "admission", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = start_wandb("multi-scale", "adenoid-hypertrophy", args.output.name, "offline",
                      None, {"split": args.split}, args.output, ["fgpi", "initialization"])
    try:
        _, record = export_point_seeds(**vars(args))
        finalize_tracking(run, args.output, {"early_point_seeds": len(record["early_point_seeds"])},
                          ["receipt.json", "frozen_prompts.jsonl"])
    finally:
        run.finish()


if __name__ == "__main__":
    main()
