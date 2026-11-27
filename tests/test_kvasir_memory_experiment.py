import sys
from types import ModuleType

import numpy as np
from PIL import Image
import torch

from scripts.capture_lean_memory_train import capture_still_image
from scripts.kvasir_memory_experiment import (
    duplicate_components, image_signature, prepare, validate_dev_capture_manifest,
)


def test_duplicate_components_keep_transitive_near_matches_together():
    groups = duplicate_components([("a", 0), ("b", 3), ("c", 15), ("d", 65535)])
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_decoded_signature_ignores_file_encoding(tmp_path):
    image = Image.fromarray(np.arange(192, dtype=np.uint8).reshape(8, 8, 3))
    first, second = tmp_path / "one.png", tmp_path / "two.bmp"
    image.save(first)
    image.save(second)
    assert image_signature(first) == image_signature(second)


def test_prepare_refuses_to_overwrite_protocol_outputs(tmp_path):
    target = tmp_path / "protocol/split_file.json"
    target.parent.mkdir()
    target.write_text("preserve me")
    try:
        prepare(tmp_path, None)
    except FileExistsError:
        pass
    else:
        raise AssertionError("prepare accepted an existing protocol output")
    assert target.read_text() == "preserve me"


def test_validation_manifest_must_cover_dev_groups_and_receipt_count():
    rows = [
        {"image_id": "a", "source_group": "dev_a", "split": "dev",
         "teacher_presence_mode": "gt_mask", "initialization_mode": "single_image_box"},
        {"image_id": "b", "source_group": "dev_b", "split": "dev",
         "teacher_presence_mode": "gt_mask", "initialization_mode": "single_image_box"},
    ]
    partition = {"train": ["train_a"], "dev": ["dev_a", "dev_b"]}
    validate_dev_capture_manifest(rows, partition, {"capture_count": 2})
    import pytest
    with pytest.raises(ValueError, match="Validation partition"):
        validate_dev_capture_manifest(rows[:1], partition, {"capture_count": 1})
    with pytest.raises(ValueError, match="Validation partition"):
        validate_dev_capture_manifest(rows, partition, {"capture_count": 1})


def test_fixed_scale_validator_scores_candidate_and_native_control(tmp_path, monkeypatch):
    from dataclasses import asdict
    import json
    from scripts import kvasir_memory_ungated_preservation as experiment

    output = tmp_path / "run"
    (output / "checkpoints").mkdir(parents=True)
    (output / "captures/train").mkdir(parents=True)
    (output / "captures/dev").mkdir(parents=True)
    (output / "protocol").mkdir()
    backbone = tmp_path / "backbone.pt"
    backbone.write_bytes(b"pinned backbone")
    train_manifest = output / "captures/train/train_memory_captures.json"
    train_manifest.write_text("[]")
    dev_manifest = output / "captures/dev/train_memory_captures.json"
    dev_manifest.write_text("[]")
    split = output / "protocol/split_file.json"
    split.write_text('{"train": [], "dev": []}')
    dev_receipt = {
        "capture_manifest_sha256": experiment.file_sha256(dev_manifest),
        "backbone_sha256": experiment.file_sha256(backbone),
        "capture_source_sha256": "capture-source",
    }
    (output / "captures/dev/receipt.json").write_text(json.dumps(dev_receipt))

    config = experiment.MemoryFeatureFusionConfig(preserve_native_no_object=False)
    state = {"output_projection.weight": torch.ones(1),
             "output_projection.bias": torch.ones(1)}
    payload = {
        "config": asdict(config), "preservation_weight": 0.5, "epochs": 5,
        "seed": experiment.SEED, "lr": experiment.LEARNING_RATE,
        "training_source_sha256": experiment.training_source_sha256(),
        "implementation_sha256": experiment.implementation_sha256(),
        "capture_count": 1, "training_steps": 5,
        "fusion_input_mode": "full", "teacher_target_policy": "feasible_clipped",
        "backbone_sha256": experiment.file_sha256(backbone),
        "no_object_fusion_ablation": True,
        "train_manifest_sha256": experiment.file_sha256(train_manifest),
        "split_file_sha256": experiment.file_sha256(split),
        "capture_source_sha256": "capture-source", "model_state_dict": state,
    }
    trained = output / "checkpoints/fusion_kvasir.pt"
    torch.save(payload, trained)
    (output / "checkpoints/fusion_kvasir.pt.receipt.json").write_text(json.dumps({
        "checkpoint_sha256": experiment.file_sha256(trained),
        "no_object_fusion_ablation": True,
    }))
    monkeypatch.setattr(experiment, "validate_dev_capture_manifest", lambda *args: None)
    monkeypatch.setattr(experiment, "score_dev_state", lambda state, *args:
                        0.4 if state["output_projection.weight"].count_nonzero() else 0.5)

    result = experiment.validate_existing(output, backbone, "cpu")

    assert result["scale"] == 1.0
    assert result["validation_losses"] == {"0.0": 0.5, "1.0": 0.4}
    assert result["beats_native_validation_loss"] is True
    selected = torch.load(output / "checkpoints/fusion_kvasir_selected.pt",
                          map_location="cpu", weights_only=True)
    assert selected["post_training_calibration"]["scale"] == 1.0
    assert json.loads((output / "validation.json").read_text())["checkpoint_sha256"] == \
        experiment.file_sha256(output / "checkpoints/fusion_kvasir_selected.pt")


def test_fixed_scale_validator_refuses_existing_result_files(tmp_path):
    import pytest
    from scripts.kvasir_memory_ungated_preservation import validate_existing

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "validation.json").write_text("keep")
    (tmp_path / "backbone.pt").write_bytes(b"backbone")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        validate_existing(tmp_path, tmp_path / "backbone.pt", "cpu")
    assert (tmp_path / "validation.json").read_text() == "keep"


def test_still_capture_uses_prediction_and_separate_gt_soft_memory(tmp_path, monkeypatch):
    module = ModuleType("sam2.utils.misc")
    module._load_img_as_tensor = lambda *args: (torch.ones(3, 8, 8)*0.5, 8, 8)
    monkeypatch.setitem(sys.modules, "sam2.utils.misc", module)
    truth = np.zeros((8, 8), dtype=np.uint8)
    truth[2:6, 2:6] = 255
    annotation = tmp_path / "mask.png"
    Image.fromarray(truth).save(annotation)

    class Predictor:
        image_size = 8
        calls = []
        resets = 0
        def _reset_swr_runtime(self):
            self.resets += 1
        def forward_image(self, image):
            assert self.resets == len(self.calls)//2 + 1
            assert image.shape == (1, 3, 8, 8)
            return image
        def _prepare_backbone_features(self, image):
            return None, [torch.ones(16, 1, 32), torch.ones(4, 1, 64),
                          torch.ones(1, 1, 256)], [], [(4, 4), (2, 2), (1, 1)]
        def track_step(self, **kwargs):
            assert kwargs["mask_inputs"] is None
            assert kwargs["run_mem_encoder"] is False
            assert kwargs["num_frames"] == 1
            return {"pred_masks_high_res": torch.full((1, 1, 8, 8), 0.3),
                    "object_score_logits": torch.ones(1, 1)}
        def _encode_new_memory(self, **kwargs):
            assert kwargs["is_mask_from_pts"] is False
            self.calls.append(kwargs["pred_masks_high_res"].clone())
            return torch.full((1, 64, 1, 1), float(len(self.calls))), []

    predictor = Predictor()
    data = capture_still_image(predictor, "image.jpg", annotation, "image", device="cpu")
    assert len(predictor.calls) == 2
    assert torch.all(predictor.calls[0] == 0.3)
    assert set(predictor.calls[1].unique().tolist()) == {-16.0, 16.0}
    assert torch.all(data["native_memory"] == 1)
    assert torch.all(data["teacher_memory"] == 2)
    assert predictor.resets == 1
    capture_still_image(predictor, "image.jpg", annotation, "second", device="cpu")
    assert predictor.resets == 2


def test_original_timeline_keeps_pre_prompt_frames_and_scores_future_only(tmp_path, monkeypatch):
    from datasets.video import ManifestFrame
    from scripts import run_lean_memory_fusion_ablation as runner
    frames = []
    for index in range(6):
        path = tmp_path / f"{index}.jpg"
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(path)
        frames.append(ManifestFrame("seq2", index, path, None))
    prompt_mask = tmp_path / "prompt.png"
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(prompt_mask)
    prompt = {"frame_index": 2, "resolved_mask": str(prompt_mask),
              "image_sha256": runner.file_sha256(frames[2].image_path),
              "mask_sha256": runner.file_sha256(prompt_mask),
              "prompt_origin": "oracle_gt_initial_mask"}
    monkeypatch.setattr(runner, "summarize_resident_memory", lambda state: {})

    class Predictor:
        def init_state(self, video_path, **kwargs):
            from pathlib import Path
            assert len(list(Path(video_path).glob("*.jpg"))) == 6
            return {"video_height": 4, "video_width": 4}
        def add_new_mask(self, state, frame_idx, obj_id, mask):
            assert frame_idx == 2 and obj_id == 1
        def propagate_in_video(self, state, start_frame_idx, reverse):
            assert start_frame_idx == 2 and not reverse
            for index in range(2, 6):
                yield index, [1], torch.ones(1, 1, 4, 4)
        def reset_state(self, state):
            pass

    folder = tmp_path / "predictions"
    folder.mkdir()
    record = runner.infer_sequence(Predictor(), frames, prompt, folder, None,
                                  "native", "cpu", preserve_source_timeline=True)
    assert [p["frame_index"] for p in record["predictions"]] == [3, 4, 5]
    assert [p["local_frame_index"] for p in record["per_frame_resident_memory"]] == [0, 1, 2, 3]
    assert [p["source_frame_index"] for p in record["per_frame_resident_memory"]] == [2, 3, 4, 5]
