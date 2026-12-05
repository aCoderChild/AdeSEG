import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from datasets.video import ManifestFrame
from scripts.evaluate_lean_fusion_video import (
    LEGACY_LEAN_RUN_FORMAT, LEGACY_NATIVE_RUN_FORMAT, RUN_FORMAT, infer_sequence, score_run,
)
from modeling.inference.interactive_video import (
    InteractiveLeanVideoSession,
    run_interactive_sequence,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Predictor(torch.nn.Module):
    image_size = 8

    def __init__(self, frames):
        super().__init__()
        self.eval()

    def init_state(self, video_path, **_kwargs):
        self.frame_count = len(list(Path(video_path).glob("*.jpg")))
        return {"video_height": 4, "video_width": 6, "num_frames": self.frame_count}

    def add_new_mask(self, _state, **_kwargs):
        return None

    def propagate_in_video(self, _state, start_frame_idx, reverse):
        assert reverse is False
        for index in range(start_frame_idx, _state["num_frames"]):
            value = 5.0 if index == start_frame_idx else -1024.0
            yield index, [1], torch.full((1, 1, 4, 6), value)

    def reset_state(self, _state):
        return None


class _PrefixOnlyPredictor(torch.nn.Module):
    """Fake native predictor that checks the streaming state."""

    image_size = 8

    def init_state(self, video_path, **_kwargs):
        paths = sorted(Path(video_path).glob("*.jpg"))
        # Opening every staged path makes an accidental future symlink visible.
        for path in paths:
            Image.open(path).close()
        return {"video_height": 4, "video_width": 6, "num_frames": len(paths)}

    def add_new_mask(self, _state, **_kwargs):
        return None

    def propagate_in_video(self, state, start_frame_idx, reverse):
        assert reverse is False
        index = start_frame_idx
        assert state["num_frames"] == index + 1
        assert state.setdefault("tracked", []) == list(range(index))
        if index:
            assert list(state["images"]) == [index]
            assert state["images"][index].shape == (3, self.image_size, self.image_size)
        state["tracked"].append(index)
        yield index, [1], torch.ones((1, 1, 4, 6))

    def reset_state(self, _state):
        return None


@contextlib.contextmanager
def _fake_memory_fusion_context(predictor, _fusion):
    yield


def test_inference_maps_trimmed_local_frames_back_to_source_ids(tmp_path):
    frames = []
    for index in (40, 41, 42):
        image_path = tmp_path / f"{index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
        frames.append(ManifestFrame("videoA", index, image_path, None))
    prompt_path = tmp_path / "frozen_prompt.png"
    prompt_mask = np.zeros((4, 6), dtype=np.uint8)
    prompt_mask[1:3, 1:3] = 255
    Image.fromarray(prompt_mask).save(prompt_path)
    prompt = {
        "frame_index": 41,
        "resolved_mask": str(prompt_path),
        "mask_sha256": _sha(prompt_path),
        "image_sha256": _sha(frames[1].image_path),
        "prompt_origin": "automatic_mask",
    }
    folder = tmp_path / "sequence_out"
    result = infer_sequence(
        _Predictor(frames[1:]), frames, prompt, folder, object(),
        memory_context_factory=_fake_memory_fusion_context)
    assert result["prompt_frame_index"] == 41
    assert result["predicted_frame_count"] == 1
    assert result["predictions"][0]["frame_index"] == 42
    assert (folder / "native" / "000042.png").is_file()
    with Image.open(folder / "native" / "000042.png") as image:
        assert not np.asarray(image).any()
    assert result["initialization_prediction"]["predicted_present"] is True
    assert result["predictions"][0]["predicted_present"] is False
    assert result["predictions"][0]["predicted_pixels"] == 0


def test_inference_records_prompt_availability(tmp_path):
    frames = []
    for index in (40, 41, 42, 43):
        image_path = tmp_path / f"available_{index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
        frames.append(ManifestFrame("videoA", index, image_path, None))
    prompt_path = tmp_path / "available_prompt.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(prompt_path)
    prompt = {
        "frame_index": 41, "available_frame_index": 43,
        "resolved_mask": str(prompt_path), "mask_sha256": _sha(prompt_path),
        "image_sha256": _sha(frames[1].image_path), "prompt_origin": "automatic_mask",
    }
    result = infer_sequence(
        _Predictor(frames[1:]), frames, prompt, tmp_path / "available_out", object(),
        memory_context_factory=_fake_memory_fusion_context)
    assert result["available_frame_index"] == 43
    assert result["initialization_prediction"] is None
    assert [row["frame_index"] for row in result["predictions"]] == [43]
    assert sorted(p.name for p in (tmp_path / "available_out" / "native").iterdir()) == [
        "000043.png",
    ]


def test_interactive_session_consumes_only_ordered_prefix(tmp_path):
    frames = []
    for index in (40, 41, 42):
        image_path = tmp_path / f"stream_{index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
        frames.append(ManifestFrame("videoA", index, image_path, None))
    prompt_path = tmp_path / "stream_prompt.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(prompt_path)
    prompt = {
        "frame_index": 40,
        "resolved_mask": str(prompt_path),
        "mask_sha256": _sha(prompt_path),
        "image_sha256": _sha(frames[0].image_path),
        "prompt_origin": "automatic_mask",
    }
    session = InteractiveLeanVideoSession(
        lambda: _Predictor(frames), initialization_mode="mask_reprompt")
    first = session.step(frames[0], frozen_prompt=prompt)
    assert first["frame_index"] == 40
    assert first["prefix_length"] == 1
    assert first["past_frame_indices"] == []
    second = session.step(frames[1])
    assert second["frame_index"] == 41
    assert second["prefix_length"] == 2
    assert second["past_frame_indices"] == [40]
    with pytest.raises(ValueError, match="expects frame 42"):
        session.step(frames[0])
    session.close()


def test_interactive_session_stages_only_received_prefix(tmp_path):
    frames = []
    for index in (40, 41):
        image_path = tmp_path / f"prefix_{index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
        frames.append(ManifestFrame("videoA", index, image_path, None))
    future = ManifestFrame("videoA", 42, tmp_path / "future_frame.jpg", None)
    prompt_path = tmp_path / "prefix_prompt.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(prompt_path)
    prompt = {
        "frame_index": 40,
        "resolved_mask": str(prompt_path),
        "mask_sha256": _sha(prompt_path),
        "image_sha256": _sha(frames[0].image_path),
        "prompt_origin": "automatic_mask",
    }
    staged_sizes = []

    def factory():
        predictor = _PrefixOnlyPredictor()
        original = predictor.init_state

        def record(video_path, **kwargs):
            staged_sizes.append(len(list(Path(video_path).glob("*.jpg"))))
            return original(video_path, **kwargs)

        predictor.init_state = record
        return predictor

    session = InteractiveLeanVideoSession(factory)
    assert session.step(frames[0], frozen_prompt=prompt)["prefix_length"] == 1
    assert session.step(frames[1])["prefix_length"] == 2
    session.close()
    assert staged_sizes == [1]
    assert not future.image_path.exists()


def test_interactive_sequence_delivers_prompt_on_arrival_frame(tmp_path):
    frames = []
    for index in (40, 41, 42):
        image_path = tmp_path / f"delayed_{index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image_path)
        frames.append(ManifestFrame("videoA", index, image_path, None))
    prompt_path = tmp_path / "delayed_prompt.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(prompt_path)
    prompt = {
        "video_id": "videoA",
        "frame_index": 41,
        "resolved_mask": str(prompt_path),
        "mask_sha256": _sha(prompt_path),
        "image_sha256": _sha(frames[1].image_path),
        "prompt_origin": "automatic_mask",
    }
    results = run_interactive_sequence(frames, prompt, lambda: _Predictor(frames))
    assert [row["status"] for row in results] == [
        "waiting_for_prompt", "predicted", "predicted"
    ]
    assert [row["past_frame_indices"] for row in results] == [
        [], [40], [40, 41]
    ]


def test_interactive_sequence_rejects_delayed_prompt(tmp_path):
    image = tmp_path / "delayed_rejected.jpg"
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image)
    mask = tmp_path / "delayed_rejected.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(mask)
    prompt = {
        "video_id": "videoA", "frame_index": 40, "available_frame_index": 41,
        "resolved_mask": str(mask), "mask_sha256": _sha(mask),
        "image_sha256": _sha(image), "prompt_origin": "automatic_mask",
    }
    with pytest.raises(ValueError, match="available on its source frame"):
        run_interactive_sequence(
            [ManifestFrame("videoA", 40, image, None)], prompt, lambda: _Predictor([])
        )


def _write_scoring_fixture(root, receipt_format=RUN_FORMAT):
    image_paths, mask_paths = [], []
    for frame_index in (10, 11, 12):
        image = root / f"image_{frame_index:06d}.jpg"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image)
        image_paths.append(image)
        mask_path = root / f"mask_{frame_index:06d}.png"
        mask = np.zeros((4, 6), dtype=np.uint8)
        if frame_index == 11:
            mask[1:3, 1:3] = 1
        Image.fromarray(mask).save(mask_path)
        mask_paths.append(mask_path)
    labeled_manifest = root / "labeled.jsonl"
    labeled_manifest.write_text("\n".join(json.dumps({
        "video_id": "videoA", "frame_index": frame_index,
        "split": "test", "image": str(image), "mask": str(mask),
    }) for frame_index, image, mask in zip((10, 11, 12), image_paths, mask_paths)) + "\n")
    run_root = root / "run"
    pred_dir = run_root / "predictions" / "videoA"
    (pred_dir / "native").mkdir(parents=True)
    frame_rows = []
    for frame_index, image in zip((11, 12), image_paths[1:]):
        native = np.zeros((4, 6), dtype=np.uint8)
        if frame_index == 11:
            native[1:3, 1:3] = 255
        else:
            native[0, 0] = 255
        native_path = pred_dir / "native" / f"{frame_index:06d}.png"
        Image.fromarray(native).save(native_path)
        frame_rows.append({
            "frame_index": frame_index, "image_sha256": _sha(image),
            "native_file": native_path.name, "native_sha256": _sha(native_path),
        })
    prompt_mask = root / "initial_mask.png"
    Image.fromarray(np.ones((4, 6), dtype=np.uint8) * 255).save(prompt_mask)
    receipt = {
        "format": receipt_format, "prediction_arms": ["native"],
        "protocol": "one_frozen_mask_then_forward_propagation_v1",
        "split": "test", "label_id": 1,
        "labels_read_during_inference": False, "mask_rule": "logits > 0",
        "sequences": {"videoA": {
            "status": "completed", "total_source_frames": 3,
            "prompt_frame_index": 10, "prompt_image_sha256": _sha(image_paths[0]),
            "prompt_mask_sha256": _sha(prompt_mask), "prompt_origin": "automatic_mask",
            "predicted_frame_count": 2, "predictions": frame_rows,
        }},
    }
    (run_root / "receipt.json").write_text(json.dumps(receipt))
    return run_root, labeled_manifest


@pytest.mark.parametrize("receipt_format", [RUN_FORMAT, LEGACY_LEAN_RUN_FORMAT,
                                             LEGACY_NATIVE_RUN_FORMAT])
def test_score_reports_native_dice_empty_false_alarms_and_frame_counts(tmp_path, receipt_format):
    run_root, labeled_manifest = _write_scoring_fixture(tmp_path, receipt_format)
    result = score_run(run_root, labeled_manifest, tmp_path / "scores",
                       include_unprompted=True, allow_temporary_output=True)
    assert result["all_timeline_frames"] == 3
    assert result["present_frames"] == 1
    assert result["empty_frames"] == 2
    assert result["native_present_frame_weighted_dice"] == 1.0
    assert result["native_empty_false_alarms"] == 1
    assert [row["has_prediction"] for row in result["per_frame"]] == [False, True, True]


@pytest.mark.parametrize("receipt_format", [RUN_FORMAT, LEGACY_LEAN_RUN_FORMAT])
def test_score_hides_predictions_before_prompt_availability(tmp_path, receipt_format):
    run_root, labeled_manifest = _write_scoring_fixture(tmp_path, receipt_format)
    receipt_path = run_root / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    sequence = receipt["sequences"]["videoA"]
    sequence["available_frame_index"] = 12
    if receipt_format == RUN_FORMAT:
        sequence["predictions"].pop(0)
        sequence["predicted_frame_count"] = 1
    else:
        anchor = run_root / "predictions" / "videoA" / "native" / "000010.png"
        Image.fromarray(np.full((4, 6), 255, dtype=np.uint8)).save(anchor)
        sequence["initialization_prediction"] = {
            "frame_index": 10, "image_sha256": sequence["prompt_image_sha256"],
            "native_file": anchor.name, "native_sha256": _sha(anchor),
        }
    receipt_path.write_text(json.dumps(receipt))
    result = score_run(run_root, labeled_manifest, tmp_path / "availability_scores",
                       include_unprompted=True, allow_temporary_output=True)
    assert [row["has_prediction"] for row in result["per_frame"]] == [False, False, True]
    assert result["all_timeline_frames"] == 3
    assert result["per_frame"][0]["native_dice"] == 1.0
    assert result["per_frame"][1]["native_dice"] == 0.0
    assert result["per_frame"][0].get("anchor_dice") == (
        None if receipt_format == RUN_FORMAT else 0.0)
    assert result["native_empty_false_alarms"] == 1


def test_score_rejects_frame_reordering(tmp_path):
    run_root, labeled_manifest = _write_scoring_fixture(tmp_path)
    receipt_path = run_root / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["sequences"]["videoA"]["predictions"][0]["frame_index"] = 12
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="source-frame order"):
        score_run(run_root, labeled_manifest, tmp_path / "scores",
                  allow_temporary_output=True)


def test_score_accepts_fusion_prediction_arm(tmp_path):
    run_root, labeled_manifest = _write_scoring_fixture(tmp_path)
    receipt_path = run_root / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["prediction_arms"] = ["fusion"]
    receipt_path.write_text(json.dumps(receipt))
    result = score_run(run_root, labeled_manifest, tmp_path / "scores",
                       allow_temporary_output=True)
    assert result["native_present_frame_weighted_dice"] == 1.0
