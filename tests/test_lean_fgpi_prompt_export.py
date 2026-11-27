"""GT-free Lean-SAM2 automatic prompt exporter and pinned-FPN contracts."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from datasets.video import ManifestFrame
from scripts.export_lean_fgpi_prompts import (
    SOFT_ACQUISITION, accumulate_evidence, produce_sequence, score_acquisition,
)
from scripts.run_lean_memory_fusion_ablation import (
    initialize_frozen_lean_prompt, validate_direct_prompt,
)
from scripts.export_yolo_detections import export_detections
from scripts.detection_provenance import verify_detection_export
from adeseg.modules.fgpi.acquisition import (
    AcquisitionGate, learned_candidate, visible_field_mask,
)


class FakeLeanPromptPredictor:
    def __init__(self, *, empty=False):
        self.empty = empty
        self.reset_calls = 0

    def init_state(self, **kwargs):
        return {"video_height": 32, "video_width": 32}

    def reset_state(self, state):
        self.reset_calls += 1

    def _get_image_feature(self, state, frame_idx, batch_size):
        assert frame_idx == 0 and batch_size == 1
        early = torch.ones(1, 32, 32, 32)
        early[:, 0, 8:24, 8:24] = 5
        mid = torch.ones(1, 64, 16, 16)
        deep = torch.ones(1, 256, 8, 8)
        return None, {"backbone_fpn": [early, mid, deep]}, None, None, None

    def add_new_points_or_box(self, state, **kwargs):
        self.received = kwargs
        values = torch.full((1, 1, 32, 32), -10.)
        if not self.empty:
            values[:, :, 8:24, 8:24] = 10
        return kwargs["frame_idx"], [kwargs["obj_id"]], values


def video(tmp_path):
    frames = []
    for i in range(3):
        path = tmp_path / f"{i}.jpg"
        Image.fromarray(np.ones((32, 32, 3), np.uint8) * 20).save(path)
        frames.append(ManifestFrame("seq", i, path, None))
    d = {
        "video_id": "seq", "frame_index": 1,
        "box_xyxy": [8, 8, 24, 24], "confidence": .8,
        "image_sha256": hashlib.sha256(frames[1].image_path.read_bytes()).hexdigest(),
    }
    return frames, d


class StubAcquisitionHead:
    def __init__(self, *, weak_first=False, foreground=True):
        self.weak_first = weak_first
        self.foreground = foreground
        self.calls = 0

    def __call__(self, features):
        self.calls += 1
        logits = torch.full((1, 1, 32, 32), -10.)
        if self.foreground:
            logits[:, :, 8:24, 8:24] = 10
        objectness = -10. if self.weak_first and self.calls == 1 else 10.
        return {
            "foreground_logits": logits,
            "objectness_logits": torch.full((1, 1), objectness),
        }


POINT_SETTINGS = AcquisitionGate(
    objectness=0.5, foreground=0.75, background=0.25,
    min_area=0.01, max_area=0.5,
)


def test_fgpi_point_selection_excludes_black_field_border():
    image = np.ones((32, 32, 3), np.uint8) * 40
    image[:4] = image[-4:] = 0
    image[:, :4] = image[:, -4:] = 0
    eligible = visible_field_mask(image)
    assert not eligible[:4].any()
    assert not eligible[:, :4].any()

    class Head:
        def __call__(self, features):
            logits = torch.full((1, 1, 8, 8), -4.)
            logits[:, :, 2:6, 2:6] = 4.
            return {"foreground_logits": logits,
                    "objectness_logits": torch.tensor([[4.]])}

    features = torch.randn(1, 8, 8, 8)
    prompt, details, _ = learned_candidate(
        Head(), features, (32, 32), gate=POINT_SETTINGS, positives=2,
        negatives=2, eligible_mask=eligible)
    assert prompt is not None
    assert details["visible_eligible_fraction"] < 1
    for x, y in prompt["point_coords"]:
        assert eligible[int(y), int(x)]


def test_fgpi_background_points_use_background_confidence():
    class Head:
        def __call__(self, features):
            logits = torch.full((1, 1, 8, 8), 2.0)
            logits[:, :, 2:6, 2:6] = 6.0
            logits[:, :, 0, 0] = -6.0
            logits[:, :, 0, 3] = -6.0
            return {"foreground_logits": logits,
                    "objectness_logits": torch.tensor([[4.]])}

    features = torch.randn(1, 8, 8, 8)
    prompt, _, _ = learned_candidate(
        Head(), features, (32, 32), gate=POINT_SETTINGS, positives=2,
        negatives=2, eligible_mask=np.ones((32, 32), dtype=bool))
    assert prompt is not None
    negative_points = [
        (x, y) for (x, y), label in zip(prompt["point_coords"], prompt["point_labels"])
        if label == 0
    ]
    assert len(negative_points) == 2
    assert all(x < 8 or y < 8 for x, y in negative_points)


def test_frozen_fgpi_points_reinitialize_native_sam_decoder(tmp_path):
    frames, _ = video(tmp_path)
    producer = FakeLeanPromptPredictor()
    prompt_row, _ = produce_sequence(
        producer, frames, [], tmp_path / "producer",
        acquisition_head=StubAcquisitionHead(), acquisition_gate=POINT_SETTINGS)
    assert prompt_row["direct_prompt"]["mode"] == "box_free"
    assert validate_direct_prompt(
        prompt_row["direct_prompt"], frames[0].image_path)
    frozen = {
        **prompt_row,
        "resolved_mask": str(tmp_path / "producer" / prompt_row["mask_path"]),
    }
    direct = FakeLeanPromptPredictor()
    assert initialize_frozen_lean_prompt(
        direct, direct.init_state(), frozen,
        initialization_mode="direct_prompt") == "direct_prompt"
    assert direct.received["box"] is None
    assert direct.received["labels"] == [1, 0]
    bad = dict(frozen)
    bad["direct_prompt"] = {
        **frozen["direct_prompt"], "point_coords": [[9999, 0], [8, 8]],
    }
    with pytest.raises(ValueError, match="outside"):
        validate_direct_prompt(bad["direct_prompt"], frames[0].image_path)
    mismatched = FakeLeanPromptPredictor(empty=True)
    with pytest.raises(RuntimeError, match="no longer reproduces"):
        initialize_frozen_lean_prompt(
            mismatched, mismatched.init_state(), frozen,
            initialization_mode="direct_prompt")


def test_lean_fgpi_explicit_missing_and_empty_initialization(tmp_path):
    frames, d = video(tmp_path)
    row, diagnostic = produce_sequence(
        FakeLeanPromptPredictor(), frames, [d], tmp_path / "none",
        acquisition_head=StubAcquisitionHead(foreground=False),
        acquisition_gate=POINT_SETTINGS)
    assert row is None
    assert diagnostic["status"] == "learned_abstain"
    row, diagnostic = produce_sequence(
        FakeLeanPromptPredictor(), frames, [d], tmp_path / "weak",
        acquisition_head=StubAcquisitionHead(foreground=False),
        acquisition_gate=POINT_SETTINGS)
    assert row is None
    assert diagnostic["status"] == "learned_abstain"
    row, diagnostic = produce_sequence(
        FakeLeanPromptPredictor(empty=True), frames, [d], tmp_path / "empty",
        acquisition_head=StubAcquisitionHead(), acquisition_gate=POINT_SETTINGS)
    assert row is None
    assert diagnostic["status"] == "empty_initial_mask"


def test_repeated_weak_evidence_stays_below_admission_threshold():
    evidence = 0.0
    for _ in range(100):
        evidence = accumulate_evidence(evidence, 0.4)
    assert evidence == pytest.approx(0.4)
    assert evidence < SOFT_ACQUISITION["evidence_threshold"]


@pytest.mark.parametrize("box", [None, [0, 0, 4, 4], [8, 8, 24, 24]])
def test_box_free_fgpi_decodes_once_per_attempt_and_stops_detection(tmp_path, box):
    frames, detection = video(tmp_path)

    class RecordingPredictor(FakeLeanPromptPredictor):
        def __init__(self):
            super().__init__()
            self.decodes = []

        def add_new_points_or_box(self, state, **kwargs):
            self.decodes.append((self.reset_calls, kwargs))
            return super().add_new_points_or_box(state, **kwargs)

    calls = []

    def detect(frame):
        calls.append(frame.frame_index)
        if frame.frame_index == 1 and box is not None:
            return dict(detection, box_xyxy=box)
        return None

    predictor = RecordingPredictor()
    row, diagnostic = produce_sequence(
        predictor, frames, [],
        tmp_path / "acquisition",
        acquisition_head=StubAcquisitionHead(weak_first=True),
        acquisition_gate=POINT_SETTINGS,
        detect_frame=detect,
    )
    assert diagnostic["status"] == "completed"
    assert diagnostic["selected_frame"] == 1
    assert diagnostic["acquisition_source"] == "learned_current_frame"
    attempts = [(item["frame_index"], item["status"]) for item in diagnostic["attempts"]]
    assert attempts == [(0, "deferred"), (1, "admitted")]
    assert calls == [0, 1]
    assert [count for count, _ in predictor.decodes] == [0, 1]
    assert all(prompt["box"] is None and prompt["labels"] == [1, 0]
               for _, prompt in predictor.decodes)
    assert diagnostic["attempts"][-1]["detector_box"] == box
    assert row["frame_index"] == 1
    assert (tmp_path / "acquisition" / row["mask_path"]).is_file()


def test_live_yolo_stops_after_hit_while_fgpi_continues_box_free(tmp_path):
    frames, detection = video(tmp_path)

    class RecordingPredictor(FakeLeanPromptPredictor):
        def __init__(self):
            super().__init__()
            self.decodes = []

        def add_new_points_or_box(self, state, **kwargs):
            self.decodes.append((self.reset_calls, kwargs))
            return super().add_new_points_or_box(state, **kwargs)

    calls = []

    def detect(frame):
        calls.append(frame.frame_index)
        return dict(detection, box_xyxy=[8, 8, 24, 24]) if frame.frame_index == 1 else None

    class DeferredHead(StubAcquisitionHead):
        def __call__(self, features):
            result = super().__call__(features)
            if self.calls <= 2:
                result["objectness_logits"].fill_(-10.)
            return result

    predictor = RecordingPredictor()
    row, diagnostic = produce_sequence(
        predictor, frames, [], tmp_path / "deferred_hit",
        acquisition_head=DeferredHead(),
        acquisition_gate=POINT_SETTINGS,
        detect_frame=detect,
    )
    assert diagnostic["status"] == "completed"
    assert diagnostic["selected_frame"] == 2
    assert calls == [0, 1]
    assert [attempt["frame_index"] for attempt in diagnostic["attempts"]] == [0, 1, 2]
    assert diagnostic["attempts"][1]["detector_box"] == detection["box_xyxy"]
    assert diagnostic["attempts"][2]["detector_box"] is None
    assert row["frame_index"] == 2


def test_dense_overlap_reduces_admission_weight_for_mask_spill():
    foreground = torch.zeros(32, 32)
    foreground[8:24, 8:24] = 1
    supported = score_acquisition(foreground.bool().numpy(), foreground, 0.8, None)
    oversized = score_acquisition(np.ones((32, 32), dtype=bool), foreground, 0.8, None)
    assert 0 < oversized["admission_weight"] < supported["admission_weight"] < 1


def test_high_objectness_defers_spilled_mask_before_admitting_supported_mask(tmp_path):
    frames, _ = video(tmp_path)

    class SpillFirstPredictor(FakeLeanPromptPredictor):
        def add_new_points_or_box(self, state, **kwargs):
            frame, object_ids, values = super().add_new_points_or_box(state, **kwargs)
            if self.reset_calls == 0:
                values.fill_(10)
            return frame, object_ids, values

    row, diagnostic = produce_sequence(
        SpillFirstPredictor(), frames, [], tmp_path / "acquisition",
        acquisition_head=StubAcquisitionHead(), acquisition_gate=POINT_SETTINGS)
    assert row["frame_index"] == 1
    spilled, supported = diagnostic["attempts"]
    assert spilled["objectness"] > 0.99
    assert spilled["status"] == "deferred"
    assert supported["status"] == "admitted"


def test_lean_fgpi_rejects_gt_bearing_source_and_corrupted_fpn(tmp_path):
    frames, d = video(tmp_path)
    source_with_gt = [ManifestFrame(x.video_id, x.frame_index,
                                    x.image_path, tmp_path / "a.png")
                      for x in frames]
    with pytest.raises(ValueError, match="GT-bearing"):
        produce_sequence(FakeLeanPromptPredictor(), source_with_gt,
                         [d], tmp_path / "gt",
                         acquisition_head=StubAcquisitionHead(), acquisition_gate=POINT_SETTINGS)
    class BadFPN(FakeLeanPromptPredictor):
        def _get_image_feature(self, state, frame_idx, batch_size):
            return None, {"backbone_fpn": [torch.ones(1, 256, 8, 8)]}, None, None, None
    with pytest.raises(RuntimeError, match="32/64/256"):
        produce_sequence(BadFPN(), frames, [d], tmp_path / "bad",
                         acquisition_head=StubAcquisitionHead(), acquisition_gate=POINT_SETTINGS)


class FakeYOLO:
    def predict(self, **kwargs):
        from types import SimpleNamespace
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=torch.tensor([[8., 8., 24., 24.]]),
            cls=torch.tensor([1.]), conf=torch.tensor([.8])))]

def test_gt_free_yolo_export_and_metadata_are_strict(tmp_path):
    frames, d = video(tmp_path)
    manifest = tmp_path / "images.jsonl"
    manifest.write_text("".join(json.dumps({
        "split": "train", "video_id": x.video_id,
        "frame_index": x.frame_index,
        "image": x.image_path.name,
    }) + "\n" for x in frames))
    checkpoint = tmp_path / "yolo.pt"
    checkpoint.write_bytes(b"fake detector")
    detections = tmp_path / "detections.jsonl"
    report = export_detections(
        manifest, FakeYOLO(), checkpoint, detections,
        split="train", target_class=1, image_only_manifest=True)
    assert report["image_only_manifest"] is True
    verified = verify_detection_export(
        manifest, detections, checkpoint, split="train",
        image_only_manifest=True)
    assert verified["detected_frames"] == len(frames)
    with pytest.raises(ValueError, match="metadata"):
        verify_detection_export(manifest, detections, checkpoint, split="train")
