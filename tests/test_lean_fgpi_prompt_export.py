"""GT-free Lean-SAM2 automatic prompt exporter and pinned-FPN contracts."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from datasets.video import ManifestFrame, load_manifest
from scripts.evaluate_fgpi_tamp_video import (
    _verify_learned_decision, _verify_prompt_mode, verify_prompts,
)
from scripts.export_lean_fgpi_prompts import (
    SOFT_ACQUISITION, accumulate_evidence, admission_policy, decode_frame_alternatives, export_lean_prompts,
    produce_sequence, score_acquisition,
)
from scripts.run_lean_memory_fusion_ablation import (
    file_sha256, initialize_frozen_lean_prompt, validate_direct_prompt,
)
from scripts.export_yolo_detections import export_detections
from scripts.detection_provenance import verify_detection_export
from modeling.modules.fgpi import FGPI
from modeling.prompts.point_seed_admission import _decoder_iou, _point_support
from modeling.modules.fgpi.acquisition_head import (
    AcquisitionGate, CandidateQualityGate, MultiScaleForegroundAcquisitionHead,
    learned_candidate, visible_field_mask,
)


def test_point_support_rejects_malformed_prompt_coordinates():
    with pytest.raises(ValueError, match="finite in-bounds"):
        _point_support(np.zeros((2, 2), dtype=bool), [[float("nan"), 0]], [1])


def test_decoder_iou_handles_decoder_abstention():
    assert _decoder_iou(None) is None
    assert _decoder_iou(torch.tensor([float("nan"), 0.7])) is None
    assert _decoder_iou(torch.tensor([0.5, 0.7])) == pytest.approx(0.7)


def test_prompt_modes_each_decode_with_fresh_state(monkeypatch, tmp_path):
    class Predictor:
        def init_state(self, **kwargs):
            return {}

        def reset_state(self, state):
            # Model a cache outside the maps cleared by reset_state.
            pass

    def decode(predictor, state, fgpi, proposal, *, capture_iou):
        assert not state
        state["decoded"] = True
        return proposal[0]["mode"]

    monkeypatch.setattr(
        "scripts.export_lean_fgpi_prompts.construct_point_proposal",
        lambda *args, **kwargs: ({"mode": "box_free"}, {}, None),
    )
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_proposal", decode)
    assert decode_frame_alternatives(
        Predictor(), tmp_path / "000000.jpg", None, None, None,
        detector={"box_xyxy": [0, 0, 10, 10]},
    ) == ["combined", "box_only", "box_free"]


@pytest.mark.parametrize("has_points", [True, False])
def test_unified_prompts_decode_once_and_verify_fixed_budget(tmp_path, monkeypatch, has_points):
    predictor = FakeLeanPromptPredictor()
    points = {"mode": "box_free", "point_coords": [[16, 16], [4, 4]],
              "point_labels": [1, 0], "box_xyxy": None, "decision": "augmented"}
    details = {"positive_point_count": 1, "negative_point_count": int(has_points)}
    if not has_points:
        details["reason"] = "insufficient_spatial_tokens"
    monkeypatch.setattr(
        "scripts.export_lean_fgpi_prompts.construct_point_proposal",
        lambda *args, **kwargs: (points if has_points else None, details, None),
    )
    calls = []
    box = [8, 8, 24, 24]
    gate = CandidateQualityGate(0.5, 1, 1)
    with predictor.sam_mask_decoder.register_forward_hook(lambda *_: calls.append(1)):
        [(prompt, evidence, _, _, iou)] = decode_frame_alternatives(
            predictor, tmp_path / "000000.jpg", FGPI(), None, gate,
            detector={"box_xyxy": box}, unified=True,
        )
    assert calls == [1]
    assert predictor.reset_calls == 1
    assert predictor.received["box"] == box
    assert prompt["point_labels"] == ([1, 0] if has_points else [])
    attempt = dict(evidence, prompt_mode=prompt["mode"], status="empty_initial_mask",
                   decoder_predicted_iou=iou)
    policy = admission_policy(gate=gate, unified_prompts=True)
    _verify_prompt_mode(attempt, True, None, policy, "synthetic")
    with pytest.raises(ValueError, match="Invalid unified prompt evidence"):
        _verify_prompt_mode(dict(attempt, negative_point_count=int(not has_points)),
                            True, None, policy, "synthetic")


def test_quality_threshold_override_changes_only_admission_policy():
    gate = CandidateQualityGate(0.5, 1, 1)
    policy = admission_policy(gate=gate, quality_threshold=0.6)
    assert policy["quality_threshold"] == 0.6
    with pytest.raises(ValueError, match="quality threshold"):
        admission_policy(gate=gate, quality_threshold=0)
    with pytest.raises(ValueError, match="learned-point"):
        admission_policy(gate=AcquisitionGate(), quality_threshold=0.6)


class FakeLeanPromptPredictor:
    def __init__(self, *, empty=False):
        self.empty = empty
        self.reset_calls = 0
        self.sam_mask_decoder = torch.nn.Identity()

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
        self.sam_mask_decoder((None, torch.tensor([[0.9]])))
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
            logits[:, :, 2:5, 2:5] = 4.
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


@pytest.mark.parametrize("has_background", [True, False])
def test_fgpi_background_points_require_confidence_and_prefer_nearby_tissue(has_background):
    class Head:
        def __call__(self, features):
            logits = torch.zeros((1, 1, 8, 8))
            logits[:, :, 3:6, 3:6] = 6.0
            if has_background:
                logits[0, 0, [0, 3, 5], [0, 2, 6]] = -6.0
            return {"foreground_logits": logits,
                    "objectness_logits": torch.tensor([[4.]])}

    features = torch.randn(1, 8, 8, 8)
    prompt, details, _ = learned_candidate(
        Head(), features, (32, 32), gate=POINT_SETTINGS, positives=2,
        negatives=2, eligible_mask=np.ones((32, 32), dtype=bool))
    if not has_background:
        assert prompt is None
        assert details["reason"] == "insufficient_spatial_tokens"
        return
    assert prompt is not None
    negative_points = [
        (x, y) for (x, y), label in zip(prompt["point_coords"], prompt["point_labels"])
        if label == 0
    ]
    assert set(negative_points) == {(10.0, 14.0), (26.0, 22.0)}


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
    assert attempts == [(0, "learned_abstain"), (1, "admitted")]
    assert diagnostic["attempts"][0]["reason"] == "objectness_below_gate"
    assert calls == [0, 1]
    assert [count for count, _ in predictor.decodes] == [1]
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


@pytest.mark.parametrize(
    "indices, qualities, support_box, support_offset, prefer_quality, expected",
    [
        ([0, 1], [0.6, 0.1], None, 1, False, None),
        ([0, 1], [0.7, 0.6], None, 1, False, (1, 1)),
        ([0, 1], [0.7, 0.6], None, 1, True, (0, 1)),
        ([0, 1], [0.6, 0.7], None, 1, True, (1, 1)),
        ([0, 1], [0.6, 0.6], None, 1, True, (1, 1)),
        ([0, 1], [0.6, 0.1], None, 1, True, None),
        ([0, 1], [0.1, 0.6], None, 1, True, None),
        ([0, 2], [0.6, 0.1], None, 1, True, None),
        ([0, 1], [0.6, 0.1], [0, 0, 4, 4], 1, True, None),
        ([0, 1], [0.6, 0.1], None, 10, True, None),
    ],
)
def test_learned_admission_with_adjacent_support(
        tmp_path, monkeypatch, indices, qualities, support_box, support_offset,
        prefer_quality, expected):
    frames, _ = video(tmp_path)
    frames = [frames[index] for index in indices]
    head = StubAcquisitionHead()
    head.quality_logit = lambda quality: torch.tensor(quality).logit()
    seed = np.zeros((32, 32), dtype=bool)
    seed[8:24, 8:24] = True
    masks = [seed, np.roll(seed, support_offset, axis=1)]
    results = [({"mode": "box_free"}, {}, quality, mask, quality)
               for quality, mask in zip(qualities, masks)]
    if support_box is not None:
        point_retry = results.pop()
        results.extend([
            ({"mode": "combined"}, {}, qualities[1], masks[1], .2),
            ({"mode": "box_only"}, {}, None, masks[1], 0.9),
            point_retry,
        ])
    candidates = iter(results)

    def decode(*args, detector, **kwargs):
        return [next(candidates) for _ in range(3 if detector else 1)]

    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_frame_alternatives", decode)
    detections = ([{"frame_index": 1, "box_xyxy": support_box, "confidence": 0.9}]
                  if support_box is not None else [])
    row, diagnostic = produce_sequence(
        None, frames, detections, tmp_path / "acquisition",
        acquisition_head=head, acquisition_gate=CandidateQualityGate(0.5, 1, 1),
        min_yolo_containment=0.8 if detections else None,
        prefer_confirmed_quality=prefer_quality)
    if support_box is not None:
        attempt = diagnostic["attempts"][-1]
        assert attempt["status"] == "deferred"
        assert attempt["prompt_mode"] == "box_only"
        assert attempt["status_reason"] == "candidate_outside_yolo_box"
        alternates = {item["prompt_mode"]: item
                      for item in attempt["alternate_prompt_attempts"]}
        assert alternates["combined"]["status_reason"] == "candidate_outside_yolo_box"
        assert alternates["box_free"]["status_reason"] == "candidate_quality_below_threshold"
    if expected is None:
        assert row is None
        assert diagnostic["status"] == "learned_abstain"
    else:
        assert (row["frame_index"], row["available_frame_index"]) == expected
        assert diagnostic["admission_weight"] == pytest.approx(qualities[expected[0]])
        with Image.open(tmp_path / "acquisition" / row["mask_path"]) as saved:
            assert np.array_equal(np.asarray(saved) > 0, masks[expected[0]])


@pytest.mark.parametrize("winning_mode", ["box_only", "box_free", None])
def test_alternate_prompt_attempts_and_receipt(tmp_path, monkeypatch, winning_mode):
    frames, detection = video(tmp_path)
    seed = np.zeros((32, 32), dtype=bool)
    seed[8:24, 8:24] = True
    outside = np.zeros_like(seed)
    outside[:4, :4] = True
    empty = np.zeros_like(seed)
    results = iter([
        ({"mode": "box_free"}, {}, .8, seed, .8),
        ({"mode": "combined"}, {}, .8, outside, .8),
        ({"mode": "box_only"}, {}, None,
         seed if winning_mode == "box_only" else outside, .9),
        ({"mode": "box_free"}, {}, .8, seed if winning_mode == "box_free" else empty, .8),
    ])
    calls = []

    def decode(*args, detector, **kwargs):
        calls.append(detector is not None)
        return [next(results) for _ in range(3 if detector else 1)]

    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_frame_alternatives", decode)
    gate = CandidateQualityGate(.5, 1, 1)
    row, diagnostic = produce_sequence(
        None, frames[:2], [detection], tmp_path / "retry",
        acquisition_head=SimpleNamespace(quality_logit=lambda p: torch.tensor(p).logit()),
        acquisition_gate=gate, min_yolo_containment=.5,
    )
    pending, attempt = diagnostic["attempts"]
    assert calls == [False, True]
    policy = admission_policy(gate=gate, min_yolo_containment=.5)
    history = {"box_free": (pending, None)}
    _verify_prompt_mode(attempt, True, pending, policy, "seq", mode_history=history)
    if winning_mode != "box_free":
        assert row is None
        assert diagnostic["status"] == "learned_abstain"
    else:
        assert (row["frame_index"], row["available_frame_index"]) == (1, 1)
        assert row["direct_prompt"]["mode"] == winning_mode
        assert attempt["status"] == "admitted"
    recorded = {item["prompt_mode"]: item for item in
                [attempt, *attempt["alternate_prompt_attempts"]]}
    assert recorded["combined"]["status_reason"] == "candidate_outside_yolo_box"
    if winning_mode == "box_only":
        assert recorded["box_only"]["status"] == "candidate_pending"
        assert "confirmation_iou" not in recorded["box_only"]
        tampered = dict(attempt, status="admitted", confirmation_iou=1.0)
        with pytest.raises(ValueError, match="Unexpected temporal confirmation"):
            _verify_prompt_mode(tampered, True, pending, policy, "seq", mode_history=history)
    else:
        assert recorded["box_only"]["status_reason"] == "candidate_outside_yolo_box"
    tampered = dict(attempt, alternate_prompt_attempts=[])
    with pytest.raises(ValueError, match="Invalid alternate prompts"):
        _verify_prompt_mode(tampered, True, pending, policy, "seq")


@pytest.mark.parametrize("combined_iou", [.7, .4])
@pytest.mark.parametrize("initial_point_iou", [.96, .8])
def test_pending_box_prompts_do_not_skip_independent_points(
        tmp_path, monkeypatch, combined_iou, initial_point_iou):
    frames, detection = video(tmp_path)
    detection = dict(detection, frame_index=0)
    box_mask = np.zeros((32, 32), dtype=bool)
    box_mask[8:24, 8:24] = True
    point_mask = np.roll(box_mask, 16, axis=1)
    results = iter([
        ({"mode": "combined"}, {}, .8, box_mask, combined_iou),
        ({"mode": "box_only"}, {}, None, box_mask, .95),
        ({"mode": "box_free"}, {}, .8, point_mask, initial_point_iou),
        ({"mode": "box_free"}, {}, .8, point_mask, .96),
    ])
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_frame_alternatives",
                        lambda *args, detector, **kwargs: [next(results) for _ in range(3 if detector else 1)])
    gate = CandidateQualityGate(.5, 1, 1)
    row, diagnostic = produce_sequence(
        None, frames[:2], [detection], tmp_path / "pending",
        acquisition_head=SimpleNamespace(quality_logit=lambda p: torch.tensor(p).logit()),
        acquisition_gate=gate,
    )
    pending, admitted = diagnostic["attempts"]
    assert pending["prompt_mode"] == ("box_free" if initial_point_iou > .95 else "box_only")
    assert pending["status"] == "candidate_pending"
    assert pending["alternate_prompt_attempts"][1]["status"] == "candidate_pending"
    assert admitted["status"] == "admitted"
    assert (row["frame_index"], row["available_frame_index"]) == (1, 1)
    assert row["direct_prompt"]["mode"] == "box_free"
    policy = admission_policy(gate=gate)
    _verify_prompt_mode(pending, True, None, policy, "seq")
    history = {item["prompt_mode"]: (item, None)
               for item in [pending, *pending["alternate_prompt_attempts"]]}
    _verify_prompt_mode(admitted, False, pending, policy, "seq", mode_history=history)
    with pytest.raises(ValueError, match="Invalid alternate prompts"):
        _verify_prompt_mode(pending["alternate_prompt_attempts"][0], True, None, policy, "seq")


@pytest.mark.parametrize(
    "third_offset, expected", [(None, None), (7, 2), (16, None)],
)
def test_point_confirmation_starts_fresh_after_box_only(
        tmp_path, monkeypatch, third_offset, expected):
    frames, detection = video(tmp_path)
    seed = np.zeros((32, 32), dtype=bool)
    seed[8:24, :16] = True
    decoded = [
        ({"mode": "box_only"}, {}, None, seed, .85),
        (None, {}, None, None, None),
        ({"mode": "box_free"}, {}, .8, np.roll(seed, 8, axis=1), .8),
    ]
    if third_offset is None:
        frames = frames[:2]
    else:
        decoded.append(
            ({"mode": "box_free"}, {}, .8, np.roll(seed, third_offset, axis=1), .8)
        )
    candidates = iter(decoded)
    monkeypatch.setattr(
        "scripts.export_lean_fgpi_prompts.decode_frame_alternatives",
        lambda *args, detector, **kwargs: [next(candidates) for _ in range(2 if detector else 1)],
    )
    gate = CandidateQualityGate(.5, 1, 1)
    detection = dict(detection, frame_index=0, box_xyxy=[0, 8, 16, 24])
    row, diagnostic = produce_sequence(
        None, frames, [detection], tmp_path / "confirmed",
        acquisition_head=SimpleNamespace(quality_logit=lambda p: torch.tensor(p).logit()),
        acquisition_gate=gate,
    )
    assert [a["status"] for a in diagnostic["attempts"][:2]] == [
        "candidate_pending", "candidate_pending",
    ]
    if expected is None:
        assert row is None
    else:
        assert (row["frame_index"], row["available_frame_index"]) == (expected, expected)
        _, previous, admitted = diagnostic["attempts"]
        policy = admission_policy(gate=gate)
        _verify_learned_decision(admitted, previous, policy, "seq")
        tampered = dict(admitted, confirmation_anchor_iou=0.0)
        with pytest.raises(ValueError, match="Unexpected temporal anchor confirmation"):
            _verify_learned_decision(tampered, previous, policy, "seq")


@pytest.mark.parametrize(
    "observations, expected",
    [
        (["weak"], False),
        (["weak", "strong"], False),
        (["weak", "weak_intervening", "strong"], False),
        (["weak", "weak_intervening", "weak_intervening", "strong"], False),
        (["weak", "different", "strong"], False),
        (["weak", "missing", "strong"], True),
        (["weak", "missing", "missing", "strong"], False),
        (["weak", "missing", "unmatched_high_iou"], False),
        (["weak", "missing", "outside"], False),
        (["weak", "unmatched_high_iou"], False),
        (["isolated_high_iou"], False),
    ],
)
def test_provisional_box_confirms_independently_of_point_quality(
        tmp_path, monkeypatch, observations, expected):
    frames, detection = video(tmp_path)
    frames.append(ManifestFrame("seq", 3, frames[-1].image_path, None))
    frames = frames[:len(observations)]
    seed = np.zeros((32, 32), dtype=bool)
    seed[8:24, :12] = True
    other = np.roll(seed, 16, axis=1)
    scores = {
        "weak": (.485, .006, seed),
        "weak_intervening": (.287, .019, seed),
        "different": (.3, .01, other),
        "strong": (.546, .03, seed),
        "outside": (.9, .03, seed),
        "unmatched_high_iou": (.890, .01, other),
        "isolated_high_iou": (.890, .01, seed),
    }
    steps = iter(observations)

    def decode(*args, detector, **kwargs):
        observation = next(steps)
        if detector is None:
            assert observation == "missing"
            return [(None, {}, None, None, None)]
        iou, point_quality, box_mask = scores[observation]
        return [
            ({"mode": "combined"}, {}, point_quality, other, .2),
            ({"mode": "box_only"}, {}, None, box_mask, iou),
            ({"mode": "box_free"}, {}, point_quality, other, .3),
        ]

    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_frame_alternatives", decode)
    detections = [dict(detection, frame_index=i,
                       box_xyxy=[16, 8, 32, 24] if name == "outside" else [0, 8, 32, 24])
                  for i, name in enumerate(observations) if name != "missing"]
    gate = CandidateQualityGate(.1, 1, 1)
    row, diagnostic = produce_sequence(
        None, frames, detections, tmp_path / "provisional",
        acquisition_head=SimpleNamespace(quality_logit=lambda p: torch.tensor(p).logit()),
        acquisition_gate=gate,
    )
    attempts = diagnostic["attempts"]
    if observations[0] == "weak":
        assert attempts[0]["status"] == "box_provisional"
        assert attempts[0]["admission_weight"] == .485
    if expected:
        assert row["direct_prompt"]["mode"] == "box_only"
        assert row["frame_index"] == row["available_frame_index"] == len(observations) - 1
        policy = admission_policy(gate=gate)
        assert attempts[-1]["status"] == "box_provisional_confirmed"
        _verify_prompt_mode(attempts[-1], True, None, policy, "seq",
                            provisional_box=attempts[0], previous_attempt=attempts[1])
        with pytest.raises(ValueError, match="Unexpected provisional box overlap"):
            _verify_prompt_mode(
                attempts[-1], True, None, policy, "seq", provisional_box=attempts[0],
                previous_attempt=dict(attempts[1], detector_box=detection["box_xyxy"]))
        tampered = dict(attempts[-1], provisional_box_iou=.2)
        with pytest.raises(ValueError, match="Invalid acquisition decision"):
            _verify_prompt_mode(tampered, True, None, policy, "seq",
                                provisional_box=attempts[0], previous_attempt=attempts[1])
    else:
        assert row is None


def test_dense_overlap_reduces_admission_weight_for_mask_spill():
    foreground = torch.zeros(32, 32)
    foreground[8:24, 8:24] = 1
    supported = score_acquisition(foreground.bool().numpy(), foreground, 0.8, None)
    oversized = score_acquisition(np.ones((32, 32), dtype=bool), foreground, 0.8, None)
    assert 0 < oversized["admission_weight"] < supported["admission_weight"] < 1


@pytest.mark.parametrize(("first_iou", "second_iou", "confidence", "disjoint", "expected"), [
    (.55, .43, .9, False, (0, 1)),
    (.43, .55, .9, False, (1, 1)),
    (.55, .43, .6, False, None),
    (.55, .43, .9, True, None),
    (.43, .44, .9, False, None),
])
def test_detector_confirmation_export_and_replay(
        tmp_path, monkeypatch, first_iou, second_iou, confidence, disjoint, expected):
    frames, _ = video(tmp_path)
    manifest, backbone, checkpoint, detector, detections, output = (
        tmp_path / name for name in (
            "images.jsonl", "lean.pt", "fgpi.pt", "yolo.pt", "detections.jsonl", "prompts"))
    manifest.write_text("".join(
        json.dumps(dict(split="dev", video_id="seq", frame_index=frame.frame_index,
                        image=frame.image_path.name)) + "\n" for frame in frames))
    for path in (backbone, checkpoint, detector):
        path.write_bytes(path.name.encode())
    revision = "lean-test-revision"
    gate = CandidateQualityGate(.5, 1, 1)
    provenance = {"backbone_sha256": file_sha256(backbone), "lean_source_revision": revision}

    def detect(_model, frame, **_options):
        i = frame.frame_index
        if i > 1:
            return None
        box = [16, 0, 32, 32] if i == 1 and disjoint else [0, 0, 16, 32]
        return dict(video_id="seq", frame_index=i, box_xyxy=box,
                    confidence=confidence if i == 1 else .9,
                    image_sha256=file_sha256(frame.image_path))

    def decode(*_args, detector, **_options):
        abstain = (None, {}, None, None, None)
        if detector is None:
            return [abstain]
        i = detector["frame_index"]
        x = detector["box_xyxy"][0]
        mask = np.zeros((32, 32), dtype=bool)
        mask[16*i:16*i+8, x:x+8] = True
        prompt = dict(mode="box_only", box_xyxy=detector["box_xyxy"],
                      point_coords=[], point_labels=[], decision="augmented",
                      point_residual_weight=None)
        return [(prompt, {}, None, mask, [first_iou, second_iou][i]), abstain]

    monkeypatch.setattr("scripts.run_author_baseline.source_identity",
                        lambda method: (tmp_path, revision))
    monkeypatch.setattr("scripts.run_author_baseline.build_author_predictor", lambda *_: None)
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.load_acquisition_checkpoint",
                        lambda *_args, **_kwargs: (object(), gate, provenance))
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.predict_detection", detect)
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.decode_frame_alternatives", decode)
    args = SimpleNamespace(
        image_manifest=manifest, backbone_sha256=file_sha256(backbone),
        detector_sha256=file_sha256(detector), split="dev", positives=1, negatives=1,
        unrestricted_points=False, admission_calibration=None, min_yolo_containment=None,
        quality_threshold=None, prefer_confirmed_quality=False, confirm_with_detector=True)
    receipt = export_lean_prompts(
        manifest, detections, detector, args.detector_sha256, backbone, args.backbone_sha256,
        output, acquisition_checkpoint=checkpoint, device="cpu", positives=1, negatives=1,
        confirm_with_detector=True, detector_model=object(), detector_options=dict(
            target_class=0, image_size=640, yolo_conf=.25, iou=.7, device="cpu"))
    videos = load_manifest(manifest, "dev", require_masks=False)
    frozen = output / "frozen_prompts.jsonl"
    prompts = verify_prompts(args, frozen, videos, detections,
                             revision, file_sha256(checkpoint), gate, provenance)
    if expected is None:
        assert not prompts
        return
    prompt = prompts["seq"]
    assert (prompt["frame_index"], prompt["available_frame_index"]) == expected
    assert receipt["per_video"]["seq"].pop("detector_confirmed") is True
    (output / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Invalid acquisition decision"):
        verify_prompts(args, frozen, videos, detections,
                       revision, file_sha256(checkpoint), gate, provenance)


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


def test_verify_exported_sparse_points_and_yolo_coverage(tmp_path, monkeypatch):
    frames, _ = video(tmp_path)
    manifest = tmp_path / "images.jsonl"
    manifest.write_text("".join(
        json.dumps(dict(split="dev", video_id=name, frame_index=frame.frame_index,
                        image=frame.image_path.name)) + "\n"
        for name in ("seq_a", "seq_b") for frame in frames))
    backbone, checkpoint, detector = (
        tmp_path / name for name in ("lean.pt", "fgpi.pt", "yolo.pt"))
    for path in (backbone, checkpoint, detector):
        path.write_bytes(path.name.encode())
    revision = "lean-test-revision"
    gate = CandidateQualityGate(0.5, 5, 5, variable_point_counts=True)
    provenance = {"backbone_sha256": file_sha256(backbone), "lean_source_revision": revision}

    class SparseHeatmaps:
        quality_descriptor = staticmethod(MultiScaleForegroundAcquisitionHead.quality_descriptor)

        def __call__(self, features):
            maps = torch.full((1, 2, *features.shape[-2:]), -10.)
            maps[0, 0, 8, 8] = 10
            return {"point_logits": maps, "quality_features": features.unsqueeze(0)}

        def quality_logit(self, descriptor):
            assert descriptor.shape == (1, 2 * 32 + 4)
            return torch.tensor(2.)

    monkeypatch.setattr("scripts.run_author_baseline.source_identity",
                        lambda method: (tmp_path, revision))
    monkeypatch.setattr("scripts.run_author_baseline.build_author_predictor",
                        lambda *args: FakeLeanPromptPredictor())
    monkeypatch.setattr("scripts.export_lean_fgpi_prompts.load_acquisition_checkpoint",
                        lambda *args, **kwargs: (SparseHeatmaps(), gate, provenance))
    detections = tmp_path / "detections.jsonl"
    output = tmp_path / "prompts"
    args = SimpleNamespace(
        image_manifest=manifest, backbone_sha256=file_sha256(backbone),
        detector_sha256=file_sha256(detector), split="dev", positives=5, negatives=5,
        unrestricted_points=False, admission_calibration=None, min_yolo_containment=None,
        quality_threshold=None, prefer_confirmed_quality=False)
    receipt = export_lean_prompts(
        manifest, detections, detector, args.detector_sha256, backbone, args.backbone_sha256,
        output, acquisition_checkpoint=checkpoint, device="cpu", variable_point_counts=True,
        detector_model=FakeYOLO(), detector_options=dict(
            target_class=1, image_size=640, yolo_conf=0.25, iou=0.7, device="cpu"))
    videos = load_manifest(manifest, "dev", require_masks=False)
    prompts = verify_prompts(args, output / "frozen_prompts.jsonl", videos, detections,
                             revision, file_sha256(checkpoint), gate, provenance)
    assert receipt["detector_calls"] == 4
    assert prompts.keys() == videos.keys()
    for prompt in prompts.values():
        assert prompt["direct_prompt"]["mode"] == "combined"
        assert prompt["direct_prompt"]["point_labels"] == [1]

    receipt["per_video"]["seq_b"]["detector_frames_processed"] = 1
    (output / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="YOLO prefix ends at the wrong frame for seq_b"):
        verify_prompts(args, output / "frozen_prompts.jsonl", videos, detections,
                       revision, file_sha256(checkpoint), gate, provenance)
