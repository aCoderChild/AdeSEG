from pathlib import Path

import numpy as np
import pytest

import scripts.run_capg_lean_polypgen as runner
from modeling.modules.CAPG.prompt_generation import (
    apply_capg_prompt,
    validate_capg_prompt,
)


def _frames(count):
    return [(i, Path(f"frame{i}.jpg"), Path(f"mask{i}.jpg")) for i in range(count)]


def test_prompt_validation_checks_calibrated_confidences():
    prompt = {
        "mode": "box_free", "point_coords": [[1.0, 1.0]],
        "point_labels": [1], "point_calibrated_confidences": [1.2],
    }
    with pytest.raises(ValueError, match="point_calibrated_confidences"):
        validate_capg_prompt(prompt, image_hw=(4, 4))


def test_capg_prompt_is_point_only():
    prompt = {
        "mode": "box_free",
        "point_coords": [[10.0, 10.0], [70.0, 70.0], [90.0, 90.0]],
        "point_labels": [1, 0, 1],
        "point_confidences": [0.9, 0.8, 0.7],
        "point_calibrated_confidences": [0.8, 0.7, 0.6],
    }
    capg, metadata = runner._prompt_for_mode(
        prompt, (0.9, [0.0, 0.0, 60.0, 60.0]), mode="capg", image_hw=(100, 100)
    )
    assert capg["mode"] == "box_free"
    assert "box_xyxy" not in capg
    assert capg["point_coords"] == prompt["point_coords"]
    assert capg["point_labels"] == prompt["point_labels"]
    assert metadata["prompt_inputs"] == "capg_points_only"


def test_capg_prompt_recovery_has_no_detector_box():
    prompt = {
        "mode": "box_free", "point_coords": [[10.0, 10.0], [20.0, 20.0]],
        "point_labels": [1, 0], "point_confidences": [0.7, 0.95],
    }
    capg, metadata = runner._prompt_for_mode(prompt, None, mode="capg", image_hw=(40, 40))
    assert capg["mode"] == "box_free"
    assert "box_xyxy" not in capg
    assert capg["point_coords"] == prompt["point_coords"]
    assert metadata["yolo_box_added"] is False


def test_yolo_prompt_mode_is_strictly_box_only():
    capg = {
        "mode": "box_free", "point_coords": [[10.0, 10.0]],
        "point_labels": [1], "point_confidences": [0.9],
    }
    yolo, yolo_meta = runner._prompt_for_mode(
        capg, (0.9, [1.0, 2.0, 20.0, 30.0]), mode="yolo", image_hw=(40, 40)
    )
    assert yolo["mode"] == "box_only"
    assert yolo_meta["capg_points_generated"] == 0
    no_detection, no_detection_meta = runner._prompt_for_mode(
        capg, None, mode="yolo", image_hw=(40, 40)
    )
    assert no_detection is None
    assert no_detection_meta["yolo_fallback"] is False
    assert no_detection_meta["selection_strategy"] == "yolo_no_detection"


def test_yolo_first_recovery_keeps_prompt_sources_separate():
    capg = {
        "mode": "box_free", "point_coords": [[10.0, 10.0]],
        "point_labels": [1], "point_confidences": [0.9],
    }
    yolo, yolo_meta = runner._prompt_for_mode(
        capg, (0.9, [1.0, 2.0, 20.0, 30.0]),
        mode="yolo_first_capg_recovery", image_hw=(40, 40),
    )
    assert yolo["mode"] == "box_only"
    assert yolo_meta["selection_strategy"] == "yolo_first"
    assert yolo_meta["capg_points_used"] == 0
    recovery, recovery_meta = runner._prompt_for_mode(
        capg, None, mode="yolo_first_capg_recovery", image_hw=(40, 40)
    )
    assert recovery["mode"] == "box_free"
    assert recovery_meta["selection_strategy"] == "capg_recovery"
    assert recovery_meta["yolo_fallback"] is True


def test_yolo_receipt_contract_has_no_capg_fallback():
    contract = runner._receipt_prompt_contract("yolo")
    assert contract["capg_generated_in_every_mode"] is False
    assert "strict YOLO box-only" in contract["initialization"]
    assert "CAPG fallback" in contract["initialization"]


def test_yolo_first_recovery_receipt_contract():
    contract = runner._receipt_prompt_contract("yolo_first_capg_recovery")
    assert contract["capg_generated_in_every_mode"] is True
    assert "YOLO box-only" in contract["initialization"]
    assert "CAPG points-only recovery" in contract["initialization"]


def test_yolo_initialization_searches_late_frames_without_capg(monkeypatch):
    detections = [None, None, (0.88, [1.0, 2.0, 20.0, 30.0])]
    monkeypatch.setattr(runner, "_yolo_box", lambda *args, **kwargs: detections.pop(0))
    result = runner._find_initialization(
        _frames(4), object(), device="cpu", confidence=0.25,
        image_size=640, iou=0.7, minimum_yolo_confidence=0.7,
        capg_prompt_for_frame=None,
    )
    assert result["source"] == "yolo"
    assert result["frame_index"] == 2
    assert result["detector_frames_tested"] == 3


def test_yolo_initialization_records_no_detection_without_capg(monkeypatch):
    monkeypatch.setattr(runner, "_yolo_box", lambda *args, **kwargs: None)
    result = runner._find_initialization(
        _frames(3), object(), device="cpu", confidence=0.25,
        image_size=640, iou=0.7, minimum_yolo_confidence=0.7,
        capg_prompt_for_frame=None,
    )
    assert result["source"] == "yolo_no_detection"
    assert result["frame_index"] is None
    assert result["detector_frames_tested"] == 3


def test_box_only_prompt_validation():
    prompt = runner._box_only_prompt((0.9, [0.0, 0.0, 10.0, 10.0]))
    assert validate_capg_prompt(prompt, image_hw=(20, 20)) == ([], [])
    with pytest.raises(ValueError, match="Box-only"):
        validate_capg_prompt(
            dict(prompt, point_coords=[[1.0, 1.0]], point_labels=[1]),
            image_hw=(20, 20),
        )


def test_box_only_apply_does_not_pass_custom_weights():
    calls = []

    class Predictor:
        def add_new_points_or_box(self, *args, **kwargs):
            calls.append(kwargs)

    apply_capg_prompt(
        Predictor(), {"video_height": 20, "video_width": 20}, 0, 1,
        {"mode": "box_only", "box_xyxy": [0.0, 0.0, 10.0, 10.0],
         "point_coords": [], "point_labels": []},
    )
    assert calls[0]["box"] == [0.0, 0.0, 10.0, 10.0]
    assert calls[0]["points"] is None
    assert calls[0]["labels"] is None
    assert "point_weights" not in calls[0]
    assert "box_weight" not in calls[0]


def test_capg_fallback_selects_best_early_candidate(monkeypatch):
    monkeypatch.setattr(runner, "_yolo_box", lambda *args, **kwargs: None)
    scores = [0.12, 0.67, 0.41, 0.91]
    result = runner._find_initialization(
        _frames(6), object(), device="cpu", confidence=0.25,
        image_size=640, iou=0.7, minimum_yolo_confidence=0.7,
        capg_prompt_for_frame=lambda index: (
            {"point_coords": [[float(index), 1.0]], "point_labels": [1]},
            {"positive_confidence": scores[index]},
        ), capg_frame_window=4, forward_only=True,
    )
    assert result["source"] == "capg"
    assert result["frame_index"] == 3
    assert result["detector_frames_tested"] == 6


def test_reliable_yolo_frame_remains_primary(monkeypatch):
    detections = [None, (0.88, [1.0, 2.0, 20.0, 30.0])]
    monkeypatch.setattr(runner, "_yolo_box", lambda *args, **kwargs: detections.pop(0))
    result = runner._find_initialization(
        _frames(4), object(), device="cpu", confidence=0.25,
        image_size=640, iou=0.7, minimum_yolo_confidence=0.7,
        capg_prompt_for_frame=lambda index: (_ for _ in ()).throw(
            AssertionError("CAPG must not replace a reliable YOLO initialization")
        ), capg_frame_window=4,
    )
    assert result["source"] == "yolo"
    assert result["frame_index"] == 1


def test_decoder_quality_applies_explicit_thresholds():
    result = runner._quality_decision(
        {"predicted_iou": 0.2, "object_presence": 0.3},
        minimum_predicted_iou=0.7,
        minimum_object_presence=0.5,
    )
    assert result["accepted"] is False
    assert result["action"] == "reject"
    assert result["reasons"] == [
        "predicted_iou_below_threshold",
        "object_presence_below_threshold",
    ]


def test_decoder_quality_without_thresholds_remains_telemetry():
    result = runner._quality_decision(
        {"predicted_iou": 0.2, "object_presence": 0.3}
    )
    assert result["accepted"] is None
    assert result["action"] == "record_only"


def test_independent_candidate_selection_uses_isolated_prompt_states():
    class Predictor:
        def init_state(self, **kwargs):
            return {"video_height": 40, "video_width": 40, "num_frames": 2}

        def reset_state(self, state):
            return None

        def _make_capg_prompt_with_details(self, state, frame_index):
            return (
                {"mode": "box_free", "point_coords": [[5.0, 5.0]],
                 "point_labels": [1]},
                {"positive_confidence": 0.8},
            )

        def initialize(self, state, *, frame_index, object_id, prompt):
            state["prompt_mode"] = prompt["mode"]

        def initialization_quality(self, state, frame_index, object_id=1):
            return ({"predicted_iou": 0.9, "object_presence": 0.8}
                    if state["prompt_mode"] == "box_only" else
                    {"predicted_iou": 0.75, "object_presence": 0.75})

    result = runner._select_independent_candidate(
        Predictor(), "staged", 0, (0.9, [0.0, 0.0, 20.0, 20.0]),
        minimum_predicted_iou=0.7, minimum_object_presence=0.5,
    )
    assert result["selected"]["source"] == "yolo"
    assert {item["source"] for item in result["candidates"]} == {"yolo", "capg"}
    assert all(item["prompt"]["mode"] != "native" for item in result["candidates"])


def test_independent_candidate_selection_rejects_missing_decoder_quality():
    class Predictor:
        def init_state(self, **kwargs):
            return {"video_height": 40, "video_width": 40, "num_frames": 1}

        def reset_state(self, state):
            return None

        def _make_capg_prompt_with_details(self, state, frame_index):
            return ({"mode": "box_free", "point_coords": [[5.0, 5.0]],
                     "point_labels": [1]}, {})

        def initialize(self, state, *, frame_index, object_id, prompt):
            state["prompt_mode"] = prompt["mode"]

        def initialization_quality(self, state, frame_index, object_id=1):
            return {}

    result = runner._select_independent_candidate(
        Predictor(), "staged", 0, None,
        minimum_predicted_iou=0.7, minimum_object_presence=0.5,
    )
    assert result["selected"] is None
    assert result["candidates"][0]["quality"]["accepted"] is False


def test_mask_box_iou_uses_mask_extent_and_detector_box():
    mask = np.zeros((6, 8), dtype=bool)
    mask[2:5, 1:4] = True
    assert runner._mask_box_iou(mask, [1.0, 2.0, 4.0, 5.0]) == pytest.approx(1.0)
    assert runner._mask_box_iou(np.zeros_like(mask), [1.0, 2.0, 4.0, 5.0]) is None


def test_mask_box_coverage_detects_undersegmentation_inside_detector_box():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:4, 2:4] = True
    assert runner._mask_box_coverage(mask, [0.0, 0.0, 10.0, 10.0]) == pytest.approx(0.04)
    assert runner._mask_box_coverage(mask, [2.0, 2.0, 4.0, 4.0]) == pytest.approx(1.0)
    assert runner._mask_box_coverage(np.zeros_like(mask), [0.0, 0.0, 10.0, 10.0]) == 0.0


def test_box_iou_detects_detector_transition():
    assert runner._box_iou([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]) == pytest.approx(1.0)
    assert runner._box_iou([0.0, 0.0, 10.0, 10.0], [8.0, 0.0, 18.0, 10.0]) == pytest.approx(1 / 9)


def test_high_confidence_transition_starts_a_new_episode():
    detections = {
        0: (0.9, [0.0, 0.0, 10.0, 10.0]),
        1: (0.9, [0.0, 0.0, 10.0, 10.0]),
        2: (0.9, [40.0, 40.0, 50.0, 50.0]),
        3: (0.9, [40.0, 40.0, 50.0, 50.0]),
    }
    assert runner._detector_episodes(
        detections, 0.7, minimum_transition_iou=0.1,
        minimum_episode_hits=1,
    ) == [(0, 1), (2, 3)]


def test_detector_episode_uses_continuation_threshold_and_closes_at_end():
    detections = {
        0: (0.8, [0.0, 0.0, 4.0, 4.0]),
        1: (0.3, [0.0, 0.0, 4.0, 4.0]),
        2: None,
        3: None,
        4: (0.8, [0.0, 0.0, 4.0, 4.0]),
    }
    assert runner._detector_episodes(
        detections, 0.7, continuation_confidence=0.25,
        minimum_episode_hits=1,
    ) == [(0, 1), (4, 4)]


def test_weak_detection_cannot_bridge_a_missed_frame():
    detections = {
        0: (0.8, [0.0, 0.0, 4.0, 4.0]),
        1: None,
        2: (0.3, [0.0, 0.0, 4.0, 4.0]),
        3: (0.8, [0.0, 0.0, 4.0, 4.0]),
    }
    assert runner._detector_episodes(
        detections, 0.7, continuation_confidence=0.25,
        minimum_episode_hits=1,
    ) == [(0, 0), (3, 3)]


def test_weak_spatially_unrelated_detection_cannot_continue_episode():
    detections = {
        0: (0.8, [0.0, 0.0, 10.0, 10.0]),
        1: (0.3, [20.0, 20.0, 30.0, 30.0]),
        2: (0.3, [20.0, 20.0, 30.0, 30.0]),
        3: (0.8, [0.0, 0.0, 10.0, 10.0]),
    }
    assert runner._detector_episodes(
        detections, 0.7, continuation_confidence=0.25,
        minimum_episode_hits=1,
    ) == [(0, 0), (3, 3)]


def test_sequence_eight_detector_episodes_exclude_false_transition_boxes():
    detections = {
        0: (0.89, [0.0, 0.0, 661.6, 1071.4]),
        1: (0.94, [2.7, 1.2, 574.9, 981.6]),
        2: (0.92, [3.1, 0.3, 573.1, 1004.5]),
        3: (0.89, [3.7, 0.6, 568.2, 974.8]),
        4: (0.88, [1.7, 0.0, 518.9, 987.5]),
        5: (0.86, [2.0, 0.0, 518.6, 969.6]),
        6: (0.89, [3.2, 0.0, 541.2, 1000.4]),
        7: (0.87, [0.3, 0.0, 517.8, 959.6]),
        8: (0.89, [0.0, 0.1, 389.5, 679.7]),
        9: (0.48, [489.8, 192.0, 839.4, 608.5]),
        10: (0.65, [362.9, 278.2, 740.2, 652.7]),
        11: (0.84, [311.4, 312.3, 701.3, 741.9]),
        12: (0.69, [231.0, 331.1, 624.9, 802.5]),
        13: (0.76, [166.2, 272.3, 735.6, 988.3]),
        14: (0.81, [162.9, 205.8, 740.4, 811.9]),
        15: None,
        16: (0.42, [122.4, 0.0, 1291.9, 995.4]),
        17: None,
        18: (0.92, [4.2, 0.0, 406.3, 1012.3]),
    }
    assert runner._detector_episodes(
        detections, 0.7, continuation_confidence=0.25,
    ) == [(0, 8), (11, 14)]


def test_detector_episode_requires_temporal_confirmation_for_false_short_run():
    detections = {index: None for index in range(73)}
    detections.update({
        65: (0.85, [345.0, 31.0, 1238.0, 953.0]),
        66: (0.86, [14.0, 0.0, 1105.0, 999.0]),
        69: (0.85, [772.0, 1.0, 1035.0, 516.0]),
        70: (0.84, [599.0, 0.0, 929.0, 487.0]),
        71: (0.92, [1.0, 0.0, 687.0, 1068.0]),
        72: (0.91, [6.0, 0.0, 730.0, 1060.0]),
    })
    assert runner._detector_episodes(detections, 0.7) == [(69, 72)]


def test_rejected_initialization_uses_next_detector_frame():
    detections = {
        3: (0.86, [0.0, 0.0, 4.0, 4.0]),
        4: (0.84, [0.0, 0.0, 4.0, 4.0]),
        5: (0.65, [0.0, 0.0, 4.0, 4.0]),
    }
    assert runner._next_accepted_detection(detections, 4, 5, 0.7) == 4
    assert runner._initialization_is_reliable({"predicted_iou": 0.69}, 0.7) is False
    assert runner._initialization_is_reliable({"predicted_iou": 0.7}, 0.7) is True
    assert runner._initialization_is_reliable(
        {"predicted_iou": 0.9, "object_presence": 0.4},
        0.7,
        0.5,
    ) is False


