import torch
from pathlib import Path
import subprocess
import sys


def test_cafe_adapter_only_gradients():
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(attention_grid=4).train()
    reader.freeze_attention()
    current = [
        torch.randn(1, 32, 8, 8),
        torch.randn(1, 64, 4, 4),
        torch.randn(1, 256, 2, 2),
    ]
    history = [[value.detach().clone() for value in current]]

    loss = reader(current, history)[2].square().mean()
    loss.backward()

    assert all(not parameter.requires_grad for parameter in reader.attention_parameters)
    assert all(parameter.grad is not None for parameter in reader.trainable_adapter_parameters())


def test_cafe_training_path_does_not_import_detectors():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import modeling.modules.CAFE; "
                "import modeling.training.cafe_trainer; "
                "assert not any(n == 'modeling.modules.CAPG' or n.startswith('modeling.modules.CAPG.') for n in sys.modules); "
                "assert not any(n == 'ultralytics' or n.startswith('ultralytics.') for n in sys.modules)"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_cafe_training_uses_detector_independent_mask_seed(tmp_path):
    from PIL import Image

    from modeling.training.cafe_trainer import _ground_truth_mask_seed

    background = tmp_path / "background.png"
    foreground = tmp_path / "foreground.png"
    image = Image.new("L", (8, 6), 0)
    image.save(background)
    image.putpixel((3, 2), 255)
    image.save(foreground)
    frame, mask = _ground_truth_mask_seed([{"mask": background}, {"mask": foreground}])

    expected = torch.zeros((6, 8), dtype=torch.bool)
    expected[2, 3] = True
    assert frame == 1
    assert torch.equal(mask, expected)


def test_cafe_rejects_mismatched_level_batches():
    from modeling.modules.CAFE import LeanCMSAReader
    from modeling.modules.CAFE.memory_update import _as_bchw

    reader = LeanCMSAReader(attention_grid=4)
    current = [
        torch.zeros(1, 32, 2, 2),
        torch.zeros(2, 64, 1, 1),
        torch.zeros(1, 256, 1, 1),
    ]
    try:
        reader(current, [])
    except ValueError as exc:
        assert "share a batch size" in str(exc)
    else:
        raise AssertionError("mismatched FPN batches were accepted")

    native = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 2, 64),
        torch.zeros(1, 1, 256),
    ]
    try:
        _as_bchw(native, [(2, 2), (1, 1), (1, 1)], reader)
    except ValueError as exc:
        assert "share a batch size" in str(exc)
    else:
        raise AssertionError("FPN conversion accepted mismatched batches")


def test_cmsa_batched_clips_match_independent_reads():
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(attention_grid=2).eval()
    generator = torch.Generator().manual_seed(7)
    frames = [
        [torch.randn(2, channels, size, size, generator=generator)
         for channels, size in ((32, 8), (64, 4), (256, 2))]
        for _ in range(3)
    ]
    with torch.no_grad():
        batched = reader.cmsa_output(frames[-1], frames[:-1])
        independent = []
        for index in range(2):
            clip = [[level[index:index + 1] for level in frame] for frame in frames]
            independent.append(reader.cmsa_output(clip[-1], clip[:-1]))
    torch.testing.assert_close(batched, torch.cat(independent))


def test_cafe_rejects_history_device_or_dtype_mismatch():
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(attention_grid=4)
    current = [
        torch.zeros(1, 32, 2, 2),
        torch.zeros(1, 64, 1, 1),
        torch.zeros(1, 256, 1, 1),
    ]
    history = [value.double() for value in current]
    try:
        reader(current, [history])
    except ValueError as exc:
        assert "match the reference device and dtype" in str(exc)
    else:
        raise AssertionError("history dtype mismatch was accepted")


def test_cafe_rejects_malformed_feature_values_and_sizes():
    from modeling.modules.CAFE import LeanCMSAReader
    from modeling.modules.CAFE.memory_update import _as_bchw

    reader = LeanCMSAReader(attention_grid=4)
    current = [
        torch.zeros(1, 32, 2, 2),
        torch.zeros(1, 64, 1, 1),
        torch.zeros(1, 256, 1, 1),
    ]
    try:
        reader([current[0], "bad", current[2]], [])
    except ValueError as exc:
        assert "three BCHW levels" in str(exc)
    else:
        raise AssertionError("non-tensor FPN level was accepted")

    native = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    try:
        _as_bchw(native, [(2, 2), 1, (1, 1)], reader)
    except ValueError as exc:
        assert "Invalid FPN size" in str(exc)
    else:
        raise AssertionError("malformed FPN size was accepted")


def test_cafe_checkpoint_and_runtime_scale_contract(tmp_path):
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(attention_grid=4)
    assert reader.update_scale == 1.0
    path = Path(tmp_path) / "adapter.pt"
    torch.save(reader.checkpoint_payload(), path)
    restored = LeanCMSAReader(attention_grid=4)
    restored.load_adapter_checkpoint(path)
    assert restored.update_scale == 1.0
    finetune = LeanCMSAReader(attention_grid=4)
    assert finetune.load_adapter_checkpoint_for_finetune(path) == "lean_cmsa_adapter_finetune"

    legacy_payload = reader.checkpoint_payload()
    legacy_payload["format"] = "adeseg_lean_cmsa_adapter_v8"
    legacy_payload.pop("history_policy")
    legacy_path = Path(tmp_path) / "legacy_adapter.pt"
    torch.save(legacy_payload, legacy_path)
    legacy_finetune = LeanCMSAReader(attention_grid=4)
    assert (
        legacy_finetune.load_adapter_checkpoint_for_finetune(legacy_path)
        == "lean_cmsa_adapter_finetune"
    )


def test_cafe_preserves_causal_history_order_for_three_frames():
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(max_history=3)
    frames = [object(), object(), object()]
    current = object()
    causal = reader._causal_frames(current, frames)
    assert causal == [frames[0], frames[1], frames[2], current]


def test_cafe_rejects_explicit_frames_beyond_history_bound():
    from modeling.modules.CAFE import LeanCMSAReader

    reader = LeanCMSAReader(max_history=2)
    frame = [
        torch.zeros(1, 32, 2, 2),
        torch.zeros(1, 64, 1, 1),
        torch.zeros(1, 256, 1, 1),
    ]
    try:
        reader.cmsa_output(frame, frames=[frame, frame, frame, frame])
    except ValueError as exc:
        assert "maximum is 3" in str(exc)
    else:
        raise AssertionError("explicit CMSA frames bypassed the history bound")


def test_cafe_routes_delayed_memory_encoding_through_enriched_features():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True, quality_iou=1.0,
        ):
            return {
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
                "predicted_iou": torch.tensor([quality_iou]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            self.encoded_features = current_vision_feats

        def _run_memory_encoder(self, frame_idx, **kwargs):
            native = [
                torch.zeros(4, 1, 32),
                torch.zeros(1, 1, 64),
                torch.zeros(1, 1, 256),
            ]
            self._encode_new_memory(current_vision_feats=native)

        def _encode_new_memory(self, current_vision_feats):
            self.encoded_features = current_vision_feats

    reader = LeanCMSAReader(attention_grid=4).eval()
    reader.forward = lambda current, history, **kwargs: [
        current[0], current[1], current[2] + 1
    ]
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
        )
        predictor._run_memory_encoder(frame_idx=1)
    assert torch.allclose(predictor.encoded_features[2], torch.ones(1, 256, 1))


def test_cafe_stores_returned_native_memory_in_deferred_output():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            return {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "predicted_iou": torch.tensor([1.0]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_new_memory(
            self, current_vision_feats, feat_sizes, pred_masks_high_res,
            object_score_logits, is_mask_from_pts,
        ):
            self.encoded_features = current_vision_feats
            return "enriched-memory", "memory-position"

    reader = LeanCMSAReader(attention_grid=4).eval()
    reader.forward = lambda current, history, **kwargs: [
        current[0], current[1], current[2] + 1
    ]
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
        result = predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
    assert torch.allclose(predictor.encoded_features[2], torch.ones(1, 256, 1))
    assert result["maskmem_features"] == "enriched-memory"
    assert result["maskmem_pos_enc"] == "memory-position"


def test_cafe_uses_conditioning_anchor_and_latest_reliable_frame():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True, quality_iou=1.0,
        ):
            return {
                "predicted_iou": torch.tensor([quality_iou]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    seen = []

    def forward(current, history, **kwargs):
        seen.append(history)
        return list(current)

    reader.forward = forward
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    sizes = [(2, 2), (1, 1), (1, 1)]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(0, True, current, sizes)
        predictor.track_step(1, False, current, sizes)
        predictor.track_step(2, False, current, sizes, quality_iou=0.1)
        predictor.track_step(3, False, current, sizes)

    assert [len(history) for history in seen] == [0, 2, 2, 2]
    assert seen[1][0][2] is seen[1][1][2]
    assert seen[2][0][2] is not seen[2][1][2]
    assert seen[3][1][2] is seen[2][1][2]


def test_cafe_rejects_reader_device_or_dtype_changes():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            return {"predicted_iou": torch.tensor([1.0])}

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    reader.forward = lambda current, history, **kwargs: [
        current[0], current[1], current[2].double()
    ]
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    predictor = Predictor()
    with apply_cafe_to_predictor(predictor, reader):
        try:
            predictor.track_step(
                frame_idx=0,
                is_init_cond_frame=True,
                current_vision_feats=current,
                feat_sizes=[(2, 2), (1, 1), (1, 1)],
            )
        except RuntimeError as exc:
            assert "device/dtype contract" in str(exc)
        else:
            raise AssertionError("reader dtype change was accepted")


def test_cafe_zero_native_slots_skip_delayed_memory_encoding():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False
        num_maskmem = 7

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=False,
        ):
            return {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "predicted_iou": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            raise AssertionError("unexpected immediate memory encoding")

        def _run_memory_encoder(self, frame_idx, **kwargs):
            raise AssertionError("wrapper should intercept delayed memory encoding")

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(
        predictor, reader, native_memory_slots=0
    ):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
        )
        assert predictor.num_maskmem == 0
        assert predictor._run_memory_encoder(frame_idx=0) == (None, None)
    assert predictor.num_maskmem == 7


def test_cafe_rejects_unreliable_propagated_delayed_memory_encoding():
    import weakref

    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            self.last_feature = weakref.ref(current_vision_feats[-1])
            return {
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
                "predicted_iou": torch.tensor([0.1]),
                "object_presence": torch.tensor([0.1]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            self.encoded = current_vision_feats

        def _run_memory_encoder(self, frame_idx):
            self._encode_memory_in_output(current_vision_feats=[])

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        result = predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
        assert result["maskmem_features"] is not None
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
        )
        assert predictor.last_feature() is None
        assert predictor._run_memory_encoder(frame_idx=1) == (None, None)


class _FakePredictor:
    training = False
    num_maskmem = 7

    def track_step(self, frame_idx, is_init_cond_frame, current_vision_feats,
                   feat_sizes, quality_iou, quality_presence):
        return {
            "pred_masks_high_res": torch.ones(1, 1, 2, 2),
            "maskmem_features": torch.ones(1, 2, 1, 1),
            "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
            "maskmem_features_seq": torch.ones(2, 1, 2),
            "maskmem_pos_seq": torch.ones(2, 1, 2),
            "predicted_iou": torch.tensor([quality_iou]),
            "object_presence": torch.tensor([quality_presence]),
        }

    def _encode_memory_in_output(self, **kwargs):
        return None


def test_cafe_skips_unreliable_temporal_memory():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = _FakePredictor()
    telemetry = []
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(
        predictor, reader, telemetry=telemetry
    ):
        conditioning = predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=0.1,
            quality_presence=0.1,
        )
        reliable = predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=0.9,
            quality_presence=0.9,
        )
        unreliable = predictor.track_step(
            frame_idx=2, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=0.2,
            quality_presence=0.9,
        )
    assert reliable["maskmem_features"] is not None
    assert conditioning["maskmem_features"] is not None
    assert unreliable["maskmem_features"] is None
    assert unreliable["maskmem_pos_enc"] is None
    assert unreliable["maskmem_features_seq"] is None
    assert unreliable["maskmem_pos_seq"] is None
    assert [row["history_cached"] for row in telemetry] == [True, True, False]
    assert telemetry[-1]["memory_write"] is False


def test_cafe_never_keeps_rejected_frame_in_history():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = _FakePredictor()
    telemetry = []
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    sizes = [(2, 2), (1, 1), (1, 1)]
    with apply_cafe_to_predictor(predictor, reader, telemetry=telemetry):
        predictor.track_step(
            0, True, current, sizes, quality_iou=1.0, quality_presence=1.0
        )
        predictor.track_step(
            1, False, current, sizes, quality_iou=0.45, quality_presence=1.0
        )
        predictor.track_step(
            2, False, current, sizes, quality_iou=0.3, quality_presence=1.0
        )

    assert telemetry[1]["memory_rejected"] is True
    assert telemetry[1]["history_rejected"] is True
    assert telemetry[1]["history_cached"] is False
    assert telemetry[2]["consecutive_memory_rejections"] == 2
    assert telemetry[2]["latest_frame"] is None


def test_cafe_rejects_only_gross_temporal_mask_jump():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            mask = torch.zeros(1, 1, 2, 2)
            if frame_idx == 0:
                mask[..., 0, 0] = 1
            else:
                mask[...] = 1
            return {
                "pred_masks_high_res": mask,
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
                "predicted_iou": torch.tensor([1.0]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    telemetry = []
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader, telemetry=telemetry):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)],
        )
        result = predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)],
        )
    assert result["maskmem_features"] is None
    assert telemetry[-1]["history_cached"] is False
    assert telemetry[-1]["temporal_reasons"] == ["temporal_mask_geometry_jump"]


def test_cafe_admits_recovery_with_presence_after_rejection():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            mask = torch.zeros(1, 1, 2, 2)
            if frame_idx == 0 or frame_idx == 2:
                mask[..., 0, 0] = 1
            return {
                "pred_masks_high_res": mask,
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
                "predicted_iou": torch.tensor([0.45 if frame_idx == 2 else 1.0]),
                "object_presence": torch.tensor([0.9]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    telemetry = []
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    sizes = [(2, 2), (1, 1), (1, 1)]
    with apply_cafe_to_predictor(predictor, reader, telemetry=telemetry):
        predictor.track_step(0, True, current, sizes)
        rejected = predictor.track_step(1, False, current, sizes)
        recovered = predictor.track_step(2, False, current, sizes)
        predictor.track_step(3, False, current, sizes)
        predictor.track_step(4, False, current, sizes)
    assert rejected["maskmem_features"] is None
    assert telemetry[1]["quality_reliable"] is True
    assert recovered["maskmem_features"] is not None
    assert telemetry[2]["recovery_admitted"] is True
    assert telemetry[3]["temporal_checked"] is False
    assert telemetry[3]["latest_frame"] == 2
    assert telemetry[4]["latest_frame"] is None


def test_cafe_does_not_admit_frames_without_quality_signals():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True,
        ):
            return {
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    telemetry = []
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader, telemetry=telemetry):
        conditioning = predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)],
        )
        unknown = predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)],
        )

    assert conditioning["maskmem_features"] is not None
    assert unknown["maskmem_features"] is None
    assert telemetry[-1]["quality_known"] is False
    assert telemetry[-1]["quality_reliable"] is False
    assert telemetry[-1]["history_cached"] is False




def test_cafe_applies_delayed_quality_per_object_call():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=True, quality_iou=1.0,
        ):
            return {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "predicted_iou": torch.tensor([quality_iou]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            self.encoded = current_vision_feats

        def _run_memory_encoder(self, frame_idx):
            self._encode_memory_in_output(current_vision_feats=[])
            return "encoded", "encoded"

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
            quality_iou=0.1,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
            quality_iou=0.9,
        )
        assert predictor._run_memory_encoder(frame_idx=1) == (None, None)
        assert predictor._run_memory_encoder(frame_idx=1) == ("encoded", "encoded")


def test_cafe_drops_delayed_memory_from_rewound_prompt_branch():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, run_mem_encoder=False,
        ):
            return {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "predicted_iou": torch.tensor([1.0]),
                "object_presence": torch.tensor([1.0]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

        def _run_memory_encoder(self, frame_idx):
            return "native", "native"

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    sizes = [(2, 2), (1, 1), (1, 1)]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(0, True, current, sizes, run_mem_encoder=False)
        predictor.track_step(1, False, current, sizes, run_mem_encoder=False)
        predictor.track_step(0, True, current, sizes, run_mem_encoder=False)
        assert predictor._run_memory_encoder(frame_idx=1) == (None, None)



def test_cafe_rewinds_history_for_an_earlier_conditioning_prompt():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = _FakePredictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=1.0,
            quality_presence=1.0,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=1.0,
            quality_presence=1.0,
        )
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=1.0,
            quality_presence=1.0,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], quality_iou=1.0,
            quality_presence=1.0,
        )


def test_cafe_rewinds_history_for_a_prompted_correction():
    from modeling.modules.CAFE import LeanCMSAReader, apply_cafe_to_predictor

    class Predictor:
        training = False

        def track_step(
            self, frame_idx, is_init_cond_frame, current_vision_feats,
            feat_sizes, point_inputs=None, mask_inputs=None,
            run_mem_encoder=True,
        ):
            return {
                "maskmem_features": torch.ones(1, 2, 1, 1),
                "maskmem_pos_enc": [torch.ones(1, 2, 1, 1)],
                "predicted_iou": torch.tensor([0.1]),
                "object_presence": torch.tensor([0.1]),
            }

        def _encode_memory_in_output(self, current_vision_feats):
            return None

    reader = LeanCMSAReader(attention_grid=4).eval()
    predictor = Predictor()
    current = [
        torch.zeros(4, 1, 32),
        torch.zeros(1, 1, 64),
        torch.zeros(1, 1, 256),
    ]
    with apply_cafe_to_predictor(predictor, reader):
        predictor.track_step(
            frame_idx=0, is_init_cond_frame=True, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=False,
        )
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
        corrected = predictor.track_step(
            frame_idx=0, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)],
            point_inputs={"point_coords": torch.zeros(1, 1, 2)},
            run_mem_encoder=False,
        )
        assert corrected["maskmem_features"] is not None
        predictor.track_step(
            frame_idx=1, is_init_cond_frame=False, current_vision_feats=current,
            feat_sizes=[(2, 2), (1, 1), (1, 1)], run_mem_encoder=True,
        )
