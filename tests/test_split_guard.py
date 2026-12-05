"""Check the public trainer refuses mislabeled and modified captures."""
import hashlib
import json

import pytest
from datasets.video import ManifestFrame

from modeling.training.split_guard import (
    contains_forbidden_source, reject_forbidden_video_sources, validate_train_sources,
)


def test_forbidden_source_marker_is_case_insensitive():
    assert contains_forbidden_source("POLYPGEN_seq11")
    assert not contains_forbidden_source("cvc_seq_11")


def test_train_partition_and_capture_hash(tmp_path):
    payload = b"capture bytes"
    p = tmp_path / "capture.pt"
    p.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "manifest.json"
    lock = tmp_path / "split.json"
    lock.write_text(json.dumps({
        "train": ["patient_A"], "dev": ["patient_B"], "test": ["patient_C"]
    }))
    rows = [{"split": "train", "source_group": "patient_A",
             "tensor_file": "capture.pt", "capture_sha256": digest}]
    manifest.write_text(json.dumps(rows))
    verified = validate_train_sources(manifest, lock, file_field="tensor_file")
    assert verified["train_source_groups"] == ["patient_A"]
    assert verified["capture_count"] == 1
    rows[0]["source_group"] = "patient_C"
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="partition"):
        validate_train_sources(manifest, lock, file_field="tensor_file")
    rows[0]["source_group"] = "patient_A"
    manifest.write_text(json.dumps(rows))
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        validate_train_sources(manifest, lock, file_field="tensor_file")


def test_overlapping_patient_groups_rejected(tmp_path):
    manifest = tmp_path / "manifest.json"
    lock = tmp_path / "split.json"
    p = tmp_path / "x.pt"
    p.write_bytes(b"test")
    manifest.write_text(json.dumps([{
        "split": "train", "source_group": "patient_A",
        "file": "x.pt", "capture_sha256": hashlib.sha256(b"test").hexdigest()
    }]))
    lock.write_text(json.dumps({
        "train": ["patient_A"], "dev": ["patient_A"], "test": []
    }))
    with pytest.raises(ValueError, match="Overlapping"):
        validate_train_sources(manifest, lock, file_field="file")


def test_polypgen_is_forbidden_in_any_partition(tmp_path):
    manifest = tmp_path / "manifest.json"
    lock = tmp_path / "split.json"
    capture = tmp_path / "x.pt"
    capture.write_bytes(b"test")
    manifest.write_text(json.dumps([{
        "split": "train", "source_group": "public_train",
        "file": "x.pt", "capture_sha256": hashlib.sha256(b"test").hexdigest()
    }]))
    lock.write_text(json.dumps({
        "train": ["public_train"], "dev": ["public_dev"],
        "test": ["polypgen_seq11"]
    }))
    with pytest.raises(ValueError, match="PolypGen"):
        validate_train_sources(manifest, lock, file_field="file")


def test_polypgen_record_is_forbidden_even_with_public_group(tmp_path):
    manifest = tmp_path / "manifest.json"
    lock = tmp_path / "split.json"
    capture = tmp_path / "x.pt"
    capture.write_bytes(b"test")
    manifest.write_text(json.dumps([{
        "split": "train", "source_group": "public_train",
        "video_id": "polypgen_seq11", "file": "x.pt",
        "capture_sha256": hashlib.sha256(b"test").hexdigest()
    }]))
    lock.write_text(json.dumps({
        "train": ["public_train"], "dev": ["public_dev"], "test": []
    }))
    with pytest.raises(ValueError, match="PolypGen"):
        validate_train_sources(manifest, lock, file_field="file")


def test_polypgen_capture_path_is_forbidden_even_with_public_record(tmp_path):
    manifest = tmp_path / "manifest.json"
    lock = tmp_path / "split.json"
    capture_dir = tmp_path / "polypgen_capture"
    capture_dir.mkdir()
    capture = capture_dir / "capture.pt"
    capture.write_bytes(b"test")
    manifest.write_text(json.dumps([{
        "split": "train", "source_group": "public_train",
        "file": "polypgen_capture/capture.pt",
        "capture_sha256": hashlib.sha256(b"test").hexdigest()
    }]))
    lock.write_text(json.dumps({
        "train": ["public_train"], "dev": ["public_dev"], "test": []
    }))
    with pytest.raises(ValueError, match="PolypGen"):
        validate_train_sources(manifest, lock, file_field="file")


def test_polypgen_video_path_is_forbidden(tmp_path):
    image = tmp_path / "polypgen_frames" / "000000.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image")
    videos = {"public_video": [ManifestFrame("public_video", 0, image, None)]}
    with pytest.raises(ValueError, match="PolypGen"):
        reject_forbidden_video_sources(videos)
