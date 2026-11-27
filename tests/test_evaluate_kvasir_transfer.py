import subprocess

import pytest

from scripts.evaluate_kvasir_transfer import (
    frozen_source_head,
    require_prepare_targets_absent,
    verify_frozen_source_unchanged,
)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def clean_git_repo(root):
    git(root, "init", "--quiet")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    (root / "source.py").write_text("value = 1\n")
    git(root, "add", "source.py")
    git(root, "commit", "--quiet", "-m", "initial")


def test_frozen_source_gate_rejects_untracked_files(tmp_path):
    clean_git_repo(tmp_path)
    (tmp_path / "untracked_import.py").write_text("value = 2\n")

    with pytest.raises(RuntimeError, match="including untracked files"):
        frozen_source_head(tmp_path)


def test_frozen_source_gate_detects_changes_during_evaluation(tmp_path):
    clean_git_repo(tmp_path)
    head = frozen_source_head(tmp_path)
    (tmp_path / "untracked_import.py").write_text("value = 2\n")

    with pytest.raises(RuntimeError, match="including untracked files"):
        verify_frozen_source_unchanged(tmp_path, head)


def test_prepare_refuses_existing_protocol_outputs_without_overwriting(tmp_path):
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    receipt = protocol / "external_evaluation.json"
    receipt.write_text("original receipt\n")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        require_prepare_targets_absent(protocol)

    assert receipt.read_text() == "original receipt\n"
