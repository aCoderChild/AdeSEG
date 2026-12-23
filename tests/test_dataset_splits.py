import pytest

from datasets.public_polyp import POLYPGEN_EVAL_SEQUENCES
from datasets.splits import assign_group_splits, validate_manifest_partitions


def test_group_assignment_is_deterministic_and_non_overlapping():
    rows = [
        {"source_group": f"sequence_{index}", "tensor_file": f"{index}.pt"}
        for index in range(9)
    ]
    first = assign_group_splits(rows, seed=7)
    second = assign_group_splits(rows, seed=7)
    assert first == second
    assert all(first[name] for name in ("train", "val", "test"))
    groups = {
        name: {row["source_group"] for row in values}
        for name, values in first.items()
    }
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_polypgen_rows_are_rejected():
    with pytest.raises(ValueError, match="PolypGen"):
        assign_group_splits([{"source_group": "polypgen_seq2"}] * 3)


def test_train_validation_group_overlap_is_rejected():
    with pytest.raises(ValueError, match="appears in both"):
        validate_manifest_partitions(
            [{"source_group": "cvc_sequence_01"}],
            [{"source_group": "cvc_sequence_01"}],
        )


def test_polypgen_evaluation_population_has_21_sequences():
    assert len(POLYPGEN_EVAL_SEQUENCES) == 21
    assert "seq1" not in POLYPGEN_EVAL_SEQUENCES
    assert "seq7" not in POLYPGEN_EVAL_SEQUENCES
