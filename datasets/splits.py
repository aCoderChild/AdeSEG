"""Deterministic, group-disjoint dataset partitions for AdeSEG training.

The feature-tensor trainers receive manifests after image encoding.  This
module keeps the partition contract at that boundary: every row belongs to a
source group, groups are assigned as a unit, and PolypGen is reserved for the
evaluation protocol.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


SPLIT_NAMES = ("train", "val", "test")
FORBIDDEN_SOURCE_MARKERS = ("polypgen",)


def contains_forbidden_source(value) -> bool:
    """Return whether a value identifies the held-out PolypGen source."""
    return isinstance(value, (str, Path)) and any(
        marker in str(value).casefold() for marker in FORBIDDEN_SOURCE_MARKERS
    )


def _row_contains_forbidden_source(row: Mapping) -> bool:
    return any(contains_forbidden_source(value) for value in row.values())


def _validate_rows(
    rows: Sequence[Mapping], group_field: str, *, allow_empty: bool = False
) -> None:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("Dataset rows must be a sequence")
    if not rows and not allow_empty:
        raise ValueError("Dataset rows must be a non-empty sequence")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Dataset row {index} must be a mapping")
        group = row.get(group_field)
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"Dataset row {index} needs a non-empty {group_field}")
        if _row_contains_forbidden_source(row):
            raise ValueError("PolypGen rows are reserved for evaluation and cannot be trained")


def validate_group_disjoint(
    partitions: Mapping[str, Sequence[Mapping]], *, group_field: str = "source_group"
) -> None:
    """Validate that no source group appears in more than one partition."""
    if not isinstance(partitions, Mapping) or not partitions:
        raise ValueError("Partitions must be a non-empty mapping")
    seen: dict[str, str] = {}
    for split, rows in partitions.items():
        if not isinstance(split, str) or not split:
            raise ValueError("Partition names must be non-empty strings")
        _validate_rows(rows, group_field, allow_empty=True)
        for row in rows:
            group = row[group_field]
            previous = seen.get(group)
            if previous is not None and previous != split:
                raise ValueError(
                    f"Source group {group!r} appears in both {previous!r} and {split!r}"
                )
            seen[group] = split


def assign_group_splits(
    rows: Sequence[Mapping], *, group_field: str = "source_group", seed: int = 0,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    split_names: Sequence[str] = SPLIT_NAMES,
) -> dict[str, list[dict]]:
    """Assign rows to deterministic train/validation/test group partitions.

    Group sizes, rather than individual frames, determine the assignment.  A
    stable hash orders groups and a greedy target-size assignment keeps the
    resulting row counts close to ``fractions`` without splitting a sequence.
    """
    _validate_rows(rows, group_field)
    if len(split_names) != len(fractions) or len(split_names) < 2:
        raise ValueError("split_names and fractions must contain at least two matching entries")
    if len(set(split_names)) != len(split_names) or any(
        not isinstance(name, str) or not name for name in split_names
    ):
        raise ValueError("split names must be unique non-empty strings")
    if any(not isinstance(value, (int, float)) or value <= 0 for value in fractions):
        raise ValueError("split fractions must be positive")
    total_fraction = float(sum(fractions))
    if abs(total_fraction - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row[group_field]), []).append(dict(row))
    if len(grouped) < len(split_names):
        raise ValueError(
            f"Need at least {len(split_names)} source groups for non-empty partitions"
        )
    target = {name: len(rows) * float(fraction) for name, fraction in zip(split_names, fractions)}
    counts = {name: 0 for name in split_names}
    assignment: dict[str, str] = {}
    ordered_groups = sorted(
        grouped,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode("utf8")).digest(),
    )
    # Place larger groups first so a single long sequence cannot be stranded in
    # a small partition after the short groups have already been assigned.
    order_index = {group: index for index, group in enumerate(ordered_groups)}
    ordered_groups.sort(key=lambda group: (-len(grouped[group]), order_index[group]))
    seeded_groups = ordered_groups[: len(split_names)]
    for group, split in zip(seeded_groups, split_names):
        assignment[group] = split
        counts[split] += len(grouped[group])
    for group in ordered_groups[len(split_names):]:
        name = min(
            split_names,
            key=lambda split: (counts[split] - target[split], split_names.index(split)),
        )
        assignment[group] = name
        counts[name] += len(grouped[group])

    partitions = {name: [] for name in split_names}
    for group in grouped:
        partitions[assignment[group]].extend(grouped[group])
    for name, partition in partitions.items():
        for row in partition:
            row["split"] = name
    validate_group_disjoint(partitions, group_field=group_field)
    return partitions


def read_manifest_rows(path: str | Path) -> list[dict]:
    """Read a JSON list or ``{"samples": [...]}`` manifest."""
    manifest_path = Path(path).expanduser().resolve(strict=True)
    value = json.loads(manifest_path.read_text(encoding="utf8"))
    rows = value.get("samples") if isinstance(value, dict) else value
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifest must contain a non-empty JSON list: {manifest_path}")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Manifest rows must be JSON objects: {manifest_path}")
    return rows


def validate_manifest_partitions(
    train_rows: Sequence[Mapping], validation_rows: Sequence[Mapping], *,
    group_field: str = "source_group",
) -> None:
    """Validate the common train/validation boundary used by CAPG and CAFE.

    ``source_group`` is required in both manifests so a frame-level split
    cannot silently bypass the sequence or patient grouping contract.
    """
    if not train_rows or not validation_rows:
        raise ValueError("Training and validation manifests must both be non-empty")
    combined_rows = [*train_rows, *validation_rows]
    if any(not isinstance(row, Mapping) for row in combined_rows):
        raise ValueError("Manifest rows must be mappings")
    validate_group_disjoint(
        {"train": train_rows, "val": validation_rows}, group_field=group_field
    )
    for row in combined_rows:
        if _row_contains_forbidden_source(row):
            raise ValueError("PolypGen rows are reserved for evaluation and cannot be trained")


def write_split_manifests(
    output_dir: str | Path, rows: Sequence[Mapping], *, prefix: str = "manifest",
    group_field: str = "source_group", seed: int = 0,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
) -> dict[str, Path]:
    """Write split manifests and a machine-readable partition receipt."""
    partitions = assign_group_splits(
        rows, group_field=group_field, seed=seed, fractions=fractions
    )
    return write_partitioned_manifests(
        output_dir, partitions, prefix=prefix, group_field=group_field,
        seed=seed, fractions=fractions,
    )


def write_partitioned_manifests(
    output_dir: str | Path,
    partitions: Mapping[str, Sequence[Mapping]],
    *,
    prefix: str = "manifest",
    group_field: str = "source_group",
    seed: int = 0,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
) -> dict[str, Path]:
    """Write an already assigned partition without reassigning its groups."""
    validate_group_disjoint(partitions, group_field=group_field)
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, samples in partitions.items():
        samples = [dict(row, split=split) for row in samples]
        path = directory / f"{prefix}_{split}.json"
        path.write_text(
            json.dumps({
                "format": "adeseg_group_manifest_v1",
                "split": split,
                "group_field": group_field,
                "samples": samples,
            }, indent=2) + "\n",
            encoding="utf8",
        )
        paths[split] = path
    receipt = directory / f"{prefix}_splits.json"
    receipt.write_text(
        json.dumps({
            "format": "adeseg_group_split_v1",
            "seed": seed,
            "group_field": group_field,
            "fractions": list(fractions),
            "splits": {
                split: {
                    "groups": sorted({row[group_field] for row in samples}),
                    "sample_count": len(samples),
                }
                for split, samples in partitions.items()
            },
        }, indent=2) + "\n",
        encoding="utf8",
    )
    paths["receipt"] = receipt
    return paths


__all__ = [
    "FORBIDDEN_SOURCE_MARKERS", "SPLIT_NAMES", "assign_group_splits",
    "contains_forbidden_source", "read_manifest_rows", "validate_group_disjoint",
    "validate_manifest_partitions", "write_partitioned_manifests",
    "write_split_manifests",
]
