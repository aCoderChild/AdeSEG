"""Manifest-based datasets, source splits, and shared mask I/O."""

from .splits import (
    assign_group_splits,
    contains_forbidden_source,
    read_manifest_rows,
    validate_group_disjoint,
    validate_manifest_partitions,
    write_partitioned_manifests,
    write_split_manifests,
)

__all__ = [
    "assign_group_splits",
    "contains_forbidden_source",
    "read_manifest_rows",
    "validate_group_disjoint",
    "validate_manifest_partitions",
    "write_split_manifests",
    "write_partitioned_manifests",
]
