# Experiments by research contribution

| Research line | Controlled intervention | Documentation |
|---|---|---|
| **FGPI** | Box-free learned acquisition from early Lean-SAM2 features, with a matched soft-admission replay | [Method](../docs/methodology/FGPI.md) |
| **TAMP** | Seed target anchors from the admitted mask and apply Lean-SAM2 token retention | [Method](../docs/methodology/TAMP.md) |
| **Early-memory fusion** | Early FPN information enriches native mask-conditioned Lean temporal memory | [Architecture](../docs/methodology/LEAN_MEMORY_FEATURE_FUSION.md) |
| **Reference models** | Pinned author SAM2, Lean-SAM2, SAM2Long, SAMURAI and CMSA-Net | [Reference utilities](reference_baselines/README.md) |

## Experimental strategy

1. Freeze the PolypGen manifests, source groups, checkpoints and acquisition receipt.
2. Evaluate first accepted-mask quality before interpreting propagation effects.
3. Verify TAMP anchors are available during fixed-budget memory retention.
4. Report initialization coverage, deferred frames, propagation failures and per-video metrics.

Do not combine MedSAM2 Hiera-T and Lean Hiera-B+ results as one matched model.
