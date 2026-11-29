"""Keep the public research tree small and prevent legacy recipe regressions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_package_and_methods():
    for name in ("backbones", "losses", "memory", "inference", "evaluation"):
        assert (ROOT / "adeseg" / name / "__init__.py").is_file()
    for name in ("reference_baselines", "exploratory_ablations"):
        assert (ROOT / "experiments" / name / "README.md").is_file()


def test_no_inactive_experimental_runners_in_active_main():
    assert not (ROOT / "protocols").exists()
    assert not (ROOT / "modeling/seq23_viewport.py").exists()
    assert not (ROOT / "scripts/run_lean_auto_multiscale.py").exists()
    assert (ROOT / "experiments/reference_baselines/checkpoint.json").is_file()
    for name in ("compare_models", "evaluate_cmsa",
                 "evaluate_lean", "validate_results", "validate_cmsa"):
        assert (ROOT / "scripts" / f"{name}.py").is_file()


def test_historical_compatibility_sources_still_present():
    assert (ROOT / "modeling" / "medsam2_latest.py").is_file()


def test_scientific_module_structure_and_experiment_docs():
    assert not (ROOT / "adeseg/modules/fgpi.py").exists()
    for name in ("FGPI", "TAMP"):
        assert (ROOT / "docs/methodology" / f"{name}.md").is_file()
    assert (ROOT / "adeseg" / "modules" / "__init__.py").is_file()
    assert not (ROOT / "legacy").exists()
    assert not (ROOT / "archive").exists()
    assert (ROOT / "docs" / "methodology" / "OVERVIEW.md").is_file()
    assert (ROOT / "docs" / "experiments" / "PLAN.md").is_file()


def test_public_main_omits_separate_thesis_and_superseded_documents():
    assert not (ROOT / "docs" / "thesis").exists()
    for relative in (
        "docs/ARCHITECTURE.md",
        "docs/CONTRIBUTIONS.md",
        "docs/MODEL_ARCHITECTURE.md",
        "docs/MEDICAL_HIGHRES_ARCHITECTURE.md",
        "docs/REPORT_FRAMEWORK_2026-11.md",
        "docs/REPORT_FRAMEWORK_2026-11.tex",
        "experiments/reference_baselines/modified_lean_742.md",
    ):
        assert not (ROOT / relative).exists()


def test_fgpi_algorithms_live_in_canonical_module_package():
    for filename in ("__init__.py", "acquisition.py", "prompts.py"):
        assert (ROOT / "adeseg/modules/fgpi" / filename).is_file()


def test_training_losses_have_one_canonical_implementation():
    from adeseg.losses import (
        cmsa_boundary_loss,
        expand_logits,
        positive_preservation_penalty,
        positive_teacher_penalty,
        robust_bce_dice_loss,
    )
    from modeling.cmsa_boundary_training_loss import cmsa_boundary_loss as legacy_boundary
    from modeling.positive_teacher_preservation_loss import positive_teacher_penalty as legacy_teacher
    from modeling.robust_segmentation_loss import robust_bce_dice_loss as legacy_robust
    from modeling.training_foreground_preservation_v1 import (
        expand_logits as legacy_expand,
        positive_preservation_penalty as legacy_preservation,
    )

    assert legacy_boundary is cmsa_boundary_loss
    assert legacy_robust is robust_bce_dice_loss
    assert legacy_teacher is positive_teacher_penalty
    assert legacy_expand is expand_logits
    assert legacy_preservation is positive_preservation_penalty


def test_memory_fusion_has_one_canonical_implementation():
    from adeseg.lean_memory_feature_fusion import (
        EarlyFeatureMemoryFusion,
        FGPIDecoderCorrection,
        MemoryFeatureFusionConfig,
        implementation_sha256,
    )
    from modeling.lean_memory_feature_fusion import (
        EarlyFeatureMemoryFusion as legacy_fusion,
        FGPIDecoderCorrection as legacy_correction,
        MemoryFeatureFusionConfig as legacy_config,
        implementation_sha256 as legacy_digest,
    )

    assert legacy_fusion is EarlyFeatureMemoryFusion
    assert legacy_correction is FGPIDecoderCorrection
    assert legacy_config is MemoryFeatureFusionConfig
    assert legacy_digest is implementation_sha256


def test_memory_position_controls_have_one_canonical_implementation():
    from adeseg.memory.lean_indexed_spatial_rope import indexed_spatial_rope
    from adeseg.memory.lean_indexed_spatial_rope_mps import (
        decode_mps_positions,
        indexed_spatial_rope_mps,
    )
    from adeseg.memory.lean_memory_position_lookup import MemoryPositionLookup
    from adeseg.memory.lean_mps_blocking_pointer_position import blocking_mps_pointer_position
    from adeseg.memory.lean_rope_cpu_repeat_fix import corrected_cpu_key_frequency_repeat
    from modeling.lean_indexed_spatial_rope import indexed_spatial_rope as legacy_cpu
    from modeling.lean_indexed_spatial_rope_mps import (
        decode_mps_positions as legacy_decode,
        indexed_spatial_rope_mps as legacy_mps,
    )
    from modeling.lean_memory_position_lookup import MemoryPositionLookup as legacy_lookup
    from modeling.lean_mps_blocking_pointer_position import (
        blocking_mps_pointer_position as legacy_blocking,
    )
    from modeling.lean_rope_cpu_repeat_fix import (
        corrected_cpu_key_frequency_repeat as legacy_repeat,
    )

    assert legacy_cpu is indexed_spatial_rope
    assert legacy_decode is decode_mps_positions
    assert legacy_mps is indexed_spatial_rope_mps
    assert legacy_lookup is MemoryPositionLookup
    assert legacy_blocking is blocking_mps_pointer_position
    assert legacy_repeat is corrected_cpu_key_frequency_repeat
