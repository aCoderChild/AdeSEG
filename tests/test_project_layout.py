"""Keep the public research tree small and prevent legacy recipe regressions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_package_and_methods():
    for name in (
        "backbones", "evaluation", "inference", "losses", "memory",
        "modules", "prompts", "research", "training",
    ):
        assert (ROOT / "modeling" / name / "__init__.py").is_file()
    for name in ("adeseg", "evaluation", "training"):
        assert not (ROOT / name).exists()
    for relative in (
        "backbones/lean_sam2_adapter.py",
        "backbones/medsam2_adapter.py",
        "inference/memory_fusion_runtime.py",
        "inference/prompt_anchor_runtime.py",
        "memory/memory_feature_fusion.py",
        "memory/spatial_rope.py",
        "memory/memory_position_lookup.py",
        "training/memory_fusion_trainer.py",
        "training/causal_rollout_trainer.py",
        "training/wandb_tracking.py",
        "evaluation/segmentation_metrics.py",
        "evaluation/temporal_metrics.py",
        "evaluation/statistical_tests.py",
    ):
        assert (ROOT / "modeling" / relative).is_file()


def test_no_inactive_experimental_runners_in_active_main():
    assert not (ROOT / "protocols").exists()
    assert not (ROOT / "modeling/seq23_viewport.py").exists()
    assert not (ROOT / "scripts/run_lean_auto_multiscale.py").exists()
    for name in ("compare_models", "evaluate_cmsa",
                 "evaluate_lean", "validate_results", "validate_cmsa"):
        assert (ROOT / "scripts" / f"{name}.py").is_file()


def test_scientific_module_structure():
    assert not (ROOT / "modeling/modules/fgpi.py").exists()
    assert (ROOT / "modeling" / "modules" / "__init__.py").is_file()
    assert not (ROOT / "legacy").exists()
    assert not (ROOT / "archive").exists()
    assert (ROOT / "modeling" / "README.md").is_file()
    assert (ROOT / "scripts" / "README.md").is_file()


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
    for filename in ("__init__.py", "acquisition_head.py", "prompt_generation.py"):
        assert (ROOT / "modeling/modules/fgpi" / filename).is_file()


def test_training_losses_have_one_canonical_implementation():
    from modeling.losses import (
        cmsa_boundary_loss,
        expand_logits,
        positive_preservation_penalty,
        positive_teacher_penalty,
        robust_bce_dice_loss,
    )
    from modeling.losses.foreground_preservation import (
        expand_logits as canonical_expand,
        positive_preservation_penalty as canonical_preservation,
        positive_teacher_penalty as canonical_teacher,
    )
    from modeling.losses.segmentation import (
        cmsa_boundary_loss as canonical_boundary,
        robust_bce_dice_loss as canonical_robust,
    )

    assert cmsa_boundary_loss is canonical_boundary
    assert robust_bce_dice_loss is canonical_robust
    assert positive_teacher_penalty is canonical_teacher
    assert expand_logits is canonical_expand
    assert positive_preservation_penalty is canonical_preservation
