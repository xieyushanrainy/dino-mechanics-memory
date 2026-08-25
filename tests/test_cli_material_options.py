from types import SimpleNamespace

from dino_mechanics_memory.cli import _material_options


def arguments(stage):
    return SimpleNamespace(
        stage=stage, epochs=120, draws=320, lr=3e-4, patience=20,
        accumulation=4, max_batches=None, lr_plateau_patience=3,
        lr_plateau_factor=0.5, min_lr=1e-6, global_com_weight=1.0,
        global_rotation_weight=2.0,
    )


def test_mvp_cli_selects_causal_envelope_without_ground_truth_constraints():
    options = _material_options(arguments("material-routed-deformation-mvp"))
    assert options.causal_envelope_peak_fraction == 0.05
    assert options.soft_amplitude_weight == 0
    assert options.soft_direction_weight == 0
    assert options.checkpoint_min_soft_amplitude_fraction is None
    assert options.checkpoint_min_soft_direction_cosine is None


def test_original_material_stage_retains_ground_truth_objective():
    options = _material_options(arguments("material-routed-deformation"))
    assert options.causal_envelope_peak_fraction is None
    assert options.soft_amplitude_weight == 0.5
    assert options.soft_direction_weight == 0.5


def test_directional_mvp_keeps_causal_scale_and_uses_revised_smoothness():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp")
    )
    assert options.causal_envelope_peak_fraction == 0.05
    assert options.causal_envelope_temporal_weight == 0.1
    assert options.causal_envelope_spatial_weight == 0.1
    assert options.causal_directional_mvp is True


def test_directional_mvp_v2_uses_localized_spatial_weight_and_causal_clock():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp-v2")
    )
    assert options.causal_envelope_peak_fraction == 0.05
    assert options.causal_directional_mvp is True
    assert options.causal_directional_mvp_v2 is True
    assert options.causal_envelope_temporal_weight == 0.1
    assert options.causal_envelope_spatial_weight == 0.03


def test_directional_mvp_v3_retains_v2_and_reduces_spatial_homogenization():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp-v3")
    )
    assert options.causal_directional_mvp is True
    assert options.causal_directional_mvp_v2 is True
    assert options.causal_directional_mvp_v3 is True
    assert options.causal_envelope_peak_fraction == 0.05
    assert options.causal_envelope_spatial_weight == 0.01


def test_gt_guided_contrast_is_separate_and_uses_exact_point_one_weight():
    causal = _material_options(
        arguments("material-routed-deformation-directional-mvp-v3")
    )
    guided = _material_options(
        arguments("material-routed-deformation-directional-mvp-v3-gt-guided")
    )
    assert causal.phase_aware_gt_guidance_weight == 0.0
    assert guided.phase_aware_gt_guidance_weight == 0.1
    assert guided.causal_directional_mvp_v3 is True


def test_v31_scalar_guidance_uses_v2_base_and_separate_weight():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp-v3-1-gt-scalar")
    )
    assert options.causal_directional_mvp is True
    assert options.causal_directional_mvp_v2 is True
    assert options.causal_directional_mvp_v3 is False
    assert options.causal_envelope_spatial_weight == 0.03
    assert options.phase_aware_gt_guidance_weight == 0.0
    assert options.phase_aligned_gt_scalar_weight == 0.1


def test_v32_replaces_relative_top_stability_with_top_no_down():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp-v3-2-top-no-down")
    )
    assert options.causal_directional_mvp_v2 is True
    assert options.causal_directional_mvp_v3 is False
    assert options.phase_aligned_gt_scalar_weight == 0.1
    assert options.top_no_down_tolerance == 0.03


def test_multibounce_ablation_arms_share_v31_base_without_conflicting_gt_losses():
    causal = _material_options(
        arguments("material-routed-deformation-directional-mvp-v4-multibounce")
    )
    guided = _material_options(
        arguments("material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental")
    )
    for options in (causal, guided):
        assert options.causal_directional_mvp_v2 is True
        assert options.causal_directional_mvp_v3 is False
        assert options.causal_envelope_spatial_weight == 0.03
        assert options.top_no_down_tolerance == 0.03
        assert options.phase_aware_gt_guidance_weight == 0.0
        assert options.phase_aligned_gt_scalar_weight == 0.0
        assert options.causal_multi_bounce is True
    assert causal.multi_bounce_gt_incremental_weight == 0.0
    assert guided.multi_bounce_gt_incremental_weight == 0.1
