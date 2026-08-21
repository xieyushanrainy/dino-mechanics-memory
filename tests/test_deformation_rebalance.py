import pytest

from dino_mechanics_memory.training import deformation_cohort_scale, oracle_deformation_scale


def test_validation_scale_is_exact_soft_plus_lambda_rigid():
    soft_loss, rigid_loss = 0.8, 0.02
    for weight in (0.0, 0.1, 0.25):
        balanced_mean = 0.5 * (
            deformation_cohort_scale("soft_body", weight, False) * soft_loss
            + deformation_cohort_scale("rigid", weight, False) * rigid_loss
        )
        assert balanced_mean == pytest.approx(soft_loss + weight * rigid_loss)


def test_training_scale_has_unit_mean_for_balanced_cohorts():
    for weight in (0.0, 0.1, 0.25, 1.0):
        mean_scale = 0.5 * (
            deformation_cohort_scale("soft_body", weight, True)
            + deformation_cohort_scale("rigid", weight, True)
        )
        assert mean_scale == pytest.approx(1.0)


def test_historical_loss_scale_is_unchanged_when_weight_is_unset():
    assert deformation_cohort_scale("soft_body", None, True) == 1.0
    assert deformation_cohort_scale("rigid", None, False) == 1.0


def test_oracle_gate_preserves_soft_gradient_scale_and_bypasses_rigid():
    assert oracle_deformation_scale("soft_body") == 2.0
    assert oracle_deformation_scale("rigid") == 0.0
    with pytest.raises(ValueError, match="unsupported deformation cohort"):
        oracle_deformation_scale("mixed")
