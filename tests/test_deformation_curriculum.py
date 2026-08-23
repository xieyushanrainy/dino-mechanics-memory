from dataclasses import replace

from dino_mechanics_memory.training import (
    TrainOptions, _checkpoint_selection_key,
)


def test_constrained_checkpoint_selection_prefers_feasible_vector_loss():
    options = replace(
        TrainOptions(),
        checkpoint_min_soft_amplitude_fraction=.4,
        checkpoint_min_soft_direction_cosine=.35,
    )
    infeasible = _checkpoint_selection_key(1.0, {
        "soft_body_deformation": .8,
        "soft_amplitude_fraction": .7,
        "soft_direction_cosine": .34,
    }, options)
    feasible = _checkpoint_selection_key(2.0, {
        "soft_body_deformation": .9,
        "soft_amplitude_fraction": .4,
        "soft_direction_cosine": .35,
    }, options)
    assert feasible < infeasible


def test_feasible_checkpoint_selection_uses_vector_not_composite():
    options = replace(
        TrainOptions(),
        checkpoint_min_soft_amplitude_fraction=.4,
        checkpoint_min_soft_direction_cosine=.35,
    )
    lower_vector = _checkpoint_selection_key(2.0, {
        "soft_body_deformation": .7, "soft_amplitude_fraction": .5,
        "soft_direction_cosine": .4,
    }, options)
    lower_composite = _checkpoint_selection_key(1.0, {
        "soft_body_deformation": .8, "soft_amplitude_fraction": .5,
        "soft_direction_cosine": .4,
    }, options)
    assert lower_vector < lower_composite
