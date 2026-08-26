from types import SimpleNamespace

from dino_mechanics_memory.cli import _material_options


def arguments(stage):
    return SimpleNamespace(
        stage=stage, epochs=120, draws=320, lr=3e-4, patience=20,
        accumulation=4, max_batches=None, lr_plateau_patience=3,
        lr_plateau_factor=0.5, min_lr=1e-6, global_com_weight=1.0,
        global_rotation_weight=2.0,
    )


def test_active_material_stage_is_exact_causal_multibounce_v4():
    options = _material_options(
        arguments("material-routed-deformation-directional-mvp-v4-multibounce")
    )
    assert options.epochs == 120
    assert options.draws_per_epoch == 320
    assert options.learning_rate == 3e-4


def test_non_selected_material_stage_is_not_active():
    try:
        _material_options(arguments("unsupported-material-stage"))
    except ValueError as error:
        assert "only the authoritative" in str(error)
    else:
        raise AssertionError("historical material stage unexpectedly remained active")
