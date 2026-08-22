import torch

from dino_mechanics_memory.rigidity_gate import (
    RigidityGate, binary_metrics, calibrate_threshold,
)


def test_gate_ablations_keep_one_checkpoint_shape():
    gate = RigidityGate(4, 5, 6, dropout=0)
    values = {"dino": torch.randn(3, 4), "geometry": torch.randn(3, 5), "interaction": torch.randn(3, 6)}
    for arm in ("dino", "geometry", "interaction", "combined"):
        assert gate(values, arm).shape == (3,)


def test_calibration_respects_rigid_false_positive_constraint():
    probability = torch.tensor([.02, .05, .10, .12, .80, .84, .88, .93])
    target = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.bool)
    threshold, feasible = calibrate_threshold(
        probability, target, max_false_positives=1, min_true_positives=3,
    )
    metrics = binary_metrics(probability, target, threshold)
    assert feasible
    assert metrics.false_positive_rate <= .25
    assert metrics.recall >= .75


def test_binary_metrics_tie_aware_auroc():
    metrics = binary_metrics(torch.full((4,), .5), torch.tensor([0, 0, 1, 1]), .5)
    assert metrics.auroc == .5
    assert metrics.brier == .25
