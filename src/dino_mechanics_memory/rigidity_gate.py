from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


GATE_ARMS = ("constant", "dino", "geometry", "interaction", "combined")


class RigidityGate(nn.Module):
    """Small independently trainable soft/rigid classifier.

    Each feature family is projected separately so that ablations use the same
    capacity per active family.  The downstream deformation model is not part
    of this module or its checkpoint.
    """

    contract_version = "v5_rigidity_gate_v1"

    def __init__(
        self, dino_dim: int, geometry_dim: int, interaction_dim: int,
        projection_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dims = {
            "dino": int(dino_dim), "geometry": int(geometry_dim),
            "interaction": int(interaction_dim),
        }
        self.projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, projection_dim), nn.SiLU(),
            )
            for name, width in self.input_dims.items()
        })
        self.classifier = nn.Sequential(
            nn.LayerNorm(3 * projection_dim),
            nn.Linear(3 * projection_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: dict[str, Tensor], arm: str = "combined") -> Tensor:
        if arm not in GATE_ARMS or arm == "constant":
            raise ValueError(f"unsupported learned gate arm: {arm}")
        active = {arm} if arm != "combined" else set(self.input_dims)
        values = []
        for name in self.input_dims:
            projected = self.projections[name](features[name])
            values.append(projected if name in active else torch.zeros_like(projected))
        return self.classifier(torch.cat(values, -1)).squeeze(-1)


def masked_mean_std(value: Tensor, mask: Tensor, dim: tuple[int, ...]) -> Tensor:
    weight = mask.to(value.dtype)
    while weight.ndim < value.ndim:
        weight = weight.unsqueeze(-1)
    count = weight.sum(dim=dim).clamp_min(1)
    mean = (value * weight).sum(dim=dim) / count
    centred = value - mean[(slice(None),) + (None,) * len(dim)]
    variance = (centred.square() * weight).sum(dim=dim) / count
    return torch.cat((mean, variance.clamp_min(0).sqrt()), -1)


@dataclass(frozen=True)
class GateMetrics:
    auroc: float
    balanced_accuracy: float
    recall: float
    false_positive_rate: float
    precision: float
    brier: float
    ece: float


def binary_metrics(probability: Tensor, target: Tensor, threshold: float) -> GateMetrics:
    probability = probability.detach().double().flatten()
    target = target.detach().bool().flatten()
    predicted = probability >= threshold
    tp = int((predicted & target).sum())
    fn = int((~predicted & target).sum())
    fp = int((predicted & ~target).sum())
    tn = int((~predicted & ~target).sum())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    # Pairwise definition handles ties exactly and avoids an sklearn dependency.
    positive, negative = probability[target], probability[~target]
    comparisons = positive[:, None] - negative[None, :]
    auroc = float(((comparisons > 0).double() + .5 * (comparisons == 0).double()).mean())
    brier = float((probability - target.double()).square().mean())
    ece = 0.0
    for lower in torch.linspace(0, .9, 10, dtype=probability.dtype):
        selected = (probability >= lower) & (probability < lower + .1)
        if selected.any():
            ece += float(selected.double().mean()) * abs(
                float(probability[selected].mean()) - float(target[selected].double().mean())
            )
    return GateMetrics(auroc, .5 * (recall + 1 - fpr), recall, fpr, precision, brier, ece)


def calibrate_threshold(
    probability: Tensor, target: Tensor, *, max_false_positives: int = 1,
    min_true_positives: int = 10,
) -> tuple[float, bool]:
    """Choose a validation-only threshold under asymmetric safety constraints."""
    candidates = sorted({0.0, 1.0, *map(float, probability.detach().cpu())})
    feasible: list[tuple[float, float]] = []
    fallback: list[tuple[tuple[int, int, float], float]] = []
    target = target.detach().bool().cpu()
    values = probability.detach().cpu()
    for threshold in candidates:
        predicted = values >= threshold
        fp = int((predicted & ~target).sum())
        tp = int((predicted & target).sum())
        metrics = binary_metrics(values, target, threshold)
        if fp <= max_false_positives and tp >= min_true_positives:
            feasible.append((metrics.balanced_accuracy, threshold))
        fallback.append(((-max(0, fp - max_false_positives), tp, metrics.balanced_accuracy), threshold))
    if feasible:
        return max(feasible)[1], True
    return max(fallback)[1], False
