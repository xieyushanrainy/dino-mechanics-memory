"""Differentiable seated settling, so the model is trained to emit settled poses.

WHY THIS AND NOT A STABILITY PENALTY
Six configurations tried to LEARN stability by penalising a scalar margin. All learned
0.8-1.8 deg with ~58 deg available and converged within a few epochs, because escaping
a balanced pose needs a large rotation through intermediate poses that score worse --
gradient descent will not take the first step.

A penalty on the ENERGY GRADIENT would be worse still, not better: the gradient
vanishes at every stationary point, and a balanced pose IS a stationary point. Such a
term would actively reward balancing.

What works is to differentiate THROUGH the settling. The inner loop crosses the
barrier, lands in a real minimum, and the outer gradient only has to say which way to
nudge the raw output so that the SETTLED result is closer to the truth. The physics
handles the hard part; the network never has to.

WHAT THE INNER LOOP IS
e27's `settle`, unrolled with the graph kept. The object is re-seated on the plane at
every step, so the energy is the centre-of-mass height of a RESTING body as a function
of orientation alone -- a landscape whose minima are exactly the statically stable
faces. Validated there on an edge-balanced cube: from 44, 35 and 20 deg of tilt the
descent rotates back by 43.9, 35.0 and 19.9 deg.

THE ONE REAL NUMERICAL CONCERN
`height = -(cloud @ R @ normal).min()` takes a hard minimum over points, so each
iteration's gradient flows through a single point -- the current lowest. That is sparse
and can be jumpy. Over the unrolled steps the argmin usually moves, so several points
contribute in total, but `softness > 0` replaces the hard min with a soft one
(log-sum-exp) when a smoother signal is wanted. Which to use is an empirical question
and `gradient_health` below is what answers it, before any training run depends on it.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from dino_mechanics_memory.contact_corrector import axis_angle_rotation


def seated_height(cloud: Tensor, rotation: Tensor, normal: Tensor,
                  softness: float = 0.0) -> Tensor:
    """Centre-of-mass height of the body once seated on the plane.

    The body is placed so its lowest point touches, so the centre of mass sits at
    -min(along) above the plane. `softness` > 0 uses a log-sum-exp minimum, which is
    differentiable everywhere rather than only through the single lowest point.
    """
    along = (cloud @ rotation) @ normal
    if softness <= 0:
        return -along.min()
    return softness * torch.logsumexp(-along / softness, dim=0)


def settle_differentiable(cloud: Tensor, rotation: Tensor, normal: Tensor,
                          steps: int = 120, rate: float = 0.05,
                          softness: float = 0.0) -> Tensor:
    """Roll the pose downhill, keeping the graph so gradients reach `rotation`.

    e27's version returns under `no_grad` because it only ever ran at inference.
    Training needs the derivative of the SETTLED pose with respect to the raw one,
    which means unrolling with `create_graph=True`.

    `steps` defaults to 120 to match e27. A first version used 15 and did not
    converge -- from 44 deg of tilt it rotated 3.1 deg and the seated height went UP,
    against e27's measured 43.9 deg. Unrolling is expensive, so `steps` is the knob
    to trade cost against convergence, but it must be validated rather than guessed.
    """
    delta = torch.zeros(3, dtype=cloud.dtype, device=cloud.device,
                        requires_grad=True)
    for _ in range(steps):
        turned = rotation @ axis_angle_rotation(delta[None])[0]
        height = seated_height(cloud, turned, normal, softness)
        gradient, = torch.autograd.grad(height, delta, create_graph=True)
        delta = delta - rate * gradient
    return rotation @ axis_angle_rotation(delta[None])[0]


@torch.enable_grad()
def gradient_health(cloud: Tensor, rotation: Tensor, normal: Tensor,
                    target: Tensor, steps: int = 120, rate: float = 0.05,
                    softness: float = 0.0) -> dict:
    """Does a gradient actually reach the raw pose, and is it finite and non-trivial?

    The gate from the execution plan. An inert term is indistinguishable from a
    genuine null unless this is measured first -- which is how six stability-loss
    runs were misread.
    """
    source = rotation.detach().clone().requires_grad_(True)
    settled = settle_differentiable(cloud, source, normal, steps, rate, softness)
    # Chordal distance to the true pose -- the real training signal. An earlier
    # version used ||settled||^2, which is CONSTANT (3) for any rotation, so its
    # gradient was the trivial 2R and reported an identical norm at every tilt.
    objective = (settled - target).square().sum()
    gradient, = torch.autograd.grad(objective, source)
    moved = float(torch.linalg.matrix_norm(settled.detach() - rotation.detach()))
    return {
        "gradient_norm": float(gradient.norm()),
        "finite": bool(torch.isfinite(gradient).all()),
        "settled_moved": moved,
        "height_before": float(seated_height(cloud, rotation.detach(), normal)),
        "height_after": float(seated_height(cloud, settled.detach(), normal)),
    }


def settled_pose_loss(output, batch, targets, *, rest_window: int = 10,
                      steps: int = 120, rate: float = 0.05,
                      softness: float = 0.05):
    """Train the model to emit a resting pose that is ALREADY at an energy minimum.

    Supervises ONE frame -- the last valid resting frame -- rather than the whole
    window, for two reasons that happen to agree:

      * cost. Unrolling 120 inner steps is 0.072 s per frame against a 0.74 s
        training step. Ten frames would double the step; one costs 10%.
      * physics. A resting object has ONE pose. Supervising ten independent settled
        poses is the same mistake that made the deterministic version jitter, where
        adjacent frames fell into different basins and jumped by up to 49 deg.

    Returns a chordal distance between the SETTLED prediction and the truth, so the
    gradient says which way to nudge the raw pose such that where it settles is
    right -- not whether the raw pose scores well on a stability statistic.
    """
    import torch
    from dino_mechanics_memory.model import centered_reference

    valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
    frames = output.rotation.shape[1]
    window = torch.zeros(frames, dtype=torch.bool, device=valid.device)
    window[max(frames - rest_window, 0):] = True
    rest = torch.nonzero(valid & window, as_tuple=False).squeeze(-1)
    if not len(rest):
        return output.rotation.new_zeros(())
    frame = int(rest[-1])

    shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
    cloud = shape[0][batch["input_mask"][0]]
    normal = torch.nn.functional.normalize(
        batch["boundary_normal"], dim=-1, eps=1e-8,
    )[0, 0]
    settled = settle_differentiable(
        cloud, output.rotation[0, frame], normal,
        steps=steps, rate=rate, softness=softness,
    )
    # Chordal rather than geodesic: no arccos, and no SVD in the training graph.
    return (settled - targets.rotation[0, frame]).square().sum() / 8.0


@torch.enable_grad()
def settling_sensitivity(cloud: Tensor, rotation: Tensor, normal: Tensor,
                         steps: int = 120, rate: float = 0.05,
                         softness: float = 0.05) -> dict:
    """How much does the SETTLED pose move when the raw pose moves? ||d settle/d R||.

    This is the quantity a weight cannot change, and it separates two explanations of
    a small training gradient that call for opposite responses:

      weight too small          -> reweighting is the fix, the direction is alive
      settling locally flat     -> reweighting is useless, because the derivative is
                                   already ~0 and scaling zero leaves zero

    The second is a real hazard of this design rather than a bug. A descent that
    CONVERGES maps every start inside a basin to the same minimum, so `settle` is
    piecewise constant in its input and its derivative vanishes almost everywhere.
    The better the inner loop works, the less gradient it leaves -- which is exactly
    the tension between being physically correct and being trainable.

    Reported as the Frobenius norm of the Jacobian, estimated by the gradient of
    each settled entry, alongside how far the settling actually moved the pose so a
    flat-because-already-settled case is distinguishable from a flat-because-
    converged one.
    """
    source = rotation.detach().clone().requires_grad_(True)
    settled = settle_differentiable(cloud, source, normal, steps, rate, softness)
    total = 0.0
    for row in range(3):
        for column in range(3):
            grad, = torch.autograd.grad(
                settled[row, column], source, retain_graph=True,
            )
            total += float((grad * grad).sum())
    moved = float(torch.arccos(
        (((settled.detach() * rotation.detach()).sum() - 1) / 2).clamp(-1, 1)
    ) * 180 / math.pi)
    return {"jacobian_norm": math.sqrt(total), "settled_moved_degrees": moved}


def turn_surrogate(rotation):
    """4 sin^2(theta/2) = 3 - trace(R): monotone in the turn angle and smooth
    everywhere, unlike arccos, whose gradient blows up at the ends."""
    return 3.0 - rotation.diagonal(dim1=-2, dim2=-1).sum(-1)


def magnitude_loss(output, targets, valid, form: str = "squared"):
    """Match the predicted turn magnitude to the truth's, frame by frame.

    E39 measured the trunk turning only 46.9% as far as the truth at the final
    frame, over-predicting small turns by 1.308x and under-predicting large ones
    by 0.345x -- conditional-mean shrinkage, which is a systematic and therefore
    correctable part of the error. That measurement, not a gradient statistic, is
    the case for this term: E48's survival ranking was retracted by E49, which
    found the advantage was norm skew (see below).

    TWO FORMS, and `huber` is the one to train with.

    `squared` is the original: the raw surrogate difference, squared. Because the
    surrogate is 2(1-cos theta), that is roughly QUARTIC in the angle error, so a
    few large-turn episodes dominate completely -- E49 measured per-episode
    gradient norms spanning 0.002 to 95.9, a 32x max/median against the main
    loss's 1.7x, with one episode carrying 27.8% of the total. At weight 2.0 its
    gradient ran 10.6x the main loss's on one episode and 0.00x on another. Kept
    only so E48's numbers reproduce.

    `huber` applies this file's surrounding convention -- the same one
    `two_pass_physical_loss` uses for every one of its own terms: normalise to
    O(1) (the surrogate's range is [0, 4]) and pass it through a smooth L1, which
    is quadratic for small errors and linear beyond, so the large-turn episodes
    still pull hardest but cannot swamp the batch.
    """
    predicted = turn_surrogate(output.rotation[0])
    truth = turn_surrogate(targets.rotation[0])
    weight = valid.to(predicted.dtype)
    if form == "huber":
        difference = (predicted - truth) / 4.0
        raw = torch.nn.functional.smooth_l1_loss(
            difference, torch.zeros_like(difference), reduction="none", beta=0.1,
        )
    elif form == "squared":
        raw = (predicted - truth) ** 2
    else:
        raise ValueError(f"unknown magnitude form {form!r}")
    return (raw * weight).sum() / weight.sum().clamp_min(1)
