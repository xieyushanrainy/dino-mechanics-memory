#!/usr/bin/env python3
"""E15 / R2a -- does a K-way head escape the 43-45 deg validation plateau?

See `mixture_head.py` for the hypothesis and what is held fixed. This file is
the runner: it reuses E11's matched-passes protocol unchanged so the numbers
land on the same scale as every earlier probe.

READING THE RESULT

  1. Check `mode_spread_degrees` FIRST. If it is near zero the K heads are
     duplicates, winner-take-all collapsed, and the run says nothing either way.
  2. Then compare `validation_min_error_degrees` at K=5 against
     `validation_error_degrees` at K=1.

       large drop  -> mean collapse confirmed; R2b (generative head) justified
       no change   -> mean collapse is NOT the mechanism here; do not build R2b

  3. `validation_error_degrees` at K=5 is the mixture's committed single pose
     (chordal mean of the K). It is expected to stay near the plateau even when
     min-over-K falls -- that IS the mean-collapse signature, not a failure.

Both arms run from the same seed on the same episodes with the same passes per
episode, so the only difference is the number of heads.

Sealed test is never touched: train and validation splits only.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from dataclasses import replace
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from ..losses import two_pass_physical_loss
from ..model import RigidPriorTwoPassPhysicalModel
from .settled_loss import magnitude_loss, settled_pose_loss
from .mixture_head import (
    MixtureDirect9DRotation, MixtureKabschRotation, chordal_mean, voronoi_nll,
)

DEG = 180.0 / torch.pi
_INTERRUPTED = {"flag": False}


def _request_stop(signum, frame):  # noqa: ARG001
    _INTERRUPTED["flag"] = True
    print(f"\n  signal {signum} received - saving at the next checkpoint",
          flush=True)


signal.signal(signal.SIGINT, _request_stop)
signal.signal(signal.SIGTERM, _request_stop)


def atomic_save(obj, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def build(config: V5Config, device, heads: int, blocks: int,
          rotation_head: str = "kabsch"):
    """Baseline trunk, with the final pose head widened to K branches."""
    values = config.model
    model = RigidPriorTwoPassPhysicalModel(
        hidden_dim=values.hidden_dim,
        frames=values.frames,
        dropout=values.dropout,
        blocks=blocks,
        heads=values.heads,
        boundary_message_dim=values.boundary_message_dim,
        boundary_top_k=values.boundary_top_k,
    )
    # Only the FINAL pose becomes a mixture. The provisional pose stays single:
    # it builds the boundary graph, which is evaluated at one pose, and making
    # it K-way would multiply the graph cost by K for no test value.
    if rotation_head == "kabsch":
        model.final_kabsch = MixtureKabschRotation(
            values.hidden_dim, values.hidden_dim, heads=heads,
        )
    elif rotation_head == "direct9d":
        model.final_kabsch = MixtureDirect9DRotation(
            values.hidden_dim, values.hidden_dim, heads=heads,
        )
    else:
        raise ValueError(f"unknown rotation head {rotation_head}")
    return model.to(device)


class StreamingEpisodes:
    """List-like view that loads episodes from disk instead of holding them in RAM.

    The cached path keeps every episode resident, which costs 6.68 MB each. That is
    10.6 GB for the 1584-episode v2 pool and 27.6 GB for v3's 4137 -- enough to push
    a 48 GB machine into swap, which is how two runs died earlier in this project.

    Streaming costs 97 ms per episode against a 740 ms training step, so about 13%,
    and bounds memory to one episode. A one-slot cache makes the batch/targets/weights
    triple for a given index load once rather than three times, since the training
    loop asks for all three of the same index in succession.
    """

    def __init__(self, pool, indices, device):
        self.pool, self.indices, self.device = pool, list(indices), device
        self._at = None
        self._value = None

    def __len__(self):
        return len(self.indices)

    def _load(self, index):
        if self._at != index:
            batch = to_device(self.pool[self.indices[index]], self.device)
            targets, stages = targets_and_stages(batch)
            self._value = (batch, targets, stages.weights[:, 1:].to(self.device))
            self._at = index
        return self._value

    def batch(self, index):
        return self._load(index)[0]

    def targets(self, index):
        return self._load(index)[1]

    def weights(self, index):
        return self._load(index)[2]

    def pairs(self, count=None):
        """(batch, targets) for the first `count` episodes, for evaluation."""
        for index in range(min(count or len(self), len(self))):
            batch, targets, _ = self._load(index)
            yield batch, targets


def to_device(sample, device):
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def move(value, device):
    if isinstance(value, dict):
        return {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in value.items()
        }
    fields = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in value.__dict__.items()
    }
    return type(value)(**fields)


def per_head_error(stack, targets, batch):
    """Mean geodesic error of each head, in radians. [B,K] -> [K] at B=1."""
    valid = (targets.valid_rotation & batch["target_mask"].any(2))[:, None]
    error = rotation_geodesic(stack, targets.rotation[:, None])
    return (error * valid).sum((0, 2)) / valid.sum((0, 2)).clamp_min(1)


def matrix_space_loss(rotation, output, batch, targets, frame_weights):
    """Every rotation term in Frobenius space, so BOTH heads get the same
    objective and the Stage 3 comparison is about the head alone.

    The R1 run compared a kabsch arm carrying the full objective against a
    direct9d arm whose `angular_velocity`, `angular_acceleration` and
    `rigid_fit` terms were computed from a DETACHED tensor and therefore
    carried no gradient -- 0.60 of 2.35 units of rotation supervision, removed
    from one arm only, including the only temporal coupling in the objective.
    Recomputing all of them here from the same `rotation` argument removes that
    asymmetry: pass a raw matrix for direct9d, an orthonormal one for kabsch.

    Scale note: a matrix difference relates to an angle by |R1-R2|_F ~= sqrt(2)*theta
    for small theta, so the temporal terms are divided by sqrt(2) to sit in
    roughly the same units as the geodesic path's radians. This is an
    approximation and only needs to hold well enough that the two arms see
    comparably weighted objectives.
    """
    mask = batch["target_mask"]
    frame_valid = mask.any(2)
    rotation_mask = targets.valid_rotation & frame_valid
    radius = targets.radius
    target = targets.rotation
    root_two = math.sqrt(2.0)

    # Chordal, normalised so a 180 degree error scores ~1 as geodesic/pi does.
    final_error = (rotation - target).square().sum((-1, -2)) / 8.0
    final_rotation = _masked_mean(final_error, rotation_mask)
    key = [h - 1 for h in (1, 8, 16, 30, 40, 59) if h <= rotation.shape[1]]
    rotation_key = _masked_mean(final_error[:, key], rotation_mask[:, key])
    rotation_event = (
        final_rotation.new_zeros(()) if frame_weights is None
        else _masked_mean(final_error, frame_weights * rotation_mask)
    )
    provisional = _masked_mean(
        (output.provisional_rotation - target).square().sum((-1, -2)) / 8.0,
        rotation_mask,
    )

    pair = rotation_mask[:, 1:] & rotation_mask[:, :-1]
    velocity_error = (
        (rotation[:, 1:] - rotation[:, :-1]) - (target[:, 1:] - target[:, :-1])
    ) / root_two
    angular_velocity = _huber(velocity_error, pair)
    acceleration_error = (
        velocity_error[:, 1:] - velocity_error[:, :-1]
    )
    angular_acceleration = _huber(
        acceleration_error, pair[:, 1:] & pair[:, :-1],
    )

    rigid = torch.tensor(
        [family == "rigid" for family in batch["family"]],
        device=rotation.device, dtype=torch.bool,
    )
    rigid_fit = _huber(
        (torch.einsum("bni,btij->btnj", targets.reference_shape, rotation)
         - torch.einsum("bni,btij->btnj", targets.reference_shape, target))
        / radius[:, None, None, None],
        mask & rigid[:, None, None],
    )
    return (
        final_rotation + 0.25 * rotation_key + 0.50 * rotation_event
        + 0.50 * provisional
        + 0.25 * angular_velocity + 0.10 * angular_acceleration
        + 0.25 * rigid_fit
    )


def _huber(values, mask, beta: float = 0.01):
    error = torch.nn.functional.huber_loss(
        values, torch.zeros_like(values), reduction="none", delta=beta,
    ) / beta
    # The mask is per-frame [B,T] or per-point [B,T,N] while `values` carries
    # one or two further trailing dims (a 3-vector, or a 3x3 matrix). Grow the
    # mask to match rather than assuming a single trailing axis.
    while mask.dim() < error.dim():
        mask = mask[..., None]
    weight = mask.expand_as(error).to(error.dtype)
    return (error * weight).sum() / weight.sum().clamp_min(1)


def _masked_mean(values, mask):
    weight = mask.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1)


def winner_take_all(model, output, batch, targets, frame_weights, epsilon,
                    loss_space: str = "geodesic"):
    """Relaxed WTA: full loss for the best head, epsilon for the rest.

    The winner is chosen without gradient -- selection is a discrete decision,
    and backpropagating through it would just be a soft-min by another name.
    """
    stack = model.final_kabsch.stack
    # A direct head's `stack` is projected from a detached raw matrix, so the
    # loss MUST consume `raw_stack` or nothing reaches the head at all. This is
    # precisely the fault that silenced three loss terms in the R1 run.
    trainable = getattr(model.final_kabsch, "raw_stack", None)
    if trainable is None:
        trainable = stack
    heads = stack.shape[1]
    if stack.shape[0] != 1:
        raise ValueError(
            "winner-take-all here assumes one episode per step (the E11 "
            f"protocol); got batch {stack.shape[0]}. Per-sample winners would "
            "need the loss to stop reducing over the batch."
        )
    def rotation_loss(index):
        if loss_space == "matrix":
            return matrix_space_loss(
                trainable[:, index], output, batch, targets, frame_weights,
            )
        return two_pass_physical_loss(
            replace(output, rotation=trainable[:, index]),
            batch, targets, rotation_frame_weights=frame_weights,
        ).total

    if heads == 1:
        if loss_space == "geodesic":
            result = two_pass_physical_loss(
                output, batch, targets, rotation_frame_weights=frame_weights,
            )
            return result.total, result
        return rotation_loss(0), None

    with torch.no_grad():
        winner = int(per_head_error(stack, targets, batch).argmin())

    share = epsilon / (heads - 1)
    total = None
    for index in range(heads):
        weight = (1.0 - epsilon) if index == winner else share
        term = weight * rotation_loss(index)
        total = term if total is None else total + term
    return total, None


def density_nll(model, batch, targets, bandwidth_degrees: float):
    """Voronoi-WTA NLL as a TRAINING loss over the K hypotheses.

    Why it exists. Relaxed WTA optimises `min over k`, which IS the best-of-K
    metric, so a WTA model scoring well on best-of-K partly restates its own
    loss -- and E22 showed best-of-K is inflationary besides, since min-over-K can
    only fall as K grows. NLL cannot be gamed that way: too wide wastes
    probability mass on outcomes that did not happen, too narrow misses the one
    that did. Under it K=5 beat K=8 (0.669 against 0.892), reversing the
    dose-response reading. It had never been trained against.

    A RISK TO WATCH, and the spread guard is load-bearing because of it. The
    Voronoi kernel truncates each hypothesis to its own cell, which it does via
    `distance.amin(1)` -- so only the NEAREST hypothesis receives gradient on any
    given frame. That makes this effectively HARD winner-take-all, without the
    epsilon that relaxed WTA uses to keep losing heads alive. `mixture_head`'s own
    docstring records what hard WTA does: one head wins everything, the rest never
    receive gradient and stay at initialisation. So read `mode_spread_degrees`
    before reading any result from an NLL arm -- the trainer already refuses to
    interpret a run whose heads collapsed, and that refusal matters more here than
    it does for a WTA arm.

    THE TRAP THIS GUARDS. A direct9d head's `stack` is projected from a DETACHED
    raw matrix, so a loss consuming `stack` reaches the head with zero gradient --
    it trains nothing while looking healthy, which is the fault that silenced
    three loss terms in the R1 run (see `winner_take_all`). The Voronoi kernel
    needs real rotations so it cannot consume `raw_stack` instead; this asserts
    the gradient path exists rather than failing silently.
    """
    stack = model.final_kabsch.stack
    if not stack.requires_grad:
        raise ValueError(
            "final_kabsch.stack carries no gradient, so an NLL loss on it would "
            "train nothing -- the R1 fault, where a direct9d head projects its "
            "stack from a detached raw matrix. Use --rotation-head kabsch with "
            "--mixture-loss nll."
        )
    valid = targets.valid_rotation & batch["target_mask"].any(2)
    return voronoi_nll(stack, targets.rotation, valid, bandwidth_degrees)


@torch.no_grad()
def mixture_metrics(model, batches, targets_cache, device=None, limit=None):
    """Committed error, best-of-K, spread across heads (degrees), and turn ratio.

    The spread is the guard against a silent collapse: without it, a flat
    best-of-K is ambiguous between "the hypothesis is wrong" and "the heads
    never separated, so nothing was tested".

    The turn ratio is the second goal made visible. E39 measured the trunk
    turning only 46.9% as far as the truth, and error alone cannot distinguish a
    run that fixed that from one that merely got safer: shrinking every
    prediction toward the conditional mean LOWERS error while making the motion
    less dramatic. Reporting predicted turn / true turn next to the error means a
    weight that buys error by flattening the motion is visible as it happens.
    """
    was_training = model.training
    model.eval()
    committed = best = spread = 0.0
    predicted_turn = truth_turn = 0.0
    # E17 found the five heads spanning 36.8 to 72.5 deg: a couple of good ones
    # and several far worse than the single-head baseline. A rising best-of-K
    # could therefore come from ADDING BAD HEADS rather than from covering the
    # outcome distribution, and min alone cannot tell those apart. Recording the
    # per-head profile makes the dose-response readable.
    profile = None
    count = 0
    # `limit` matters for the streaming view: without it this walked all 4137
    # training episodes at every check instead of the `curve_episodes` probe,
    # costing ~20 minutes per check.
    source = (batches.pairs(limit or len(batches))
              if isinstance(batches, StreamingEpisodes)
              else zip(batches, targets_cache))
    for batch, targets in source:
        if device is not None:
            batch, targets = move(batch, device), move(targets, device)
        output = model(**model_inputs(batch))
        stack = model.final_kabsch.stack
        heads = stack.shape[1]
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        committed += float(
            (rotation_geodesic(output.rotation, targets.rotation) * DEG * valid
             ).sum() / divisor
        )
        identity = torch.eye(
            3, dtype=output.rotation.dtype, device=output.rotation.device,
        ).expand_as(output.rotation)
        predicted_turn += float(
            (rotation_geodesic(output.rotation, identity) * DEG * valid
             ).sum() / divisor
        )
        truth_turn += float(
            (rotation_geodesic(targets.rotation, identity) * DEG * valid
             ).sum() / divisor
        )
        errors = per_head_error(stack, targets, batch) * DEG
        best += float(errors.min())
        ranked = errors.sort().values
        profile = ranked if profile is None else profile + ranked
        if heads > 1:
            pairwise = rotation_geodesic(
                stack[:, :, None], stack[:, None, :],
            ) * DEG
            # Off-diagonal mean: K*(K-1) ordered pairs per valid frame.
            off_diagonal = pairwise.sum((1, 2)) - torch.diagonal(
                pairwise, dim1=1, dim2=2,
            ).sum(-1)
            spread += float(
                (off_diagonal * valid).sum()
                / (divisor * heads * (heads - 1))
            )
        count += 1
    if was_training:
        model.train()
    denominator = max(count, 1)
    ranked = (
        [float(v) / denominator for v in profile] if profile is not None
        else []
    )
    return (
        committed / denominator, best / denominator, spread / denominator,
        ranked, predicted_turn / max(truth_turn, 1e-6),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heads", default="1,5",
                        help="comma-separated K; 1 is the single-head control")
    parser.add_argument("--episodes", type=int, default=200,
                        help="training episodes (rigid only)")
    parser.add_argument("--passes-per-episode", type=int, default=40,
                        help="matched across arms; steps = passes * episodes")
    parser.add_argument("--max-steps", type=int, default=12000)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--rotation-head", default="kabsch",
                        choices=("kabsch", "direct9d"),
                        help="direct9d regresses an unconstrained matrix and "
                             "projects only at inference")
    parser.add_argument("--loss-space", default="geodesic",
                        choices=("geodesic", "matrix"),
                        help="matrix puts every rotation term in Frobenius "
                             "space so both heads share one objective; "
                             "required for a fair direct9d comparison")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="relaxed-WTA share for the losing heads; 0 is "
                             "hard WTA and collapses readily")
    parser.add_argument("--validation-episodes", type=int, default=64)
    # The fit probe is context; the decision rests on validation. Scoring all N
    # training episodes at every checkpoint costs more than the training does.
    parser.add_argument("--curve-episodes", type=int, default=64,
                        help="training episodes scored per checkpoint; "
                             "0 = all N")
    parser.add_argument("--check-every", type=int, default=0,
                        help="0 = auto (~24 checkpoints)")
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--cache", default="auto",
                        choices=("auto", "cpu", "device", "stream"),
                        help="stream: load episodes from disk instead of holding "
                             "them in RAM. 13%% slower per step, but caching v3's "
                             "4137 episodes would need 27.6 GB.")
    parser.add_argument("--save-every", type=int, default=0,
                        help="write the resume checkpoint every N steps, separately "
                             "from --check-every. Validation costs a forward pass "
                             "per held-out episode, so checkpointing often and "
                             "validating rarely is the cheap way to survive an "
                             "interruption.")
    parser.add_argument("--trunk-checkpoint", default=None,
                        help="load TRUNK weights from a trained checkpoint, "
                             "skipping the mixture head whose K differs. Required "
                             "in practice with --freeze-trunk on: a frozen RANDOM "
                             "trunk leaves the head learning on noise, which looks "
                             "like a training run and measures nothing.")
    parser.add_argument("--mixture-loss", default="wta", choices=("wta", "nll"),
                        help="wta is relaxed winner-take-all, which optimises "
                             "min-over-k and so the best-of-K metric itself. nll "
                             "is the Voronoi-WTA negative log-likelihood, which "
                             "cannot be gamed by adding hypotheses. K=1 always "
                             "uses the plain objective. See `density_nll`.")
    parser.add_argument("--nll-bandwidth", type=float, default=20.0,
                        help="kernel bandwidth in degrees for --mixture-loss nll. "
                             "E22 scored at this value; it is a real "
                             "hyperparameter and should be swept.")
    parser.add_argument("--freeze-trunk", default="off", choices=("on", "off"),
                        help="train only the mixture head. Isolates 'this loss "
                             "trains the head better' from 'the trunk trained "
                             "more', and skips the backward pass through the "
                             "trunk. The FORWARD pass still runs: the head "
                             "consumes per-point per-frame trunk features "
                             "([1,59,2048,hidden], ~62 MB/episode), so caching "
                             "them over 4137 episodes would need ~256 GB.")
    parser.add_argument("--magnitude-weight", type=float, default=0.0,
                        help="weight on the TURN-MAGNITUDE term. E39 measured the "
                        "trunk turning only 46.9%% as far as the truth, "
                        "over-predicting small turns 1.308x and under-predicting "
                        "large ones 0.345x -- conditional-mean shrinkage, which is "
                        "systematic and therefore correctable. That measurement is "
                        "the case for this term; E48's gradient-survival ranking of "
                        "it was retracted by E49 as a norm-skew artefact.")
    parser.add_argument("--magnitude-form", default="huber",
                        choices=("huber", "squared"),
                        help="huber normalises the surrogate and applies a smooth "
                             "L1, as every term of the main loss already does. "
                             "squared is the original raw form, whose per-episode "
                             "gradient norms span 32x (E49) and which is kept only "
                             "to reproduce E48.")
    parser.add_argument("--settled-weight", type=float, default=0.0,
                        help="weight on the differentiable settled-pose term. 0 is "
                             "the plain objective; >0 trains the model to emit poses "
                             "that are already at an energy minimum.")
    parser.add_argument("--settled-steps", type=int, default=120)
    parser.add_argument("--settled-softness", type=float, default=0.05)
    parser.add_argument("--resume", default="auto", choices=("auto", "off"))
    parser.add_argument("--gradient-checkpointing", default="off",
                        choices=("on", "off"))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    head_counts = [int(x) for x in args.heads.split(",") if x]

    train_pool = dataset(args.dataset, manifest, "train",
                         families=("rigid",), seed=args.seed)
    validation_pool = dataset(args.dataset, manifest, "validation",
                              families=("rigid",), seed=args.seed)
    print(f"  train pool {len(train_pool)}, validation pool "
          f"{len(validation_pool)}", flush=True)

    def subset(pool, count):
        total = len(pool)
        if count >= total:
            return [pool[i] for i in range(total)]
        stride = total / count
        return [pool[int(i * stride)] for i in range(count)]

    validation_batches, validation_targets = [], []
    for sample in subset(validation_pool, args.validation_episodes):
        batch = to_device(sample, device)
        validation_batches.append(batch)
        validation_targets.append(targets_and_stages(batch)[0])
    print(f"  validation held at {len(validation_batches)} episodes", flush=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_path.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results = []

    def run_cell(heads: int) -> dict:
        size = min(args.episodes, len(train_pool))
        cache_device = (
            device if args.cache == "device"
            else torch.device("cpu") if args.cache == "cpu"
            else (device if size <= 256 else torch.device("cpu"))
        )
        if args.cache == "stream":
            total = len(train_pool)
            stride = max(total / size, 1.0)
            batches = StreamingEpisodes(
                train_pool, [int(i * stride) for i in range(size)], device,
            )
            targets_cache = weights = batches
        else:
            batches, targets_cache, weights = [], [], []
            for sample in subset(train_pool, size):
                batch = to_device(sample, cache_device)
                targets, stages = targets_and_stages(batch)
                batches.append(batch)
                targets_cache.append(targets)
                weights.append(stages.weights[:, 1:].to(cache_device))

        probe = (len(batches) if args.curve_episodes <= 0
                 else min(len(batches), args.curve_episodes))
        steps = min(args.passes_per_episode * size, args.max_steps)
        seed_all(args.seed)
        model = build(config, device, heads, args.blocks, args.rotation_head)
        model.gradient_checkpointing = args.gradient_checkpointing == "on"
        if args.trunk_checkpoint:
            source = torch.load(args.trunk_checkpoint, map_location=device,
                                weights_only=False)["model"]
            own = model.state_dict()
            copied = {
                key: value for key, value in source.items()
                if key in own and own[key].shape == value.shape
                and not key.startswith("final_kabsch")
            }
            missing = model.load_state_dict(copied, strict=False)
            print(f"  trunk loaded: {len(copied)} tensors from "
                  f"{Path(args.trunk_checkpoint).name}, "
                  f"{len(missing.missing_keys)} left at initialisation "
                  f"(the K={heads} head)", flush=True)
        elif args.freeze_trunk == "on":
            print("  WARNING: --freeze-trunk with no --trunk-checkpoint freezes a "
                  "RANDOM trunk;\n           the head would train on noise.",
                  flush=True)

        if args.freeze_trunk == "on":
            head = {id(p) for p in model.final_kabsch.parameters()}
            for parameter in model.parameters():
                if id(parameter) not in head:
                    parameter.requires_grad_(False)
            trainable = [p for p in model.parameters() if p.requires_grad]
            print(f"  trunk frozen: {sum(p.numel() for p in trainable):,} of "
                  f"{sum(p.numel() for p in model.parameters()):,} parameters "
                  f"trainable", flush=True)
        else:
            trainable = list(model.parameters())
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)
        model.train()

        interval = args.check_every or max(200, steps // 24)
        curve, best_committed, stale = [], float("inf"), 0
        learning_rate, reductions, start_step = args.lr, 0, 0
        tag = f"K{heads}_N{size}_{args.rotation_head}_{args.loss_space}"
        if args.mixture_loss != "wta":
            tag += f"_{args.mixture_loss}{args.nll_bandwidth:g}"
        if args.freeze_trunk == "on":
            tag += "_frozen"
        if args.settled_weight > 0:
            tag += f"_settled{args.settled_weight:g}"
        if args.magnitude_weight > 0:
            tag += f"_mag{args.magnitude_weight:g}{args.magnitude_form[0]}"
        resume_path = checkpoint_dir / f"resume_{tag}.pt"
        state = None
        if args.resume == "auto" and resume_path.exists():
            try:
                state = torch.load(resume_path, map_location=device,
                                   weights_only=False)
            except Exception as error:
                print(f"    unreadable resume state ({type(error).__name__}); "
                      f"starting fresh", flush=True)
                state = None
        compatible = (
            state is not None and state.get("heads") == heads
            and state.get("episodes") == size
            and state.get("rotation_head", "kabsch") == args.rotation_head
            and state.get("loss_space", "geodesic") == args.loss_space
            and float(state.get("settled_weight", 0.0)) == args.settled_weight
            and float(state.get("magnitude_weight", 0.0)) == args.magnitude_weight
            # The form only exists when the term is on, so an arm at weight 0
            # must stay compatible with a checkpoint written before the flag.
            and (args.magnitude_weight == 0.0
                 or state.get("magnitude_form", "squared") == args.magnitude_form)
        )
        if compatible:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            curve = state.get("curve", [])
            best_committed = state.get("best_committed", float("inf"))
            stale = int(state.get("stale", 0))
            reductions = int(state.get("lr_reductions", 0))
            learning_rate = float(state.get("lr", args.lr))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            print(f"    resumed K={heads} from step {start_step}", flush=True)
        elif state is not None:
            print("    ignoring incompatible resume state", flush=True)

        print(f"  K={heads}  N={size}  steps={steps}  params={parameters:,}",
              flush=True)
        start, executed, stop_reason = time.time(), start_step, "step_cap"
        for step in range(start_step, steps):
            # Heartbeat. Validation checks can be an hour apart on a long run, and a
            # silent log is indistinguishable from a stalled job -- a confusion that
            # cost most of a day on T8. This makes progress observable, not inferred.
            if step % 500 == 0 and step > start_step:
                rate = (time.time() - start) / max(step - start_step, 1)
                left = (steps - step) * rate / 3600
                print(f"    .. step {step}/{steps}  {rate:.2f}s/step  "
                      f"~{left:.1f}h left", flush=True)
            index = step % len(batches)
            if isinstance(batches, StreamingEpisodes):
                batch = batches.batch(index)
                targets = batches.targets(index)
                frame_weights = batches.weights(index)
            else:
                batch = (batches[index] if cache_device == device
                         else move(batches[index], device))
                targets = (targets_cache[index] if cache_device == device
                           else move(targets_cache[index], device))
                frame_weights = (weights[index] if cache_device == device
                                 else weights[index].to(device))
            if (args.save_every and step > start_step
                    and step % args.save_every == 0):
                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step, "heads": heads, "episodes": size,
                    "rotation_head": args.rotation_head,
                    "loss_space": args.loss_space,
                    "settled_weight": args.settled_weight,
                    "magnitude_weight": args.magnitude_weight,
                    "magnitude_form": args.magnitude_form,
                    "curve": curve, "best_committed": best_committed,
                    "stale": stale, "lr_reductions": reductions,
                    "lr": learning_rate,
                }, resume_path)
            optimizer.zero_grad(set_to_none=True)
            output = model(**model_inputs(batch))
            if args.mixture_loss == "nll" and heads > 1:
                total = density_nll(model, batch, targets, args.nll_bandwidth)
            else:
                total, _ = winner_take_all(
                    model, output, batch, targets,
                    frame_weights, args.epsilon, args.loss_space,
                )
            if args.magnitude_weight > 0:
                valid_frames = (targets.valid_rotation
                                & batch["target_mask"].any(2))[0]
                total = total + args.magnitude_weight * magnitude_loss(
                    output, targets, valid_frames, args.magnitude_form,
                )
            if args.settled_weight > 0:
                # Differentiate THROUGH the settling: the gradient says which way to
                # nudge the raw pose so that where it SETTLES is right. Not a
                # stability penalty -- that formulation failed six ways.
                total = total + args.settled_weight * settled_pose_loss(
                    output, batch, targets,
                    steps=args.settled_steps, softness=args.settled_softness,
                )
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            executed = step + 1

            if (step + 1) % interval == 0 or _INTERRUPTED["flag"]:
                fit, fit_best, fit_spread, _, fit_turn = mixture_metrics(
                    model,
                    batches if isinstance(batches, StreamingEpisodes) else batches[:probe],
                    None if isinstance(batches, StreamingEpisodes) else targets_cache[:probe],
                    None if cache_device == device else device,
                    limit=probe,
                )
                (held, held_best, held_spread, held_profile,
                 held_turn) = mixture_metrics(
                    model, validation_batches, validation_targets,
                )
                curve.append({
                    "step": step + 1,
                    "passes": (step + 1) / max(size, 1),
                    "fit_error_degrees": fit,
                    "fit_min_error_degrees": fit_best,
                    "validation_error_degrees": held,
                    "validation_min_error_degrees": held_best,
                    "mode_spread_degrees": held_spread,
                    "per_head_degrees": held_profile,
                    "turn_ratio": held_turn,
                    "fit_turn_ratio": fit_turn,
                    "lr": learning_rate,
                    "elapsed_minutes": (time.time() - start) / 60.0,
                })
                print(f"    step {step + 1:>6}  fit {fit:6.2f}  "
                      f"val {held:6.2f}  val-best {held_best:6.2f}  "
                      f"turn {held_turn:5.3f}  "
                      f"spread {held_spread:6.2f}  lr {learning_rate:.1e}  "
                      f"[{(time.time() - start) / 60.0:5.1f}m]", flush=True)

                if best_committed - fit > 0.02 * max(best_committed, 1e-6):
                    best_committed, stale = fit, 0
                else:
                    stale += 1
                    if stale >= args.lr_patience and learning_rate > args.min_lr:
                        learning_rate = max(learning_rate * 0.5, args.min_lr)
                        for group in optimizer.param_groups:
                            group["lr"] = learning_rate
                        stale = 0

                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1, "heads": heads, "episodes": size,
                    "rotation_head": args.rotation_head,
                    "loss_space": args.loss_space,
                    "settled_weight": args.settled_weight,
                    "magnitude_weight": args.magnitude_weight,
                    "magnitude_form": args.magnitude_form,
                    "curve": curve, "best_committed": best_committed,
                    "stale": stale, "lr_reductions": reductions,
                    "lr": learning_rate,
                }, resume_path)
                if _INTERRUPTED["flag"]:
                    stop_reason = "interrupted"
                    break

        fit, fit_best, fit_spread, _, fit_turn = mixture_metrics(
            model,
            batches if isinstance(batches, StreamingEpisodes) else batches[:probe],
            None if isinstance(batches, StreamingEpisodes) else targets_cache[:probe],
            None if cache_device == device else device,
            limit=probe,
        )
        held, held_best, held_spread, held_profile, held_turn = mixture_metrics(
            model, validation_batches, validation_targets,
        )
        return {
            "heads": heads,
            "rotation_head": args.rotation_head,
            "loss_space": args.loss_space,
            "mixture_loss": args.mixture_loss,
            "nll_bandwidth": args.nll_bandwidth,
            "freeze_trunk": args.freeze_trunk,
            "trunk_checkpoint": args.trunk_checkpoint,
            "curve_episodes": probe,
            "episodes": size,
            "parameters": parameters,
            "steps_requested": steps,
            "steps_executed": executed,
            "passes_per_episode": executed / max(size, 1),
            "stop_reason": stop_reason,
            "epsilon": args.epsilon,
            "settled_weight": args.settled_weight,
            "magnitude_weight": args.magnitude_weight,
            "magnitude_form": args.magnitude_form,
            "fit_error_degrees": fit,
            "fit_min_error_degrees": fit_best,
            "validation_error_degrees": held,
            "validation_min_error_degrees": held_best,
            "mode_spread_degrees": held_spread,
            # Predicted turn / true turn. 1.0 is as dramatic as the truth; E39
            # measured the trunk at 0.469 on the final frame. Read it WITH the
            # error: shrinking predictions lowers error and this ratio together.
            "turn_ratio": held_turn,
            "fit_turn_ratio": fit_turn,
            # Sorted best-to-worst mean error of each head. A wide profile with
            # a good minimum means the mixture is winning by breadth, not by
            # covering outcomes -- read this before believing a dose-response.
            "per_head_degrees": held_profile,
            "validation_worst_head_degrees": (
                held_profile[-1] if held_profile else float("nan")
            ),
            "fit_mode_spread_degrees": fit_spread,
            "curve": curve,
            "elapsed_minutes": (time.time() - start) / 60.0,
        }

    for heads in head_counts:
        results.append(run_cell(heads))
        # `complete` is what the stage launcher checks to decide whether to
        # skip this cell on a restart. It must be true only when every
        # requested cell actually finished -- an interrupted cell has to stay
        # rerunnable, or a lab restart silently freezes a partial result.
        finished = (
            not _INTERRUPTED["flag"]
            and len(results) == len(head_counts)
            and all(r["stop_reason"] != "interrupted" for r in results)
        )
        atomic_write_text(output_path, json.dumps({
            "probe": "e15_mixture_head",
            "complete": finished,
            "question": "does a K-way winner-take-all head escape the "
                        "43-45 deg validation plateau?",
            "seed": args.seed,
            "device": args.device,
            "sealed_test_used": False,
            "results": results,
        }, indent=2) + "\n")
        if _INTERRUPTED["flag"]:
            print("  stopping after interrupt; rerun to resume", flush=True)
            break

    print(f"\nwrote {output_path}")
    baseline = next((r for r in results if r["heads"] == 1), None)
    for row in results:
        if row["heads"] == 1:
            continue
        if row["mode_spread_degrees"] < 1.0:
            verdict = ("INCONCLUSIVE - heads collapsed to duplicates "
                       f"(spread {row['mode_spread_degrees']:.2f} deg)")
        elif baseline is None:
            verdict = "no K=1 control in this run"
        else:
            drop = (baseline["validation_error_degrees"]
                    - row["validation_min_error_degrees"])
            verdict = (
                f"best-of-{row['heads']} is {drop:+.2f} deg vs the single-head "
                f"control ({baseline['validation_error_degrees']:.2f})"
            )
        print(f"  K={row['heads']}: {verdict}")


if __name__ == "__main__":
    main()
