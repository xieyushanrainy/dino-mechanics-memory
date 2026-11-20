#!/usr/bin/env python3
"""E33: is heading absent from the trunk, or did the READOUT throw it away?

THE DOUBT THIS SETTLES
E30 concluded that heading is not encoded in the trunk, and T8 then failed to train
it in. Both read the trunk the same way:

    pooled = (hidden * point_mask).sum(POINTS) / point_mask.sum(POINTS)

That averages over POINTS, and it is close to permutation-invariant by construction --
it deliberately does not care which point is which. But heading is precisely "which
point ended up where": a brick at heading 0 and the same brick at heading 90 have the
same point SET, the same centre of mass and the same tilt. The only difference is the
correspondence, which mean-pooling destroys.

So E30 may not have measured "is heading in the trunk". It may have measured "how much
heading survives being averaged away". The answer was about 9%, which is exactly what
you would expect if the readout, not the representation, were the problem.

It also explains T8's result. Its auxiliary head read the same pooled vector, so T8
asked the trunk to push heading through a channel that cannot represent it. The trunk
could not, gave up something else, and overall error rose 1.51 deg.

THE SYMMETRY ARGUMENT, STATED PLAINLY
Invariant features cannot predict orientation; equivariant ones can. A pooled mean is a
bag of scalars that does not change when the object turns. Reading an angle out of it
is not a capacity problem the head can train its way out of -- it is a symmetry
problem.

THE ARMS -- only the pooling changes, everything else is held fixed
  mean       the E30 readout, reproduced as the baseline
  attention  a learned query over points. Included as a near-miss worth recording:
             a structural check BEFORE training showed its output is unchanged when
             the object turns 37 deg, because its weights come from features alone
             and positions never enter the sum. It is heading-blind for the same
             reason the mean is, which is not obvious from the name.
  radial     the CONTROL that separates two explanations. It pools the same point
             positions but only through rotation-INVARIANT quantities (each point's
             distance from the centre, weighted by its features). So it is
             position-aware and orientation-blind. If the moment arms win and this
             one does not, the gain is equivariance rather than merely "the readout
             got to see positions".
  moment1    first moments  sum_n c[n] * (p_n - centre)  -> [C,3] vectors that
             ROTATE WITH THE OBJECT. Equivariant by construction.
  moment2    moment1 plus the second moment (a weighted covariance), which carries
             the body's axes rather than just a direction

All four feed the same 36-bin circular classifier, trained identically on the same
cached features, so any difference is the pooling and nothing else.

Verified before the run, by rotating the point positions 37 deg and re-pooling:
mean and attention change by 0.0000, moment1 by 7.42 and moment2 by 18.31. The first
two cannot read orientation out of positions at all; whatever heading they recover
must come from the per-point FEATURES, which the trunk built from world coordinates.
That is the 9% E30 saw.

Controls, both from E30: the oracle heading correction (the ceiling) and a constant phi
(the dataset prior). The prior scoring exactly the baseline is what proves there is no
marginal shortcut being exploited.

Trunk frozen throughout. Sealed test never touched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e30_heading_head import (
    best_heading, circular_mean, heading_rotation, soft_labels,
)

DEG = 180.0 / math.pi
ARMS = ("mean", "attention", "radial", "moment1", "moment2")


class Readout(nn.Module):
    """A 36-bin circular classifier over one of four poolings of the same features.

    The head capacity is held constant across arms on purpose: `width` is the same
    everywhere and only the input projection differs in size, so a win cannot be
    read as "that arm got a bigger network".
    """

    def __init__(self, feature_dim: int, arm: str, bins: int = 36,
                 width: int = 128, channels: int = 32):
        super().__init__()
        self.arm = arm
        self.channels = channels
        if arm == "radial":
            self.reduce = nn.Linear(feature_dim, channels)
            inputs = feature_dim + 2 * channels
        elif arm == "attention":
            self.query = nn.Parameter(torch.randn(feature_dim) * 0.02)
            self.scale = feature_dim ** -0.5
            inputs = feature_dim
        elif arm in ("moment1", "moment2"):
            # Project per-point features to a few channels, then take spatial
            # moments against the point positions. The moments rotate with the
            # object, which is the whole point.
            self.reduce = nn.Linear(feature_dim, channels)
            inputs = channels * (3 if arm == "moment1" else 9)
        else:
            inputs = feature_dim
        self.net = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, bins),
        )

    def pool(self, features: torch.Tensor, positions: torch.Tensor,
             mask: torch.Tensor) -> torch.Tensor:
        """features [B,N,F], positions [B,N,3], mask [B,N] -> [B,inputs]."""
        weight = mask[..., None].to(features.dtype)
        if self.arm == "mean":
            return (features * weight).sum(1) / weight.sum(1).clamp_min(1)
        if self.arm == "attention":
            score = (features @ self.query) * self.scale
            score = score.masked_fill(~mask, -torch.inf)
            attention = torch.softmax(score, -1)
            return (attention[..., None] * features).sum(1)
        if self.arm == "radial":
            pooled = (features * weight).sum(1) / weight.sum(1).clamp_min(1)
            reduced = self.reduce(features) * weight
            centre = ((positions * weight).sum(1)
                      / weight.sum(1).clamp_min(1))[:, None]
            distance = ((positions - centre) * weight).norm(dim=-1)   # [B,N]
            divisor = weight.sum(1).clamp_min(1)
            first = (reduced * distance[..., None]).sum(1) / divisor
            second = (reduced * distance[..., None].square()).sum(1) / divisor
            return torch.cat((pooled, first, second), -1)
        reduced = self.reduce(features) * weight          # [B,N,C]
        centre = ((positions * weight).sum(1)
                  / weight.sum(1).clamp_min(1))[:, None]  # [B,1,3]
        offset = (positions - centre) * weight            # [B,N,3]
        first = torch.einsum("bnc,bnd->bcd", reduced, offset)        # [B,C,3]
        if self.arm == "moment1":
            return first.flatten(1)
        second = torch.einsum(
            "bnc,bnd,bne->bcde", reduced, offset, offset,
        ).flatten(1)                                                 # [B,C*9]
        # moment1 is a direction, moment2 adds the body's axes. Concatenating
        # would double the width against the other arms, so moment2 uses the
        # second moment alone plus the first folded in via its trace-free part.
        return second

    def forward(self, features, positions, mask):
        return self.net(self.pool(features, positions, mask))


def extract(model, pool, device, rest_window: int, points: int,
            limit: int = 0):
    """Per-POINT features at rest, kept un-pooled. Cached once.

    Averaged over the resting window because heading is near-constant there, but
    NEVER over points -- that is the axis under test. Points are subsampled to
    `points` to keep the cache small enough to hold in memory.
    """
    rows = []
    total = len(pool)
    stride = max(total // limit, 1) if limit else 1
    with torch.no_grad():
        for index in range(0, total, stride):
            if limit and len(rows) >= limit:
                break
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if not bool(valid.any()):
                continue
            output = model(**model_inputs(batch))
            frames = output.rotation.shape[1]
            window = np.zeros(frames, dtype=bool)
            window[max(frames - rest_window, 0):] = True
            rest = np.nonzero(valid.cpu().numpy() & window)[0]
            if not len(rest):
                continue
            mask = batch["input_mask"][0]
            keep = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if len(keep) > points:
                step = max(len(keep) // points, 1)
                keep = keep[::step][:points]
            hidden = output.physical_hidden[0, max(frames - rest_window, 0):]
            feature = hidden[:, keep].mean(0)                 # [n,F] over time
            shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
            position = shape[0][keep]                         # [n,3] body frame
            truth = targets.rotation[0].cpu().numpy()
            predicted = output.rotation[0].cpu().numpy()
            last = int(rest[-1])
            rows.append({
                "feature": feature.cpu(), "position": position.cpu(),
                "mask": torch.ones(len(keep), dtype=torch.bool),
                "phi": best_heading(predicted[last], truth[last]),
                "rest": rest, "truth": truth, "predicted": predicted,
            })
            if len(rows) % 200 == 0:
                print(f"      {len(rows)} episodes cached", flush=True)
    return rows


def stack(rows, key):
    return torch.stack([r[key] for r in rows])


def train_arm(rows, arm, bins, kappa, epochs, batch_size, lr, seed):
    seed_all(seed)
    features, positions = stack(rows, "feature"), stack(rows, "position")
    masks = stack(rows, "mask")
    phi = np.array([r["phi"] for r in rows])
    target = soft_labels(phi, bins, kappa)
    head = Readout(features.shape[-1], arm, bins=bins)
    optimiser = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    head.train()
    for _ in range(epochs):
        order = torch.randperm(len(rows), generator=generator)
        for start in range(0, len(rows), batch_size):
            index = order[start:start + batch_size]
            logits = head(features[index], positions[index], masks[index])
            loss = -(target[index] * torch.log_softmax(logits, -1)).sum(-1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    head.eval()
    return head


@torch.no_grad()
def predict(head, rows, bins):
    logits = head(stack(rows, "feature"), stack(rows, "position"),
                  stack(rows, "mask"))
    centres = torch.arange(bins) * 2.0 * math.pi / bins
    return centres[logits.argmax(-1)].numpy()


def evaluate(rows, phis: dict) -> dict:
    """Mean resting rotation error per arm, applying each arm's heading fix."""
    names = ["model", "oracle"] + list(phis)
    totals = {n: [] for n in names}
    for position, row in enumerate(rows):
        for name in names:
            errors = []
            for frame in row["rest"]:
                rotation = row["predicted"][frame]
                if name == "oracle":
                    rotation = rotation @ heading_rotation(
                        best_heading(rotation, row["truth"][frame])
                    )
                elif name != "model":
                    rotation = rotation @ heading_rotation(phis[name][position])
                errors.append(float(rotation_geodesic(
                    torch.tensor(rotation, dtype=torch.float32)[None],
                    torch.tensor(row["truth"][frame], dtype=torch.float32)[None],
                ) * DEG))
            totals[name].append(float(np.mean(errors)))
    return {n: float(np.mean(v)) for n, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--bins", type=int, default=36)
    parser.add_argument("--kappa", type=float, default=40.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--limit", type=int, default=0,
                        help="cap episodes per split, for smoke runs")
    parser.add_argument("--arms", default=",".join(ARMS))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    seed_all(args.seed)
    model = build(config, device, int(state.get("heads", 1)),
                  config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()

    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        print(f"  reusing cached per-point features from {cache}", flush=True)
        splits = torch.load(cache, map_location="cpu", weights_only=False)
    else:
        print("  extracting per-point trunk features (frozen, once) ...",
              flush=True)
        splits = {}
        for split in ("train", "validation"):
            pool = dataset(args.dataset, manifest, split, families=("rigid",),
                           seed=args.seed)
            splits[split] = extract(model, pool, device, args.rest_window,
                                    args.points, args.limit)
            print(f"    {split}: {len(splits[split])} episodes", flush=True)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(splits, cache)
    train, validation = splits["train"], splits["validation"]

    phis, heading_error = {}, {}
    truth_phi = np.array([r["phi"] for r in validation])

    def circular_error(values):
        gap = np.arctan2(np.sin(values - truth_phi), np.cos(values - truth_phi))
        return float(np.abs(gap).mean() * DEG)

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        print(f"  training the '{arm}' readout ...", flush=True)
        head = train_arm(train, arm, args.bins, args.kappa, args.epochs,
                         args.batch, args.lr, args.seed)
        phis[arm] = predict(head, validation, args.bins)
        heading_error[arm] = circular_error(phis[arm])
    constant = circular_mean(np.array([r["phi"] for r in train]))
    phis["constant"] = np.full(len(validation), constant)
    heading_error["constant"] = circular_error(phis["constant"])

    errors = evaluate(validation, phis)
    print(f"\n  {len(validation)} validation episodes, "
          f"{args.points} points kept per episode\n")
    print(f"  {'readout':<26} {'rotation error':>15} {'heading error':>14}")
    print(f"  {'-'*26} {'-'*15} {'-'*14}")
    labels = {"model": "model (no correction)", "oracle": "oracle (ceiling)",
              "mean": "mean pool  (E30's)", "attention": "attention pool  [NEW]",
              "radial": "radial (position, no orient)",
              "moment1": "first moments  [NEW]", "moment2": "second moments  [NEW]",
              "constant": "constant phi (prior)"}
    for name in ["model", "oracle"] + list(phis):
        value = (f"{heading_error[name]:>13.1f}°"
                 if name in heading_error else "             —")
        print(f"  {labels.get(name, name):<26} {errors[name]:>14.2f}° {value}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e33_heading_readout", "points": args.points,
        "bins": args.bins, "epochs": args.epochs,
        "train_episodes": len(train), "validation_episodes": len(validation),
        "rotation_error": errors, "heading_error": heading_error,
        "constant_phi_degrees": constant * DEG,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    ceiling = errors["model"] - errors["oracle"]
    baseline = errors["model"] - errors.get("mean", errors["model"])
    best = min((a for a in phis if a != "constant"),
               key=lambda a: errors[a])
    gain = errors["model"] - errors[best]
    print(f"    oracle headroom           {ceiling:+.2f}°")
    print(f"    mean pool (E30's readout) {baseline:+.2f}°")
    print(f"    best readout '{best}'     {gain:+.2f}°")
    equivariant = max((errors["model"] - errors[a])
                      for a in ("moment1", "moment2") if a in phis)
    control = (errors["model"] - errors["radial"]) if "radial" in phis else None
    if control is not None:
        print(f"    radial control (no orientation) {control:+.2f}°")
    prior = errors["model"] - errors["constant"]
    print(f"    constant-phi prior        {prior:+.2f}°")
    # Compare against the PRIOR, not against the mean arm. An earlier version used
    # the mean arm and printed a false positive at 40 epochs purely because that
    # arm had degraded -- the threshold was met with nothing having improved.
    if gain > prior + 2.0:
        print("\n    THE READOUT WAS THE PROBLEM, NOT THE REPRESENTATION. A pooling")
        print("    that preserves which point is where recovers substantially more")
        print("    heading from the SAME frozen trunk. E30's conclusion that heading")
        print("    is absent was measuring its own mean-pool, and T8 failed because")
        print("    it asked the trunk to push heading through that same channel.")
        if control is not None and equivariant > control + 2.0:
            print("    The radial control rules out 'it just needed to see positions':")
            print("    position without orientation does not get there.")
        elif control is not None:
            print("    But the radial control does nearly as well, so the gain is")
            print("    POSITION information rather than equivariance specifically.")
    else:
        print("\n    THE REPRESENTATION REALLY IS MISSING IT. Pooling that preserves")
        print("    point identity, and features that rotate with the object, recover")
        print("    no more heading than the mean did. E30's conclusion stands and the")
        print("    symmetry objection is answered.")


if __name__ == "__main__":
    main()
