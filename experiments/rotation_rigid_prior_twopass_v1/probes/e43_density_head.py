"""E43 (plan V2 step C/D): a density over SO(3) for the resting pose.

    log p(R | episode)  =  score(feature, R)  +  lambda * log p_physics(R)  -  log Z
    p_physics(R) ~ exp( -seated_height(cloud, R) / (radius * T) )
    readout = argmax over an SO(3) grid                      -- NOT a mean

Trained IPDF-style: cross-entropy over the true resting pose against negatives
sampled from the grid. The trunk is frozen and its features are cached, so this
trains in minutes.

Why this is not the closed results (see docs/PLAN_V2_MEAN_COLLAPSE.md):
  * E16 learned selection among K heads at 0.96x chance. Here the physics prior
    does the gross selection and learning only ranks within the plausible set.
  * E28/E31 reweighted 5-8 heads, but e40 showed only 52.7% of episodes contain
    even ONE stable head -- a dense grid guarantees stable candidates exist.
  * k7 flow matching changed the generator and still committed via a chordal
    mean. The collapse was in the READOUT, which is what argmax changes.

Reports mean AND median error, accuracy within a threshold, turn-magnitude ratio
and the unstable rate, because mean error rewards hedging and e39 showed the
hedge only turns 46.9% as far as reality.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.training import seed_all
from experiments.angular_contact_expert_v1.support_polygon import frame_margin
from .so3_density import so3_grid, seated_heights, geodesic_degrees


def encode_rotation(rotation: torch.Tensor, bands: int = 4) -> torch.Tensor:
    """Flattened matrix plus sinusoidal bands. IPDF found the encoding matters."""
    flat = rotation.reshape(*rotation.shape[:-2], 9)
    scales = (2.0 ** torch.arange(bands, device=flat.device, dtype=flat.dtype))
    angles = flat[..., None] * scales * torch.pi
    return torch.cat((flat, angles.sin().flatten(-2), angles.cos().flatten(-2)), -1)


class Scorer(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 256, bands: int = 4):
        super().__init__()
        rotation_dim = 9 + 2 * 9 * bands
        self.bands = bands
        self.body = nn.Sequential(
            nn.Linear(feature_dim + rotation_dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feature, rotation, height):
        """feature [B,F], rotation [B,C,3,3], height [B,C] -> [B,C] logits."""
        encoded = encode_rotation(rotation, self.bands)
        spread = feature[:, None].expand(-1, rotation.shape[1], -1)
        return self.body(torch.cat((spread, encoded, height[..., None]), -1)).squeeze(-1)


def load(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["records"], blob["feature_dim"]


def heights_for(record, grid, device):
    return seated_heights(record["cloud"].to(device).double(), grid,
                          record["normal"].to(device).double()) / max(record["radius"], 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="runs/plan_v2/cache_train.pt")
    parser.add_argument("--validation", default="runs/plan_v2/cache_validation.pt")
    parser.add_argument("--grid", type=int, default=32768)
    parser.add_argument("--negatives", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.05,
                        help="physics prior temperature, in radius units")
    parser.add_argument("--lambdas", default="0,0.25,0.5,1,2,4,8",
                        help="prior weights to sweep at evaluation")
    parser.add_argument("--threshold", type=float, default=30.0)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs/plan_v2/e43_density_head.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    seed_all(args.seed)
    train, feature_dim = load(args.train)
    validation, _ = load(args.validation)
    if args.limit_train:
        train = train[:args.limit_train]
    grid = so3_grid(args.grid, seed=0, dtype=torch.float64)
    print(f"  train {len(train)}  validation {len(validation)}  "
          f"feature dim {feature_dim}  grid {args.grid}", flush=True)

    # Validation heights are reused at every evaluation, so pay for them once.
    started = time.time()
    validation_heights = [heights_for(r, grid, device) for r in validation]
    print(f"  precomputed validation heights in {time.time()-started:.0f}s", flush=True)

    scorer = Scorer(feature_dim).to(device)
    optimiser = torch.optim.AdamW(scorer.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    lambdas = [float(v) for v in args.lambdas.split(",")]

    def evaluate(prior_weight, with_score=True):
        rows = []
        scorer.eval()
        with torch.no_grad():
            for record, heights in zip(validation, validation_heights):
                prior = -heights / args.temperature
                total = prior_weight * prior
                if with_score:
                    feature = record["feature"][None]
                    logits = scorer(feature, grid.float()[None], heights.float()[None])[0]
                    total = total + logits.double()
                chosen = grid[total.argmax()]
                truth = record["truth"].double()
                com = record["com"].double()
                cloud = record["cloud"].double()
                position = (com[None] + cloud @ chosen).numpy()
                margin = frame_margin(position, com.numpy(),
                                      np.ones(cloud.shape[0], dtype=bool),
                                      record["normal"].double().numpy(),
                                      record["radius"])[0]
                identity = torch.eye(3, dtype=torch.float64)[None]
                rows.append((
                    float(geodesic_degrees(chosen[None], truth[None])),
                    float(geodesic_degrees(chosen[None], identity)),
                    float(geodesic_degrees(truth[None], identity)),
                    bool(margin > 0),
                ))
        scorer.train()
        error = np.array([r[0] for r in rows])
        turn = np.array([r[1] for r in rows])
        truth_turn = np.array([r[2] for r in rows])
        unstable = np.array([r[3] for r in rows], dtype=float)
        return {"mean": float(error.mean()), "median": float(np.median(error)),
                "acc": float((error <= args.threshold).mean()),
                "turn": float(turn.mean()),
                "turn_ratio": float(turn.mean() / truth_turn.mean()),
                "unstable": float(unstable.mean())}

    baseline_error = np.array([
        float(geodesic_degrees(r["model"].double()[None], r["truth"].double()[None]))
        for r in validation])
    print(f"\n  arm A baseline on this set: mean {baseline_error.mean():.2f}  "
          f"median {np.median(baseline_error):.2f}  "
          f"acc@{args.threshold:.0f} {(baseline_error<=args.threshold).mean():.0%}")
    print("  physics-only floor (no learning):")
    for weight in (1.0,):
        row = evaluate(weight, with_score=False)
        print(f"    lambda {weight}: mean {row['mean']:.2f}  median {row['median']:.2f}  "
              f"acc {row['acc']:.0%}  turn/GT {row['turn_ratio']:.3f}  "
              f"unstable {row['unstable']:.0%}", flush=True)

    print(f"\n  training {args.steps} steps", flush=True)
    history = []
    started = time.time()
    for step in range(1, args.steps + 1):
        picks = torch.randint(0, len(train), (args.batch,), generator=generator)
        features, candidates, heights_batch = [], [], []
        for index in picks:
            record = train[int(index)]
            negatives = grid[torch.randint(0, args.grid, (args.negatives,),
                                           generator=generator)]
            everything = torch.cat((record["truth"].double()[None], negatives))
            cloud = record["cloud"].double()
            local = seated_heights(cloud, everything,
                                   record["normal"].double()) / max(record["radius"], 1e-8)
            features.append(record["feature"])
            candidates.append(everything.float())
            heights_batch.append(local.float())
        logits = scorer(torch.stack(features), torch.stack(candidates),
                        torch.stack(heights_batch))
        loss = nn.functional.cross_entropy(
            logits, torch.zeros(args.batch, dtype=torch.long))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % 250 == 0 or step == args.steps:
            row = evaluate(1.0)
            history.append({"step": step, "loss": float(loss), **row})
            print(f"    step {step:>5}  loss {float(loss):6.3f}  "
                  f"mean {row['mean']:6.2f}  median {row['median']:6.2f}  "
                  f"acc {row['acc']:.0%}  turn/GT {row['turn_ratio']:.3f}  "
                  f"unstable {row['unstable']:.0%}  ({(time.time()-started)/60:.1f}m)",
                  flush=True)

    print(f"\n  lambda sweep at the final head")
    sweep = {}
    for weight in lambdas:
        row = evaluate(weight)
        sweep[str(weight)] = row
        print(f"    lambda {weight:>5}: mean {row['mean']:6.2f}  median {row['median']:6.2f}  "
              f"acc {row['acc']:.0%}  turn/GT {row['turn_ratio']:.3f}  "
              f"unstable {row['unstable']:.0%}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "args": vars(args),
        "baseline": {"mean": float(baseline_error.mean()),
                     "median": float(np.median(baseline_error)),
                     "acc": float((baseline_error <= args.threshold).mean())},
        "physics_only": evaluate(1.0, with_score=False),
        "history": history, "lambda_sweep": sweep,
    }, indent=2))
    torch.save({"model": scorer.state_dict(), "args": vars(args)},
               str(Path(args.out).with_suffix(".pt")))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
