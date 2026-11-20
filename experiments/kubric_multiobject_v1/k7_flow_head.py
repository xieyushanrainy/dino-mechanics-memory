#!/usr/bin/env python3
"""K7: does a generative (flow-matching) head beat the discrete mixture on Kubric?

WHAT K6 LICENSED, AND WHAT IT DID NOT
K6 showed Kubric's rotation multimodality is real and conditioned: best-of-8 reached
41.57 deg against a matched-spread null of 56.59 deg, a margin of +15.01 that GREW
with K. So a conditional generative model has something to condition on. What K6 did
not show is that any particular generative model exploits it better than the discrete
mixture already does.

E18 asked exactly this on our data and the answer was no: flow matching reached
min-of-8 33.03 deg against the mixture's 30.34. The mixture won. Kubric differs in the
ways that should favour a generative model -- 4x the trajectories, 9x the objects,
exact quaternion targets, far more rotation per object -- so the comparison is worth
re-running rather than assuming it transfers.

THE BAR, SET BEFORE THE RUN
  mixture best-of-8      41.57 deg   <- beat this and the generative head wins
  matched-spread null    56.59 deg   <- fail this and the samples are scatter
  single head committed  69.39 deg   <- fail this and nothing was learned

THE ANCHOR, AND WHY IT IS THE TRUNK'S OWN PREDICTION
The flow predicts a residual on a prior. E18 measured the obvious physical prior and
found it worthless: extrapolating observed spin scored 73.30 deg against 73.88 for
predicting no rotation at all -- once the object bounces, constant angular velocity is
no better than nothing. Anchoring there forces the flow to undo 73 deg before it can
add anything.

Anchoring on the trunk's own point prediction gives the standard decomposition
instead: the point model supplies the centre, the flow models the spread around it. A
zero-output flow reproduces the trunk exactly, and any learning improves on it. This is
not circular -- the anchor IS the collapsed conditional mean, and the distribution the
flow learns is precisely what that mean was collapsing.

THE TRUNK IS FROZEN
It is K6's trained K=1 Kubric model, so the flow is compared against the mixture on
identical features. Training it jointly would confound "the generative head helps" with
"more trunk training helps", and K6's own K=1 curve shows the trunk had converged.

Sealed test is not involved: Kubric has no such split, and the holdout is by asset.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.rotation_rigid_prior_twopass_v1.probes.flow_head import (
    FlowMatchingPoseHead, decode, encode_target,
)
from experiments.rotation_rigid_prior_twopass_v1.probes.mixture_head import (
    project_to_so3,
)

from .history_model import build_history_model
from .k5_budget_and_dino import collate, exact_rotation, model_feed
from .kubric_data import KubricObjects

DEG = 180.0 / math.pi


def conditioning(trunk, batch):
    """Per-frame features plus the two anchors the flow predicts residuals on."""
    output = trunk(**model_feed(batch, 0))
    mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
    pooled = (output.physical_hidden * mask).sum(2) / mask.sum(2).clamp_min(1)
    return pooled, output.com, output.rotation


def targets_of(batch):
    """Centre-of-mass and rotation ground truth, from the simulator."""
    return batch["target"].mean(2), exact_rotation(batch)


@torch.no_grad()
def fit_token_statistics(head, trunk, batches, device):
    """Freeze per-channel standardisation over the training set.

    E18 lost a run to this: the COM channels had standard deviation 10.27 against
    the rotation channels' 0.53, so an unnormalised flow spent its capacity on
    translation and never modelled rotation at all. The statistics are computed
    once and registered as buffers, never updated during training, so the
    normalisation cannot drift with the model.
    """
    tokens = []
    for batch in batches:
        _, ballistic, prior = conditioning(trunk, batch)
        com, rotation = targets_of(batch)
        _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        tokens.append(encode_target(com, rotation, ballistic, radius, prior))
    stacked = torch.cat(tokens, 0).reshape(-1, head.token_mean.numel())
    head.token_mean.copy_(stacked.mean(0))
    head.token_scale.copy_(stacked.std(0).clamp_min(1e-3))
    return head.token_mean.tolist(), head.token_scale.tolist()


@torch.no_grad()
def evaluate(head, trunk, batches, samples: int, steps: int, generator):
    """Min-of-N and the sample mean, in degrees, plus the spread between samples."""
    head.eval()
    best = committed = spread = 0.0
    count = 0
    for batch in batches:
        features, ballistic, prior = conditioning(trunk, batch)
        _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        token = head.sample(features, samples=samples, steps=steps,
                            generator=generator)
        _, rotation = decode(token, ballistic, radius, prior)   # [B,N,T,3,3]
        _, truth = targets_of(batch)
        valid = batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        error = rotation_geodesic(rotation, truth[:, None]) * DEG   # [B,N,T]
        best += float(error.min(1).values.mul(valid).sum() / divisor)
        # The committed answer a generative model would ship: the chordal mean of
        # its samples. Reported because that, not min-of-N, is what a deployed
        # system returns.
        # project_to_so3 is the project's own orthonormalisation; on MPS its SVD
        # falls back to CPU, which is why this is not simply torch.linalg.svd here.
        projected = project_to_so3(rotation.mean(1))
        committed += float(
            (rotation_geodesic(projected, truth) * DEG * valid).sum() / divisor
        )
        pair = rotation_geodesic(rotation[:, :, None], rotation[:, None, :]) * DEG
        off = ~torch.eye(samples, dtype=torch.bool, device=pair.device)
        spread += float(
            (pair.permute(0, 3, 1, 2)[:, :, off] * valid[..., None]).sum()
            / divisor / max(samples * (samples - 1), 1)
        )
        count += 1
    head.train()
    n = max(count, 1)
    return {"best_of_n": best / n, "committed": committed / n, "spread": spread / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk", required=True,
                        help="K6's trained K=1 Kubric checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument("--predict-from", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=6400)
    parser.add_argument("--check-every", type=int, default=800)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--solver-steps", type=int, default=16)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    seed_all(args.seed)

    train_pool = KubricObjects(args.root, "train", observed_frames=2,
                               predict_from=args.predict_from,
                               limit=args.episodes)
    validation_pool = KubricObjects(args.root, "validation", observed_frames=2,
                                    predict_from=args.predict_from,
                                    limit=args.validation_episodes)
    train = [collate(train_pool[i], device) for i in range(len(train_pool))]
    validation = [collate(validation_pool[i], device)
                  for i in range(len(validation_pool))]
    print(f"  {len(train)} train / {len(validation)} validation objects",
          flush=True)

    trunk = build_history_model(config, device, 0, 0, frames=args.horizon)
    state = torch.load(args.trunk, map_location=device, weights_only=False)
    # strict: E18 lost a run to a trunk pose head that silently failed to load,
    # leaving the flow anchored on an untrained prediction.
    trunk.load_state_dict(state["model"], strict=True)
    trunk.gradient_checkpointing = False
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)

    head = FlowMatchingPoseHead(
        condition_dim=config.model.hidden_dim, width=args.width,
        blocks=args.blocks, frames=args.horizon,
    ).to(device)
    mean, scale = fit_token_statistics(head, trunk, train, device)
    print(f"  token scale per channel: "
          f"com {scale[0]:.3f}/{scale[1]:.3f}/{scale[2]:.3f}  "
          f"rot {min(scale[3:]):.3f}-{max(scale[3:]):.3f}", flush=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    parameters = sum(p.numel() for p in head.parameters())
    print(f"  flow head {parameters:,} params, {args.max_steps} steps\n",
          flush=True)

    curve, start = [], time.time()
    head.train()
    for step in range(args.max_steps):
        batch = train[step % len(train)]
        with torch.no_grad():
            features, ballistic, prior = conditioning(trunk, batch)
            _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            com, rotation = targets_of(batch)
            target = head.normalise(
                encode_target(com, rotation, ballistic, radius, prior)
            )
        noise = torch.randn(target.shape, device=target.device,
                            dtype=target.dtype, generator=generator)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        view = t[:, None, None]
        # Rectified flow: the path from noise to data is a straight line, and the
        # velocity field along it is constant, so the target is just (data - noise).
        noisy = (1 - view) * noise + view * target
        velocity = head.velocity(noisy, t, features)
        loss = (velocity - (target - noise)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % args.check_every == 0:
            value = evaluate(head, trunk, validation, args.samples,
                             args.solver_steps, generator)
            value.update(step=step + 1, loss=float(loss),
                         elapsed_minutes=(time.time() - start) / 60.0)
            curve.append(value)
            print(f"    step {step+1:>5}  min-of-{args.samples} "
                  f"{value['best_of_n']:6.2f}°  committed "
                  f"{value['committed']:6.2f}°  spread {value['spread']:5.1f}°  "
                  f"loss {float(loss):.4f}  [{value['elapsed_minutes']:5.1f}m]",
                  flush=True)

    final = evaluate(head, trunk, validation, args.samples, args.solver_steps,
                     generator)
    report = {"probe": "k7_flow_head", "seed": args.seed,
              "width": args.width, "blocks": args.blocks,
              "steps": args.max_steps, "samples": args.samples,
              "solver_steps": args.solver_steps, "parameters": parameters,
              "final": final, "curve": curve,
              "reference": {"mixture_best_of_8": 41.57,
                            "matched_spread_null": 56.59,
                            "single_head_committed": 69.39},
              "elapsed_minutes": (time.time() - start) / 60.0,
              "sealed_test_used": False}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    reference = report["reference"]
    print(f"\n  {'method':<34} {'best/min-of-8':>14} {'committed':>11}")
    print(f"  {'-'*34} {'-'*14} {'-'*11}")
    print(f"  {'single head (K6 K=1)':<34} {reference['single_head_committed']:>13.2f}° "
          f"{reference['single_head_committed']:>10.2f}°")
    print(f"  {'matched-spread null':<34} {reference['matched_spread_null']:>13.2f}° "
          f"{'—':>11}")
    print(f"  {'discrete mixture K=8 (K6)':<34} {reference['mixture_best_of_8']:>13.2f}° "
          f"{70.52:>10.2f}°")
    print(f"  {'flow matching  [NEW]':<34} {final['best_of_n']:>13.2f}° "
          f"{final['committed']:>10.2f}°")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if final["spread"] < 1.0:
        print("    SAMPLES COLLAPSED (spread < 1°). The flow is emitting one answer,")
        print("    so min-of-N is meaningless. Check the token statistics and the")
        print("    noise schedule before reading anything else.")
    elif final["best_of_n"] > reference["matched_spread_null"]:
        print(f"    FAILS THE NULL ({final['best_of_n']:.2f}° vs "
              f"{reference['matched_spread_null']:.2f}°). The samples are no better")
        print("    than random scatter at matched spread -- the head is not using the")
        print("    conditioning K6 showed is there.")
    elif final["best_of_n"] < reference["mixture_best_of_8"]:
        print(f"    THE GENERATIVE HEAD WINS: {final['best_of_n']:.2f}° against the")
        print(f"    mixture's {reference['mixture_best_of_8']:.2f}°. Unlike E18 on our")
        print("    data, flow matching exploits Kubric's multimodality better than K")
        print("    discrete heads. Diffusion is worth building out properly.")
    else:
        print(f"    THE MIXTURE STILL WINS ({reference['mixture_best_of_8']:.2f}° vs "
              f"{final['best_of_n']:.2f}°),")
        print("    as it did in E18 on our data. The samples clear the null, so the")
        print("    head is learning something real -- it just does not beat K discrete")
        print("    heads. Prefer the mixture, which is far cheaper to sample.")


if __name__ == "__main__":
    main()
