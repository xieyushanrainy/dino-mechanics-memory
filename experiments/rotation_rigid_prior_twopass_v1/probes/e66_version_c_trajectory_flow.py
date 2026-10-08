"""VERSION C of step 3: flow matching over whole TRAJECTORIES, not endpoints.

Hypothesis: the path problem and the distribution problem are one problem, and
sampling a complete motion solves both at once.

WHY THIS IS THE ONLY VERSION THAT CAN FIX THE PATH. Every correction this project
has tried substitutes an ENDPOINT and then has to invent a way to get there. The
stable-face readout's measurement is the clearest statement of the cost: the
correction is **83 deg of rotation where the true trajectory contains about 20** over
the same frames, which renders as a pause, a 15.9 deg/frame lurch and a freeze. A
trajectory sampler never substitutes anything -- each sample is a full motion drawn
from a model trained on real motions, so temporal coherence is a property of the
construction rather than something eased in afterwards.

And `e59` says why a sampler is the right object for the uncertainty too: the initial
spin axis predicts the rotation axis to 14.1 deg at frame 5 and only 57.5 by frame
15, with 22 deg of turning in between. That interval is the first bounce. Free flight
is nearly deterministic and contact is not, so the correct output is one trajectory
drawn from a distribution that is tight early and wide late -- which a per-frame
point predictor cannot represent at all.

THE ROTATION WRINKLE, which is not optional. Rotations live on SO(3) and the midpoint
of two rotation MATRICES is not a rotation, so the interpolation happens in the Lie
algebra: `log_map` to rotation vectors, interpolate and learn there, `axis_angle_
rotation` back. Both maps already exist in this repo. `log_map` is ill-conditioned
near 180 deg and has a degenerate-axis fallback; e57 measured that at 0% of episodes,
so it is a real caveat with no observed instances.

THE LOSS is conditional flow matching, which is a plain MSE on a velocity field:

    w1 = log_map(true rotations)            [T,3]
    w0 ~ N(0, sigma^2)                      noise, same shape
    tau ~ U(0,1)
    loss = || v(tau*w1 + (1-tau)*w0, tau, condition) - (w1 - w0) ||^2

The averaging happens over DIRECTIONS at each point in space, not over answers --
which is exactly why a sampler does not collapse to the conditional mean the way a
regressor does. 3.5 is the average of die faces and is not a die face; a sample from
a learned die is always a face.

A COST NOTE, measured rather than assumed. The field trains at **1.4 ms/step** on
CPU, so the training loop is seconds and the whole version is dominated by
`prepare()` -- one trunk forward per episode, cached. That makes the training budget
nearly free, which is why the step default is 150000 rather than the 12000 a
first version used: 12000 steps over 800 episodes is 15 passes, which is not enough
to fit a distribution and would have been read as "flow matching does not work".

RESUMABLE anyway, because an interrupted prepare is expensive even if the training is
not. `--resume auto` picks up field weights,
optimiser state, step count and the RNG state (which matters: training draws noise,
so without it a resumed run is a different experiment). The prepared trajectories
are cached separately since they cost a trunk forward per episode. Checkpoints are
written atomically every `--save-every` steps, so a kill mid-write cannot leave a
truncated file. A resume is refused if the field width, frame count or condition
dimension differ from the saved state, rather than silently continuing a different
experiment under the same name.

RISK, stated plainly: this is the largest build of the three and the only one whose
machinery is new rather than reused. The honest expectation is that its committed
pose is WORSE than a point predictor's -- sampling is penalised by error-to-truth,
which is the whole argument of the retrospective -- and that its value shows up in
e63's motion-plausibility and NLL columns instead. Judge it there.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from . import e63_prediction_io as io
from .e15_mixture_head import build, to_device
from .e51_magnitude_ceiling import log_map

DEG = 180.0 / math.pi


class VelocityField(nn.Module):
    """v(w_tau, tau, condition) -> the direction from noise toward data.

    Per-frame MLP with a frame-index embedding and a shared episode condition. A
    per-frame field rather than a sequence model is a deliberate simplification:
    the interpolation path is linear in the Lie algebra, so the field does not need
    to see the whole trajectory to point the right way -- and it keeps this version
    inside one lab session. If the version shows promise, a temporal model is the
    obvious upgrade.
    """

    def __init__(self, condition_dim: int, frames: int, hidden: int = 256):
        super().__init__()
        self.frame = nn.Embedding(frames, 32)
        self.body = nn.Sequential(
            nn.LayerNorm(3 + 1 + 32 + condition_dim),
            nn.Linear(3 + 1 + 32 + condition_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, w, tau, condition):
        frames = w.shape[0]
        index = torch.arange(frames, device=w.device)
        features = torch.cat((
            w,
            tau.expand(frames, 1),
            self.frame(index),
            condition[None].expand(frames, -1),
        ), -1)
        return self.body(features)


def sample(field, condition, frames, steps: int, sigma: float, generator):
    """Integrate the field from noise to data with uniform Euler steps."""
    w = torch.randn(frames, 3, generator=generator) * sigma
    for index in range(steps):
        tau = torch.tensor([index / steps], dtype=w.dtype)
        w = w + field(w, tau, condition) / steps
    return w


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk-checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--episodes", type=int, default=0,
                        help="0 = the complete train split (4137). The prepared "
                             "rows are tiny (~2.4 KB each, so ~10 MB for the whole "
                             "pool) and cached, so there is no reason to use less "
                             "-- the one-off cost is the trunk forwards, ~1.7 h.")
    parser.add_argument("--max-steps", type=int, default=150000,
                        help="the field trains at ~1.4 ms/step (measured, CPU), so "
                             "12000 steps was 17 seconds and 15 passes over 800 "
                             "episodes -- far too few for a generative model. "
                             "150000 is ~3.5 min and ~190 passes. The cost of this "
                             "version is the one-off prepare, not the training")
    parser.add_argument("--check-every", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--sigma", type=float, default=0.5,
                        help="noise scale in the Lie algebra; 0.5 rad ~ 29 deg, "
                             "the order of this dataset's rotations")
    parser.add_argument("--integration-steps", type=int, default=32)
    parser.add_argument("--samples", type=int, default=5,
                        help="hypotheses drawn per validation episode. Unlike a "
                             "fixed-K mixture this is an inference-time choice")
    parser.add_argument("--out", default="runs/plan_v3/step3_c_predictions.npz")
    parser.add_argument("--resume", default="auto", choices=("auto", "off"))
    parser.add_argument("--state", default="runs/plan_v3/step3_c_state.pt",
                        help="resume checkpoint: field weights, optimiser, step "
                             "and RNG state. Written atomically every "
                             "--save-every steps")
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--cache", default="runs/plan_v3/step3_c_cache.pt",
                        help="prepared trajectories and trunk conditions. These "
                             "cost a forward pass per episode, so a resume must "
                             "not redo them")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
    seed_all(42)
    trunk = build(config, device, 1, config.model.blocks, "kabsch")
    trunk.load_state_dict(torch.load(args.trunk_checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)

    train_pool = dataset("new_datasets", manifest, "train",
                         families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)

    def prepare(pool, limit):
        rows = []
        count = min(limit, len(pool)) if limit else len(pool)
        stride = len(pool) / count
        for index in range(count):
            sample_data = pool[int(index * stride)]
            batch = to_device(sample_data, device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if int(valid.sum()) < 4:
                continue
            with torch.no_grad():
                output = trunk(**model_inputs(batch))
            axis, angle, degenerate = log_map(targets.rotation[0])
            rows.append({
                "w": (axis * angle[..., None]).float().cpu(),
                "condition": output.physical_hidden[0][
                    :, batch["input_mask"][0].bool()].mean((0, 1)).float().cpu(),
                "com": output.com[0].float().cpu(),
                "valid": valid.cpu(),
                "degenerate": int(degenerate.sum()),
                "uid": sample_data["uid"], "rollout": sample_data["episode_id"],
                "environment": sample_data["environment"],
            })
            if len(rows) % 25 == 0:
                print(f"    prepared {len(rows)}/{count}", flush=True)
        return rows

    cache = Path(args.cache)
    if cache.exists():
        print(f"  reusing prepared data from {cache}", flush=True)
        blob = torch.load(cache, map_location="cpu", weights_only=False)
        train_rows, eval_rows = blob["train"], blob["eval"]
    else:
        train_rows = prepare(train_pool, args.episodes)
        eval_rows = prepare(validation_pool, 0)
        io.save_state(cache, {"train": train_rows, "eval": eval_rows,
                              "episodes": args.episodes})
        print(f"  cached prepared data to {cache}", flush=True)
    degenerate = sum(r["degenerate"] for r in train_rows)
    print(f"  {len(train_rows)} train, {len(eval_rows)} validation episodes")
    print(f"  frames with a degenerate log_map axis: {degenerate} "
          f"(e57 measured 0%; a large number here would invalidate the "
          f"Lie-algebra representation)\n")

    frames = train_rows[0]["w"].shape[0]
    condition_dim = train_rows[0]["condition"].shape[0]
    field = VelocityField(condition_dim, frames, args.hidden)
    optimizer = torch.optim.AdamW(field.parameters(), lr=args.lr)
    print(f"  velocity field: {sum(p.numel() for p in field.parameters()):,} "
          f"parameters, {frames} frames\n", flush=True)

    generator = torch.Generator().manual_seed(42)
    start_step, running = 0, 0.0
    if args.resume == "auto":
        state = io.load_state(args.state)
        # A resume is only valid if the thing being resumed is the same thing:
        # a different field width or episode count would silently continue a
        # different experiment under the same name.
        compatible = (state is not None
                      and state.get("condition_dim") == condition_dim
                      and state.get("frames") == frames
                      and state.get("hidden") == args.hidden)
        if state is not None and not compatible:
            print(f"  ignoring incompatible resume state "
                  f"(hidden/frames/condition differ)", flush=True)
        elif compatible:
            field.load_state_dict(state["field"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            running = float(state.get("running", 0.0))
            generator.set_state(state["generator"])
            print(f"  RESUMED from step {start_step} of {args.max_steps}",
                  flush=True)

    def checkpoint(step):
        io.save_state(args.state, {
            "field": field.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "running": running,
            "generator": generator.get_state(),
            "condition_dim": condition_dim, "frames": frames,
            "hidden": args.hidden,
        })

    field.train()
    for step in range(start_step, args.max_steps):
        row = train_rows[step % len(train_rows)]
        w1 = row["w"]
        w0 = torch.randn(w1.shape, generator=generator) * args.sigma
        tau = torch.rand(1, generator=generator)
        w_tau = tau * w1 + (1 - tau) * w0
        target = w1 - w0
        prediction = field(w_tau, tau, row["condition"])
        weight = row["valid"][:, None].float()
        loss = (((prediction - target) ** 2) * weight).sum() / weight.sum().clamp_min(1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        optimizer.step()
        running += float(loss)
        if (step + 1) % args.check_every == 0:
            print(f"    step {step + 1:>6}  flow loss "
                  f"{running / args.check_every:8.4f}", flush=True)
            running = 0.0
        if (step + 1) % args.save_every == 0:
            checkpoint(step + 1)

    checkpoint(args.max_steps)

    field.eval()
    records = []
    with torch.no_grad():
        for position, row in enumerate(eval_rows):
            drawn = []
            for _ in range(args.samples):
                w = sample(field, row["condition"], frames,
                           args.integration_steps, args.sigma, generator)
                drawn.append(axis_angle_rotation(w))
            hypotheses = torch.stack(drawn)
            # The committed pose is the FIRST sample, not a mean of samples.
            # Averaging samples from a multimodal distribution lands between the
            # modes, which is the collapse this version exists to avoid -- k7 did
            # exactly that and it is why its committed pose matched a single head's.
            records.append({
                "uid": row["uid"], "rollout": row["rollout"],
                "environment": row["environment"],
                "rotation": hypotheses[0], "hypotheses": hypotheses,
                "com": row["com"], "valid": row["valid"],
            })
            if (position + 1) % 50 == 0:
                print(f"    sampled {position + 1}/{len(eval_rows)}", flush=True)

    io.save(args.out, records, {
        "version": "C_trajectory_flow",
        "hypothesis": "sampling whole trajectories fixes the path and the "
                      "distribution together",
        "addresses": ["the path / 83 deg injection", "distributional output"],
        "does_not_address": ["committed error, which sampling is penalised on"],
        "samples": args.samples, "integration_steps": args.integration_steps,
        "sigma": args.sigma, "train_episodes": len(train_rows),
        "steps": args.max_steps, "degenerate_frames": degenerate,
        "committed_is": "the first sample, never a mean of samples",
    })


if __name__ == "__main__":
    main()
