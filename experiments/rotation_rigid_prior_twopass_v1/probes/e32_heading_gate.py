#!/usr/bin/env python3
"""E32 (T8 gate): can a heading term move the trunk at all?

WHY A GATE, AND WHY THIS ONE
T8 proposes training the trunk with a heading-aware objective. Two precedents say
spend nothing on it until a cheap test passes:

  * Stability as a loss term failed SIX ways. Every configuration learned a
    correction of 0.8-1.8 deg with ~58 deg available, converged within a few epochs
    and then stopped. The term was effectively inert.
  * E13 trained 112k steps and moved validation +0.47 deg, so trunk training on this
    dataset has not generalised before.

E3 gated the original architecture by overfitting a single episode: if a model cannot
fit a handful of examples, nothing about the full run is worth discussing. This is the
same move for the new objective.

WHY THIS IS NOT A PURE MICRO-OVERFIT, AFTER ALL
The plan called for an E3-style micro-overfit: can a trunk with a heading term fit
heading on a handful of episodes? Run as stated it is uninformative, and the smoke
run showed why -- on 2 episodes the BASELINE alone reaches 1.30 deg of heading error
in 20 steps. E3's own result (one episode to 1.86 deg) predicts exactly that: this
architecture memorises a handful of episodes whatever the objective, so every arm
passes and nothing is learned.

The question with content is transfer. T8's claim is that the trunk's REPRESENTATION
lacks heading, and a representation claim is only testable on data the model did not
fit. So this trains on a modest set and reports heading error on HELD-OUT episodes,
with the fit set reported alongside to show the arms are training at all.

THE QUESTION, STATED SO IT CAN FAIL
At matched steps, does a heading term lower HELD-OUT heading error below the baseline
objective? Three arms from one initialisation:

  control     the existing loss, unchanged
  residual    + lambda * (1 - cos(phi*)) on the final rotation        [NEW]
  auxiliary   + mu * cross-entropy over heading bins, read off the trunk's
              hidden state so gradients shape the REPRESENTATION      [NEW]

The control is what makes this readable. The architecture can already overfit a
single episode to 1.86 deg (E3), so with enough steps every arm will fit heading
eventually; what is being tested is whether the heading term does anything the
baseline objective was not already doing.

THE INERTNESS CHECK, AND WHY THE WEIGHTS ARE CALIBRATED NOT CHOSEN
A term can look alive in the loss and contribute nothing to the update. Measured at
the smoke run's hand-picked weights, the residual term's gradient was 0.002x the
baseline's -- 0.2%, which is inert, and is how the six stability-loss runs failed.
Hand-tuning a weight until something happens invites the opposite error, so both
weights are CALIBRATED at initialisation: scale each term so its gradient norm is a
set fraction of the baseline's (default 0.25). The fraction is the knob, it is
reported, and the resulting weight is recorded.

WHERE EPISODES LIVE, AFTER TWO FAILED ATTEMPTS
MPS uses unified memory, so the episode cache competes with system RAM. Caching 176
episodes on the device drove the machine into swap and stalled training in
uninterruptible IO wait at 3% CPU. Moving the cache to the CPU and transferring one
episode per step did NOT fix it -- a fresh allocation and free on every step churns
the MPS allocator, and the run stalled the same way.

What works is a working set small enough to stay resident: fewer episodes, cached on
the device, with no per-step transfer. That trades statistical power for a run that
actually progresses, and the holdout size is reported so the noise is visible.

GRADIENT CHECKPOINTING IS OFF HERE, DELIBERATELY
Trunk training usually argues for it -- E18's unfrozen flow arm OOMed without it. Not
here: the 1.19 GB resident footprint is dominated by the episode cache, which lives in
unified memory and counts toward RSS, not by activations. Turning checkpointing on
therefore bought no memory and cost recompute, taking a 5.3-minute 300-step stretch
past 15 minutes. Measured, reverted.

Held-out episodes are validation, never the sealed test, and nothing here is
model selection for a deployed artefact.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from ..losses import two_pass_physical_loss
from .e15_mixture_head import build, move, to_device
from .heading_objective import (
    HeadingAuxiliary, auxiliary_loss, heading_residual_loss, split_angles,
)

ARMS = ("control", "residual", "auxiliary")


def fit_metrics(model, batches, targets_cache, device):
    """Full, tilt and heading error on a cached set, in degrees."""
    was_training = model.training
    model.eval()
    totals = np.zeros(3)
    count = 0
    with torch.no_grad():
        for batch, targets in zip(batches, targets_cache):
            batch, targets = move(batch, device), move(targets, device)
            output = model(**model_inputs(batch))
            mask = targets.valid_rotation & batch["target_mask"].any(2)
            if not bool(mask.any()):
                continue
            full, tilt, heading = split_angles(output.rotation, targets.rotation)
            weight = mask.to(full.dtype)
            divisor = weight.sum().clamp_min(1)
            totals += np.array([
                float((full * weight).sum() / divisor),
                float((tilt * weight).sum() / divisor),
                float((heading * weight).sum() / divisor),
            ])
            count += 1
    if was_training:
        model.train()
    return totals / max(count, 1)


def gradient_split(model, auxiliary, batch, targets, arm, weight_residual,
                   weight_auxiliary):
    """Gradient norm of the baseline term and the heading term, separately.

    Both are taken through the same parameters at the same point, so the ratio
    says directly whether the new term reaches the weights at all.
    """
    parameters = [p for p in model.parameters() if p.requires_grad]
    output = model(**model_inputs(batch))
    mask = targets.valid_rotation & batch["target_mask"].any(2)
    base = two_pass_physical_loss(output, batch, targets).total
    base_grad = torch.autograd.grad(base, parameters, retain_graph=True,
                                    allow_unused=True)
    base_norm = math.sqrt(sum(float((g * g).sum()) for g in base_grad
                              if g is not None))
    if arm == "residual":
        extra = weight_residual * heading_residual_loss(
            output.rotation, targets.rotation, mask,
        )
    elif arm == "auxiliary":
        logits = auxiliary(output.physical_hidden, batch["input_mask"])
        extra = weight_auxiliary * auxiliary_loss(
            logits, targets.rotation, mask, auxiliary.bins,
        )
    else:
        return base_norm, 0.0
    extra_grad = torch.autograd.grad(extra, parameters, retain_graph=False,
                                     allow_unused=True)
    extra_norm = math.sqrt(sum(float((g * g).sum()) for g in extra_grad
                               if g is not None))
    return base_norm, extra_norm


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=50)
    parser.add_argument("--bins", type=int, default=36)
    parser.add_argument("--weight-residual", type=float, default=0.0,
                        help="0 means calibrate from --gradient-share")
    parser.add_argument("--weight-auxiliary", type=float, default=0.0,
                        help="0 means calibrate from --gradient-share")
    parser.add_argument("--gradient-share", type=float, default=0.25,
                        help="target gradient norm of the heading term, as a "
                             "fraction of the baseline term's, at initialisation")
    parser.add_argument("--cache-device", choices=("device", "cpu"),
                        default="device",
                        help="device: resident working set, no per-step transfer")
    parser.add_argument("--fit-eval", type=int, default=24,
                        help="fit episodes scored at each check; the fit numbers "
                             "are only there to show the arms are training, so "
                             "scoring all of them would cost more than training")
    parser.add_argument("--holdout", type=int, default=48,
                        help="held-out validation episodes; the transfer claim "
                             "rests on these, not on the fit set")
    parser.add_argument("--arms", default=",".join(ARMS))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)

    cache_device = (device if args.cache_device == "device"
                    else torch.device("cpu"))
    pool = dataset(args.dataset, manifest, "train", families=("rigid",),
                   seed=args.seed)
    stride = max(len(pool) // args.episodes, 1)
    batches, targets_cache = [], []
    for index in range(0, len(pool), stride):
        if len(batches) >= args.episodes:
            break
        batch = to_device(pool[index], device)
        batches.append(batch)
        targets_cache.append(targets_and_stages(batch)[0])
    holdout_pool = dataset(args.dataset, manifest, "validation",
                           families=("rigid",), seed=args.seed)
    stride = max(len(holdout_pool) // args.holdout, 1)
    holdout, holdout_targets = [], []
    for index in range(0, len(holdout_pool), stride):
        if len(holdout) >= args.holdout:
            break
        batch = to_device(holdout_pool[index], cache_device)
        holdout.append(batch)
        holdout_targets.append(targets_and_stages(batch)[0])
    print(f"  fitting {len(batches)} episodes, {args.steps} steps per arm, "
          f"{len(holdout)} held out\n", flush=True)


    def calibrate(model, auxiliary, arm) -> float:
        """Weight that puts this term's gradient at `gradient_share` of the base."""
        base, extra = gradient_split(
            model, auxiliary, move(batches[0], device),
            move(targets_cache[0], device), arm, 1.0, 1.0,
        )
        if extra <= 1e-12:
            return 0.0
        return args.gradient_share * base / extra

    report = {"probe": "e32_heading_gate", "episodes": len(batches),
              "steps": args.steps, "lr": args.lr, "bins": args.bins,
              "weight_residual": args.weight_residual,
              "weight_auxiliary": args.weight_auxiliary,
              "arms": {}, "sealed_test_used": False}

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        seed_all(args.seed)
        model = build(config, device, int(state.get("heads", 1)),
                      config.model.blocks, "kabsch")
        model.load_state_dict(state["model"], strict=True)
        model.gradient_checkpointing = False
        model.train()
        auxiliary = None
        parameters = list(model.parameters())
        if arm == "auxiliary":
            auxiliary = HeadingAuxiliary(config.model.hidden_dim,
                                         bins=args.bins).to(device)
            parameters += list(auxiliary.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=args.lr)

        weight_residual, weight_auxiliary = args.weight_residual, args.weight_auxiliary
        if arm == "residual" and weight_residual <= 0:
            weight_residual = calibrate(model, auxiliary, arm)
        if arm == "auxiliary" and weight_auxiliary <= 0:
            weight_auxiliary = calibrate(model, auxiliary, arm)
        if arm != "control":
            used = weight_residual if arm == "residual" else weight_auxiliary
            print(f"  {arm}: calibrated weight {used:.3f} "
                  f"(target gradient share {args.gradient_share})", flush=True)

        probe = batches[:args.fit_eval]
        probe_targets = targets_cache[:args.fit_eval]
        start = fit_metrics(model, probe, probe_targets, device)
        start_out = fit_metrics(model, holdout, holdout_targets, device)
        print(f"  {arm}: start  fit full {start[0]:6.2f} heading {start[2]:6.2f}"
              f"  |  held-out full {start_out[0]:6.2f} heading {start_out[2]:6.2f}",
              flush=True)
        curve = [{"step": 0, "full": start[0], "tilt": start[1],
                  "heading": start[2], "holdout_full": start_out[0],
                  "holdout_tilt": start_out[1], "holdout_heading": start_out[2]}]
        began = time.time()
        for step in range(1, args.steps + 1):
            index = (step - 1) % len(batches)
            batch = move(batches[index], device)
            targets = move(targets_cache[index], device)
            output = model(**model_inputs(batch))
            mask = targets.valid_rotation & batch["target_mask"].any(2)
            loss = two_pass_physical_loss(output, batch, targets).total
            if arm == "residual":
                loss = loss + weight_residual * heading_residual_loss(
                    output.rotation, targets.rotation, mask,
                )
            elif arm == "auxiliary":
                logits = auxiliary(output.physical_hidden, batch["input_mask"])
                loss = loss + weight_auxiliary * auxiliary_loss(
                    logits, targets.rotation, mask, args.bins,
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 100 == 0 and step % args.check_every != 0:
                print(f"    .. step {step} ({(time.time()-began)/60:.1f} min)",
                      flush=True)
            if step % args.check_every == 0 or step == args.steps:
                value = fit_metrics(model, probe, probe_targets, device)
                out = fit_metrics(model, holdout, holdout_targets, device)
                curve.append({"step": step, "full": value[0], "tilt": value[1],
                              "heading": value[2], "holdout_full": out[0],
                              "holdout_tilt": out[1], "holdout_heading": out[2]})
                print(f"    step {step:>4}  fit {value[0]:6.2f}/{value[2]:5.2f}"
                      f"  held-out {out[0]:6.2f}/{out[2]:5.2f}  "
                      f"({(time.time()-began)/60:.1f} min)", flush=True)

        # Keep each arm's trained trunk. The gate's verdict does not need it, but
        # the follow-up question does -- whether a FROZEN readout can now recover
        # heading, which is what separates "the representation changed" from "the
        # output was shaped". Retraining for that would cost another two hours.
        checkpoint_dir = Path(args.output).parent / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "heads": int(state.get("heads", 1)),
                    "arm": arm, "steps": args.steps,
                    "weight_residual": weight_residual,
                    "weight_auxiliary": weight_auxiliary,
                    "auxiliary": (auxiliary.state_dict()
                                  if auxiliary is not None else None)},
                   checkpoint_dir / f"t8_{arm}.pt")

        base_norm, extra_norm = gradient_split(
            model, auxiliary, move(batches[0], device),
            move(targets_cache[0], device), arm,
            weight_residual, weight_auxiliary,
        )
        report["arms"][arm] = {
            "curve": curve, "start": dict(zip(("full", "tilt", "heading"), start)),
            "final": curve[-1],
            "gradient_baseline": base_norm,
            "gradient_heading_term": extra_norm,
            "gradient_ratio": extra_norm / max(base_norm, 1e-12),
            "weight_residual": weight_residual,
            "weight_auxiliary": weight_auxiliary,
            "minutes": (time.time() - began) / 60.0,
        }
        print(f"    gradient: baseline {base_norm:.4f}, heading term "
              f"{extra_norm:.4f}  (ratio {extra_norm/max(base_norm,1e-12):.3f})\n",
              flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    done = report["arms"]
    print(f"  {'arm':<12} {'fit full':>9} {'fit head':>9} "
          f"{'HELD full':>10} {'HELD head':>10} {'grad ratio':>11}")
    print(f"  {'-'*12} {'-'*9} {'-'*9} {'-'*10} {'-'*10} {'-'*11}")
    for arm, row in done.items():
        f = row["final"]
        print(f"  {arm:<12} {f['full']:>8.2f}° {f['heading']:>8.2f}° "
              f"{f['holdout_full']:>9.2f}° {f['holdout_heading']:>9.2f}° "
              f"{row['gradient_ratio']:>11.3f}")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if "control" not in done:
        print("    no control arm; nothing to compare against.")
        return
    control = done["control"]["final"]["holdout_heading"]
    control_full = done["control"]["final"]["holdout_full"]
    best, gain = None, 0.0
    for arm in ("residual", "auxiliary"):
        if arm in done:
            value = control - done[arm]["final"]["holdout_heading"]
            if value > gain:
                best, gain = arm, value
    inert = all(done[a]["gradient_ratio"] < 0.01
                for a in ("residual", "auxiliary") if a in done)
    print(f"    control reaches held-out heading {control:.2f}° "
          f"(full {control_full:.2f}°)")
    if best:
        row = done[best]["final"]
        print(f"    best heading arm '{best}' reaches "
              f"{row['holdout_heading']:.2f}° ({gain:+.2f}°), "
              f"full {row['holdout_full']:.2f}°")
    if inert:
        print("\n    THE TERM IS INERT. Its gradient is negligible beside the")
        print("    baseline's, so it never reached the weights -- the same failure")
        print("    as the six stability-loss runs. Reweight it and re-gate before")
        print("    concluding anything about heading.")
    elif gain > 2.0:
        print("\n    GATE PASSED. The heading term lowers HELD-OUT heading error well")
        print("    beyond the baseline objective, so the representation claim has")
        print("    something in it and a full run is justified. That run still has to")
        print("    clear E13's warning that fitting here has not generalised before.")
    else:
        print(f"\n    GATE FAILED ({gain:+.2f}° held out). The term reaches the weights")
        print("    and trains, but no heading advantage transfers off the fit set.")
        print("    Asking the trunk to encode heading does not make heading")
        print("    predictable, so T8 closes -- cheaply, which is what a gate is for.")


if __name__ == "__main__":
    main()
