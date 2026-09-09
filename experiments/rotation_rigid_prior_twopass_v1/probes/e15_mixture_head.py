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
from .mixture_head import MixtureKabschRotation, chordal_mean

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


def build(config: V5Config, device, heads: int, blocks: int):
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
    model.final_kabsch = MixtureKabschRotation(
        values.hidden_dim, values.hidden_dim, heads=heads,
    )
    return model.to(device)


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


def winner_take_all(model, output, batch, targets, frame_weights, epsilon):
    """Relaxed WTA: full loss for the best head, epsilon for the rest.

    The winner is chosen without gradient -- selection is a discrete decision,
    and backpropagating through it would just be a soft-min by another name.
    """
    stack = model.final_kabsch.stack
    heads = stack.shape[1]
    if stack.shape[0] != 1:
        raise ValueError(
            "winner-take-all here assumes one episode per step (the E11 "
            f"protocol); got batch {stack.shape[0]}. Per-sample winners would "
            "need the loss to stop reducing over the batch."
        )
    if heads == 1:
        result = two_pass_physical_loss(
            output, batch, targets, rotation_frame_weights=frame_weights,
        )
        return result.total, result

    with torch.no_grad():
        winner = int(per_head_error(stack, targets, batch).argmin())

    share = epsilon / (heads - 1)
    total, winning = None, None
    for index in range(heads):
        weight = (1.0 - epsilon) if index == winner else share
        result = two_pass_physical_loss(
            replace(output, rotation=stack[:, index]),
            batch, targets, rotation_frame_weights=frame_weights,
        )
        total = weight * result.total if total is None else total + weight * result.total
        if index == winner:
            winning = result
    return total, winning


@torch.no_grad()
def mixture_metrics(model, batches, targets_cache, device=None):
    """Committed-pose error, best-of-K error, and spread across heads (degrees).

    The spread is the guard against a silent collapse: without it, a flat
    best-of-K is ambiguous between "the hypothesis is wrong" and "the heads
    never separated, so nothing was tested".
    """
    was_training = model.training
    model.eval()
    committed = best = spread = 0.0
    count = 0
    for batch, targets in zip(batches, targets_cache):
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
        errors = per_head_error(stack, targets, batch) * DEG
        best += float(errors.min())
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
    return (
        committed / denominator, best / denominator, spread / denominator,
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
                        choices=("auto", "cpu", "device"))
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
        model = build(config, device, heads, args.blocks)
        model.gradient_checkpointing = args.gradient_checkpointing == "on"
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        model.train()

        interval = args.check_every or max(200, steps // 24)
        curve, best_committed, stale = [], float("inf"), 0
        learning_rate, reductions, start_step = args.lr, 0, 0
        resume_path = checkpoint_dir / f"resume_K{heads}_N{size}.pt"
        state = None
        if args.resume == "auto" and resume_path.exists():
            try:
                state = torch.load(resume_path, map_location=device,
                                   weights_only=False)
            except Exception as error:
                print(f"    unreadable resume state ({type(error).__name__}); "
                      f"starting fresh", flush=True)
                state = None
        if state is not None and state.get("heads") == heads \
                and state.get("episodes") == size:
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
            index = step % len(batches)
            batch = (batches[index] if cache_device == device
                     else move(batches[index], device))
            targets = (targets_cache[index] if cache_device == device
                       else move(targets_cache[index], device))
            frame_weights = (weights[index] if cache_device == device
                             else weights[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            total, _ = winner_take_all(
                model, model(**model_inputs(batch)), batch, targets,
                frame_weights, args.epsilon,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            executed = step + 1

            if (step + 1) % interval == 0 or _INTERRUPTED["flag"]:
                fit, fit_best, fit_spread = mixture_metrics(
                    model, batches[:probe], targets_cache[:probe],
                    None if cache_device == device else device,
                )
                held, held_best, held_spread = mixture_metrics(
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
                    "lr": learning_rate,
                    "elapsed_minutes": (time.time() - start) / 60.0,
                })
                print(f"    step {step + 1:>6}  fit {fit:6.2f}  "
                      f"val {held:6.2f}  val-best {held_best:6.2f}  "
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
                    "curve": curve, "best_committed": best_committed,
                    "stale": stale, "lr_reductions": reductions,
                    "lr": learning_rate,
                }, resume_path)
                if _INTERRUPTED["flag"]:
                    stop_reason = "interrupted"
                    break

        fit, fit_best, fit_spread = mixture_metrics(
            model, batches[:probe], targets_cache[:probe],
            None if cache_device == device else device,
        )
        held, held_best, held_spread = mixture_metrics(
            model, validation_batches, validation_targets,
        )
        return {
            "heads": heads,
            "curve_episodes": probe,
            "episodes": size,
            "parameters": parameters,
            "steps_requested": steps,
            "steps_executed": executed,
            "passes_per_episode": executed / max(size, 1),
            "stop_reason": stop_reason,
            "epsilon": args.epsilon,
            "fit_error_degrees": fit,
            "fit_min_error_degrees": fit_best,
            "validation_error_degrees": held,
            "validation_min_error_degrees": held_best,
            "mode_spread_degrees": held_spread,
            "fit_mode_spread_degrees": fit_spread,
            "curve": curve,
            "elapsed_minutes": (time.time() - start) / 60.0,
        }

    for heads in head_counts:
        results.append(run_cell(heads))
        atomic_write_text(output_path, json.dumps({
            "probe": "e15_mixture_head",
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
