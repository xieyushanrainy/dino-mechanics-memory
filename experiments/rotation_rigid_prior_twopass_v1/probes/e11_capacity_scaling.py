#!/usr/bin/env python3
"""E11: does the model run out of capacity, or fail to represent the function?

E10 established that there is no generalisation gap -- training error in eval
mode (47.9 deg) is no better than validation (44.6), and both sit ~30 deg above
the E8 floor. The model does not fit data it has already seen, so the constraint
is on the model side, not the data side.

E3 showed it fits ONE episode to 1.86 deg. It fits 1584 to 47.9. The failure is
somewhere between those scales, and *where* separates the two remaining causes:

  * error stays low through moderate N and then climbs -> the mapping is
    learnable and the model runs out of CAPACITY. Widening is the fix, and the
    curve sizes how much.
  * error degrades immediately from N=1 -> the model can memorise but cannot
    REPRESENT the general function. More parameters will not fix that; the
    architecture needs contact-aware structure.

Method: train from scratch on a fixed subset of N episodes and report the
training error **on those same N episodes, in eval mode**. This is deliberately
a fitting measurement, not a generalisation one -- validation error is reported
alongside only as context. Repeat across N and, optionally, across model widths,
which turns the same run into a capacity sweep.

Rigid episodes only. The sealed test is never loaded.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from ..model import RigidPriorTwoPassPhysicalModel
from .variant_losses import VARIANTS, variant_loss

DEG = 180.0 / torch.pi

# A long run will sometimes be killed, and losing 20 hours to a stray SIGTERM is
# unacceptable. The handler only raises a flag; the training loop notices it at
# the next checkpoint and shuts down after writing resumable state, so we never
# save a half-written file from inside a signal handler.
_INTERRUPTED = {"flag": False}


def _request_stop(signum, frame):  # noqa: ARG001
    _INTERRUPTED["flag"] = True
    print(f"\n  signal {signum} received - will save and stop at the next "
          f"checkpoint", flush=True)


signal.signal(signal.SIGINT, _request_stop)
signal.signal(signal.SIGTERM, _request_stop)


def atomic_save(obj, path: Path) -> None:
    """torch.save via a temp file + rename, so an interrupted write cannot
    leave a corrupt checkpoint behind."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def build(
    config: V5Config, device, hidden: int, blocks: int, visual_dim: int = 0,
    rotation_head: str = "kabsch", contact_tokens: bool = False,
):
    values = config.model
    return RigidPriorTwoPassPhysicalModel(
        visual_dim=visual_dim,
        hidden_dim=hidden,
        frames=values.frames,
        dropout=values.dropout,
        blocks=blocks,
        heads=values.heads,
        boundary_message_dim=values.boundary_message_dim,
        boundary_top_k=values.boundary_top_k,
        final_rotation_head=rotation_head,
        contact_tokens=contact_tokens,
    ).to(device)


def to_device(sample, device):
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def move(value, device):
    """Move a batch dict or a targets dataclass to `device`."""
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


@torch.no_grad()
def fitting_error(model, batches, targets_cache, device=None) -> tuple[float, float]:
    """Mean rotation error and predicted magnitude over a batch list, eval mode."""
    was_training = model.training
    model.eval()
    total, magnitude, count = 0.0, 0.0, 0
    for batch, targets in zip(batches, targets_cache):
        if device is not None:
            batch, targets = move(batch, device), move(targets, device)
        output = model(**model_inputs(batch))
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        eye = torch.eye(
            3, device=output.rotation.device, dtype=output.rotation.dtype,
        ).expand_as(output.rotation)
        total += float(
            (rotation_geodesic(output.rotation, targets.rotation) * DEG * valid
             ).sum() / divisor
        )
        magnitude += float(
            (rotation_geodesic(eye, output.rotation) * DEG * valid).sum() / divisor
        )
        count += 1
    if was_training:
        model.train()
    return total / max(count, 1), magnitude / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", default="1,10,50,200",
                        help="comma-separated N (episodes to fit)")
    parser.add_argument("--widths", default="128",
                        help="comma-separated hidden dims; add e.g. 256 for a "
                             "capacity sweep at fixed N")
    parser.add_argument("--blocks", type=int, default=4)
    # 0 keeps the trunk geometry-only (what every rotation experiment so far
    # used); 32 adds per-point DINO features. The point cloud already carries
    # shape, so what appearance uniquely adds is material -- which governs
    # restitution and friction, i.e. exactly the post-contact regime where E6
    # localised 75% of the error.
    parser.add_argument("--visual-dim", type=int, default=0)
    parser.add_argument(
        "--rotation-head", default="kabsch", choices=("kabsch", "direct9d"),
        help="final pose head; direct9d supervises unconstrained absolute "
             "matrices and detaches the SVD reconstruction path",
    )
    parser.add_argument(
        "--contact-tokens", default="off", choices=("on", "off"),
        help="add lever-arm, torque-proxy, and inertia contact features",
    )
    parser.add_argument("--max-steps", type=int, default=12000,
                        help="hard cap; a cell that hits it did NOT converge "
                             "and is flagged as such in the output")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--arm", default="baseline", choices=sorted(VARIANTS))
    parser.add_argument("--validation-episodes", type=int, default=32,
                        help="context only; 0 to skip")
    # Records fit error during training, not just at the end. Without this a
    # high final error is ambiguous between "out of capacity" and "not yet
    # converged" -- if the curve is still descending at the last checkpoint the
    # run was undertrained and the capacity reading is not safe.
    # Train to CONVERGENCE, not to a fixed budget. Matching epochs across
    # widths does not match convergence: at 4x the parameters and the same
    # learning rate the wider model is still descending when a fixed budget
    # ends, which makes a fixed-epoch width comparison meaningless. Each cell
    # now runs until its fit error stops improving, so the comparison is the
    # "best achievable fit at this capacity".
    parser.add_argument("--check-every", type=int, default=0,
                        help="steps between checkpoints; 0 = auto (~32 total)")
    parser.add_argument("--converge-patience", type=int, default=0,
                        help="0 = run the full budget (recommended: equal steps "
                             "across widths is what makes them comparable). A "
                             "positive value early-stops, which gives the two "
                             "widths unequal budgets -- only use it for a pilot.")
    parser.add_argument("--converge-tolerance", type=float, default=0.02,
                        help="relative improvement that counts as progress")
    parser.add_argument("--min-steps", type=int, default=750)
    # Without LR decay, "converged" can mean "stuck at this learning rate"
    # rather than "at its capacity limit" -- and the wider model is precisely
    # the one likely to need a smaller step size. A cell now halves its LR on
    # plateau and is only declared converged once the LR has bottomed out AND
    # it still is not improving.
    parser.add_argument("--lr-patience", type=int, default=2,
                        help="checkpoints without improvement before halving LR")
    parser.add_argument("--min-lr", type=float, default=3e-5)
    # Matched passes per episode. With a fixed step budget, larger N means each
    # episode is seen fewer times (8000 steps is 8000 passes at N=1 but 160 at
    # N=50), so a rising fit error confounds "ran out of capacity" with "had
    # less practice per example". Setting this makes steps = passes * N, so
    # every episode gets the same amount of training regardless of N, and the
    # N-axis becomes interpretable. 0 keeps the fixed budget, which is the right
    # choice when comparing WIDTHS at one N.
    parser.add_argument("--passes-per-episode", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="steps between saved model checkpoints; 0 = none")
    # Caching every episode on the GPU costs ~5.2 MB each: fine for tens of
    # episodes, but 8.2 GB for the full 1584, on top of ~4 GB of activations.
    # Holding them in host memory and transferring ~5 MB per step is far safer
    # and costs about a millisecond.
    parser.add_argument("--cache", default="auto",
                        choices=("auto", "cpu", "device"),
                        help="auto keeps <=256 episodes on device, more on cpu")
    parser.add_argument("--resume", default="auto", choices=("auto", "off"),
                        help="auto continues an interrupted cell from its "
                             "saved state; off always starts fresh")

    parser.add_argument("--gradient-checkpointing", default="auto",
                        choices=("auto", "on", "off"),
                        help="auto enables it for width > 128")
    # Default covers every N used here, so the convergence criterion and the
    # reported fit are the SAME quantity. A smaller value would let a cell
    # "converge" on a subset while still improving on the full set.
    parser.add_argument("--curve-episodes", type=int, default=0,
                        help="0 = all N, so the curve matches the reported fit")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    variant = VARIANTS[args.arm]
    sizes = [int(x) for x in args.sizes.split(",") if x]
    widths = [int(x) for x in args.widths.split(",") if x]

    # Index the pools without materialising them. Loading all 1584 training
    # episodes eagerly costs ~8 GB of RAM and several minutes, when at most
    # max(sizes) of them are ever used.
    train_pool = dataset(args.dataset, manifest, "train",
                         families=("rigid",), seed=args.seed)
    validation_pool = dataset(args.dataset, manifest, "validation",
                              families=("rigid",), seed=args.seed)
    print(f"  train pool {len(train_pool)}, validation pool "
          f"{len(validation_pool)} (loaded on demand)", flush=True)

    # A fixed, evenly spread subset so larger N samples the same distribution
    # rather than a different corner of it, and so the subset for a given N is
    # identical across widths.
    def subset(pool, count):
        total = len(pool)
        if count >= total:
            return [pool[i] for i in range(total)]
        stride = total / count
        return [pool[int(i * stride)] for i in range(count)]

    validation_batches, validation_targets = [], []
    if args.validation_episodes:
        for sample in subset(validation_pool, args.validation_episodes):
            batch = to_device(sample, device)
            validation_batches.append(batch)
            validation_targets.append(targets_and_stages(batch)[0])

    results = []
    output_path = Path(args.output)
    progress_path = output_path.with_name(output_path.stem + "_progress.json")
    # Always present: resume state is written here at every checkpoint whether
    # or not periodic model snapshots were requested.
    checkpoint_dir = output_path.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run_cell(width: int, size: int) -> dict:
        """One (width, N) configuration; returns its result row."""
        # Clamp first: callers pass a large sentinel to mean "the whole pool",
        # and every downstream quantity -- step count, passes per episode, the
        # cache-size estimate -- must use the real episode count, not the
        # sentinel.
        size = min(size, len(train_pool))
        cache_device = (
            device if args.cache == "device"
            else torch.device("cpu") if args.cache == "cpu"
            else (device if size <= 256 else torch.device("cpu"))
        )
        if cache_device != device:
            print(f"    caching {size} episodes in host memory "
                  f"(~{size * 5.2 / 1000:.1f} GB), moved per step", flush=True)
        batches, targets_cache, weights = [], [], []
        for sample in subset(train_pool, size):
            batch = to_device(sample, cache_device)
            targets, stages = targets_and_stages(batch)
            batches.append(batch)
            targets_cache.append(targets)
            weights.append(stages.weights[:, 1:].to(cache_device))

        steps = (
            min(args.passes_per_episode * size, args.max_steps)
            if args.passes_per_episode else args.max_steps
        )
        seed_all(args.seed)
        model = build(
            config, device, width, args.blocks, args.visual_dim,
            args.rotation_head, args.contact_tokens == "on",
        )
        checkpointing = (
            width > 128 if args.gradient_checkpointing == "auto"
            else args.gradient_checkpointing == "on"
        )
        model.gradient_checkpointing = checkpointing
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        model.train()
        curve = []
        # Aim for a fixed number of checkpoints whatever the budget, so the
        # evaluation overhead does not grow with the step count.
        interval = (
            args.check_every if args.check_every > 0 else max(250, steps // 32)
        )
        # 0 means all N, which keeps the curve and the reported fit the SAME
        # quantity -- otherwise best_fit_error would be measured on a subset
        # while fit_error is measured on everything.
        probe_count = (
            len(batches) if args.curve_episodes <= 0
            else min(len(batches), args.curve_episodes)
        )
        best_error, stale, stop_reason, executed = float("inf"), 0, "step_cap", 0
        learning_rate, reductions = args.lr, 0
        start_step = 0
        resume_path = (
            checkpoint_dir
            / f"resume_w{width}_N{size}_v{args.visual_dim}.pt"
        )
        state = None
        if args.resume == "auto" and resume_path.exists():
            try:
                state = torch.load(
                    resume_path, map_location=device, weights_only=False,
                )
            except Exception as error:  # truncated, half-written, wrong torch
                print(f"    unreadable resume state ({type(error).__name__}); "
                      f"starting this cell fresh", flush=True)
                state = None
        if state is not None:
            if (state.get("width") == width and state.get("episodes") == size
                    and state.get("architecture_contract") == model.contract_version):
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                start_step = int(state["step"])
                curve = state.get("curve", [])
                best_error = state.get("best_error", float("inf"))
                stale = int(state.get("stale", 0))
                reductions = int(state.get("lr_reductions", 0))
                learning_rate = float(state.get("lr", args.lr))
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                print(f"    resumed w{width} N{size} from step {start_step}",
                      flush=True)
            else:
                print(f"    ignoring incompatible resume state at {resume_path}",
                      flush=True)
        executed = start_step
        start = time.time()
        for step in range(start_step, steps):
            index = step % len(batches)
            batch = (
                batches[index] if cache_device == device
                else move(batches[index], device)
            )
            targets = (
                targets_cache[index] if cache_device == device
                else move(targets_cache[index], device)
            )
            frame_weights = (
                weights[index] if cache_device == device
                else weights[index].to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            total, _ = variant_loss(
                model(**model_inputs(batch)), batch, variant, targets,
                rotation_frame_weights=frame_weights,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            executed = step + 1
            if (step + 1) % interval == 0:
                error, _ = fitting_error(
                    model, batches[:probe_count], targets_cache[:probe_count],
                    None if cache_device == device else device,
                )
                # Validation at every checkpoint, not just at the end. For a
                # long run the question is whether fitting better IMPROVES
                # generalisation or is pure memorisation, and only the pair of
                # curves side by side answers that.
                held_out = (
                    fitting_error(model, validation_batches, validation_targets)[0]
                    if validation_batches else float("nan")
                )
                curve.append({
                    "step": step + 1,
                    "passes": (step + 1) / max(size, 1),
                    "fit_error_degrees": error,
                    "validation_error_degrees": held_out,
                    "lr": learning_rate,
                    "elapsed_minutes": (time.time() - start) / 60.0,
                })
                print(f"    step {step + 1:>7} "
                      f"({(step + 1) / max(size, 1):>6.1f} passes)  "
                      f"fit {error:>6.2f}  val {held_out:>6.2f}  "
                      f"lr {learning_rate:.1e}", flush=True)
                # Persist progress now. Previously the results file was written
                # only after a cell finished, so a 20 hour cell produced nothing
                # readable until it ended.
                if progress_path is not None:
                    atomic_write_text(progress_path, json.dumps({
                        "probe": "e11_capacity_scaling",
                        "status": "in_progress",
                        "width": width, "episodes": size,
                        "steps_done": step + 1, "steps_planned": steps,
                        "curve": curve,
                    }, indent=2) + "\n")
                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1, "width": width, "episodes": size,
                    "curve": curve, "best_error": best_error, "stale": stale,
                    "lr": learning_rate, "lr_reductions": reductions,
                    "architecture_contract": model.contract_version,
                }, resume_path)
                if _INTERRUPTED["flag"]:
                    stop_reason = "interrupted"
                    print(f"    stopped at step {step + 1}; rerun the same "
                          f"command to resume", flush=True)
                    break
                if (args.checkpoint_every
                        and (step + 1) % args.checkpoint_every == 0):
                    atomic_save({
                        "model": model.state_dict(),
                        "step": step + 1, "width": width, "episodes": size,
                        "fit_error_degrees": error,
                        "validation_error_degrees": held_out,
                        "architecture_contract": model.contract_version,
                    }, checkpoint_dir / f"w{width}_N{size}_step{step + 1}.pt")
                if error < best_error * (1.0 - args.converge_tolerance):
                    best_error, stale = error, 0
                else:
                    stale += 1
                    if stale >= args.lr_patience and learning_rate > args.min_lr:
                        learning_rate = max(learning_rate * 0.5, args.min_lr)
                        for group in optimizer.param_groups:
                            group["lr"] = learning_rate
                        reductions += 1
                        stale = 0
                    elif (args.converge_patience
                          and stale >= args.converge_patience
                          and step + 1 >= args.min_steps):
                        stop_reason = "early_stopped"
                        break

        fit_error, fit_magnitude = fitting_error(
            model, batches, targets_cache,
            None if cache_device == device else device,
        )
        eye_error = 0.0
        for batch, targets in zip(batches, targets_cache):
            # Cached tensors may live on the host; compare on their own device.
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            eye = torch.eye(
                3, device=targets.rotation.device, dtype=targets.rotation.dtype,
            ).expand_as(targets.rotation)
            eye_error += float(
                (rotation_geodesic(eye, targets.rotation) * DEG * valid).sum()
                / valid.sum().clamp_min(1)
            )
        eye_error /= len(batches)
        validation_error = (
            fitting_error(model, validation_batches, validation_targets)[0]
            if validation_batches else float("nan")
        )
        row = {
            "width": width,
            "blocks": args.blocks,
            "visual_dim": args.visual_dim,
            "rotation_head": args.rotation_head,
            "contact_tokens": args.contact_tokens == "on",
            "parameters": parameters,
            "episodes": size,
            "steps": executed,
            "passes_per_episode": executed / max(size, 1),
            "epochs_equivalent": executed / max(size, 1),
            "stop_reason": stop_reason,
            "final_lr": learning_rate,
            "lr_reductions": reductions,
            "undertrained": stop_reason == "step_cap",
            "fit_error_degrees": fit_error,
            "best_fit_error_degrees": (
                min((c["fit_error_degrees"] for c in curve), default=fit_error)
            ),
            "fit_predicted_magnitude": fit_magnitude,
            "identity_error_degrees": eye_error,
            "validation_error_degrees": validation_error,
            "gradient_checkpointing": checkpointing,
            "seconds": time.time() - start,
            "curve": curve,
            "curve_episodes": probe_count,
            # Fractional improvement over the last quarter of training. Near
            # zero means converged, so the final error is a capacity
            # reading; still falling means undertrained and it is not.
            "still_improving": (
                (curve[-2]["fit_error_degrees"] - curve[-1]["fit_error_degrees"])
                / max(curve[-2]["fit_error_degrees"], 1e-6)
                if len(curve) >= 2 else None
            ),
        }
        if stop_reason == "interrupted":
            raise KeyboardInterrupt(f"interrupted at step {executed}")
        flag = f"  lr halved {reductions}x"
        if stop_reason == "early_stopped":
            flag += "  EARLY STOPPED - unequal budget"
        print(f"  width {width:>4} N {size:>4}  {executed:>5} steps "
              f"({row['epochs_equivalent']:.0f} ep)  fit {fit_error:>6.2f}  "
              f"identity {eye_error:>6.2f}  val {validation_error:>6.2f}  "
              f"({row['seconds']:.0f}s){flag}", flush=True)

        resume_path.unlink(missing_ok=True)
        return row

    for width in widths:
        for size in sizes:
            try:
                results.append(run_cell(width, size))
            except KeyboardInterrupt:
                print("\n  sweep interrupted; progress saved. Rerun the same "
                      "command to resume.", flush=True)
                break
            except torch.OutOfMemoryError as error:
                # Record and continue: one oversized configuration must not
                # cost the rest of a multi-hour sweep, and the cells that did
                # fit stay interpretable on their own.
                print(f"  width {width:>4} N {size:>4}  OUT OF MEMORY - skipped",
                      flush=True)
                results.append({
                    "width": width, "blocks": args.blocks, "episodes": size,
                    "failed": "out_of_memory", "detail": str(error)[:200],
                })
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()
                atomic_write_text(Path(args.output), json.dumps(
                    {"probe": "e11_capacity_scaling", "arm": args.arm,
                     "seed": args.seed, "lr": args.lr,
                     "sealed_test_used": False, "results": results}, indent=2,
                ) + "\n")

    print(f"\n{'width':>6} {'params':>10} {'N':>5} {'ep':>5} {'fit':>8} "
          f"{'identity':>9} {'gain':>7} {'val':>8}")
    print("-" * 68)
    for row in results:
        if row.get("failed"):
            print(f"{row['width']:>6} {'-':>10} {row['episodes']:>5} "
                  f"{'-':>5} {'OUT OF MEMORY':>34}")
            continue
        gain = row["identity_error_degrees"] - row["fit_error_degrees"]
        mark = " *" if row["undertrained"] else ""
        print(f"{row['width']:>6} {row['parameters']:>10} {row['episodes']:>5} "
              f"{row['epochs_equivalent']:>5.0f} {row['fit_error_degrees']:>8.2f} "
              f"{row['identity_error_degrees']:>9.2f} {gain:>7.2f} "
              f"{row['validation_error_degrees']:>8.2f}{mark}")
    for row in results:
        if row.get("curve"):
            marks = " ".join(
                f"{c['fit_error_degrees']:.1f}" for c in row["curve"]
            )
            print(f"  width {row['width']} N {row['episodes']} curve: {marks}")
    if any(r.get("undertrained") for r in results):
        print("\n* step cap bound at this N: fewer passes than the others, so its")
        print("  fit error is pessimistic. Raise --max-steps before concluding.")
    print("\nread the FIT column against N at fixed width:")
    print("  low through moderate N, then climbing -> capacity limit; widen it")
    print("  degrading immediately from N=1        -> representation limit;")
    print("                                           more parameters will not help")
    print("compare widths at the same N to size the capacity fix directly.")


if __name__ == "__main__":
    main()
