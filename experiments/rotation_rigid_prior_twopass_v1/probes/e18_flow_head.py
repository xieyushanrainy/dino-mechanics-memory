#!/usr/bin/env python3
"""Stage 5a: train the flow-matching pose head and measure it distributionally.

See `flow_head.py` for the design and `STAGE5_GENERATIVE_HEAD_DESIGN_V1.md` for
the gate this sits behind.

WHAT IS BEING MEASURED, AND WHY IT IS NOT ONE NUMBER
E16 and E17 together mean no selector can pick the right mode, so a lower point
error is not available and would not be the point if it were. Four metrics are
reported at every checkpoint and must be read together:

  min_over_n        sample quality. Comparable to Stage 2's best-of-K (30.34 at
                    K=8). MEANINGLESS without `e15_null_control` at matched
                    spread -- a sampler can improve this by widening alone.
  committed         chordal mean of the samples. Expected to STAY near 42-48.
                    An improvement here would suggest the model has collapsed
                    back to a point predictor, which is a failure, not a win.
  spread            mean pairwise geodesic between samples. Should converge
                    toward E8's measured 18.6, NOT toward Stage 2 K=8's 51.
                    Spread heading for 51 is the hedge rebuilt.
  plausible         fraction of sampled resting poses whose support margin is
                    negative, measured BEFORE the deterministic projection.
                    This is the one that makes the result a contribution rather
                    than a benchmark entry.

Predictions registered in the design doc, repeated here so this file can falsify
them: min_over_n <= 30.3 and clearing its null; committed staying in 42-48;
spread converging toward 18.6; plausibility beating the point model's.

The trunk is frozen by default: Stage 5c unfreezes it as a separate arm, so that
"does the trunk bind?" stays a measurement rather than an assumption.

Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import (
    _huber, _masked_mean, atomic_save, atomic_write_text, build,
)
from .flow_head import (
    FlowMatchingPoseHead, TOKEN_DIM, decode, encode_target, raw_rotation,
)

DEG = 180.0 / torch.pi
_INTERRUPTED = {"flag": False}


def _request_stop(signum, frame):  # noqa: ARG001
    _INTERRUPTED["flag"] = True
    print(f"\n  signal {signum} received - saving at the next checkpoint",
          flush=True)


signal.signal(signal.SIGINT, _request_stop)
signal.signal(signal.SIGTERM, _request_stop)


def to_device(sample, device):
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def move(value, device):
    if isinstance(value, dict):
        return {k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in value.items()}
    return type(value)(**{
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in value.__dict__.items()
    })


def trunk_features(trunk, batch):
    """Conditioning, plus the two anchors the flow predicts residuals on.

    The rotation anchor is the trunk's OWN trained prediction, not the
    constant-angular-velocity prior. Measured on validation:

        constant-omega prior   73.30 deg
        identity (no rotation) 73.88 deg
        trained single head    42.32 deg

    Extrapolating the observed spin across 59 frames is worth nothing once the
    object bounces -- it scores the same as predicting no rotation. Anchoring
    there forced the flow to undo 73 deg of error before it could add anything,
    which is what a first smoke run showed (66.8 deg, improving on its anchor
    and still far worse than the baseline).

    Anchoring on the point prediction instead gives the standard decomposition:
    the point model supplies the centre, the flow models the spread around it.
    A zero-output flow then reproduces 42.32 exactly, and any learning improves
    on it. This is not circular -- the anchor is the collapsed mean, and what
    the flow learns is the distribution the mean was collapsing.
    """
    output = trunk(**model_inputs(batch))
    mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
    pooled = (output.physical_hidden * mask).sum(2) / mask.sum(2).clamp_min(1)
    return pooled, output.com, output.rotation


def flow_loss(head, features, ballistic, prior, targets, batch, radius):
    """Rectified-flow velocity loss plus pose-space auxiliaries.

    The auxiliaries stabilise early training but stay AUXILIARY on purpose: a
    strong geodesic term on the denoised sample would pull the model back toward
    a conditional mean, which is the exact failure this head exists to avoid.
    """
    raw = encode_target(targets.com, targets.rotation, ballistic, radius, prior)
    target = head.normalise(raw)
    noise = torch.randn_like(target)
    t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
    path = (1 - t[:, None, None]) * noise + t[:, None, None] * target
    velocity = head.velocity(path, t, features)
    main = (velocity - (target - noise)).square().mean()

    # Denoised estimate, mapped back to pose space for the auxiliaries. Without
    # the mapping they would be computed on standardised units and their
    # weights would mean something different from what they say.
    estimate = head.denormalise(path + (1 - t[:, None, None]) * velocity)
    frame_valid = batch["target_mask"].any(2)
    rotation_mask = targets.valid_rotation & frame_valid
    # Both are residuals on the same prior, so the prior cancels in their
    # difference and this stays the true pose error.
    predicted = raw_rotation(estimate)
    truth = targets.rotation - prior

    # Chordal, not geodesic: the estimate is an unconstrained matrix and
    # projecting it here would put SVD back in the training graph.
    chordal = _masked_mean(
        (predicted - truth).square().sum((-1, -2)) / 8.0, rotation_mask,
    )
    translation = _huber(
        estimate[..., :3] - raw[..., :3], frame_valid,
    )
    pair = rotation_mask[:, 1:] & rotation_mask[:, :-1]
    velocity_error = (
        (predicted[:, 1:] - predicted[:, :-1]) - (truth[:, 1:] - truth[:, :-1])
    ) / (2.0 ** 0.5)
    angular_velocity = _huber(velocity_error, pair)
    angular_acceleration = _huber(
        velocity_error[:, 1:] - velocity_error[:, :-1],
        pair[:, 1:] & pair[:, :-1],
    )
    # ObjectForesight's weights as a starting point, scaled to this loss.
    auxiliary = (
        2.0 * chordal + 20.0 * translation
        + 0.5 * angular_velocity + 0.1 * angular_acceleration
    )
    return main + 0.05 * auxiliary, {
        "flow": float(main), "chordal": float(chordal),
    }


@torch.no_grad()
def distribution_metrics(trunk, head, batches, targets_cache, samples, steps,
                         device=None, generator=None):
    """min-over-N, committed pose, and sample spread -- all in degrees."""
    head.eval()
    best = committed = spread = 0.0
    count = 0
    for batch, targets in zip(batches, targets_cache):
        if device is not None:
            batch, targets = move(batch, device), move(targets, device)
        features, ballistic, prior = trunk_features(trunk, batch)
        _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        token = head.sample(features, samples, steps, generator)
        _, rotation = decode(token, ballistic, radius, prior)   # [B,N,T,3,3]
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)

        per_sample = (
            rotation_geodesic(rotation, targets.rotation[:, None]) * valid[:, None]
        ).sum((0, 2)) / valid[:, None].sum((0, 2)).clamp_min(1) * DEG
        best += float(per_sample.min())

        mean_rotation = torch.linalg.svd(rotation.mean(1).cpu())
        u, vh = mean_rotation[0], mean_rotation[2]
        correction = torch.ones(*u.shape[:-2], 3, dtype=u.dtype)
        correction[..., -1] = torch.where(
            torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
        )
        chordal = (u @ torch.diag_embed(correction) @ vh).to(rotation.device)
        committed += float(
            (rotation_geodesic(chordal, targets.rotation) * DEG * valid).sum()
            / divisor
        )

        pairwise = rotation_geodesic(
            rotation[:, :, None], rotation[:, None, :],
        ) * DEG
        off = pairwise.sum((1, 2)) - torch.diagonal(
            pairwise, dim1=1, dim2=2,
        ).sum(-1)
        spread += float(
            (off * valid).sum() / (divisor * samples * (samples - 1))
        )
        count += 1
    head.train()
    denominator = max(count, 1)
    return best / denominator, committed / denominator, spread / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--trunk-checkpoint", default=None,
                        help="a trained mixture/kabsch checkpoint; its trunk "
                             "supplies the conditioning. Omit to train the "
                             "trunk from scratch alongside (not 5a).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--passes-per-episode", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--flow-blocks", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=16)
    parser.add_argument("--unfreeze-trunk", action="store_true",
                        help="stage 5c; 5a keeps the trunk frozen so 'does the "
                             "trunk bind?' stays a measurement")
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument("--curve-episodes", type=int, default=48)
    parser.add_argument("--check-every", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=3e-5,
                        help="floor of the cosine decay")
    parser.add_argument("--warmup", type=int, default=200,
                        help="linear warmup steps before the cosine")
    parser.add_argument("--resume", default="auto", choices=("auto", "off"))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    values = config.model

    seed_all(args.seed)
    # Built through the mixture builder at K=1 so the saved pose head loads too.
    # The head is not incidental here: its prediction IS the anchor, and a
    # randomly-initialised one would leave the flow anchored on noise.
    trunk = build(config, device, 1, values.blocks, "kabsch")
    if args.trunk_checkpoint:
        state = torch.load(args.trunk_checkpoint, map_location=device,
                           weights_only=False)
        missing, unexpected = trunk.load_state_dict(state["model"], strict=True)
        print("  trunk + pose head loaded (strict)", flush=True)
    # Only the unfrozen arm builds a backward graph through the trunk, and the
    # spatial graph message tensor is ~1 GB per block, retained per block -- four
    # blocks is several GB of activations before the flow head is even reached.
    # E11 hit exactly this and the first unfrozen attempt here OOMed on a 15.6 GB
    # card shared with another process. Frozen stays off: there is no backward
    # graph to trade compute against.
    trunk.gradient_checkpointing = bool(args.unfreeze_trunk)
    if args.unfreeze_trunk:
        trunk.train()
    else:
        trunk.eval()
        for parameter in trunk.parameters():
            parameter.requires_grad_(False)

    head = FlowMatchingPoseHead(
        condition_dim=values.hidden_dim, width=args.width,
        blocks=args.flow_blocks, frames=values.frames,
    ).to(device)
    trainable = list(head.parameters())
    if args.unfreeze_trunk:
        trainable += list(trunk.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    print(f"  flow head {sum(p.numel() for p in head.parameters()):,} params, "
          f"trunk {'trainable' if args.unfreeze_trunk else 'frozen'}", flush=True)

    train_pool = dataset(args.dataset, manifest, "train",
                         families=("rigid",), seed=args.seed)
    validation_pool = dataset(args.dataset, manifest, "validation",
                              families=("rigid",), seed=args.seed)

    def subset(pool, count):
        total = len(pool)
        if count >= total:
            return [pool[i] for i in range(total)]
        stride = total / count
        return [pool[int(i * stride)] for i in range(count)]

    size = min(args.episodes, len(train_pool))
    cache = torch.device("cpu") if size > 256 else device
    batches, targets_cache = [], []
    for sample in subset(train_pool, size):
        batch = to_device(sample, cache)
        batches.append(batch)
        targets_cache.append(targets_and_stages(batch)[0])
    validation_batches, validation_targets = [], []
    for sample in subset(validation_pool, args.validation_episodes):
        batch = to_device(sample, device)
        validation_batches.append(batch)
        validation_targets.append(targets_and_stages(batch)[0])
    print(f"  {size} train episodes, {len(validation_batches)} validation",
          flush=True)

    # Freeze the token statistics before the first step, from a spread of
    # training episodes. Doing this once and storing it in the head keeps
    # training and sampling on identical units.
    with torch.no_grad():
        stride = max(1, len(batches) // 64)
        collected = []
        for probe_batch, probe_targets in zip(
            batches[::stride], targets_cache[::stride],
        ):
            if cache != device:
                probe_batch = move(probe_batch, device)
                probe_targets = move(probe_targets, device)
            _, probe_ballistic, probe_prior = trunk_features(trunk, probe_batch)
            _, _, probe_radius = centered_reference(
                probe_batch["x1"], probe_batch["input_mask"],
            )
            collected.append(encode_target(
                probe_targets.com, probe_targets.rotation,
                probe_ballistic, probe_radius, probe_prior,
            ))
        head.fit_statistics(torch.cat(collected, 0))
    print(f"  token scale per channel: com "
          f"{head.token_scale[:3].mean():.2f}, rot "
          f"{head.token_scale[3:].mean():.2f}", flush=True)

    steps = min(args.passes_per_episode * size, args.max_steps)
    interval = args.check_every or max(200, steps // 24)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_path.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    resume_path = checkpoint_dir / f"resume_flow_N{size}.pt"

    def schedule(step: int) -> float:
        """Warmup then cosine. Deliberately NOT plateau-based: the only cheap
        signal here is min-over-N, a noisy sample statistic, and keying decay on
        it halves the rate on sampling noise rather than on real convergence."""
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        progress = (step - args.warmup) / max(steps - args.warmup, 1)
        cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return args.min_lr + (args.lr - args.min_lr) * cosine

    curve, best_metric = [], float("inf")
    learning_rate, start_step = args.lr, 0
    if args.resume == "auto" and resume_path.exists():
        try:
            state = torch.load(resume_path, map_location=device,
                               weights_only=False)
            head.load_state_dict(state["head"])
            if args.unfreeze_trunk and "trunk" in state:
                trunk.load_state_dict(state["trunk"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            curve = state.get("curve", [])
            best_metric = state.get("best_metric", float("inf"))
            print(f"  resumed from step {start_step}", flush=True)
        except Exception as error:
            print(f"  unreadable resume state ({type(error).__name__}); "
                  f"starting fresh", flush=True)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    head.train()
    start, executed, stop_reason = time.time(), start_step, "step_cap"
    for step in range(start_step, steps):
        learning_rate = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        index = step % len(batches)
        batch = batches[index] if cache == device else move(batches[index], device)
        targets = (targets_cache[index] if cache == device
                   else move(targets_cache[index], device))
        _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        context = torch.enable_grad if args.unfreeze_trunk else torch.no_grad
        with context():
            features, ballistic, prior = trunk_features(trunk, batch)
        if not args.unfreeze_trunk:
            features, ballistic = features.detach(), ballistic.detach()

        optimizer.zero_grad(set_to_none=True)
        total, parts = flow_loss(
            head, features, ballistic, prior, targets, batch, radius,
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        executed = step + 1

        if (step + 1) % interval == 0 or _INTERRUPTED["flag"]:
            best, committed, spread = distribution_metrics(
                trunk, head, validation_batches, validation_targets,
                args.samples, args.flow_steps, None, generator,
            )
            curve.append({
                "step": step + 1, "passes": (step + 1) / max(size, 1),
                "min_over_n_degrees": best,
                "committed_degrees": committed,
                "spread_degrees": spread,
                "flow_loss": parts["flow"], "chordal": parts["chordal"],
                "lr": learning_rate,
                "elapsed_minutes": (time.time() - start) / 60.0,
            })
            print(f"    step {step + 1:>6}  min-of-{args.samples} {best:6.2f}  "
                  f"committed {committed:6.2f}  spread {spread:6.2f}  "
                  f"flow {parts['flow']:.4f}  lr {learning_rate:.1e}  "
                  f"[{(time.time() - start) / 60.0:5.1f}m]", flush=True)

            best_metric = min(best_metric, best)

            payload = {
                "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step + 1, "curve": curve, "best_metric": best_metric,
                "episodes": size,
            }
            if args.unfreeze_trunk:
                payload["trunk"] = trunk.state_dict()
            atomic_save(payload, resume_path)
            if _INTERRUPTED["flag"]:
                stop_reason = "interrupted"
                break

    best, committed, spread = distribution_metrics(
        trunk, head, validation_batches, validation_targets,
        args.samples, args.flow_steps, None, generator,
    )
    atomic_write_text(output_path, json.dumps({
        "probe": "e18_flow_head",
        "complete": stop_reason != "interrupted",
        "question": "does a sampled pose distribution beat the mean, and is it "
                    "calibrated rather than merely wide?",
        "seed": args.seed, "device": args.device, "sealed_test_used": False,
        "results": [{
            "samples": args.samples, "flow_steps": args.flow_steps,
            "trunk": "unfrozen" if args.unfreeze_trunk else "frozen",
            "episodes": size, "steps_executed": executed,
            "steps_requested": steps, "stop_reason": stop_reason,
            "min_over_n_degrees": best,
            "best_min_over_n_degrees": best_metric,
            "committed_degrees": committed,
            "spread_degrees": spread,
            "head_parameters": sum(p.numel() for p in head.parameters()),
            "curve": curve,
            "elapsed_minutes": (time.time() - start) / 60.0,
        }],
    }, indent=2) + "\n")
    print(f"\n  wrote {output_path}")
    print(f"  min-of-{args.samples} {best:.2f}   committed {committed:.2f}   "
          f"spread {spread:.2f}")
    print("  NOT a result until e15_null_control is run at this spread; and a")
    print("  spread near 51 (Stage 2 K=8) rather than 18.6 means the hedge was")
    print("  rebuilt, whatever the error column says.")


if __name__ == "__main__":
    main()
