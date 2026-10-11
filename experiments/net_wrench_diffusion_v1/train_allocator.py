#!/usr/bin/env python3
import argparse
import json
import math
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.contact_conditioned_diffusion_v1.train_pose import geometry_minimum
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .allocator import PlaneWrenchAllocator, allocator_loss
from .core import make_net_targets


@torch.no_grad()
def evaluate(model, data, gravity, device, batch_size=16):
    totals = {key: 0.0 for key in (
        "com_rmse", "rotation", "invalid", "floating", "rest_speed", "rest_angular"
    )}
    count = 0
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        com, rotation, velocity, omega, *_ = model.rollout(
            batch["token"], batch["observed_com"], batch["observed_rotation"],
            batch["radius"], gravity, batch["physics_reference"],
            batch["physics_boundary_point"], batch["physics_boundary_normal"],
            batch["oracle_contact"],
        )
        valid = batch["valid"]
        com_error = torch.linalg.vector_norm(com - batch["com"], dim=-1) / batch["radius"][:, None]
        totals["com_rmse"] += float(torch.sqrt(
            (com_error.square() * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        ).sum())
        error = rotation_geodesic(rotation, batch["rotation"]) * 180 / math.pi
        totals["rotation"] += float(((error * valid).sum(-1) / valid.sum(-1).clamp_min(1)).sum())
        plane, minimum = geometry_minimum(com[:, None], rotation[:, None], batch)
        invalid = torch.relu(-minimum[:, 0]).amax(-1) > 0.01
        totals["invalid"] += float(invalid.sum())
        active = batch["oracle_contact"] & valid[..., None]
        floating = ((plane[:, 0] > 0.02) & active).sum((-1, -2)) / active.sum((-1, -2)).clamp_min(1)
        totals["floating"] += float(floating.sum())
        rest = batch["physics_rest"] & valid
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        angular = torch.linalg.vector_norm(omega, dim=-1) * 180 / math.pi
        totals["rest_speed"] += float(((speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)).sum())
        totals["rest_angular"] += float(((angular * rest).sum(-1) / rest.sum(-1).clamp_min(1)).sum())
        count += len(batch["token"])
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", default="runs/net_wrench_diffusion_v1/N5_allocator.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--check-every", type=int, default=500)
    args = parser.parse_args()
    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = make_net_targets(stack(payload["train"], True))
    validation, _ = make_net_targets(stack(payload["validation"], True), gravity)
    gravity = gravity.to(device)
    model = PlaneWrenchAllocator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(42)
    curve, started = [], time.time()
    running = {key: 0.0 for key in ("loss", "wrench", "com", "rotation", "contact_gap", "torque_correction")}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=generator)
        batch = {key: value[index].to(device) for key, value in train.items()}
        loss, values = allocator_loss(model, batch, gravity)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running["loss"] += float(loss.detach())
        for key, value in values.items():
            running[key] += float(value.detach())
        if step % args.check_every == 0:
            metrics = evaluate(model, validation, gravity, device)
            metrics.update({f"train_{key}": value / args.check_every for key, value in running.items()})
            metrics.update(step=step, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args)}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step}.pt"))
            output.write_text(json.dumps({
                "probe": "learned_plane_allocator_v1", "curve": curve,
                "final": curve[-1], "sealed_test_used": False,
            }, indent=2) + "\n")
            running = {key: 0.0 for key in running}
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
