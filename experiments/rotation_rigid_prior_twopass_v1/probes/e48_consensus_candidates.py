"""E48: how much of each candidate signal's gradient survives a minibatch?

Stage 2 put plausibility in the loss and returned a null. E36 proposed a reason:
the settled term's per-episode gradients had pairwise cosine -0.015 (49% of pairs
positive, a coin flip) against the main loss's +0.215, so the contributions were
said to cancel over a minibatch.

THIS PROBE RETRACTED THAT. Measured as gradient SURVIVAL -- the quantity that
actually decides whether a minibatch cancels -- the main loss scores 0.206, which
is 0.99x the random-direction baseline, and it trains perfectly well. Near-
orthogonal per-example gradients are the normal condition in deep learning, not a
pathology, so the consensus argument never had discriminating power. The pairwise
cosine is also too noisy to read at this sample size: the main loss measured
+0.060 in E36 and +0.002 here on the same checkpoint. The stage-2 null therefore
has no established mechanism, and a weight sweep of it is back on the table.

What the probe is still good for is ranking candidate signals by survival, which
is what the table below reports.

  main          the existing two-pass physical loss            the calibration
  settled       stage 2's unrolled settling penalty            the known null
  magnitude     match the TURN MAGNITUDE of the prediction to the truth, as a
                scalar per frame. E39 measured the trunk turning only 46.9% as
                far as the truth, so this attacks the under-rotation directly,
                and a scalar magnitude is comparable across episodes.
  face_up       pull the predicted resting pose's body-frame up vector onto the
                GT-nearest stable face. A 3-vector target with no unrolling.

Survival is ||mean gradient|| / mean ||gradient|| over per-episode gradients. The
main loss is the calibration, not zero: whatever it scores is what "trainable"
looks like here. The pairwise cosine is still reported, as a caveat rather than
as evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from ..losses import two_pass_physical_loss
from .e15_mixture_head import build, to_device
from .e37_rest_onset import rest_onset
from .e44_stable_modes import stable_support_faces, angle_between
from .settled_loss import magnitude_loss, settled_pose_loss, turn_surrogate


def face_up_loss(output, targets, batch, anchor, normal) -> torch.Tensor:
    """Pull the predicted resting pose onto the GT-nearest stable face.

    No unrolling: the target face is chosen once from the ground truth, and the
    loss is a cosine on the body-frame up vector, which is a directly comparable
    3-vector rather than a per-object rotation correction.
    """
    shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
    mask = batch["input_mask"][0].bool()
    cloud = shape[0][mask].double().detach().cpu().numpy()
    faces, _ = stable_support_faces(cloud, 10.0)
    if faces.shape[0] == 0:
        return torch.zeros((), dtype=output.rotation.dtype)
    normal_np = normal.double().cpu().numpy()
    up_truth = targets.rotation[0, anchor].double().cpu().numpy() @ normal_np
    best = int(angle_between(-faces, up_truth).argmin())
    target = torch.as_tensor(-faces[best], dtype=output.rotation.dtype,
                             device=output.rotation.device)
    predicted = output.rotation[0, anchor] @ normal.to(output.rotation.dtype)
    return 1.0 - F.cosine_similarity(predicted[None], target[None]).squeeze()


def flat(gradients, parameters):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(gradients, parameters)])


def pairwise(stack):
    unit = torch.stack([g / g.norm().clamp_min(1e-12) for g in stack])
    matrix = unit @ unit.T
    index = torch.triu_indices(len(stack), len(stack), offset=1)
    return matrix[index[0], index[1]].numpy()


def survival(stack):
    """||mean gradient|| / mean ||gradient||: what fraction of the per-episode
    magnitude survives averaging over a minibatch.

    This is the quantity that actually decides trainability, and unlike a
    pairwise cosine it is stable at small n. Reference points:
      1.0        every episode asks for the same thing
      1/sqrt(n)  independent random directions (pure cancellation)
      0.0        the episodes actively oppose each other
    Pairwise cosine in 1.3M dimensions is far too noisy at n~10 to read: the
    MAIN loss, which trains, measured +0.060 in E36 and -0.052 here on the same
    checkpoint, so the sign is not even stable.
    """
    mean = torch.stack(stack).mean(0)
    scale = torch.stack([g.norm() for g in stack]).mean()
    return float(mean.norm() / scale.clamp_min(1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint",
                        default="runs/stage12_v3/checkpoints/resume_K1_N4137_kabsch_geodesic.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--episodes", type=int, default=14)
    parser.add_argument("--settled-steps", type=int, default=120)
    parser.add_argument("--out", default="runs/plan_v3/e48_consensus.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    pool = dataset("new_datasets", load_manifest(args.manifest), "validation",
                   families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    print(f"  {len(parameters)} parameter tensors, {args.episodes} episodes\n", flush=True)

    collected = {"main": [], "settled": [], "magnitude": [], "face_up": []}
    stride = max(len(pool) // args.episodes, 1)
    for index in range(0, len(pool), stride):
        if len(collected["main"]) >= args.episodes:
            break
        batch = to_device(pool[index], device)
        targets, _ = targets_and_stages(batch)
        output = model(**model_inputs(batch))
        frames = targets.rotation.shape[1]
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        onset = rest_onset(targets.rotation[0].detach(), targets.com[0].detach(),
                           float(targets.radius[0]), valid, 1.0, 0.01)
        if onset >= frames - 1:
            continue
        boundaries = ({k: batch[k] for k in BOUNDARY_KEYS}
                      if all(k in batch for k in BOUNDARY_KEYS)
                      else floor_as_boundary(batch["floor_z"]))
        normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)[0, 0]

        terms = {
            "main": two_pass_physical_loss(output, batch, targets).total,
            "settled": settled_pose_loss(output, batch, targets,
                                         steps=args.settled_steps, softness=0.05),
            "magnitude": magnitude_loss(output, targets, valid),
            "face_up": face_up_loss(output, targets, batch, frames - 1, normal),
        }
        for name, value in terms.items():
            if not float(value):
                continue
            gradient = torch.autograd.grad(value, parameters, retain_graph=True,
                                           allow_unused=True)
            collected[name].append(flat(gradient, parameters).detach())
        print(f"    episode {len(collected['main'])}", flush=True)

    print(f"\n  GRADIENT SURVIVAL per signal: ||mean grad|| / mean ||grad||")
    print(f"  the MAIN loss is the calibration, not zero -- the cosine column is "
          f"too noisy at this n to read\n")
    print(f"  {'signal':<12}{'n':>4}{'survival':>10}{'random':>9}{'ratio':>8}"
          f"{'cosine':>9}{'norm':>10}")
    summary = {}
    for name, stack in collected.items():
        if len(stack) < 3:
            print(f"  {name:<12}{len(stack):>4}   too few episodes")
            continue
        cosine = pairwise(stack)
        norms = np.array([float(g.norm()) for g in stack])
        kept = survival(stack)
        chance = 1.0 / np.sqrt(len(stack))
        summary[name] = {"survival": kept, "random_baseline": float(chance),
                         "ratio": kept / chance,
                         "cosine_mean": float(cosine.mean()),
                         "grad_norm": float(norms.mean()), "episodes": len(stack)}
        print(f"  {name:<12}{len(stack):>4}{kept:10.3f}{chance:9.3f}"
              f"{kept / chance:8.2f}{cosine.mean():+9.3f}{norms.mean():10.3f}")

    print(f"\n  VERDICT -- survival vs the random-direction baseline")
    print(f"  the MAIN loss is the calibration: it demonstrably trains, so "
          f"whatever ratio it scores\n  is what 'trainable' looks like here.")
    base = summary.get("main", {}).get("ratio", float("nan"))
    for name, row in summary.items():
        marker = "  <- reference" if name == "main" else ""
        relative = row["ratio"] / base if base and name != "main" else None
        extra = f"  ({relative:.2f}x the main loss)" if relative else ""
        verdict = ""
        if name != "main":
            verdict = ("  TRAINABLE" if row["ratio"] >= 0.8 * base else
                       "  WEAKER THAN THE MAIN LOSS" if row["ratio"] >= 0.4 * base else
                       "  CANCELS -- near the random baseline")
        print(f"    {name:<12}survival {row['survival']:.3f}  "
              f"{row['ratio']:.2f}x chance{extra}{verdict}{marker}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
