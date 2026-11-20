"""VERSION A of step 3: the hull faces as a PRIOR, with tilt predicted not snapped.

Hypothesis: resting-pose plausibility is a property of the OUTPUT SPACE, and the
stable-face readout failed only because it was applied as a correction to a finished
prediction. Make the face set the support of a learned distribution instead.

WHAT IS DIFFERENT FROM THE SHELVED READOUT, and it is one thing. That readout snapped
the pose EXACTLY onto a hull support face, and the measurements say a real resting
pose does not sit there: it is **8.82 deg off** its nearest face on average. Scored
with `frame_margin` and carrying the model's own centre of mass, the oracle face then
measures **47.9% unstable against ground truth's 7.9%** -- an orientation pinned to a
face while the centre of mass comes from elsewhere is not what a settled object looks
like. So this predicts BOTH the face and the tilt off it, and the tilt target is the
truth's own, which centres near 8.82 rather than at zero.

WHAT IT DOES NOT ADDRESS. The path. This still produces an ENDPOINT, so the 83 deg of
injected rotation that the readout showed over ~20 deg of real motion is not fixed
here -- only version C addresses that. e63 scores the motion anyway, and a `spike`
rate near the readout's is the expected outcome, not a surprise.

Trains a head on the FROZEN trunk, so it is cheap and the trunk is not a confound.
Writes e63's shared artifact.

DEVICE NOTES, both learned the hard way, and each on a DIFFERENT accelerator.

`--device` selects where the TRUNK runs during the harvest, which is the only
expensive part. Harvested tensors are stored on the CPU and the head trains there:
it is 51k parameters over cached features and takes seconds, so there is nothing to
gain from the device and two ways to get hurt by it.

  1. A device feature concatenated with a numpy-built CPU candidate. Ran fine on a
     CPU-only box, crashed on CUDA at the first `torch.cat`.
  2. `.double()` on a device tensor. Fine on CUDA, which supports float64, and a
     hard error on MPS, which does not -- so every cast now happens AFTER the move
     to CPU: `.cpu().double()`, never `.double().cpu()`.

Neither accelerator catches both, and a CPU smoke test catches neither. Any change
to this file's tensor plumbing wants a run on a real device before it is trusted.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from . import e63_prediction_io as io
from .e15_mixture_head import build, to_device
from .e44_stable_modes import angle_between, stable_support_faces

DEG = 180.0 / math.pi
MAX_FACES = 24


class FaceTiltHead(nn.Module):
    """Score each candidate face, and predict how far off it the body rests.

    The face head is masked-softmax over a variable number of candidates (median
    10 per object), which is E45's shape. The tilt head is separate and shared:
    the tilt distribution is a property of settling in general, not of a
    particular face, and giving it its own output keeps the 8.82 deg prior from
    being diluted across candidates.
    """

    def __init__(self, feature_dim: int, candidate_dim: int, hidden: int = 128):
        super().__init__()
        self.face = nn.Sequential(
            nn.LayerNorm(feature_dim + candidate_dim),
            nn.Linear(feature_dim + candidate_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.tilt = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),      # mean and log-sigma, in degrees
        )

    def forward(self, feature, candidate, mask):
        spread = feature[:, None].expand(-1, candidate.shape[1], -1)
        logits = self.face(torch.cat((spread, candidate), -1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        tilt = self.tilt(feature)
        return logits, tilt[:, 0], tilt[:, 1]


def episode_candidates(batch, output, normal, tolerance: float):
    """The exact stable-face set, plus per-candidate features, plus the GT target."""
    shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
    mask = batch["input_mask"][0].bool()
    cloud = shape[0][mask].cpu().double().numpy()
    faces, margins = stable_support_faces(cloud, tolerance)
    if faces.shape[0] == 0:
        return None
    faces, margins = faces[:MAX_FACES], margins[:MAX_FACES]
    up_faces = -faces
    normal_np = normal.cpu().double().numpy()

    points = cloud / max(np.abs(cloud).max(), 1e-9)
    moment = points.T @ points / max(points.shape[0], 1)
    _, axes = np.linalg.eigh(moment)
    model_up = (output.rotation[0, -1].cpu().double().numpy() @ normal_np)
    candidate = np.concatenate((
        up_faces,
        (up_faces @ normal_np)[:, None],
        (up_faces @ model_up)[:, None],
        up_faces @ axes,
        margins[:, None],
    ), -1)
    return {"up_faces": up_faces, "candidate": candidate}


def minimal_rotation(current, target_up, normal, tilt_degrees, rng=None):
    """Rotate `current` so its body up-vector sits `tilt_degrees` off `target_up`.

    The minimal world rotation taking the model's up-vector onto the target, then
    backed off by the predicted tilt about an arbitrary perpendicular axis. Backing
    off is the point: a real resting pose is 8.82 deg off its face, and pinning it
    exactly there is what the 47.9% instability came from.
    """
    current_up = current @ normal
    axis = torch.linalg.cross(current_up, target_up)
    norm = float(axis.norm())
    if norm < 1e-8:
        aligned = current
    else:
        angle = float(torch.arccos(torch.clamp(current_up @ target_up, -1.0, 1.0)))
        aligned = axis_angle_rotation((axis / norm * angle)[None])[0] @ current
    if tilt_degrees <= 1e-4:
        return aligned
    up = aligned @ normal
    helper = torch.tensor([1.0, 0.0, 0.0], dtype=up.dtype)
    if abs(float(up @ helper)) > 0.9:
        helper = torch.tensor([0.0, 1.0, 0.0], dtype=up.dtype)
    perpendicular = torch.linalg.cross(up, helper)
    perpendicular = perpendicular / perpendicular.norm().clamp_min(1e-8)
    radians = math.radians(float(tilt_degrees))
    return axis_angle_rotation((perpendicular * radians)[None])[0] @ aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk-checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-episodes", type=int, default=0,
                        help="0 = the complete train split (4137). Face selection "
                             "was measured as DATA-LIMITED and unsaturated -- top-1 "
                             "48%% -> 54%% from 225 to 1804 episodes -- so this is "
                             "the one version where more data is known to help the "
                             "thing being tested. Harvest is one-off and cached.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--tolerance", type=float, default=10.0)
    parser.add_argument("--tilt-weight", type=float, default=0.5)
    parser.add_argument("--out", default="runs/plan_v3/step3_a_predictions.npz")
    parser.add_argument("--cache", default="runs/plan_v3/step3_a_cache.pt")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.trunk_checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.eval()

    def harvest(split, limit):
        pool = dataset("new_datasets", manifest, split, families=("rigid",), seed=42)
        rows = []
        count = min(limit, len(pool)) if limit else len(pool)
        for position in range(count):
            sample = pool[position]
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if int(valid.sum()) < 4:
                continue
            with torch.no_grad():
                output = model(**model_inputs(batch))
            boundaries = ({k: batch[k] for k in BOUNDARY_KEYS}
                          if all(k in batch for k in BOUNDARY_KEYS)
                          else floor_as_boundary(batch["floor_z"]))
            normal = F.normalize(boundaries["boundary_normal"], dim=-1,
                                 eps=1e-8)[0, 0]
            built = episode_candidates(batch, output, normal, args.tolerance)
            if built is None:
                continue
            final = int(valid.nonzero()[-1])
            truth = targets.rotation[0, final].cpu().double()
            up_truth = (truth @ normal.cpu().double()).numpy()
            tilts = angle_between(built["up_faces"], up_truth)
            # EVERYTHING IS STORED ON THE CPU, deliberately. The GPU is only
            # needed for the trunk forwards above; the head is 51k parameters and
            # trains on these cached features in seconds, so there is nothing to
            # gain from keeping them on the device -- and mixing a device feature
            # with a numpy-built candidate is exactly the crash this had on CUDA.
            # It also makes the cache portable between hosts.
            rows.append({
                "feature": output.physical_hidden[0, final][
                    batch["input_mask"][0].bool()].mean(0).detach().float().cpu(),
                "candidate": torch.tensor(built["candidate"],
                                          dtype=torch.float32),
                "up_faces": torch.tensor(built["up_faces"], dtype=torch.float64),
                "target": int(tilts.argmin()),
                "true_tilt": float(tilts.min()),
                "model_rotation": output.rotation[0].detach().cpu().double(),
                "com": output.com[0].detach().float().cpu(),
                "normal": normal.cpu().double(),
                "valid": valid.cpu(),
                "uid": sample["uid"], "rollout": sample["episode_id"],
                "environment": sample["environment"],
            })
            if len(rows) % 100 == 0:
                print(f"    {split} {len(rows)}/{count}", flush=True)
        return rows

    cache = Path(args.cache)
    if cache.exists():
        # map_location="cpu" also rescues a cache written by an earlier version
        # that stored device tensors, so a harvest already paid for is not lost.
        print(f"  reusing {cache}")
        blob = torch.load(cache, map_location="cpu", weights_only=False)
        train_rows, eval_rows = blob["train"], blob["eval"]
    else:
        train_rows = harvest("train", args.train_episodes)
        eval_rows = harvest("validation", 0)
        torch.save({"train": train_rows, "eval": eval_rows}, cache)
    print(f"  {len(train_rows)} train, {len(eval_rows)} validation episodes "
          f"with a stable face")
    true_tilts = np.array([r["true_tilt"] for r in train_rows])
    print(f"  true tilt off the nearest face: mean {true_tilts.mean():.2f} deg, "
          f"median {np.median(true_tilts):.2f}, p90 "
          f"{np.percentile(true_tilts, 90):.2f}")
    print(f"  (8.82 was the figure from 165 validation resting episodes; a median "
          f"below it\n   with a mean above means a right-skewed target, and the "
          f"tilt head predicts a mean)")

    feature_dim = train_rows[0]["feature"].shape[0]
    candidate_dim = train_rows[0]["candidate"].shape[1]
    head = FaceTiltHead(feature_dim, candidate_dim, args.hidden)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    print(f"  head: {sum(p.numel() for p in head.parameters()):,} parameters\n")

    def batched(rows, size=32):
        for start in range(0, len(rows), size):
            chunk = rows[start:start + size]
            width = max(r["candidate"].shape[0] for r in chunk)
            feature = torch.stack([r["feature"] for r in chunk])
            candidate = torch.zeros(len(chunk), width, candidate_dim)
            mask = torch.zeros(len(chunk), width, dtype=torch.bool)
            for row, r in enumerate(chunk):
                n = r["candidate"].shape[0]
                candidate[row, :n] = r["candidate"]
                mask[row, :n] = True
            yield (feature, candidate, mask,
                   torch.tensor([r["target"] for r in chunk]),
                   torch.tensor([r["true_tilt"] for r in chunk],
                                dtype=torch.float32))

    for epoch in range(args.epochs):
        head.train()
        total = correct = seen = 0.0
        for feature, candidate, mask, target, tilt in batched(train_rows):
            logits, tilt_mean, tilt_logsigma = head(feature, candidate, mask)
            face_loss = F.cross_entropy(logits, target)
            sigma = tilt_logsigma.clamp(-3, 3).exp()
            # Gaussian NLL on the tilt, so the head reports its own uncertainty
            # about how far off the face the body settles.
            tilt_loss = (((tilt - tilt_mean) / sigma) ** 2 / 2
                         + tilt_logsigma.clamp(-3, 3)).mean()
            loss = face_loss + args.tilt_weight * tilt_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(target)
            correct += float((logits.argmax(-1) == target).sum())
            seen += len(target)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1:>3}  loss {total / seen:7.3f}  "
                  f"train top-1 {correct / seen:5.1%}", flush=True)

    head.eval()
    records, top1, chance, tilt_error = [], 0, 0.0, []
    with torch.no_grad():
        for row in eval_rows:
            logits, tilt_mean, _ = head(
                row["feature"][None], row["candidate"][None],
                torch.ones(1, row["candidate"].shape[0], dtype=torch.bool))
            choice = int(logits.argmax(-1))
            predicted_tilt = float(tilt_mean.clamp(0.0, 45.0))
            top1 += int(choice == row["target"])
            chance += 1.0 / row["candidate"].shape[0]
            tilt_error.append(abs(predicted_tilt - row["true_tilt"]))
            # up_faces is stored as a CPU float64 tensor by harvest(), so this
            # needs no conversion -- an earlier version round-tripped it through
            # numpy for no reason.
            target_up = row["up_faces"][choice]
            rotation = row["model_rotation"].clone()
            corrected = minimal_rotation(rotation[-1], target_up,
                                         row["normal"], predicted_tilt)
            delta = corrected @ rotation[-1].transpose(-1, -2)
            # apply the same rigid delta to every frame, so the trajectory keeps
            # its own shape instead of being replaced by a constant pose
            rotation = torch.einsum("ij,tjk->tik", delta, rotation)
            records.append({
                "uid": row["uid"], "rollout": row["rollout"],
                "environment": row["environment"],
                "rotation": rotation.float(), "com": row["com"].float(),
                "valid": row["valid"],
            })
    print(f"\n  face top-1 {top1 / len(eval_rows):.1%} against chance "
          f"{chance / len(eval_rows):.1%}")
    print(f"  tilt absolute error {np.mean(tilt_error):.2f} deg")

    io.save(args.out, records, {
        "version": "A_face_tilt",
        "hypothesis": "hull faces as a learned prior, tilt predicted not snapped",
        "addresses": ["resting plausibility", "the 47.9% instability caveat"],
        "does_not_address": ["the path / 83 deg injection"],
        "face_top1": top1 / len(eval_rows), "chance": chance / len(eval_rows),
        "tilt_abs_error": float(np.mean(tilt_error)),
        "train_episodes": len(train_rows), "epochs": args.epochs,
    })


if __name__ == "__main__":
    main()
