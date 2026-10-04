"""E44 (plan V2, step A corrected): the EXACT discrete set of stable poses.

E41 picked candidates by a seated-height percentile and the oracle came out at
37.74 deg mean but 6.03 deg median -- the percentile simply misses the true
resting face whenever the object does not settle on its flattest one, which E41
also showed is the normal case (GT rests only 55.95 deg from the observed pose,
while the global height minimum sits 130 deg away).

The physically exact candidate set is the convex hull's support faces: merge
coplanar triangles into support regions (the FlipToSee paper clusters support
normals the same way), then keep the regions whose polygon contains the centre
of mass's projection. Those are the statically stable faces, typically a few
dozen, and the object must rest on one of them.

That turns "which resting pose" from regression on SO(3) into a choice among a
small, physically guaranteed set -- plausible by construction, and committed, so
no averaging and no lost turn magnitude.

Measured heading-free where possible: the body-frame up direction u(R) = R @ n
determines which face is down, and tilt error is the angle between u(pred) and
u(truth). Heading (spin about the plane normal) is reported separately because
T8 closed on heading being hard to predict, and conflating them hides which half
is the problem.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e37_rest_onset import rest_onset

DEG = 180.0 / np.pi


def stable_support_faces(cloud: np.ndarray, normal_tolerance: float = 10.0,
                         margin_tolerance: float = 0.0):
    """Outward normals of the hull faces the body can statically rest on.

    `cloud` is centred on the centre of mass, so the COM is the origin and the
    containment test is "does the origin project inside this support region".
    Returns (normals [M,3], margins [M]) with margin < 0 meaning stable.
    """
    try:
        hull = ConvexHull(cloud)
    except (QhullError, ValueError):
        return np.zeros((0, 3)), np.zeros(0)

    equations = hull.equations                      # [F,4]: n.x + d = 0, n outward
    normals, offsets = equations[:, :3], equations[:, 3]
    order = np.argsort(offsets)
    groups = []
    for index in order:
        placed = False
        for group in groups:
            if np.dot(normals[index], group["normal"]) > np.cos(
                    np.radians(normal_tolerance)):
                group["faces"].append(index)
                placed = True
                break
        if not placed:
            groups.append({"normal": normals[index].copy(), "faces": [index]})

    out_normals, out_margins = [], []
    for group in groups:
        vertices = np.unique(np.concatenate(
            [hull.simplices[face] for face in group["faces"]]))
        points = cloud[vertices]
        face_normal = points.mean(0)
        face_normal = (group["normal"] if np.linalg.norm(face_normal) < 1e-12
                       else group["normal"])
        face_normal = face_normal / max(np.linalg.norm(face_normal), 1e-12)
        # 2D basis in the face plane; the COM is the origin, so its projection
        # is the origin projected into that basis.
        helper = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(helper, face_normal)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        axis1 = np.cross(face_normal, helper)
        axis1 /= max(np.linalg.norm(axis1), 1e-12)
        axis2 = np.cross(face_normal, axis1)
        basis = np.stack((axis1, axis2), -1)
        flat = points @ basis
        if flat.shape[0] < 3:
            continue
        try:
            polygon = ConvexHull(flat)
        except (QhullError, ValueError):
            continue
        corners = flat[polygon.vertices]
        centre = corners.mean(0)
        margin = -np.inf
        count = corners.shape[0]
        for i in range(count):
            a, b = corners[i], corners[(i + 1) % count]
            edge = b - a
            edge_normal = np.array([edge[1], -edge[0]])
            edge_normal /= max(np.linalg.norm(edge_normal), 1e-12)
            if np.dot(edge_normal, centre - a) > 0:
                edge_normal = -edge_normal
            margin = max(margin, float(np.dot(edge_normal, -a)))
        scale = max(np.abs(cloud).max(), 1e-12)
        margin /= scale
        if margin <= margin_tolerance:
            out_normals.append(face_normal)
            out_margins.append(margin)
    if not out_normals:
        return np.zeros((0, 3)), np.zeros(0)
    return np.stack(out_normals), np.array(out_margins)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.clip(a @ b, -1.0, 1.0)
    return np.arccos(dot) * DEG


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--root", default="new_datasets")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--checkpoint",
                        default="runs/stage12_v3/checkpoints/resume_K1_N4137_kabsch_geodesic.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--normal-tolerance", type=float, default=10.0)
    parser.add_argument("--out", default="runs/plan_v2/e44_stable_modes.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    episodes = dataset(args.root, load_manifest(args.manifest), args.split,
                       families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"  {len(episodes)} {args.split} episodes, trunk step {state.get('step','?')}",
          flush=True)

    rows, skipped, degenerate = [], 0, 0
    with torch.no_grad():
        for index, raw in enumerate(episodes):
            batch = to_device(raw, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            frames = targets.rotation.shape[1]
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            onset = rest_onset(targets.rotation[0], targets.com[0],
                               float(targets.radius[0]), valid, 1.0, 0.01)
            if onset >= frames - 1:
                skipped += 1
                continue
            boundaries = ({key: batch[key] for key in BOUNDARY_KEYS}
                          if all(key in batch for key in BOUNDARY_KEYS)
                          else floor_as_boundary(batch["floor_z"]))
            normal = F.normalize(boundaries["boundary_normal"], dim=-1,
                                 eps=1e-8)[0, 0].double().numpy()
            shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
            mask = batch["input_mask"][0].bool()
            cloud = shape[0][mask].double().numpy()
            final = frames - 1
            truth = targets.rotation[0, final].double().numpy()
            predicted = output.rotation[0, final].double().numpy()

            faces, margins = stable_support_faces(cloud, args.normal_tolerance)
            if faces.shape[0] == 0:
                degenerate += 1
                continue
            # body-frame up for a rotation, and the up each stable face implies
            up_truth = truth @ normal
            up_model = predicted @ normal
            up_faces = -faces

            tilt_to_truth = angle_between(up_faces, up_truth)
            best = int(tilt_to_truth.argmin())
            # no-learning baseline: the basin nearest the OBSERVED pose (up = n)
            nearest = int(angle_between(up_faces, normal).argmin())
            # no-learning baseline: the flattest face (largest support margin)
            flattest = int(np.argmin(margins))

            rows.append({
                "uid": str(raw.get("uid", index)),
                "modes": int(faces.shape[0]),
                "model_tilt": float(angle_between(up_model[None], up_truth)[0]),
                "truth_tilt_from_observed": float(angle_between(up_truth[None], normal)[0]),
                "oracle_tilt": float(tilt_to_truth[best]),
                "nearest_basin_tilt": float(tilt_to_truth[nearest]),
                "flattest_tilt": float(tilt_to_truth[flattest]),
            })
            if len(rows) % 25 == 0:
                print(f"    scored {len(rows)}", flush=True)

    def column(key):
        return np.array([r[key] for r in rows], dtype=float)

    print(f"\n  {len(rows)} episodes, {skipped} never rest, {degenerate} no stable face\n")
    modes = column("modes")
    print(f"  stable modes per object: mean {modes.mean():.1f}  median {np.median(modes):.0f}  "
          f"min {modes.min():.0f}  max {modes.max():.0f}")
    print(f"  GT resting tilt from the observed pose: {column('truth_tilt_from_observed').mean():.2f} deg\n")
    print(f"  {'TILT error (heading-free)':<30}{'mean':>8}{'median':>8}{'acc@20':>8}{'acc@30':>8}")
    for label, key in (("model (arm A)", "model_tilt"),
                       ("oracle over stable faces", "oracle_tilt"),
                       ("nearest basin (no learning)", "nearest_basin_tilt"),
                       ("flattest face (no learning)", "flattest_tilt")):
        values = column(key)
        print(f"  {label:<30}{values.mean():8.2f}{np.median(values):8.2f}"
              f"{(values<=20).mean():8.0%}{(values<=30).mean():8.0%}")

    oracle, model_tilt = column("oracle_tilt"), column("model_tilt")
    print(f"\n  VERDICT")
    print(f"    the exact stable set contains the true resting tilt to within "
          f"{oracle.mean():.2f} deg mean / {np.median(oracle):.2f} median")
    print(f"    headroom over the model, if selection were perfect: "
          f"{model_tilt.mean() - oracle.mean():.2f} deg of tilt")
    best_free = min(column('nearest_basin_tilt').mean(), column('flattest_tilt').mean())
    print(f"    best no-learning baseline: {best_free:.2f} deg "
          f"({'beats' if best_free < model_tilt.mean() else 'loses to'} the model's "
          f"{model_tilt.mean():.2f})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "episodes": len(rows), "skipped": skipped, "degenerate": degenerate,
        "summary": {key: float(column(key).mean()) for key in (
            "modes", "model_tilt", "oracle_tilt", "nearest_basin_tilt",
            "flattest_tilt", "truth_tilt_from_observed")},
        "rows": rows,
    }, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
