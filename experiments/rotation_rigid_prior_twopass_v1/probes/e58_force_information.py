"""E58: would FORCE information reduce the irreducible error E57 measured?

E57 concluded the input does not determine the outcome: the true total turn was
only ~44% predictable, and the trunk (full clouds + DINO) beat 13 hand-made
scalars by nothing. But E57's feature set had two defects found afterwards, and
both understate what the input could carry:

  1. NO INITIAL ORIENTATION. The 8 rollouts of a uid are 8 CANONICAL ORIENTATIONS
     (identity, 180-deg flips, 90-deg rotations), and which face starts downward
     governs the whole tumble. E57's "tilt_cos" was normal . (R_step normal) -- a
     property of the observed STEP rotation, not of the object's pose against the
     floor. So orientation was effectively absent.
  2. NO FORCE. The metadata carries, per rollout, the exact impulse vector, the
     application POINT (an index into the same 2048 sampled points, so torque is
     directly computable), the mass, and the material parameters. None of it
     reaches the model, which sees only x0, x1 and a linear initial_velocity.

The impulse also lasts 0.00833 s against a 0.0333 s frame interval, so it begins
and ends INSIDE the first interval: x0 -> x1 measures a blurred average of the
pre- and post-impulse state, never the post-impulse state itself. The exact
velocity change is therefore not recoverable from two frames even in principle.

So this probe ablates feature groups against the same target E57 used -- the true
total turn, fitted on train and scored on validation:

  base      what the model can see: speed, observed spin, height, geometry
  orient    the object's actual pose against the boundary (body axes . normal,
            plus the initial quaternion)
  force     impulse / mass = the velocity change, r x F = the angular impulse,
            and I^-1 (r x F) = the angular velocity change, with I the uniform-
            density inertia tensor of the observed cloud
  material  friction, damping, density, Poisson -- the bounce itself

  R^2 rises well above E57's 0.446   the "irreducible" error was partly input
                                     poverty, and giving the model force and
                                     orientation is an actionable fix
  R^2 stays near 0.446               the information is genuinely absent from the
                                     outcome's dependence on the initial state,
                                     and E57's conclusion stands

A note on what this can and cannot show. These are ORACLE features in the sense
that the metadata is not available at inference on new data -- but that is not the
point. The point is whether the outcome is DETERMINED by the initial state. If it
is, the data generator knows it, and a model given the right inputs could learn
it; if even the generator's own parameters do not predict it, nothing will.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e51_magnitude_ceiling import log_map
from .e57_outcome_determinacy import kabsch

DEG = 180.0 / math.pi

GROUPS = {
    "base": ["speed", "velocity_dot_gravity", "velocity_dot_normal", "spin_rate",
             "spin_dot_normal", "spin_dot_velocity", "height", "radius",
             "inertia_0", "inertia_1", "elongation", "boundary_count"],
    "orient": ["up_x", "up_y", "up_z", "axis1_dot_normal", "axis2_dot_normal",
               "axis3_dot_normal", "quat_w", "quat_x", "quat_y", "quat_z"],
    "force": ["dv_magnitude", "dv_dot_normal", "dv_dot_gravity",
              "angular_impulse_magnitude", "angular_impulse_dot_normal",
              "domega_magnitude", "domega_dot_normal", "domega_dot_up",
              "impulse_per_mass", "mass_log"],
    # The application POINT separately from the impulse: r sets the torque jointly
    # with F, so its direction is not recoverable from the force group's scalars.
    "application": ["lever_arm", "lever_dot_normal", "lever_dot_gravity",
                    "lever_dot_velocity", "lever_dot_axis1", "lever_dot_axis2",
                    "lever_dot_axis3"],
    "material": ["friction", "damping", "density_log", "restitution"],
}


@lru_cache(maxsize=512)
def metadata_for(root: str, relative: str):
    return json.loads(Path("new_datasets", root, relative).read_text())


def manifest_index(manifest_path):
    """(uid, environment) -> (source_root, metadata path)."""
    raw = json.loads(Path(manifest_path).read_text())
    splits = raw.get("splits", raw)
    index = {}
    for split in ("train", "validation", "test"):
        for entry in splits.get(split, []):
            for environment, cfg in entry["environments"].items():
                index[(entry["uid"], environment)] = (cfg["source_root"],
                                                      cfg["metadata"])
    return index


def inertia_tensor(points, mass):
    """Uniform-density inertia about the centroid, in world axes."""
    centred = points - points.mean(0)
    squared = (centred ** 2).sum(-1)
    identity = torch.eye(3, dtype=centred.dtype)
    outer = centred.T @ centred / centred.shape[0]
    return mass * (squared.mean() * identity - outer)


def episode(sample, index):
    batch = {k: (v[None] if torch.is_tensor(v) else v) for k, v in sample.items()}
    targets, _ = targets_and_stages(batch)
    valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
    if int(valid.sum()) < 4:
        return None

    uid, environment = sample["uid"], sample["environment"]
    key = (uid, environment)
    if key not in index:
        return None
    rollout = int(str(sample["episode_id"]).rsplit("_", 1)[1])
    meta = metadata_for(*index[key])
    rollouts = meta["force"]["point_force_rollouts"]
    if rollout >= len(rollouts):
        return None
    force = rollouts[rollout]
    # physics_materials has two shapes across source roots: a list of entries
    # (v4_resimulation_*) and a dict with a "materials" list (realistic_1k).
    raw_material = meta.get("physics_materials") or {}
    entries = (raw_material.get("materials") if isinstance(raw_material, dict)
               else raw_material) or [{}]
    material = (entries[0] or {}).get("parameters", {})

    mask = batch["input_mask"][0].bool()
    x0, x1 = batch["x0"][0][mask].double(), batch["x1"][0][mask].double()
    full_x1 = batch["x1"][0].double()
    radius = float(targets.radius[0])
    boundaries = ({k: batch[k] for k in BOUNDARY_KEYS}
                  if all(k in batch for k in BOUNDARY_KEYS)
                  else floor_as_boundary(batch["floor_z"]))
    normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)[0, 0].double()
    count = float(boundaries["boundary_mask"][0].sum()) if "boundary_mask" in boundaries else 1.0

    com0, com1 = x0.mean(0), x1.mean(0)
    step = kabsch(x0 - com0, x1 - com1)
    spin_axis, spin_angle, _ = log_map(step[None])
    spin_axis, spin_angle = spin_axis[0], float(spin_angle[0])
    velocity = torch.as_tensor(sample["initial_velocity"], dtype=torch.float64)
    speed = float(velocity.norm())
    direction = velocity / max(speed, 1e-9)
    gravity = torch.as_tensor(sample["gravity"], dtype=torch.float64)
    gravity = gravity / gravity.norm().clamp_min(1e-9)

    shape = x1 - com1
    points = shape / max(float(shape.abs().max()), 1e-9)
    moment = points.T @ points / max(points.shape[0], 1)
    eigenvalues, axes = torch.linalg.eigh(moment)
    eigenvalues = (eigenvalues / eigenvalues.sum().clamp_min(1e-9))

    base = [
        speed / max(radius, 1e-9), float(direction @ gravity),
        float(direction @ normal),
        spin_angle, float(spin_axis @ normal), float(spin_axis @ direction),
        float((com1 @ normal) / max(radius, 1e-9)), radius,
        float(eigenvalues[0]), float(eigenvalues[1]),
        float(eigenvalues[2] / eigenvalues[0].clamp_min(1e-9)), count,
    ]

    # --- orientation: the object's actual pose against the boundary ---
    quaternion = force.get("initial_orientation_wxyz") or [1.0, 0.0, 0.0, 0.0]
    # body "up" expressed in the body frame: which way the boundary normal points
    # once the observed pose is undone. This is the quantity E57 lacked.
    up_body = step.T @ normal
    orient = [float(up_body[0]), float(up_body[1]), float(up_body[2])] + [
        float(axes[:, i] @ normal) for i in range(3)
    ] + [float(q) for q in quaternion]

    # --- force: the impulse, its torque, and the implied state change ---
    mass = float(force.get("loaded_mass_kg") or 1.0)
    impulse = torch.as_tensor(force.get("impulse_vector_N_s") or [0.0, 0.0, 0.0],
                              dtype=torch.float64)
    point_id = int(force.get("application_point_id") or 0)
    if 0 <= point_id < full_x1.shape[0]:
        lever = full_x1[point_id] - com1
    else:
        lever = torch.zeros(3, dtype=torch.float64)
    # SIGN CONVENTION, measured not assumed. This project builds rotations in the
    # transposed (row-vector) convention -- `kabsch` here and `canonical_targets`
    # in canonical_geometry both return R with destination = source @ R -- so an
    # axis derived from world-frame physics comes out NEGATED relative to every
    # rotation axis in this codebase. Unflipped, I^-1 (r x F) sat at 117 deg from
    # the true final axis (chance is 93) and at 171 deg from the observed x0 -> x1
    # axis; flipped it sits at 9.2 deg from the observed one, 98% within 30 deg.
    # Anyone deriving a physical axis and comparing it to these rotations needs
    # this flip.
    angular_impulse = -torch.linalg.cross(lever, impulse)
    inertia = inertia_tensor(x1, mass)
    try:
        domega = torch.linalg.solve(inertia, angular_impulse)
    except Exception:
        domega = torch.zeros(3, dtype=torch.float64)
    delta_v = impulse / max(mass, 1e-12)
    dv_magnitude = float(delta_v.norm())
    dv_direction = delta_v / max(dv_magnitude, 1e-12)
    domega_magnitude = float(domega.norm())
    domega_direction = domega / max(domega_magnitude, 1e-12)
    lever_magnitude = float(lever.norm())
    lever_direction = lever / max(lever_magnitude, 1e-12)
    application_group = [
        lever_magnitude / max(radius, 1e-9),
        float(lever_direction @ normal), float(lever_direction @ gravity),
        float(lever_direction @ direction),
    ] + [float(lever_direction @ axes[:, i]) for i in range(3)]

    force_group = [
        dv_magnitude / max(radius, 1e-9),
        float(dv_direction @ normal), float(dv_direction @ gravity),
        float(angular_impulse.norm()) / max(mass * radius ** 2, 1e-12),
        float((angular_impulse / angular_impulse.norm().clamp_min(1e-12)) @ normal),
        domega_magnitude,
        float(domega_direction @ normal), float(domega_direction @ up_body),
        float(impulse.norm()) / max(mass, 1e-12),
        math.log(max(mass, 1e-12)),
    ]

    material_group = [
        float(material.get("friction", 0.5)),
        float(material.get("damping", 0.1)),
        math.log(max(float(material.get("density_kg_m3", 1000.0)), 1e-6)),
        # restitution, not Poisson: it is the bounce itself and both source roots
        # carry it, while poisson_ratio appears only in the soft-body root.
        float(material.get("restitution", 0.2)),
    ]

    truth_axis, truth_angle, _ = log_map(targets.rotation[0])
    final = int(valid.nonzero()[-1])
    # The axis targets, and the two candidate axes that should predict them: the
    # one the model can observe (x0 -> x1) and the one only the force metadata
    # gives (I^-1 (r x F)). E59 uses these.
    horizons = {}
    for name, frame in (("h5", 4), ("h15", 14), ("h30", 29)):
        if frame <= final:
            horizons[f"axis_{name}"] = [float(v) for v in truth_axis[frame]]
            horizons[f"turn_{name}"] = float(truth_angle[frame]) * DEG
    return {"base": base, "orient": orient, "force": force_group,
            "application": application_group,
            "material": material_group,
            "total_turn": float(truth_angle[final]) * DEG,
            "axis_final": [float(v) for v in truth_axis[final]],
            **horizons,
            "axis_observed": [float(v) for v in spin_axis],
            "axis_force": [float(v) for v in domega_direction],
            "axis_angular_impulse": [float(v) for v in
                                     (angular_impulse
                                      / angular_impulse.norm().clamp_min(1e-12))],
            "boundary_normal": [float(v) for v in normal],
            "uid": uid, "environment": environment, "rollout": rollout}


def collect(pool, index, label, limit=None):
    rows, skipped = [], 0
    total = limit or len(pool)
    for i in range(total):
        row = episode(pool[i], index)
        if row is None:
            skipped += 1
        else:
            rows.append(row)
        if len(rows) % 250 == 0 and rows:
            print(f"    {label} {len(rows)}/{total}", flush=True)
    print(f"    {label}: {len(rows)} usable, {skipped} skipped", flush=True)
    return rows


def assemble(rows, groups):
    return np.array([sum((r[g] for g in groups), []) for r in rows])


def knn_r2(fit, evaluate, groups, k):
    X, Xe = assemble(fit, groups), assemble(evaluate, groups)
    y = np.array([r["total_turn"] for r in fit])
    ye = np.array([r["total_turn"] for r in evaluate])
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd
    prediction = np.array([y[np.argsort(((Z - r) ** 2).sum(1))[:k]].mean() for r in Ze])
    ss = float(((ye - y.mean()) ** 2).sum())
    r2 = 1 - float(((ye - prediction) ** 2).sum()) / max(ss, 1e-12)
    # ridge as a second family, so a null is not a verdict on kNN
    A = Z.T @ Z + 1.0 * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    linear = Ze @ w + y.mean()
    r2_linear = 1 - float(((ye - linear) ** 2).sum()) / max(ss, 1e-12)
    return r2, r2_linear, float(np.abs(ye - prediction).mean()), X.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--trunk", default="on", choices=("on", "off"))
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--out", default="runs/plan_v3/e58_force_information.json")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    index = manifest_index(args.manifest)
    train_pool = dataset("new_datasets", manifest, "train", families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    print(f"  complete dataset: {len(train_pool)} train, "
          f"{len(validation_pool)} validation rigid episodes", flush=True)

    fit = collect(train_pool, index, "train", args.train_limit or len(train_pool))
    evaluate = collect(validation_pool, index, "validation")

    combinations = [
        ("base (what the model sees)", ["base"]),
        ("base + orient", ["base", "orient"]),
        ("base + force", ["base", "force"]),
        ("base + application point", ["base", "application"]),
        ("base + force + application", ["base", "force", "application"]),
        ("base + material", ["base", "material"]),
        ("everything", ["base", "orient", "force", "application", "material"]),
        ("force alone", ["force"]),
        ("force + application alone", ["force", "application"]),
        ("orient alone", ["orient"]),
    ]
    ye = np.array([r["total_turn"] for r in evaluate])
    print(f"\n  predicting the TRUE total turn, {len(fit)} train -> "
          f"{len(evaluate)} validation episodes")
    print(f"  truth mean {ye.mean():.1f} deg, sd {ye.std():.1f} deg\n")
    print(f"  {'features':<30}{'dims':>6}{'R2 kNN':>9}{'R2 ridge':>10}{'mean err':>10}")
    results = {}
    for label, groups in combinations:
        r2, r2_linear, error, dims = knn_r2(fit, evaluate, groups, args.k)
        results[label] = {"groups": groups, "dims": dims, "r2_knn": r2,
                          "r2_ridge": r2_linear, "mean_abs_error": error}
        print(f"  {label:<30}{dims:>6}{r2:9.3f}{r2_linear:10.3f}{error:10.1f}")

    if args.trunk == "on":
        device = torch.device("cpu")
        config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
        seed_all(42)
        model = build(config, device, 1, config.model.blocks, "kabsch")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                         weights_only=False)["model"], strict=True)
        model.eval()
        trunk = []
        for i in range(len(validation_pool)):
            batch = to_device(validation_pool[i], device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if int(valid.sum()) < 4:
                continue
            with torch.no_grad():
                output = model(**model_inputs(batch))
            _, angle, _ = log_map(output.rotation[0])
            trunk.append(float(angle[int(valid.nonzero()[-1])]) * DEG)
            if len(trunk) % 50 == 0:
                print(f"    trunk {len(trunk)}/{len(validation_pool)}", flush=True)
        trunk = np.array(trunk)
        if len(trunk) == len(ye):
            slope, intercept = np.polyfit(trunk, ye, 1)
            ss = float(((ye - ye.mean()) ** 2).sum())
            r2_trunk = 1 - float(((ye - (slope * trunk + intercept)) ** 2).sum()) / ss
            print(f"  {'trunk, calibrated':<30}{'-':>6}{r2_trunk:9.3f}{'-':>10}"
                  f"{float(np.abs(ye - (slope * trunk + intercept)).mean()):10.1f}")
            results["trunk_calibrated"] = {"r2": r2_trunk}

    # Compare the BEST OF BOTH FAMILIES per feature set. kNN degrades as
    # dimensions are added (12 dims 0.443 -> 37 dims 0.377 on this data) purely
    # from neighbourhood sparsity, so reading the kNN column alone would credit
    # extra features with a loss they did not cause -- and conversely hide a real
    # gain that only ridge can express.
    def best_of(row):
        return max(row["r2_knn"], row["r2_ridge"])

    scored = {k: best_of(r) for k, r in results.items() if "r2_knn" in r}
    best_label = max(scored, key=scored.get)
    best = scored[best_label]
    base = best_of(results["base (what the model sees)"])
    print(f"\n  best of kNN/ridge per feature set:")
    for label in scored:
        print(f"    {label:<30}{scored[label]:7.3f}")
    print(f"  best is '{best_label}' at {best:.3f}")
    print(f"\n  best {best:.3f} against base {base:.3f}: "
          f"{best - base:+.3f} of variance from information the model never sees")
    verdict = (
        f"FORCE/ORIENTATION WOULD HELP -- R^2 rises {base:.2f} -> {best:.2f}. The "
        f"outcome IS substantially determined by the initial state; E57's "
        f"irreducibility was partly input poverty, and feeding the model these "
        f"inputs is actionable" if best - base >= 0.15 else
        f"MARGINAL -- R^2 {base:.2f} -> {best:.2f}. Some signal, not enough to "
        f"explain the gap to 1.0" if best - base >= 0.05 else
        f"NO -- R^2 {base:.2f} -> {best:.2f}. Even the generator's own impulse, "
        f"application point, orientation, mass and material do not predict the "
        f"turn, so E57's conclusion stands: the outcome is not a learnable "
        f"function of the initial state at this resolution")
    print(f"\n  VERDICT: {verdict}")
    results["verdict"] = verdict
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
