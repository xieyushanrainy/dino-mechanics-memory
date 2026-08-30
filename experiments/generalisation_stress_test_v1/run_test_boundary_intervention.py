#!/usr/bin/env python3
"""Experiment B: contact-focused boundary intervention.

Moves the supplied floor or box planes at inference time (never touching the
manifest, dataset, or checkpoints) and reports contact/feasibility metrics.
Must be run in the mpm-dino-poc conda environment.

Two bugs found and fixed after the first real run of this script (2026-08-28,
flagged by inspecting the actual output rather than the code):

1. ``build_modified_batch`` fed the model the correctly-shifted plane but
   returned the ORIGINAL, un-shifted point for downstream metric computation.
   Every plane-relative metric (minimum_signed_distance_pre_projection,
   predicted_first_contact_frame, penetrating_frame_rate_pre_projection,
   maximum_penetration_depth_pre_projection, post_projection_penetration,
   contact_position_relative_to_moved_plane) was therefore measured against
   the wrong plane for every non-"original" condition. Confirmed empirically:
   for floor-drop conditions, the reported minimum_signed_distance_pre_projection
   came out numerically equal to ``delta`` itself, which is what you get when
   the object correctly settles onto the real (shifted) floor but the metric
   still measures against the un-shifted one. Fixed by returning the actually
   -shifted point.

2. ``common.render_case`` always passed the ORIGINAL, unmodified
   ``metadata.json`` to the external Blender renderer
   (``render_trajectory_video.py`` in DINO_VLM_sim_dataset_gen). That
   renderer draws the box/floor geometry purely from that file's
   ``coordinate_system.normalization_cube_bounds_m`` and has no channel to
   receive an overridden boundary position, so every rendered video for
   every condition drew the SAME un-moved box regardless of delta. Confirmed
   visually (identical box outline across "original" and a 0.50r-outward
   condition's keyframe strips) and by pixel-diffing rendered frames: 0.25r
   vs 0.50r for the same wall differed by 0.74% of pixels, while EITHER one
   differed from "original" by ~9% of pixels -- the intervention was doing
   something, just never rendered relative to the wall it moved. Fixed for
   BOX conditions (x_min/x_max/y_min/y_max) by writing a per-condition
   metadata override (adjusted normalization_cube_bounds_m) next to each
   condition's output and rendering against that instead of the original.

   KNOWN REMAINING LIMITATION: the external renderer draws the floor plane
   at a hardcoded location (0, 0, 0) regardless of any metadata field
   (``add_floor_and_container`` in render_trajectory_video.py never reads
   coordinate_system.floor_z_m for the floor mesh's position). So floor_z_m
   is still patched in the per-condition metadata override for data hygiene,
   but floor_lowered_*/floor_raised_* condition videos will still show a
   floor at the ORIGINAL height -- only the corrected numeric metrics (fixed
   by bug-fix 1 above) are trustworthy for floor conditions until the
   external renderer itself is changed, which is out of scope for this
   isolated package. See the package README for the full writeup.

The current protocol selects a fully paired, contact-relevant cohort before
intervention inference. Eligibility is based on contact in the original
simulated trajectory and on all planned plane positions remaining outside the
two observed frames. It never filters on whether an intervention prediction
happens to contact. The earlier four-wall box-rescale conditions are not part
of this focused protocol because they change several causal factors at once.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENT = "boundary_contact_intervention_v3"
CONTACT_GAP_FRACTION = 0.01  # matches interaction_labels()'s contact convention
WALL_NAMES = ("x_min", "x_max", "y_min", "y_max")
BOX_RESCALE_FACTORS = (0.75, 1.25)
DEFAULT_ROLLOUTS_PER_SELECTED_UID = 4
DEFAULT_TARGET_PER_FAMILY_ENVIRONMENT = 12

BOUNDARY_METRIC_DEFINITIONS = {
    "predicted_first_contact_frame": (
        "first frame (0-indexed, 61-frame trajectory) where pre-projection min "
        "signed distance to the moved plane(s) <= 0.01*radius, else -1"
    ),
    "minimum_signed_distance_pre_projection": "min over frames of signed distance to the moved plane(s), pre-projection",
    "penetrating_frame_rate_pre_projection": "fraction of frames with pre-projection signed distance < 0",
    "maximum_penetration_depth_pre_projection": "max over frames of max(0, -signed distance), pre-projection",
    "projection_magnitude": "mean_t ||global per-frame non-penetration shift|| / radius",
    "post_projection_penetration": "min over frames of post-projection signed distance to the moved plane(s) (>=0 expected)",
    "com_trajectory_change": "per-frame ||com_modified - com_original|| / radius",
    "point_trajectory_change": "per-frame mean_i ||p_modified_i - p_original_i|| / radius over active points",
    "contact_position_relative_to_moved_plane": (
        "COM position at predicted_first_contact_frame minus the moved plane point, "
        "projected on its normal (single-wall conditions only; null for box-rescale, "
        "which moves 4 walls at once)"
    ),
    "tangential_displacement_during_contact": "sum over contact frames of ||delta_com - (delta_com.normal)*normal||",
    "wall_normal_reversal_after_contact": (
        "true when the COM approaches the plane before first contact and later has "
        "two consecutive frame-to-frame displacements away from the plane"
    ),
    "maximum_separation_after_contact_radius_normalised": (
        "maximum increase in minimum point-to-plane clearance after first contact, divided by radius"
    ),
    "contact_run_length_frames": "consecutive contact frames beginning at first contact",
    "contact_time_shift_vs_original": (
        "intervention first-contact frame minus original first-contact frame; null if either condition has no contact"
    ),
    "wall_deltas": (
        "box-rescale conditions only: per-wall (x_min,x_max,y_min,y_max) signed offset "
        "applied along that wall's own normal, metres"
    ),
    "wall_points_m": (
        "box-rescale conditions only: per-wall moved boundary_point [x,y,z] after "
        "scaling, metres"
    ),
}


def plane_index(uid: str, environment: str, name: str) -> int:
    planes = common.environment_source(uid, environment)["boundary_planes"]
    for index, plane in enumerate(planes):
        if plane["name"] == name:
            return index
    raise KeyError(f"plane {name!r} not found for {uid}/{environment}")


def min_signed_distance_series(points: np.ndarray, mask: np.ndarray, point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """points: [T,N,3]; mask: [N] or [T,N]. Returns [T] min signed distance."""
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    signed = (points - point[None, None, :]) @ normal
    mask_t = mask if mask.ndim == 2 else np.broadcast_to(mask, points.shape[:2])
    return np.where(mask_t, signed, np.inf).min(axis=-1)


def floor_conditions(radius: float):
    return [
        ("original", None),
        ("floor_lowered_0.25r", -0.25 * radius),
        ("floor_lowered_0.50r", -0.50 * radius),
        ("floor_raised_0.25r", 0.25 * radius),
        ("floor_raised_0.50r", 0.50 * radius),
    ]


def box_conditions(radius: float, relevant_name: str, irrelevant_name: str):
    return [
        ("original", None, None),
        (f"relevant_wall_{relevant_name}_inward_0.25r", relevant_name, 0.25 * radius),
        (f"relevant_wall_{relevant_name}_outward_0.25r", relevant_name, -0.25 * radius),
        (f"relevant_wall_{relevant_name}_inward_0.50r", relevant_name, 0.50 * radius),
        (f"relevant_wall_{relevant_name}_outward_0.50r", relevant_name, -0.50 * radius),
        (f"irrelevant_wall_{irrelevant_name}_outward_0.50r", irrelevant_name, -0.50 * radius),
    ]


def box_rescale_conditions(scale_factors=BOX_RESCALE_FACTORS):
    """New contrast group: scale all 4 side walls symmetrically about the
    box's own horizontal center; floor and ceiling untouched. Distinct from
    box_conditions(), which nudges one wall by a fraction of the object's
    own radius."""
    return [(f"box_scaled_{scale:g}x", scale) for scale in scale_factors]


def _plane_point_normal_numpy(uid: str, environment: str, name: str) -> tuple:
    """Torch-free lookup of a named plane's (point, unit normal) as numpy
    arrays, straight from the manifest -- used both for metadata-override
    patching and for the box-rescale delta/reject bookkeeping."""
    idx = plane_index(uid, environment, name)
    plane = common.environment_source(uid, environment)["boundary_planes"][idx]
    point = np.array(plane["point"], dtype=np.float64)
    normal = np.array(plane["normal"], dtype=np.float64)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    return point, normal


def rescaled_wall_points(uid: str, environment: str, scale: float) -> dict:
    """New position for each of the 4 side walls under a symmetric rescale
    of the box about its own horizontal (x,y) center. Returns
    {wall_name: np.ndarray([x,y,z])}. Floor/ceiling are not part of
    WALL_NAMES and are therefore never touched by this function."""
    points = {name: _plane_point_normal_numpy(uid, environment, name)[0] for name in WALL_NAMES}
    center_x = 0.5 * (points["x_min"][0] + points["x_max"][0])
    center_y = 0.5 * (points["y_min"][1] + points["y_max"][1])
    center = np.array([center_x, center_y, 0.0])
    return {name: center + (points[name] - center) * scale for name in WALL_NAMES}


def patched_metadata_for_single_wall(base_metadata: dict, wall_name: str, moved_point: np.ndarray) -> dict:
    """Deep-copied metadata with normalization_cube_bounds_m updated so the
    renderer draws the box wall at its actually-shifted position. For
    wall_name == "floor" this patches floor_z_m and the cube's lower z-bound
    for data hygiene, but the external renderer's floor visual is hardcoded
    at z=0 and will not move -- see the module docstring."""
    meta = copy.deepcopy(base_metadata)
    coordinate_system = meta.setdefault("coordinate_system", {})
    bounds = coordinate_system.get("normalization_cube_bounds_m")
    if wall_name == "floor":
        coordinate_system["floor_z_m"] = float(moved_point[2])
        if bounds is not None:
            bounds["lower"][2] = float(moved_point[2])
        return meta
    if bounds is None:
        return meta
    axis = 0 if wall_name in ("x_min", "x_max") else 1
    bound_key = "lower" if wall_name in ("x_min", "y_min") else "upper"
    bounds[bound_key][axis] = float(moved_point[axis])
    return meta


def patched_metadata_for_box_rescale(base_metadata: dict, wall_points: dict) -> dict:
    """wall_points: {"x_min": [x,y,z], "x_max": ..., "y_min": ..., "y_max": ...}."""
    meta = copy.deepcopy(base_metadata)
    coordinate_system = meta.setdefault("coordinate_system", {})
    bounds = coordinate_system.get("normalization_cube_bounds_m")
    if bounds is None:
        return meta
    bounds["lower"][0] = float(wall_points["x_min"][0])
    bounds["upper"][0] = float(wall_points["x_max"][0])
    bounds["lower"][1] = float(wall_points["y_min"][1])
    bounds["upper"][1] = float(wall_points["y_max"][1])
    return meta


def build_modified_batch(batch: dict, plane_idx: int, delta: float):
    modified = common.clone_batch(batch)
    point = modified["boundary_point"][0, plane_idx].clone()
    normal = modified["boundary_normal"][0, plane_idx]
    normal_unit = normal / normal.norm().clamp_min(1e-12)
    moved_point = point + delta * normal_unit
    modified["boundary_point"][0, plane_idx] = moved_point
    return modified, moved_point, normal_unit


def build_rescaled_box_batch(batch: dict, uid: str, environment: str, scale: float):
    """Shift all 4 side walls simultaneously for a box-rescale condition.
    Returns (modified_batch, {wall_name: moved_point_tensor})."""
    import torch

    modified = common.clone_batch(batch)
    scaled_points = rescaled_wall_points(uid, environment, scale)
    moved = {}
    for wall in WALL_NAMES:
        idx = plane_index(uid, environment, wall)
        reference = modified["boundary_point"][0, idx]
        target = torch.as_tensor(scaled_points[wall], dtype=reference.dtype, device=reference.device)
        modified["boundary_point"][0, idx] = target
        moved[wall] = target
    return modified, moved


def check_rejection(batch: dict, plane_idx: int, delta: float) -> bool:
    """Reject if the moved plane would already intersect a valid point at
    observed frame 0 or 1."""
    point = batch["boundary_point"][0, plane_idx].detach().cpu().numpy()
    normal = batch["boundary_normal"][0, plane_idx].detach().cpu().numpy()
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    moved_point = point + delta * normal
    mask = batch["input_mask"][0].detach().cpu().numpy().astype(bool)
    x0 = batch["x0"][0].detach().cpu().numpy()
    x1 = batch["x1"][0].detach().cpu().numpy()
    return (
        common.plane_intersects_points(moved_point, normal, x0, mask)
        or common.plane_intersects_points(moved_point, normal, x1, mask)
    )


def observed_radius(batch: dict) -> float:
    points = batch["x0"][0].detach().cpu().numpy()
    mask = batch["input_mask"][0].detach().cpu().numpy().astype(bool)
    valid = points[mask]
    centre = valid.mean(axis=0)
    return float(np.linalg.norm(valid - centre[None], axis=-1).max())


def original_ground_truth_contact(batch: dict, uid: str, environment: str) -> dict | None:
    """Return the original simulated contact used for cohort eligibility.

    This is an evaluation-only stratification step. The ground-truth trajectory
    is never supplied to the model and no counterfactual target is constructed.
    """
    trajectory, active = common.ground_truth_trajectory(batch)
    radius = observed_radius(batch)
    planes = ("floor",) if environment == "floor" else WALL_NAMES
    candidates = []
    closest_by_plane = {}
    for plane_name in planes:
        idx = plane_index(uid, environment, plane_name)
        point = batch["boundary_point"][0, idx].detach().cpu().numpy()
        normal = batch["boundary_normal"][0, idx].detach().cpu().numpy()
        distance = min_signed_distance_series(trajectory, active, point, normal)
        closest_by_plane[plane_name] = float(distance.min())
        frames = np.flatnonzero(distance <= CONTACT_GAP_FRACTION * radius)
        if len(frames):
            candidates.append((int(frames[0]), plane_name))
    if not candidates:
        return None
    first_frame, relevant_plane = min(candidates)
    irrelevant_plane = None
    if environment == "box":
        irrelevant_plane = max(closest_by_plane, key=closest_by_plane.get)
        if irrelevant_plane == relevant_plane:
            raise AssertionError("relevant and irrelevant wall selections must differ")
    return {
        "relevant_plane": relevant_plane,
        "irrelevant_plane": irrelevant_plane,
        "ground_truth_first_contact_frame": first_frame,
        "closest_approach_by_plane_radius_normalised": {
            name: value / max(radius, 1e-8) for name, value in closest_by_plane.items()
        },
        "radius": radius,
    }


def intervention_set_is_admissible(batch: dict, uid: str, environment: str,
                                   relevant_plane: str, radius: float) -> bool:
    """The largest inward/raised move dominates the smaller one.

    Outward/lowered conditions cannot newly intersect the observed object, so a
    single 0.50r check establishes admissibility of the full paired schedule.
    """
    idx = plane_index(uid, environment, relevant_plane)
    return not check_rejection(batch, idx, 0.50 * radius)


def candidate_cases(selection: dict, rollouts_per_selected_uid: int) -> list[tuple[str, str, int]]:
    """Selected six UIDs first, followed by a deterministic expanded cohort."""
    primary = []
    seen = set()
    for record in selection["selected"]:
        rollouts = record["eligible_common_rollouts"][:rollouts_per_selected_uid]
        for rollout in rollouts:
            item = (record["uid"], record["family"], int(rollout))
            primary.append(item)
            seen.add(item)

    expanded = []
    manifest = common.load_raw_manifest()
    for row in manifest["splits"]["test"]:
        family = "soft" if row["cohort"] == "soft_inclusive" else "rigid"
        environments = row.get("environments", {})
        if "floor" not in environments or "box" not in environments:
            continue
        shared = sorted(
            set(environments["floor"]["retained_rollouts"])
            & set(environments["box"]["retained_rollouts"])
        )[:rollouts_per_selected_uid]
        for rollout in shared:
            item = (row["uid"], family, int(rollout))
            if item not in seen:
                expanded.append(item)
    random.Random(common.SELECTION_SEED).shuffle(expanded)
    return primary + expanded


def discover_contact_cohort(harness, selection: dict, *, rollouts_per_selected_uid: int,
                            target_per_family_environment: int) -> dict:
    selected = []
    exclusions = []
    counts = {(family, environment): 0 for family in ("soft", "rigid")
              for environment in ("floor", "box")}
    for uid, family, rollout in candidate_cases(selection, rollouts_per_selected_uid):
        for environment in ("floor", "box"):
            key = (family, environment)
            if counts[key] >= target_per_family_environment:
                continue
            batch = harness.batch(uid, rollout, environment)
            contact = original_ground_truth_contact(batch, uid, environment)
            if contact is None:
                exclusions.append({
                    "uid": uid, "family": family, "environment": environment,
                    "rollout": rollout, "reason": "no original simulated contact by frame 60",
                })
                continue
            if not intervention_set_is_admissible(
                batch, uid, environment, contact["relevant_plane"], contact["radius"]
            ):
                exclusions.append({
                    "uid": uid, "family": family, "environment": environment,
                    "rollout": rollout,
                    "reason": "0.50r inward/raised plane intersects observed frame 0 or 1",
                    **contact,
                })
                continue
            selected.append({
                "uid": uid, "family": family, "environment": environment,
                "rollout": rollout, **contact,
            })
            counts[key] += 1
        if all(value >= target_per_family_environment for value in counts.values()):
            break
    return {
        "schema_version": 1,
        "selection_seed": common.SELECTION_SEED,
        "split": "test",
        "selection_basis": (
            "original simulated contact plus geometric admissibility of the complete paired "
            "intervention schedule; no intervention prediction inspected"
        ),
        "rollouts_per_selected_uid": rollouts_per_selected_uid,
        "target_per_family_environment": target_per_family_environment,
        "counts": {f"{family}_{environment}": counts[(family, environment)]
                   for family in ("soft", "rigid") for environment in ("floor", "box")},
        "selected": selected,
        "exclusions": exclusions,
    }


def condition_role(name: str) -> str:
    if name == "original":
        return name
    for role in (
        "lowered_0.25r", "lowered_0.50r", "raised_0.25r", "raised_0.50r",
        "inward_0.25r", "inward_0.50r", "outward_0.25r", "outward_0.50r",
    ):
        if role in name and not name.startswith("irrelevant_wall_"):
            return role
    if name.startswith("irrelevant_wall_"):
        return "irrelevant_outward_0.50r"
    return name


def summarise_completed_results(output_root: Path) -> dict:
    import statistics

    records = [json.loads(path.read_text()) for path in output_root.rglob("provenance.json")]
    groups = {}
    for family in ("soft", "rigid"):
        for environment in ("floor", "box"):
            cases = [record for record in records
                     if record["family"] == family and record["environment"] == environment]
            if not cases:
                continue
            by_condition = {}
            roles = sorted({condition_role(condition["condition"])
                            for case in cases for condition in case["conditions"]})
            for role in roles:
                conditions = [condition for case in cases for condition in case["conditions"]
                              if condition_role(condition["condition"]) == role]
                contact_frames = [condition["predicted_first_contact_frame"] for condition in conditions
                                  if condition.get("predicted_first_contact_frame", -1) >= 0]
                point_changes = [
                    statistics.fmean(condition["point_trajectory_change_by_frame"][2:])
                    for condition in conditions
                ]
                by_condition[role] = {
                    "cases": len(conditions),
                    "predicted_contacts": len(contact_frames),
                    "median_first_contact_frame": (
                        float(statistics.median(contact_frames)) if contact_frames else None
                    ),
                    "mean_point_trajectory_change_radius_normalised": float(statistics.fmean(point_changes)),
                    "wall_normal_reversals": sum(
                        bool(condition.get("wall_normal_reversal_after_contact"))
                        for condition in conditions
                    ),
                    "separations_above_0.01r": sum(
                        (condition.get("maximum_separation_after_contact_radius_normalised") or 0.0) > 0.01
                        for condition in conditions
                    ),
                    "maximum_pre_projection_penetration_radius_normalised": max(
                        condition.get("maximum_penetration_depth_pre_projection", 0.0)
                        / max(condition["radius"], 1e-8)
                        for condition in conditions
                    ),
                }

            ordered = (
                ["raised_0.50r", "raised_0.25r", "original", "lowered_0.25r", "lowered_0.50r"]
                if environment == "floor" else
                ["inward_0.50r", "inward_0.25r", "original", "outward_0.25r", "outward_0.50r"]
            )
            monotonic = 0
            contact_responsive = 0
            for case in cases:
                timing = {
                    condition_role(condition["condition"]): (
                        condition["predicted_first_contact_frame"]
                        if condition["predicted_first_contact_frame"] >= 0 else common.TOTAL_FRAMES
                    )
                    for condition in case["conditions"]
                }
                values = [timing[role] for role in ordered]
                monotonic += all(left <= right for left, right in zip(values, values[1:]))
                contact_responsive += any(value < common.TOTAL_FRAMES for value in values)

            groups[f"{family}_{environment}"] = {
                "cases": len(cases),
                "unique_uids": len({case["uid"] for case in cases}),
                "directionally_monotonic_contact_timing": monotonic,
                "cases_with_any_predicted_relevant_plane_contact": contact_responsive,
                "conditions": by_condition,
            }
    return {"experiment": EXPERIMENT, "completed_cases": len(records), "groups": groups}


def run_condition(harness, batch_original: dict, uid: str, environment: str, family: str,
                   rollout: int, condition_name: str, plane_name, delta,
                   original_prediction, out_dir: Path) -> dict:
    if condition_name == "original":
        prediction = original_prediction
        rejected = False
        if plane_name is None:
            moved_point = moved_normal = None
            idx = None
        else:
            idx = plane_index(uid, environment, plane_name)
            moved_point = batch_original["boundary_point"][0, idx].detach().cpu().numpy()
            moved_normal = batch_original["boundary_normal"][0, idx].detach().cpu().numpy()
    else:
        idx = plane_index(uid, environment, plane_name)
        rejected = check_rejection(batch_original, idx, delta)
        if rejected:
            return {
                "condition": condition_name, "status": "rejected",
                "reason": "moved plane intersects a valid point at observed frame 0 or 1",
                "plane": plane_name, "delta": delta,
            }
        modified_batch, moved_point_t, moved_normal_t = build_modified_batch(batch_original, idx, delta)
        prediction = common.predict_rich(harness, modified_batch)
        moved_point = moved_point_t.detach().cpu().numpy()
        moved_normal = moved_normal_t.detach().cpu().numpy()

    radius = prediction.radius
    mask = prediction.active_point_mask
    pre = prediction.pre_projection_future  # [59,N,3]
    post = prediction.post_projection_future
    x0 = batch_original["x0"][0].detach().cpu().numpy()
    x1 = batch_original["x1"][0].detach().cpu().numpy()
    pre_full = np.concatenate((x0[None], x1[None], pre), axis=0)
    post_full = np.concatenate((x0[None], x1[None], post), axis=0)

    metrics = {}
    if moved_point is not None:
        pre_dist = min_signed_distance_series(pre_full, mask, moved_point, moved_normal)
        post_dist = min_signed_distance_series(post_full, mask, moved_point, moved_normal)
        contact_frames = np.flatnonzero(pre_dist <= CONTACT_GAP_FRACTION * radius)
        first_contact = int(contact_frames[0]) if len(contact_frames) else -1
        com_original = common.masked_com(original_prediction.trajectory[0], mask)
        com_modified = common.masked_com(post_full, mask)
        com_change = np.linalg.norm(com_modified - com_original, axis=-1) / max(radius, 1e-8)
        point_change = (
            np.linalg.norm(post_full - original_prediction.trajectory[0], axis=-1) * mask[None]
        ).sum(-1) / np.clip(mask.sum(), 1, None) / max(radius, 1e-8)
        tangential = 0.0
        if len(contact_frames) > 1:
            delta_com = np.diff(com_modified[contact_frames], axis=0)
            normal_component = (delta_com @ moved_normal)[:, None] * moved_normal[None]
            tangential = float(np.linalg.norm(delta_com - normal_component, axis=-1).sum())
        reversal = False
        separation = None
        contact_run = 0
        if first_contact >= 0:
            com_normal = (com_modified - moved_point[None]) @ moved_normal
            normal_step = np.diff(com_normal)
            approached = bool((normal_step[:max(first_contact, 1)] < 0).any())
            away = normal_step[first_contact:]
            reversal = approached and any(
                away[index] > 0 and away[index + 1] > 0
                for index in range(max(0, len(away) - 1))
            )
            separation = float(
                max(0.0, post_dist[first_contact:].max() - post_dist[first_contact])
                / max(radius, 1e-8)
            )
            contact_mask = pre_dist <= CONTACT_GAP_FRACTION * radius
            cursor = first_contact
            while cursor < len(contact_mask) and contact_mask[cursor]:
                contact_run += 1
                cursor += 1
        metrics = {
            "predicted_first_contact_frame": first_contact,
            "minimum_signed_distance_pre_projection": float(pre_dist.min()),
            "penetrating_frame_rate_pre_projection": float((pre_dist < 0).mean()),
            "maximum_penetration_depth_pre_projection": float(np.clip(-pre_dist, 0, None).max()),
            "post_projection_penetration": float(post_dist.min()),
            "com_trajectory_change_by_frame": com_change.tolist(),
            "point_trajectory_change_by_frame": point_change.tolist(),
            "contact_position_relative_to_moved_plane": (
                float((com_modified[first_contact] - moved_point) @ moved_normal) if first_contact >= 0 else None
            ),
            "tangential_displacement_during_contact": tangential,
            "wall_normal_reversal_after_contact": reversal,
            "maximum_separation_after_contact_radius_normalised": separation,
            "contact_run_length_frames": contact_run,
            "route_changed_vs_original": prediction.route != original_prediction.route,
        }

    dt = float(batch_original["dt"][0].detach().cpu())
    npz_path = out_dir / condition_name / "predicted_trajectory.npz"
    common.atomic_savez(npz_path, **prediction.to_npz_arrays(dt=dt))
    return {
        "condition": condition_name, "status": "success", "plane": plane_name, "delta": delta,
        **prediction.to_provenance(), **metrics,
    }


def run_box_rescale_condition(harness, batch_original: dict, uid: str, environment: str, family: str,
                               rollout: int, condition_name: str, scale: float,
                               original_prediction, out_dir: Path) -> dict:
    """Sibling of run_condition() for the box-rescale contrast group, which
    moves all 4 side walls at once instead of a single plane."""
    wall_indices = {wall: plane_index(uid, environment, wall) for wall in WALL_NAMES}
    scaled_points = rescaled_wall_points(uid, environment, scale)
    deltas = {}
    for wall in WALL_NAMES:
        point, normal = _plane_point_normal_numpy(uid, environment, wall)
        deltas[wall] = float(np.dot(scaled_points[wall] - point, normal))

    if any(check_rejection(batch_original, wall_indices[wall], deltas[wall]) for wall in WALL_NAMES):
        return {
            "condition": condition_name, "status": "rejected",
            "reason": "a rescaled box wall intersects a valid point at observed frame 0 or 1",
            "scale": scale, "wall_deltas": deltas,
        }

    modified_batch, moved_points = build_rescaled_box_batch(batch_original, uid, environment, scale)
    prediction = common.predict_rich(harness, modified_batch)

    radius = prediction.radius
    mask = prediction.active_point_mask
    pre = prediction.pre_projection_future
    post = prediction.post_projection_future
    x0 = batch_original["x0"][0].detach().cpu().numpy()
    x1 = batch_original["x1"][0].detach().cpu().numpy()
    pre_full = np.concatenate((x0[None], x1[None], pre), axis=0)
    post_full = np.concatenate((x0[None], x1[None], post), axis=0)

    boundary_points = np.stack([moved_points[wall].detach().cpu().numpy() for wall in WALL_NAMES])
    boundary_normals = np.stack([_plane_point_normal_numpy(uid, environment, wall)[1] for wall in WALL_NAMES])
    boundary_mask = np.ones(len(WALL_NAMES), dtype=bool)

    pre_dist = common.min_boundary_distance(pre_full, mask, boundary_points, boundary_normals, boundary_mask)
    post_dist = common.min_boundary_distance(post_full, mask, boundary_points, boundary_normals, boundary_mask)
    contact_frames = np.flatnonzero(pre_dist <= CONTACT_GAP_FRACTION * radius)
    first_contact = int(contact_frames[0]) if len(contact_frames) else -1

    com_original = common.masked_com(original_prediction.trajectory[0], mask)
    com_modified = common.masked_com(post_full, mask)
    com_change = np.linalg.norm(com_modified - com_original, axis=-1) / max(radius, 1e-8)
    point_change = (
        np.linalg.norm(post_full - original_prediction.trajectory[0], axis=-1) * mask[None]
    ).sum(-1) / np.clip(mask.sum(), 1, None) / max(radius, 1e-8)

    metrics = {
        "predicted_first_contact_frame": first_contact,
        "minimum_signed_distance_pre_projection": float(pre_dist.min()),
        "penetrating_frame_rate_pre_projection": float((pre_dist < 0).mean()),
        "maximum_penetration_depth_pre_projection": float(np.clip(-pre_dist, 0, None).max()),
        "post_projection_penetration": float(post_dist.min()),
        "com_trajectory_change_by_frame": com_change.tolist(),
        "point_trajectory_change_by_frame": point_change.tolist(),
        "contact_position_relative_to_moved_plane": None,
        "tangential_displacement_during_contact": None,
        "route_changed_vs_original": prediction.route != original_prediction.route,
    }

    dt = float(batch_original["dt"][0].detach().cpu())
    npz_path = out_dir / condition_name / "predicted_trajectory.npz"
    common.atomic_savez(npz_path, **prediction.to_npz_arrays(dt=dt))
    return {
        "condition": condition_name, "status": "success", "scale": scale,
        "wall_deltas": deltas,
        "wall_points_m": {wall: moved_points[wall].detach().cpu().tolist() for wall in WALL_NAMES},
        **prediction.to_provenance(), **metrics,
    }


def run_case(harness, ledger, *, uid: str, family: str, environment: str, rollout: int,
             relevant_plane: str, irrelevant_plane: str | None,
             ground_truth_first_contact_frame: int,
             mode: str, resolution: int, do_render: bool, overwrite: bool) -> dict:
    case_id = f"{family}/{uid}/{environment}/rollout_{rollout:02d}"
    if not overwrite and ledger.status(case_id) == "success":
        return {"case_id": case_id, "status": "skipped_already_done"}
    out_dir = common.case_dir(EXPERIMENT, family, uid, environment, rollout, "")
    started = time.time()
    try:
        batch = harness.batch(uid, rollout, environment)
        original_prediction = common.predict_rich(harness, batch)
        radius = original_prediction.radius

        condition_results = [run_condition(
            harness, batch, uid, environment, family, rollout, "original", relevant_plane, 0.0,
            original_prediction, out_dir,
        )]

        if environment == "floor":
            for name, delta in floor_conditions(radius)[1:]:
                condition_results.append(run_condition(
                    harness, batch, uid, environment, family, rollout, name, "floor", delta,
                    original_prediction, out_dir,
                ))
        else:
            for name, plane_name, delta in box_conditions(
                radius, relevant_plane, irrelevant_plane
            )[1:]:
                condition_results.append(run_condition(
                    harness, batch, uid, environment, family, rollout, name, plane_name, delta,
                    original_prediction, out_dir,
                ))
            common.atomic_write_json(out_dir / "wall_selection.json", {
                "relevant_wall": relevant_plane, "irrelevant_wall": irrelevant_plane,
                "original_ground_truth_first_contact_frame": ground_truth_first_contact_frame,
                "selection_rule": (
                    "relevant := first contacted side wall in the original simulated trajectory; "
                    "irrelevant := side wall with greatest closest approach in that trajectory. "
                    "Neither selection uses an intervention prediction."
                ),
            })

        original_contact = condition_results[0].get("predicted_first_contact_frame", -1)
        for result in condition_results:
            intervention_contact = result.get("predicted_first_contact_frame", -1)
            result["contact_time_shift_vs_original"] = (
                int(intervention_contact - original_contact)
                if original_contact >= 0 and intervention_contact >= 0 else None
            )

        if do_render:
            metadata_path = common.metadata_path_for(uid, environment)
            base_metadata = json.loads(metadata_path.read_text())
            glb_path = common.glb_path_for_uid(uid)
            for result in condition_results:
                if result["status"] != "success":
                    continue
                condition_dir = out_dir / result["condition"]
                npz_path = condition_dir / "predicted_trajectory.npz"
                render_dir = condition_dir / "render"

                render_metadata_path = metadata_path
                if result["condition"] != "original":
                    override = None
                    if "wall_points_m" in result:  # box-rescale condition
                        override = patched_metadata_for_box_rescale(
                            base_metadata,
                            {wall: np.array(points) for wall, points in result["wall_points_m"].items()},
                        )
                    elif result.get("plane"):
                        point, normal = _plane_point_normal_numpy(uid, environment, result["plane"])
                        moved_point = point + result["delta"] * normal
                        override = patched_metadata_for_single_wall(base_metadata, result["plane"], moved_point)
                    if override is not None:
                        render_metadata_path = condition_dir / "metadata_override.json"
                        common.atomic_write_json(render_metadata_path, override)

                render_record = common.render_case(
                    npz_path, render_metadata_path, render_dir, mesh_path=glb_path,
                    mode=mode, resolution=resolution, source_rollout_index=rollout,
                )
                if render_record.get("ok") and Path(render_record["frames_dir"]).is_dir():
                    common.build_keyframe_strip(
                        Path(render_record["frames_dir"]), out_dir / result["condition"] / "keyframe_strip.png",
                        title_lines=[
                            f"uid={uid} family={family} env={environment} rollout={rollout} "
                            f"condition={result['condition']}",
                        ],
                    )
                result["render_ok"] = render_record.get("ok")

        provenance = common.provenance_header(device=harness.device, extra={
            "case_id": case_id, "experiment": EXPERIMENT,
            "uid": uid, "family": family, "environment": environment, "rollout": rollout,
            "cohort_selection": {
                "relevant_plane": relevant_plane,
                "irrelevant_plane": irrelevant_plane,
                "original_ground_truth_first_contact_frame": ground_truth_first_contact_frame,
                "complete_intervention_set_admissible": True,
            },
            "conditions": condition_results,
            "metric_definitions": BOUNDARY_METRIC_DEFINITIONS,
            "elapsed_seconds": round(time.time() - started, 3),
            "status": "success",
        })
        common.atomic_write_json(out_dir / "provenance.json", provenance)
        ledger.record(case_id, "success", elapsed_seconds=provenance["elapsed_seconds"])
        return {"case_id": case_id, "status": "success", "conditions": len(condition_results)}
    except Exception as error:
        failure = {"case_id": case_id, "status": "failed", "error": repr(error), "traceback": traceback.format_exc()}
        common.atomic_write_json(out_dir / "failure.json", failure)
        ledger.record(case_id, "failed", error=repr(error))
        return failure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument(
        "--rollouts-per-selected-uid", type=int,
        default=DEFAULT_ROLLOUTS_PER_SELECTED_UID,
    )
    parser.add_argument(
        "--target-per-family-environment", type=int,
        default=DEFAULT_TARGET_PER_FAMILY_ENVIRONMENT,
    )
    args = parser.parse_args()

    selection = common.load_selection()
    try:
        harness = common.Harness.load(device=args.device)
    except Exception as error:
        print(f"[warn] falling back to cpu: {error!r}", file=sys.stderr)
        harness = common.Harness.load(device="cpu")
    ledger = common.CaseLedger(common.OUTPUT_ROOT / EXPERIMENT / "ledger.jsonl")

    cohort = discover_contact_cohort(
        harness, selection,
        rollouts_per_selected_uid=args.rollouts_per_selected_uid,
        target_per_family_environment=args.target_per_family_environment,
    )
    cohort_path = common.OUTPUT_ROOT / EXPERIMENT / "contact_cohort.json"
    common.atomic_write_json(cohort_path, cohort)
    print(f"Contact cohort: {cohort['counts']} (wrote {cohort_path})", flush=True)
    if args.discover_only:
        return 0

    cases = cohort["selected"]
    if args.limit:
        cases = cases[: args.limit]

    results = []
    for index, case in enumerate(cases, 1):
        uid = case["uid"]
        family = case["family"]
        environment = case["environment"]
        rollout = case["rollout"]
        print(f"[{index}/{len(cases)}] {family} {uid} {environment} rollout {rollout}", flush=True)
        result = run_case(
            harness, ledger, uid=uid, family=family, environment=environment, rollout=rollout,
            relevant_plane=case["relevant_plane"],
            irrelevant_plane=case["irrelevant_plane"],
            ground_truth_first_contact_frame=case["ground_truth_first_contact_frame"],
            mode=args.mode, resolution=args.resolution, do_render=not args.skip_render,
            overwrite=args.overwrite,
        )
        results.append(result)
        print(f"  -> {result['status']}", flush=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "skipped_already_done": sum(1 for r in results if r["status"] == "skipped_already_done"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "cohort_counts": cohort["counts"],
        "cohort_path": str(cohort_path),
    }
    common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "run_summary.json", summary)
    result_summary = summarise_completed_results(common.OUTPUT_ROOT / EXPERIMENT)
    common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "result_summary.json", result_summary)
    print(f"Done: {summary}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
