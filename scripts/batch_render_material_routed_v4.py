#!/usr/bin/env python3
"""Export and render selected v4 rollouts with deterministic soft projection.

The job matrix is ``split / family / UID / {floor,box} / rollout_00..03``.
Each predicted NPZ and its renderer files live beside the final MP4 so runs
can be audited or resumed independently.  Test inference is authorized here
only because this script passes the exporter acknowledgement explicitly.

Every rollout directory receives, subject to ``--stages``:

``predicted_trajectory.npz``       routed multi-bounce prediction
``rollout_00_overlay.mp4``         prediction, textured mesh plus exact points
``rollout_00_mesh.mp4``            prediction, textured mesh only
``ground_truth/``                  the same pair for the frozen solver rollout
``frames/frame_00.png``            first frame, mesh only, unannotated
``frames/frame_00_force.png``      the same first frame with the impulse drawn

All four videos of one rollout are rendered through a single camera computed
over the union of the predicted and solver trajectories, so prediction and
ground truth line up frame for frame.  This needs the renderer flags added by
``scripts/patches/render_trajectory_video_shared_camera.patch``.

Frame zero is an observed model input and is bit-identical to the solver, so one
still is produced from the prediction and describes both.  The second frame is
not kept: at 1/30 s it differs from the first by under two pixels.

The selected deformation checkpoint was trained and validated on the floor-only
pure-soft cohort.  Box videos and rigid-object videos are therefore rendering
outputs for diagnostic extrapolation, not validation evidence for that model.
Training-split videos are likewise a memorization view, not held-out evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/manifests/rigid_multiboundary_v2.json"
DEFAULT_BANK_MANIFEST = ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json"
DEFAULT_RENDERER = Path("/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py")
DEFAULT_GLB_ROOT = ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects"
DEFAULT_CHECKPOINT = ROOT / "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt"
DEFAULT_VIDEO_ROOT = ROOT / "video/material_routed_directional_mvp_v4_multibounce_projected"
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
DEFAULT_CACHE_ROOT = DEFAULT_VIDEO_ROOT / ".render_cache"
ROLLOUTS = 4
# The renderer's fixed three-quarter rig, needed to test whether a trajectory
# fits inside a camera that was framed for a different trajectory.
CAMERA_OFFSET = np.array([2.25, -2.25, 1.75])
HALF_FOV_TANGENT = 18.0 / 58.0
STAGES = ("predicted", "predicted_mesh", "ground_truth", "ground_truth_mesh", "frames", "force")


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=ROOT / "new_datasets")
    value.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    value.add_argument(
        "--cache-root", type=Path, default=DEFAULT_CACHE_ROOT,
        help="Writable local Blender/cache workspace; never defaults to the lab /cs filesystem",
    )
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    value.add_argument("--bank-manifest", type=Path, default=DEFAULT_BANK_MANIFEST)
    value.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    value.add_argument("--glb-root", type=Path, default=DEFAULT_GLB_ROOT)
    value.add_argument("--renderer", type=Path, default=DEFAULT_RENDERER)
    value.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    value.add_argument("--device", default="cuda")
    value.add_argument("--mode", choices=("points", "mesh", "overlay"), default="overlay")
    value.add_argument("--resolution", type=int, default=512)
    value.add_argument(
        "--splits", nargs="+", choices=("train", "validation", "test"),
        default=("validation", "test"),
    )
    value.add_argument(
        "--objects-per-split", type=int,
        help="Render at most this many objects in each split, balanced across soft and rigid cohorts",
    )
    value.add_argument(
        "--train-objects-per-family", type=int, default=10,
        help="Training objects to render from each of the soft and rigid cohorts",
    )
    value.add_argument(
        "--stages", nargs="+", choices=STAGES, default=STAGES,
        help="Artifacts to produce; earlier stages are reused when they already exist",
    )
    value.add_argument(
        "--camera", choices=("prediction", "union", "independent"), default="prediction",
        help=(
            "prediction: ground truth adopts the framing the prediction video already has, "
            "so existing videos need no re-render; union: frame both together, which "
            "re-renders the prediction; independent: every render frames itself"
        ),
    )
    value.add_argument(
        "--no-shared-camera", dest="camera", action="store_const", const="independent",
        help="Alias for --camera independent",
    )
    value.add_argument(
        "--families", nargs="+", choices=("soft", "rigid"), default=("soft", "rigid"),
        help="Restrict the matrix to these cohorts",
    )
    value.add_argument(
        "--boundaries", nargs="+", choices=("floor", "box"), default=("floor", "box"),
        help="Restrict the matrix to these environments",
    )
    value.add_argument(
        "--no-draw-container", dest="draw_container", action="store_false",
        help="Do not send the manifest cube to the renderer; box walls then depend on dataset metadata",
    )
    value.add_argument(
        "--allow-invalid-trajectory", action="store_true",
        help="Render trajectories the renderer rejects for collapsing or expanding past its guard",
    )
    value.add_argument("--overwrite", action="store_true")
    value.add_argument("--keep-frames", action="store_true")
    value.add_argument("--dry-run", action="store_true", help="List the job matrix and exit")
    value.add_argument(
        "--report", default="batch_report.json",
        help="Report filename under the video root; name it per run so earlier reports survive",
    )
    return value


def require(path: Path, label: str, *, directory: bool = False) -> Path:
    path = path.resolve()
    if (not path.is_dir() if directory else not path.is_file()):
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def family(row: dict) -> str:
    return "soft" if row["cohort"] in {"soft_inclusive", "pure_soft"} else "rigid"


def chosen_rows(rows: list[dict], limit: int | None) -> list[dict]:
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("--objects-per-split must be positive")
    soft = [row for row in rows if family(row) == "soft"]
    rigid = [row for row in rows if family(row) == "rigid"]
    soft_count = min(len(soft), (limit + 1) // 2)
    rigid_count = min(len(rigid), limit - soft_count)
    # If one cohort is smaller, fill the remaining budget from the other.
    remaining = limit - soft_count - rigid_count
    soft_count = min(len(soft), soft_count + remaining)
    remaining = limit - soft_count - rigid_count
    rigid_count = min(len(rigid), rigid_count + remaining)
    selected = soft[:soft_count] + rigid[:rigid_count]
    return sorted(selected, key=lambda row: row["uid"])


def renderable(row: dict, glb_root: Path) -> bool:
    """A row that can produce the full mesh, ground-truth and stills set."""
    environments = row.get("environments", {})
    return (
        (glb_root / row["uid"] / "asset.glb").is_file()
        and all(name in environments for name in ("floor", "box"))
        and all(
            set(range(ROLLOUTS)) <= set(environments[name]["retained_rollouts"])
            for name in ("floor", "box")
        )
    )


def training_rows(rows: list[dict], per_family: int, glb_root: Path) -> list[dict]:
    """Pick equal soft and rigid training objects that can be fully rendered.

    Selection is the lowest UIDs among the eligible rows, so re-running the
    batch after downloading more assets keeps the earlier choices stable.
    """
    if per_family <= 0:
        raise ValueError("--train-objects-per-family must be positive")
    selected: list[dict] = []
    for name in ("soft", "rigid"):
        eligible = sorted(
            (row for row in rows if family(row) == name and renderable(row, glb_root)),
            key=lambda row: row["uid"],
        )
        if len(eligible) < per_family:
            missing = sorted(
                row["uid"] for row in rows
                if family(row) == name and not (glb_root / row["uid"] / "asset.glb").is_file()
            )
            raise SystemExit(
                f"Only {len(eligible)} training {name} objects can be rendered, "
                f"{per_family} were requested. {len(missing)} training {name} UIDs have no "
                f"asset.glb under {glb_root}. Fetch them first:\n"
                f"  python scripts/download_missing_rigid_objaverse_glbs.py "
                f"--splits train --cohorts {'soft' if name == 'soft' else 'rigid'}"
            )
        selected.extend(eligible[:per_family])
    return sorted(selected, key=lambda row: row["uid"])


def jobs(manifest: dict, args: argparse.Namespace, glb_root: Path):
    for split in args.splits:
        rows = manifest["splits"][split]
        rows = (
            training_rows(rows, args.train_objects_per_family, glb_root)
            if split == "train" else chosen_rows(rows, args.objects_per_split)
        )
        for row in rows:
            if family(row) not in args.families:
                continue
            for environment in args.boundaries:
                source = row.get("environments", {}).get(environment)
                if source is None:
                    continue
                for rollout in range(ROLLOUTS):
                    if rollout not in source["retained_rollouts"]:
                        continue
                    yield split, row, environment, rollout, source


def run(command: list[str], environment: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)


def supports_shared_camera(renderer: Path) -> bool:
    completed = subprocess.run(
        [sys.executable, str(renderer), "--help"],
        check=False, capture_output=True, text=True,
    )
    return "--camera-target" in completed.stdout


def shared_camera(paths: list[Path]) -> tuple[list[str], str]:
    """Frame every supplied trajectory of one rollout with a single camera.

    This mirrors the renderer's own rule, widened to the union of the
    trajectories so neither the prediction nor the solver leaves the frame.
    """
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for path in paths:
        with np.load(path, allow_pickle=False) as loaded:
            points = loaded["point_positions"].reshape(-1, 3)
        lower = np.minimum(lower, points.min(0))
        upper = np.maximum(upper, points.max(0))
    target = 0.5 * (lower + upper)
    scale = max(float(np.max(upper - lower)), 0.25)
    return [number(value) for value in target], number(scale)


def container_bounds(source: dict) -> list[str] | None:
    """Derive the physical cube from the manifest's axis-aligned boundary planes.

    The packaged soft runs were simulated inside the cube but their metadata
    omits the collider block the renderer looks for, so every soft box video
    came out looking like a floor video.  The manifest is the authority on what
    was actually simulated, and it is also what the quality analysis scores
    against, so the drawn container and the measured one now agree.
    """
    planes = source.get("boundary_planes") or []
    lower: dict[int, float] = {}
    upper: dict[int, float] = {}
    for plane in planes:
        normal = plane["normal"]
        axes = [index for index, value in enumerate(normal) if value]
        if len(axes) != 1:
            return None
        axis = axes[0]
        (lower if normal[axis] > 0 else upper)[axis] = float(plane["point"][axis])
    if len(lower) != 3 or len(upper) != 3:
        return None
    return [number(lower[axis]) for axis in range(3)] + [number(upper[axis]) for axis in range(3)]


def number(value: float) -> str:
    """Format a float for argparse without an exponent.

    ``repr`` renders a small magnitude as ``-2.5e-05``.  argparse only treats a
    leading ``-`` as a negative number when it matches its plain-decimal
    pattern, so an exponent makes the value look like an option flag and the
    renderer rejects the whole argument.
    """
    return f"{float(value):.12f}"


def manifest_camera(path: Path) -> tuple[list[str], str]:
    """Read the framing a previous render recorded beside its video."""
    document = json.loads(path.read_text())
    return (
        [number(value) for value in document["camera_target"]],
        number(document["camera_scene_scale"]),
    )


def frame_contains(camera: tuple[list[str], str], path: Path, margin: float = 0.98) -> bool:
    """Say whether a trajectory stays inside an existing camera's view cone.

    Reproduces the renderer's rig: a 58 mm lens on a 36 mm sensor placed at
    ``target + scale * CAMERA_OFFSET`` looking at the target.  Used to decide
    whether the solver rollout can safely borrow the prediction's framing.
    """
    target = np.asarray([float(value) for value in camera[0]])
    scale = float(camera[1])
    with np.load(path, allow_pickle=False) as loaded:
        points = loaded["point_positions"].reshape(-1, 3)
    position = target + scale * CAMERA_OFFSET
    view = target - position
    view = view / np.linalg.norm(view)
    relative = points - position
    # Summed products rather than a matmul: the macOS Accelerate BLAS backend
    # raises spurious floating-point warnings for this shape.
    depth = (relative * view).sum(-1)
    if np.any(depth <= 0):
        return False
    lateral = np.linalg.norm(relative - depth[:, None] * view, axis=1)
    return bool(np.all(lateral <= margin * depth * HALF_FOV_TANGENT))


def render_command(
    args: argparse.Namespace, trajectory: Path, metadata: Path, output_dir: Path,
    mode: str, rollout: int, glb: Path, camera: tuple[list[str], str] | None,
    container: list[str] | None, keep_frames: bool,
) -> list[str]:
    command = [
        sys.executable, str(args.renderer), "--trajectory-file", str(trajectory),
        "--metadata-file", str(metadata), "--mode", mode,
        "--source-rollout-index", str(rollout), "--blender", str(args.blender),
        "--rollout-index", "0", "--resolution", str(args.resolution),
        "--output-dir", str(output_dir), "--cache-dir", str(args.cache_root),
    ]
    if mode in {"mesh", "overlay"}:
        command.extend(("--mesh-file", str(glb), "--mesh-coordinate-mode", "fit"))
    if camera is not None:
        target, scale = camera
        command.extend(("--camera-target", *target, "--camera-scale", scale))
    if container is not None:
        command.extend(("--container-bounds", *container))
    if keep_frames:
        command.append("--keep-frames")
    if args.allow_invalid_trajectory:
        command.append("--allow-invalid-trajectory")
    return command


def collect_frames(frames_dir: Path, output_dir: Path, keep: bool) -> list[Path]:
    """Lift frame zero out of a kept PNG sequence."""
    candidate = frames_dir / "frame_0001.png"
    if not candidate.is_file():
        raise FileNotFoundError(f"renderer did not keep {candidate}")
    destination = output_dir / "frame_00.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, destination)
    if not keep:
        shutil.rmtree(frames_dir, ignore_errors=True)
    return [destination]


def main() -> int:
    args = parser().parse_args()
    dataset = require(args.dataset, "dataset", directory=True)
    glb_root = require(args.glb_root, "GLB root", directory=True)
    args.renderer = require(args.renderer, "renderer")
    args.blender = require(args.blender, "Blender executable")
    manifest_path = require(args.manifest, "multiboundary manifest")
    bank_manifest = require(args.bank_manifest, "bank manifest")
    checkpoint = require(args.checkpoint, "deformation checkpoint")
    manifest = json.loads(manifest_path.read_text())
    stages = set(args.stages)
    output_root = args.video_root.resolve()
    args.cache_root = args.cache_root.resolve()
    use_camera = args.camera != "independent"
    if use_camera and not supports_shared_camera(args.renderer):
        raise SystemExit(
            f"{args.renderer} does not accept --camera-target, so prediction and ground truth "
            "would be framed differently. Apply "
            "scripts/patches/render_trajectory_video_shared_camera.patch, or pass "
            "--no-shared-camera to accept mismatched framing."
        )

    matrix = list(jobs(manifest, args, glb_root))
    if args.dry_run:
        print(json.dumps({
            "jobs": len(matrix),
            "objects": len({(split, row["uid"]) for split, row, _, _, _ in matrix}),
            "by_split_family": {
                f"{split}/{name}": count for (split, name), count in sorted(Counter(
                    (split, family(row)) for split, row, _, _, _ in matrix
                ).items())
            },
            "stages": sorted(stages),
            "camera": args.camera,
        }, indent=2))
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    exporter = ROOT / "scripts/export_material_routed_deformation_trajectory.py"
    truth_exporter = ROOT / "scripts/export_ground_truth_trajectory.py"
    annotator = ROOT / "scripts/render_force_annotation.py"
    summary, failures = [], []

    for split, row, boundary, rollout, source in matrix:
        uid = row["uid"]
        output_dir = output_root / split / family(row) / uid / boundary / f"rollout_{rollout:02d}"
        truth_dir = output_dir / "ground_truth"
        frames_dir = output_dir / "frames"
        prediction = output_dir / "predicted_trajectory.npz"
        truth = truth_dir / "ground_truth_trajectory.npz"
        metadata = dataset / source["source_root"] / source["metadata"]
        # The supplied backupsoft bundle has textured assets for soft objects
        # only.  Rigid rows still get an exact point video when their GLB is
        # absent, which keeps the mixed-cohort batch complete.
        glb = glb_root / uid / "asset.glb"
        textured = glb.is_file()
        point_mode = args.mode if textured else "points"
        produced, skipped = [], []
        if not metadata.is_file():
            failures.append({"uid": uid, "split": split, "environment": boundary, "rollout": rollout, "error": "missing input", "paths": [str(metadata)]})
            continue
        output_dir.mkdir(parents=True, exist_ok=True)

        def wanted(stage: str, target: Path) -> bool:
            if stage not in stages:
                return False
            if target.exists() and not args.overwrite:
                skipped.append(stage)
                return False
            return True

        try:
            if wanted("predicted", prediction) or not prediction.is_file():
                run([
                    sys.executable, str(exporter), "--dataset", str(dataset),
                    "--manifest", str(manifest_path), "--bank-manifest", str(bank_manifest),
                    "--split", split, "--allow-sealed-test", "--checkpoint", str(checkpoint),
                    "--uid", uid, "--environment", boundary, "--rollout", str(rollout),
                    "--device", args.device, "--output", str(prediction),
                ], environment)
                produced.append("predicted")
            # The solver trajectory is also half of the shared framing, so it is
            # exported whenever the camera is shared.  Otherwise a run that adds
            # only the new artifacts would frame itself differently from the run
            # that later adds the ground-truth videos.
            needs_truth = use_camera or bool(stages & {"ground_truth", "ground_truth_mesh"})
            if needs_truth and (wanted("ground_truth", truth) or not truth.is_file()):
                truth_dir.mkdir(parents=True, exist_ok=True)
                run([
                    sys.executable, str(truth_exporter), "--dataset", str(dataset),
                    "--manifest", str(manifest_path), "--split", split, "--uid", uid,
                    "--environment", boundary, "--rollout", str(rollout), "--output", str(truth),
                ], environment)
                produced.append("ground_truth_trajectory")

            container = container_bounds(source) if args.draw_container else None
            predicted_manifest = output_dir / f"rollout_00_{point_mode}.json"
            camera, reframed = None, False
            if args.camera == "union":
                camera = shared_camera([prediction] + ([truth] if truth.is_file() else []))
            elif args.camera == "prediction" and predicted_manifest.is_file():
                # Borrow the framing the prediction video already has so it never
                # needs re-rendering, unless the solver rollout would fall outside
                # that frame -- then widen both and redo the prediction as well.
                camera = manifest_camera(predicted_manifest)
                if truth.is_file() and not frame_contains(camera, truth):
                    camera = shared_camera([prediction, truth])
                    reframed = True

            renders = [
                ("predicted", output_dir, prediction, point_mode, False),
                ("predicted_mesh", output_dir, prediction, "mesh", "frames" in stages),
                ("ground_truth", truth_dir, truth, point_mode, False),
                ("ground_truth_mesh", truth_dir, truth, "mesh", False),
            ]
            for stage, directory, trajectory, mode, keep in renders:
                # A widened frame must reach the prediction video even when this
                # run was not asked to produce predictions, or the pair would be
                # left on two different cameras.
                forced = reframed and stage == "predicted"
                if not forced and stage not in stages:
                    continue
                if mode == "mesh" and not textured:
                    skipped.append(f"{stage}:no_glb")
                    continue
                video = directory / f"rollout_00_{mode}.mp4"
                if not forced and not wanted(stage, video):
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                run(render_command(
                    args, trajectory, metadata, directory, mode, rollout, glb, camera,
                    container, keep or args.keep_frames,
                ), environment)
                produced.append(f"{stage}:reframed" if forced else stage)
                if keep:
                    collect_frames(
                        directory / f".rollout_00_{mode}_frames", frames_dir, args.keep_frames,
                    )
                    produced.append("frames")
                # A first-time prediction frames itself; everything after it in
                # this rollout adopts what it just recorded.
                if stage == "predicted" and camera is None and predicted_manifest.is_file():
                    camera = manifest_camera(predicted_manifest)

            force_frame = frames_dir / "frame_00_force.png"
            mesh_manifest = output_dir / "rollout_00_mesh.json"
            if "force" in stages and textured:
                if not mesh_manifest.is_file() or not (frames_dir / "frame_00.png").is_file():
                    skipped.append("force:needs_predicted_mesh_frames")
                elif wanted("force", force_frame):
                    run([
                        sys.executable, str(annotator),
                        "--render-manifest", str(mesh_manifest),
                        "--trajectory-file", str(prediction),
                        "--metadata-file", str(metadata),
                        "--source-rollout-index", str(rollout),
                        "--frame", str(frames_dir / "frame_00.png"),
                        "--output", str(force_frame),
                        "--renderer", str(args.renderer), "--blender", str(args.blender),
                        "--cache-dir", str(args.cache_root),
                    ], environment)
                    produced.append("force")
            elif "force" in stages:
                skipped.append("force:no_glb")
        except subprocess.CalledProcessError as error:
            failures.append({"uid": uid, "split": split, "environment": boundary, "rollout": rollout, "error": f"command failed ({error.returncode})", "produced": produced})
            continue
        except (FileNotFoundError, OSError) as error:
            failures.append({"uid": uid, "split": split, "environment": boundary, "rollout": rollout, "error": f"{type(error).__name__}: {error}", "produced": produced})
            continue
        summary.append({
            "status": "rendered" if produced else "skipped",
            "uid": uid, "split": split, "family": family(row), "environment": boundary,
            "rollout": rollout, "render_mode": point_mode, "textured": textured,
            "produced": produced, "skipped": skipped,
            "directory": str(output_dir.relative_to(output_root)),
        })

    report = {
        "model": "material_routed_deformation_directional_mvp_v4_multibounce",
        "post_deformation_policy": "deterministic_soft_nonpenetration_projection_v1",
        "checkpoint": str(checkpoint),
        "manifest": str(manifest_path),
        "bank_manifest": str(bank_manifest),
        "requested_splits": list(args.splits),
        "requested_stages": sorted(stages),
        "camera": args.camera,
        "train_objects_per_family": args.train_objects_per_family,
        "completed": len([item for item in summary if item["status"] == "rendered"]),
        "skipped": len([item for item in summary if item["status"] == "skipped"]),
        "failed": len(failures),
        "status_counts": dict(Counter(item["status"] for item in summary)),
        "stage_counts": dict(Counter(stage for item in summary for stage in item["produced"])),
        "runs": summary,
        "failures": failures,
    }
    report_path = output_root / Path(args.report).name
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(report_path), **{key: report[key] for key in ("completed", "skipped", "failed", "stage_counts")}}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
