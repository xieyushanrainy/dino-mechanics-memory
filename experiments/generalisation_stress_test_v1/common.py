"""Shared inference harness, provenance, geometry metrics and I/O helpers for
the generalisation / stress-test experiment package.

Design constraints (see GENERALISATION_STRESS_TEST_EXECUTION_PLAN.md):
  * Never modify or monkeypatch any existing production file.
  * Reuse model-loading logic from the frozen exporter
    (scripts/export_material_routed_deformation_trajectory.py) rather than
    re-implementing checkpoint/hash validation.
  * The harness must load the model and memory bank once per process and
    expose everything downstream scripts need to save per case.

Import policy: everything above the "Torch-dependent harness" section below
must import cleanly with only the standard library and numpy. All torch and
dino_mechanics_memory imports are deferred inside the functions that need
them, so selection, metrics, ledgering and unit tests that only touch
synthetic numpy arrays can run in a plain Python + numpy environment (which
is what is available on this machine's connected-folder shell). The actual
model harness (Harness.load / predict_rich) requires the mpm-dino-poc conda
environment (PyTorch, ideally with MPS) and must be run there.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np

EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TERM3_ROOT = REPO_ROOT.parent  # .../term3
DINO_VLM_REPO = TERM3_ROOT / "coderepos" / "DINO_VLM_sim_dataset_gen"
BLENDER_EXECUTABLE = Path("/Applications/Blender.app/Contents/MacOS/Blender")
TRAJECTORY_RENDERER = DINO_VLM_REPO / "render_trajectory_video.py"
PBR_FOUR_VIEWS = DINO_VLM_REPO / "rendering" / "pbr_four_views.py"

EXPERIMENT_VERSION = "generalisation_stress_test_v1"
OUTPUT_ROOT = REPO_ROOT / "runs" / "evaluation_generalisation_stress_test_v1"
SELECTION_PATH = OUTPUT_ROOT / "selection.json"
SELECTION_SEED = 20260828
KEYFRAMES = (0, 1, 5, 10, 20, 30, 45, 60)
TOTAL_FRAMES = 61  # 2 observed + 59 predicted future frames (config.model.frames)
FUTURE_FRAMES = 59

DEFAULT_ARTIFACTS = {
    "manifest": REPO_ROOT / "data/manifests/rigid_multiboundary_v2.json",
    "bank_manifest": REPO_ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json",
    "config": REPO_ROOT / "config/deformation_stage1_v1.json",
    "checkpoint": REPO_ROOT / "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt",
    "global_checkpoint": REPO_ROOT / "runs/official_rigid_multiboundary_v2/global/seed42/best.pt",
    "rigid_checkpoint": REPO_ROOT / "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt",
    "gate_checkpoint": REPO_ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt",
    "gate_metrics": REPO_ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json",
    "bank": REPO_ROOT / "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt",
    "dataset_root": REPO_ROOT / "new_datasets",
}


def ensure_repo_paths_on_sys_path() -> None:
    """Add src/ and scripts/ to sys.path (idempotent). Torch-free."""
    for candidate in (SRC_DIR, SCRIPTS_DIR):
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


# --------------------------------------------------------------------------- #
# Provenance (torch-free)
# --------------------------------------------------------------------------- #

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes() -> dict[str, str]:
    hashes = {}
    for key, path in DEFAULT_ARTIFACTS.items():
        if key == "dataset_root":
            continue
        hashes[key] = file_sha256(Path(path))
    return hashes


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as error:  # pragma: no cover - diagnostic path only
        return f"<unavailable: {error}>"


def git_state() -> dict[str, Any]:
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "status_porcelain": _run(["git", "status", "--porcelain"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    }


def environment_state(device: str) -> dict[str, Any]:
    state = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "<unset>"),
        "requested_device": device,
        "torch_version": None,
        "mps_available": False,
        "cuda_available": False,
    }
    try:
        import torch  # local import: optional, only for provenance reporting
        state["torch_version"] = torch.__version__
        state["cuda_available"] = bool(torch.cuda.is_available())
        try:
            state["mps_available"] = bool(torch.backends.mps.is_available())
        except Exception:
            pass
    except ImportError:
        state["torch_version"] = "<not installed in this python>"
    return state


def provenance_header(*, device: str, extra: Optional[dict] = None) -> dict[str, Any]:
    header = {
        "experiment_version": EXPERIMENT_VERSION,
        "git": git_state(),
        "environment": environment_state(device),
        "artifact_hashes": artifact_hashes(),
        "manifest_path": str(DEFAULT_ARTIFACTS["manifest"]),
        "bank_manifest_path": str(DEFAULT_ARTIFACTS["bank_manifest"]),
        "config_path": str(DEFAULT_ARTIFACTS["config"]),
        "selection_path": str(SELECTION_PATH),
        "selection_seed": SELECTION_SEED,
        "split": "test",
        "sealed_test_authorized": True,
    }
    if extra:
        header.update(extra)
    return header


def load_selection() -> dict:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(
            f"selection.json not found at {SELECTION_PATH}; run select_test_uids.py first "
            "and freeze the selection before any inference or inspection."
        )
    return json.loads(SELECTION_PATH.read_text())


# --------------------------------------------------------------------------- #
# Deterministic paths, ledger, and I/O helpers (torch-free)
# --------------------------------------------------------------------------- #

def case_dir(experiment: str, family: str, uid: str, environment: str, rollout: int, condition: str) -> Path:
    return OUTPUT_ROOT / experiment / family / uid / environment / f"rollout_{rollout:02d}" / condition


def _json_default(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".npz", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        np.savez_compressed(temp_path, **arrays)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


class CaseLedger:
    """Append-only JSONL ledger enabling resumable, --overwrite-gated runs."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._done: dict[str, dict] = {}
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                self._done[record["case_id"]] = record

    def status(self, case_id: str) -> Optional[str]:
        record = self._done.get(case_id)
        return record["status"] if record else None

    def record(self, case_id: str, status: str, **fields: Any) -> None:
        entry = {"case_id": case_id, "status": status, **fields}
        self._done[case_id] = entry
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=_json_default) + "\n")

    def all(self) -> list[dict]:
        return list(self._done.values())


# --------------------------------------------------------------------------- #
# Geometry / statistics metrics shared across experiments (torch-free: numpy
# arrays only, so these run and are unit-testable without PyTorch).
# --------------------------------------------------------------------------- #

def masked_com(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """points: [...,N,3]; mask: [...,N] -> [...,3]."""
    weight = mask.astype(np.float64)[..., None]
    return (points * weight).sum(-2) / np.clip(weight.sum(-2), 1e-8, None)


def so3_geodesic_distance(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Geodesic rotation distance in radians between batches of 3x3 matrices."""
    relative = np.einsum("...ij,...ik->...jk", r1, r2)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cos_angle)


def jaccard_overlap(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.dot(a, b) / denom)


def mean_pointwise_cosine_distance(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """a,b: [N,D]; valid: [N] bool. Mean per-point cosine distance over valid rows."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    norm_a = np.linalg.norm(a, axis=-1)
    norm_b = np.linalg.norm(b, axis=-1)
    ok = valid & (norm_a > 1e-12) & (norm_b > 1e-12)
    if not ok.any():
        return float("nan")
    cos = (a[ok] * b[ok]).sum(-1) / (norm_a[ok] * norm_b[ok])
    return float((1.0 - cos).mean())


def radius_normalised_point_error(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, radius: float) -> np.ndarray:
    """Per-frame RMS point error normalised by object radius. pred/gt: [T,N,3]."""
    diff = np.linalg.norm(pred - gt, axis=-1)
    weight = mask.astype(np.float64)
    per_frame = np.sqrt((diff ** 2 * weight).sum(-1) / np.clip(weight.sum(-1), 1e-8, None))
    return per_frame / max(radius, 1e-8)


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def kabsch_rotation_series(reference_shape: np.ndarray, mask: np.ndarray, points: np.ndarray) -> tuple:
    """Per-frame weighted-Kabsch (com, rotation) aligning a fixed canonical
    reference_shape [N,3] to a points sequence [T,N,3], for comparing methods
    whose *internal* model-reported rotation is relative to different reference
    frames (e.g. fixed vs re-anchored autoregression) on equal footing. This is
    a supplementary diagnostic, not the model's own routed rotation.
    reference_shape must already be centred (mean over masked points ~ 0)."""
    frames = points.shape[0]
    mask_bt = np.broadcast_to(mask, points.shape[:2])
    com = masked_com(points, mask_bt)
    ref = reference_shape[mask]
    rotations = np.zeros((frames, 3, 3), dtype=np.float64)
    for t in range(frames):
        centred = points[t][mask].astype(np.float64) - com[t]
        h = ref.T.astype(np.float64) @ centred
        try:
            u, _, vt = np.linalg.svd(h)
        except np.linalg.LinAlgError:
            rotations[t] = np.eye(3)
            continue
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        correction = np.diag([1.0, 1.0, d])
        rotations[t] = vt.T @ correction @ u.T
    return com, rotations


def min_boundary_distance(points: np.ndarray, mask: np.ndarray, boundary_point: np.ndarray, boundary_normal: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """points: [T,N,3]; mask: [N]; boundary_point/normal: [M,3]; boundary_mask: [M].
    Returns [T] minimum inward signed distance across active planes."""
    normal = boundary_normal / np.clip(np.linalg.norm(boundary_normal, axis=-1, keepdims=True), 1e-12, None)
    relative = points[:, :, None, :] - boundary_point[None, None, :, :]
    signed = (relative * normal[None, None, :, :]).sum(-1)  # [T,N,M]
    valid = mask[None, :, None] & boundary_mask[None, None, :]
    signed = np.where(valid, signed, np.inf)
    per_point_min = signed.min(-1)  # [T,N]
    per_point_min = np.where(mask[None, :], per_point_min, np.inf)
    return per_point_min.min(-1)


def inter_frame_velocity(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean per-frame speed of the masked COM. points: [T,N,3] -> [T] (frame 0 = 0)."""
    com = masked_com(points, mask)
    velocity = np.zeros(com.shape[0], dtype=np.float64)
    velocity[1:] = np.linalg.norm(np.diff(com, axis=0), axis=-1)
    return velocity


METRIC_DEFINITIONS = {
    "radius_normalised_point_error": "sqrt(mean_i mask_i * ||pred_i-gt_i||^2) / radius, per frame",
    "com_error": "||masked_com(pred) - masked_com(gt)||, per frame",
    "so3_geodesic_rotation_error": "arccos(clamp((trace(R1^T R2)-1)/2,-1,1)) radians",
    "jaccard_overlap": "|A n B| / |A u B| over retrieved top-3 UID sets",
    "mean_pointwise_dino_cosine_distance": "mean over valid points of 1 - cos(a_i,b_i)",
    "envelope_correlation": "Pearson correlation of two multi-bounce envelope series",
    "projection_magnitude": "||global per-frame non-penetration shift|| / radius",
    "peak_deformation_over_radius": "max_t RMS_i(||deformation_ti||) / radius",
}


# --------------------------------------------------------------------------- #
# Boundary-plane geometry helpers (torch-free; used by run_test_boundary_intervention.py)
# --------------------------------------------------------------------------- #

def shift_plane(point: np.ndarray, normal: np.ndarray, delta: float) -> np.ndarray:
    """Move a plane along its (assumed already-normalised) normal by delta (metres)."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    return np.asarray(point, dtype=np.float64) + delta * normal


def plane_intersects_points(point: np.ndarray, normal: np.ndarray, points: np.ndarray, mask: np.ndarray, tolerance: float = 0.0) -> bool:
    """True if any masked point lies on the outward (occupied) side of the plane,
    i.e. signed distance <= tolerance (would be penetrating if the plane moved here)."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    signed = (points.astype(np.float64) - np.asarray(point, dtype=np.float64)) @ normal
    signed = np.where(mask, signed, np.inf)
    return bool((signed <= tolerance).any())



# --------------------------------------------------------------------------- #
# Raw manifest access (torch-free; separate from dino_mechanics_memory.data's
# load_manifest, which requires torch just to import the package). Content-hash
# validated the same way select_test_uids.py validates it.
# --------------------------------------------------------------------------- #

def validate_manifest_content_hash(manifest: dict) -> str:
    claimed = manifest.get("manifest_content_sha256")
    content = dict(manifest)
    content.pop("manifest_content_sha256", None)
    actual = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if claimed != actual:
        raise ValueError(f"manifest_content_sha256 mismatch: claimed={claimed} actual={actual}")
    return actual


_RAW_MANIFEST_CACHE: dict[str, dict] = {}


def load_raw_manifest(path: Optional[Path] = None) -> dict:
    path = Path(path or DEFAULT_ARTIFACTS["manifest"])
    key = str(path)
    if key not in _RAW_MANIFEST_CACHE:
        manifest = json.loads(path.read_text())
        validate_manifest_content_hash(manifest)
        _RAW_MANIFEST_CACHE[key] = manifest
    return _RAW_MANIFEST_CACHE[key]


def manifest_rows_by_uid(split: str = "test", manifest: Optional[dict] = None) -> dict[str, dict]:
    manifest = manifest or load_raw_manifest()
    return {row["uid"]: row for row in manifest["splits"][split]}


def manifest_row(uid: str, split: str = "test") -> dict:
    rows = manifest_rows_by_uid(split)
    if uid not in rows:
        raise KeyError(f"uid {uid} not found in manifest split {split!r}")
    return rows[uid]


def environment_source(uid: str, environment: str, split: str = "test") -> dict:
    row = manifest_row(uid, split)
    source = row["environments"].get(environment)
    if source is None:
        raise KeyError(f"uid {uid} has no {environment!r} environment")
    return source


def metadata_path_for(uid: str, environment: str, split: str = "test") -> Path:
    source = environment_source(uid, environment, split)
    return Path(DEFAULT_ARTIFACTS["dataset_root"]) / source["source_root"] / source["metadata"]


def sample_path_for(uid: str, environment: str, split: str = "test") -> Path:
    source = environment_source(uid, environment, split)
    return Path(DEFAULT_ARTIFACTS["dataset_root"]) / source["source_root"] / source["sample"]


GLB_ROOT = REPO_ROOT / "new_datasets" / "backupsoft" / "v4_resimulation_bundle_150" / "objects"


def glb_path_for_uid(uid: str) -> Path:
    return GLB_ROOT / uid / "asset.glb"


def glb_available(uid: str) -> bool:
    return glb_path_for_uid(uid).is_file()



# --------------------------------------------------------------------------- #
# Rendering: subprocess wrapper around the frozen render_trajectory_video.py,
# and a torch-free PIL keyframe-strip compositor. Both are used by every
# experiment script; run_case_render is a thin, faithful reuse of the exact
# host-side invocation pattern already proven in
# scripts/batch_render_material_routed_v4.py (no renderer flags invented here).
# --------------------------------------------------------------------------- #

RENDER_CACHE_DIR = OUTPUT_ROOT / ".render_cache"


def save_renderer_npz(path: Path, positions: np.ndarray, active: np.ndarray, dt: float) -> None:
    """Wrap a single [T,N,3] trajectory (+[T,N] active mask) into the renderer
    contract used throughout this codebase: point_positions [rollout,frame,point,3],
    times [frame], point_active [rollout,frame,point]."""
    positions = positions.astype(np.float32)[None]
    times = (np.arange(positions.shape[1], dtype=np.float32) * float(dt))
    point_active = active.astype(bool)[None]
    atomic_savez(path, point_positions=positions, times=times, point_active=point_active)



def run_subprocess(cmd: list[str], *, timeout: int = 1800, env: Optional[dict] = None) -> dict:
    import subprocess as _subprocess
    started = None
    import time
    started = time.time()
    try:
        result = _subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env,
        )
        ok = result.returncode == 0
        return {
            "ok": ok,
            "returncode": result.returncode,
            "stdout_tail": result.stdout[-4000:],
            "stderr_tail": result.stderr[-4000:],
            "elapsed_seconds": round(time.time() - started, 3),
            "command": cmd,
        }
    except _subprocess.TimeoutExpired as error:
        return {
            "ok": False, "returncode": None, "stdout_tail": "",
            "stderr_tail": f"timed out after {timeout}s: {error}",
            "elapsed_seconds": timeout, "command": cmd,
        }


def render_case(
    trajectory_npz: Path, metadata_path: Path, output_dir: Path, *,
    mesh_path: Optional[Path] = None, mode: str = "overlay",
    resolution: int = 512, source_rollout_index: int = 0,
    camera_view: str = "three_quarter",
    camera_target: Optional[Sequence[float]] = None,
    camera_scale: Optional[float] = None,
    donor_mesh_file: Optional[Path] = None,
    donor_material_module: Optional[Path] = None,
    blender: Path = BLENDER_EXECUTABLE, renderer: Path = TRAJECTORY_RENDERER,
    cache_dir: Path = RENDER_CACHE_DIR, keep_frames: bool = True,
    timeout: int = 1800,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if mesh_path is not None and not mesh_path.is_file():
        mode = "points"
        mesh_path = None
    cmd = [
        sys.executable, str(renderer),
        "--trajectory-file", str(trajectory_npz),
        "--metadata-file", str(metadata_path),
        "--mode", mode,
        "--source-rollout-index", str(source_rollout_index),
        "--blender", str(blender),
        "--rollout-index", "0",
        "--camera-view", camera_view,
        "--resolution", str(resolution),
        "--output-dir", str(output_dir),
        "--cache-dir", str(cache_dir),
    ]
    if mode in ("mesh", "overlay") and mesh_path is not None:
        cmd.extend(["--mesh-file", str(mesh_path), "--mesh-coordinate-mode", "fit"])
    # A boundary sweep is only readable when every condition shares one camera:
    # the renderer otherwise reframes to each trajectory, hiding the very shift
    # the intervention introduces.
    if camera_target is not None and camera_scale is not None:
        cmd.extend(["--camera-target", *[f"{float(v):.12f}" for v in camera_target]])
        cmd.extend(["--camera-scale", f"{float(camera_scale):.12f}"])
    if donor_mesh_file is not None and donor_material_module is not None:
        cmd.extend(["--donor-mesh-file", str(donor_mesh_file),
                    "--donor-material-module", str(donor_material_module)])
    if keep_frames:
        cmd.append("--keep-frames")
    result = run_subprocess(cmd, timeout=timeout)
    result["video_path"] = str(output_dir / f"rollout_00_{mode}.mp4")
    result["frames_dir"] = str(output_dir / f".rollout_00_{mode}_frames")
    result["render_mode"] = mode
    return result


def build_appearance_comparison_sheet(
    rows: list, output_path: Path, *, thumb_size: int = 220,
) -> Path:
    """rows: list of dicts with keys 'label' (str), 'appearance_image' (Path|None),
    'trajectory_image' (Path|None), 'text_lines' (list[str]). One row per
    material condition, matching the plan's 'appearance comparison sheet'
    (rows=conditions, columns=[rendered appearance, route/retrieval summary,
    fixed trajectory keyframe])."""
    from PIL import Image, ImageDraw, ImageFont

    row_h = thumb_size + 8
    text_w = 420
    width = thumb_size * 2 + text_w
    sheet = Image.new("RGB", (width, row_h * len(rows)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for row_index, row in enumerate(rows):
        y = row_index * row_h
        if row.get("appearance_image") and Path(row["appearance_image"]).is_file():
            with Image.open(row["appearance_image"]) as opened:
                sheet.paste(opened.convert("RGB").resize((thumb_size, thumb_size)), (0, y))
        for line_index, line in enumerate(row.get("text_lines", [])):
            draw.text((thumb_size + 8, y + 4 + 14 * line_index), line, fill=(230, 230, 230), font=font)
        if row.get("trajectory_image") and Path(row["trajectory_image"]).is_file():
            with Image.open(row["trajectory_image"]) as opened:
                sheet.paste(opened.convert("RGB").resize((thumb_size, thumb_size)), (thumb_size + text_w, y))
        draw.line([(0, y), (width, y)], fill=(80, 80, 80))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def build_keyframe_strip(
    frames_dir: Path, output_path: Path, *, keyframes: tuple = KEYFRAMES,
    title_lines: Optional[list] = None, thumb_size: int = 256,
) -> Optional[Path]:
    """Torch-free PIL contact sheet of labelled keyframes. Returns None if no
    rendered frames are available (e.g. renderer failed or wasn't run)."""
    from PIL import Image, ImageDraw, ImageFont

    frames = sorted(Path(frames_dir).glob("frame_*.png"))
    if not frames:
        return None
    total = len(frames)

    def frame_for(index: int) -> Path:
        if total == TOTAL_FRAMES:
            return frames[min(index, total - 1)]
        scaled = round(index * (total - 1) / (TOTAL_FRAMES - 1))
        return frames[min(max(scaled, 0), total - 1)]

    label_h = 28
    title_h = 20 * len(title_lines or [])
    columns = len(keyframes)
    sheet = Image.new(
        "RGB", (thumb_size * columns, thumb_size + label_h + title_h), (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for line_index, line in enumerate(title_lines or []):
        draw.text((4, 2 + 20 * line_index), line, fill=(230, 230, 230), font=font)
    for column, frame_index in enumerate(keyframes):
        path = frame_for(frame_index)
        with Image.open(path) as opened:
            thumb = opened.convert("RGB").resize((thumb_size, thumb_size))
        x = column * thumb_size
        sheet.paste(thumb, (x, title_h))
        draw.text((x + 4, title_h + thumb_size + 4), f"t={frame_index}", fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


# =============================================================================
# Torch-dependent harness. Everything below requires PyTorch and the frozen
# dino_mechanics_memory package; run it in the mpm-dino-poc conda environment.
# =============================================================================

def _load_torch_stack():
    """Import torch + the frozen library/exporter modules. Raises a clear
    RuntimeError (not a bare ImportError) if PyTorch is unavailable, so
    callers running outside mpm-dino-poc get an actionable message."""
    ensure_repo_paths_on_sys_path()
    try:
        import torch  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required for real inference. Run this in the mpm-dino-poc "
            "conda environment: `conda activate mpm-dino-poc` then re-run with "
            "PYTHONPATH=\"$PWD/src:$PWD/scripts\"."
        ) from error
    from dino_mechanics_memory.config import V5Config
    from dino_mechanics_memory.data import dataset as build_dataset, load_manifest, model_inputs
    from dino_mechanics_memory.losses import (
        causal_com_floor_multibounce_envelope,
        multi_bounce_envelope_phase_clock,
    )
    from dino_mechanics_memory.model import reconstruct_positions
    from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary
    from dino_mechanics_memory.soft_contact_corrector import project_soft_nonpenetration
    import export_material_routed_deformation_trajectory as exporter

    return SimpleNamespace(
        torch=torch, V5Config=V5Config, build_dataset=build_dataset, load_manifest=load_manifest,
        model_inputs=model_inputs,
        causal_com_floor_multibounce_envelope=causal_com_floor_multibounce_envelope,
        multi_bounce_envelope_phase_clock=multi_bounce_envelope_phase_clock,
        reconstruct_positions=reconstruct_positions, floor_as_boundary=floor_as_boundary,
        project_soft_nonpenetration=project_soft_nonpenetration, exporter=exporter,
    )


def exporter_args(device: str) -> SimpleNamespace:
    return SimpleNamespace(
        manifest=DEFAULT_ARTIFACTS["manifest"],
        bank_manifest=DEFAULT_ARTIFACTS["bank_manifest"],
        config=DEFAULT_ARTIFACTS["config"],
        checkpoint=DEFAULT_ARTIFACTS["checkpoint"],
        global_checkpoint=DEFAULT_ARTIFACTS["global_checkpoint"],
        rigid_checkpoint=DEFAULT_ARTIFACTS["rigid_checkpoint"],
        gate_checkpoint=DEFAULT_ARTIFACTS["gate_checkpoint"],
        gate_metrics=DEFAULT_ARTIFACTS["gate_metrics"],
        bank=DEFAULT_ARTIFACTS["bank"],
        device=device,
    )


@dataclass
class Harness:
    """Loads the selected inference path and frozen memory bank exactly once.

    Adapted from ``export_material_routed_deformation_trajectory.load_model``;
    that function is called unmodified so checkpoint/bank/hash validation stays
    identical to the production exporter.
    """

    device: str
    stage: Any
    bank: Any
    routing: dict
    config: Any
    test_source: Any
    bank_source: Any
    stack: Any = None

    @classmethod
    def load(cls, device: str = "cpu") -> "Harness":
        stack = _load_torch_stack()
        args = exporter_args(device)
        config = stack.V5Config.from_dict(json.loads(stack.exporter.require_file(args.config, "config").read_text()))
        manifest = stack.load_manifest(stack.exporter.require_file(args.manifest, "manifest"))
        bank_manifest = stack.load_manifest(stack.exporter.require_file(args.bank_manifest, "bank manifest"))
        dataset_root = Path(DEFAULT_ARTIFACTS["dataset_root"]).resolve()
        test_source = stack.build_dataset(dataset_root, manifest, "test", seed=42, allow_sealed_test=True)
        bank_source = stack.build_dataset(dataset_root, bank_manifest, "train", seed=42, families=("soft_body",))
        stage, bank, routing = stack.exporter.load_model(args, config, bank_source)
        return cls(
            device=device, stage=stage, bank=bank, routing=routing, config=config,
            test_source=test_source, bank_source=bank_source, stack=stack,
        )

    def raw_batch(self, uid: str, rollout: int, environment: Optional[str]) -> dict:
        return self.stack.exporter.selected_batch(self.test_source, uid, rollout, environment)

    def batch(self, uid: str, rollout: int, environment: Optional[str]) -> dict:
        raw = self.raw_batch(uid, rollout, environment)
        torch = self.stack.torch
        device = torch.device(self.device)
        return {
            key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in raw.items()
        }


def clone_batch(batch: dict) -> dict:
    """Deep-copy a batch dict so interventions never mutate the source batch."""
    import torch
    out = {}
    for key, value in batch.items():
        out[key] = value.clone() if isinstance(value, torch.Tensor) else value
    return out


ROUTE_NAMES = {0: "rigid", 1: "soft", 2: "uncertain"}


@dataclass
class RichPrediction:
    trajectory: np.ndarray
    p_soft: float
    route: int
    route_name: str
    retrieved_uids: list
    com: np.ndarray
    rotation: np.ndarray
    reference_shape: np.ndarray
    radius: float
    canonical_deformation: np.ndarray
    envelope: np.ndarray
    phase_clock: np.ndarray
    causal_peak_future_frame: int
    pre_projection_future: np.ndarray
    post_projection_future: np.ndarray
    projection_displacement: np.ndarray
    active_point_mask: np.ndarray
    dino_sha256: str
    minimum_signed_distance: float
    mean_projection_fraction: float

    def to_npz_arrays(self, dt: float = 1.0 / 30.0) -> dict[str, np.ndarray]:
        """dt: real seconds-per-frame from the case's own batch["dt"]
        (all sealed-test UIDs in this package use 30 fps / dt=1/30, but the
        caller should always pass the case's own batch["dt"] rather than
        relying on this fallback). Fixes a bug where this previously emitted
        unit-spaced frame indices as "times", which the renderer's fps
        auto-inference read as 1 fps, making every predicted-trajectory video
        render ~30x slower than the ground-truth video (see README)."""
        return {
            "point_positions": self.trajectory,
            "times": np.arange(self.trajectory.shape[1], dtype=np.float32) * float(dt),
            "point_active": np.broadcast_to(self.active_point_mask, self.trajectory.shape[:3]).copy(),
            "routed_com": self.com,
            "routed_rotation": self.rotation,
            "reference_shape": self.reference_shape,
            "canonical_deformation": self.canonical_deformation,
            "multi_bounce_envelope": self.envelope,
            "multi_bounce_phase_clock": self.phase_clock,
            "pre_projection_future": self.pre_projection_future,
            "post_projection_future": self.post_projection_future,
            "projection_displacement": self.projection_displacement,
            "active_point_mask": self.active_point_mask,
        }

    def to_provenance(self) -> dict[str, Any]:
        return {
            "p_soft": self.p_soft,
            "route": self.route,
            "route_name": self.route_name,
            "retrieved_uids": self.retrieved_uids,
            "radius": self.radius,
            "causal_peak_future_frame": self.causal_peak_future_frame,
            "dino_sha256": self.dino_sha256,
            "minimum_signed_distance": self.minimum_signed_distance,
            "mean_projection_fraction": self.mean_projection_fraction,
            "trajectory_shape": list(self.trajectory.shape),
            "nonpenetration_projection": True,
        }


def dino_descriptor_hash(batch: dict) -> str:
    dino = batch["dino"][0].detach().cpu().numpy().astype(np.float16)
    valid = batch["dino_valid"][0].detach().cpu().numpy().astype(bool)
    digest = hashlib.sha256()
    digest.update(dino.tobytes())
    digest.update(valid.tobytes())
    return digest.hexdigest()


def predict_rich(harness: Harness, batch: dict) -> RichPrediction:
    """Adapted from exporter.predict(): same forward pass, richer outputs."""
    stack = harness.stack
    torch = stack.torch
    stage, bank = harness.stage, harness.bank
    routed = stage.routed_path(**stack.model_inputs(batch))
    selected = [bank.retrieve_uids(
        batch["uid"][0], batch["dino"][0],
        batch["dino_valid"][0] & batch["input_mask"][0], "test",
    )]
    interaction = stage.interaction(
        routed.reference_shape, routed.position, batch["input_mask"], batch["floor_z"],
        routed.physical_hidden, batch.get("boundary_point"), batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    envelope, peak, _, _ = stack.causal_com_floor_multibounce_envelope(
        routed.com, routed.radius, batch["floor_z"],
    )
    phase_clock = stack.multi_bounce_envelope_phase_clock(envelope)
    normalized_reference = routed.reference_shape / routed.radius[:, None, None]
    query = normalized_reference[:, None].expand(-1, routed.position.shape[1], -1, -1)
    deformation = stage.memory(
        torch.cat((query, interaction), -1), phase_clock,
        batch["input_mask"], routed.radius, bank, selected,
    )
    deformation = torch.where(
        routed.route[:, None, None, None].eq(0), torch.zeros_like(deformation), deformation,
    )
    future_pre = stack.reconstruct_positions(routed.com, routed.rotation, routed.reference_shape, deformation)
    boundaries = (
        {
            "boundary_point": batch["boundary_point"],
            "boundary_normal": batch["boundary_normal"],
            "boundary_mask": batch["boundary_mask"],
        }
        if all(key in batch for key in ("boundary_point", "boundary_normal", "boundary_mask"))
        else stack.floor_as_boundary(batch["floor_z"])
    )
    future_post, projection, minimum = stack.project_soft_nonpenetration(
        future_pre, batch["input_mask"], **boundaries,
    )
    future = torch.where(routed.route[:, None, None, None].eq(0), future_pre, future_post)
    trajectory = torch.cat((batch["x0"][:, None], batch["x1"][:, None], future), dim=1)

    # Route-conditional effective projection: for confident-rigid routes the
    # delivered trajectory is future_pre unchanged (any rigid-plane correction
    # already happened upstream inside the rigid expert / routed.position), so
    # the soft non-penetration projection computed above is NOT applied there.
    # "post_projection_future" and "projection_displacement" must reflect what
    # is actually in `future`/`trajectory`, not the unconditional soft-only
    # projection outcome, or downstream per-frame projection metrics would be
    # misleading on rigid-routed cases.
    effective_post_projection_future = future
    effective_projection_displacement = torch.where(
        routed.route[:, None, None].eq(0),
        torch.zeros_like(projection),
        projection,
    )

    with torch.no_grad():
        projection_norm = torch.linalg.vector_norm(projection, dim=-1) / routed.radius[:, None]

    return RichPrediction(
        trajectory=trajectory.detach().cpu().numpy().astype(np.float32),
        p_soft=float(routed.p_soft[0]),
        route=int(routed.route[0]),
        route_name=ROUTE_NAMES[int(routed.route[0])],
        retrieved_uids=list(selected[0]),
        com=routed.com[0].detach().cpu().numpy().astype(np.float32),
        rotation=routed.rotation[0].detach().cpu().numpy().astype(np.float32),
        reference_shape=routed.reference_shape[0].detach().cpu().numpy().astype(np.float32),
        radius=float(routed.radius[0]),
        canonical_deformation=deformation[0].detach().cpu().numpy().astype(np.float32),
        envelope=envelope[0].detach().cpu().numpy().astype(np.float32),
        phase_clock=phase_clock[0].detach().cpu().numpy().astype(np.float32),
        causal_peak_future_frame=int(peak[0]),
        pre_projection_future=future_pre[0].detach().cpu().numpy().astype(np.float32),
        post_projection_future=effective_post_projection_future[0].detach().cpu().numpy().astype(np.float32),
        projection_displacement=effective_projection_displacement[0].detach().cpu().numpy().astype(np.float32),
        active_point_mask=batch["input_mask"][0].detach().cpu().numpy().astype(bool),
        dino_sha256=dino_descriptor_hash(batch),
        minimum_signed_distance=float(minimum.amin()),
        mean_projection_fraction=float(projection_norm.mean()),
    )


def ground_truth_trajectory(batch: dict) -> tuple[np.ndarray, np.ndarray]:
    """[61,N,3] ground-truth positions and the [61,N] active mask for one case."""
    x0 = batch["x0"][0].detach().cpu().numpy()
    x1 = batch["x1"][0].detach().cpu().numpy()
    target = batch["target"][0].detach().cpu().numpy()
    positions = np.concatenate((x0[None], x1[None], target), axis=0).astype(np.float32)
    input_mask = batch["input_mask"][0].detach().cpu().numpy().astype(bool)
    target_mask = batch["target_mask"][0].detach().cpu().numpy().astype(bool)
    active = np.concatenate((input_mask[None], input_mask[None], target_mask), axis=0).astype(bool)
    return positions, active
