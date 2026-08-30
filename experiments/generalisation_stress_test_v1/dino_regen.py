"""DINO feature regeneration for Experiment A (appearance intervention).

Reuses run_dinov3_features.py's exact model-loading and patch-feature-sampling
functions (load_model, prepare_images, forward_patch_features, sample_points)
by importing them directly -- not reimplementing the algorithm -- and feeds
them the point<->pixel correspondence produced by
blender_appearance_pbr_and_projection.py instead of a stored
points_and_views.npz (see README.md for why one isn't available for this
dataset lineage). Requires torch + transformers (mpm-dino-poc environment);
DINOv2-small on CPU with float32 compute, per the execution plan.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DEFAULT_MODEL = "facebook/dinov2-small"
DEFAULT_INPUT_SIZE = 518


def _load_impl():
    common.ensure_repo_paths_on_sys_path()
    dino_vlm_repo = str(common.DINO_VLM_REPO)
    if dino_vlm_repo not in sys.path:
        sys.path.insert(0, dino_vlm_repo)
    import run_dinov3_features as impl  # noqa
    return impl


def _ensure_hf_home() -> None:
    """run_dinov3_features.load_model() reads os.environ["HF_HOME"]
    unconditionally (it is normally set by its own main() via
    inference_common.configure_inference_environment(), which this module
    intentionally bypasses -- we only need load_model()/prepare_images()/
    forward_patch_features()/sample_points(), not that pipeline's full
    HOME/TMPDIR/etc. env-var rewrite, which would also affect this process's
    later Blender subprocess calls). Fixes a real KeyError('HF_HOME') crash
    when this experiment package is run standalone, outside that pipeline.
    Uses setdefault so an operator-set HF_HOME (e.g. pointing at an existing
    model cache) is always respected; otherwise falls back to the standard
    Hugging Face default location, same as if this check did not exist."""
    if "HF_HOME" in os.environ:
        return
    default_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "huggingface"
    default_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(default_home)


def regenerate(view_image_paths: list, pixels_xy: np.ndarray, visible: np.ndarray, *,
                model_name: str = DEFAULT_MODEL, input_size: int = DEFAULT_INPUT_SIZE,
                device: str = "cpu", compute_dtype: str = "float32") -> dict:
    if device != "cpu" or compute_dtype != "float32":
        raise ValueError(
            "The plan requires DINO extraction on CPU with float32 compute "
            "(the frozen DINO feature extractor accepts CPU or CUDA, not MPS)."
        )
    _ensure_hf_home()
    impl = _load_impl()
    args = SimpleNamespace(
        model=model_name, hf_token_env="HF_TOKEN", device=device,
        compute_dtype=compute_dtype, local_files_only=False, input_size=input_size,
    )
    torch_mod, processor, model, torch_device, device_name, dtype_name = impl.load_model(args)
    originals, pixel_values = impl.prepare_images(processor, [Path(p) for p in view_image_paths], input_size)
    patch_maps, _cls_features = impl.forward_patch_features(torch_mod, model, pixel_values, torch_device, batch_size=4)
    aggregated, _per_view, counts, valid = impl.sample_points(
        torch_mod, patch_maps, np.asarray(pixels_xy, dtype=np.float32),
        np.asarray(visible, dtype=bool), originals, save_per_view=False,
    )
    return {
        "dino_features": aggregated.astype(np.float16), "dino_valid": valid.astype(bool),
        "counts": counts, "model": model_name, "device": device_name, "dtype": dtype_name,
        "input_size": input_size,
    }


def reproduction_check(regenerated: dict, stored_dino: np.ndarray, stored_valid: np.ndarray,
                        threshold: float = 0.10) -> dict:
    """Cycles renders are not pixel-deterministic (no fixed RNG seed in
    pbr_four_views.py), so this check is a similarity gate, not a bit-exact
    comparison: mean per-point cosine distance between freshly regenerated
    descriptors (from freshly rendered "original" images) and the descriptors
    already stored in sample.npz for the same UID."""
    common_valid = regenerated["dino_valid"] & np.asarray(stored_valid, dtype=bool)
    mean_cos_dist = common.mean_pointwise_cosine_distance(
        regenerated["dino_features"].astype(np.float32), np.asarray(stored_dino, dtype=np.float32), common_valid,
    )
    passed = (not np.isnan(mean_cos_dist)) and mean_cos_dist <= threshold
    return {
        "mean_pointwise_cosine_distance": mean_cos_dist, "threshold": threshold,
        "passed": bool(passed), "common_valid_points": int(common_valid.sum()),
    }
