# generalisation_stress_test_v1

> **Appearance experiment status:** the original six generic Blender material
> presets are superseded. Their compact result record is archived under
> `archive/generic_material_presets_v1/`. The active appearance intervention is
> the bidirectional paired donor-material experiment implemented by
> `run_test_donor_material_transplant.py`; its statistics and analysis are under
> `outputs/donor_material_transplant/`.

Sealed-test-split, inference-only generalisation stress test for the
PhysTrace V4 material-routed deformation model, implementing
`docs/GENERALISATION_STRESS_TEST_EXECUTION_PLAN.md` (a courtesy copy of the
uploaded plan lives at that path for local reference; the frozen source of
truth is whatever plan file the user retains).

This package is strictly additive. It was built entirely under
`experiments/generalisation_stress_test_v1/` (this directory) and
`runs/evaluation_generalisation_stress_test_v1/` (outputs, already covered
by the repo's top-level `.gitignore` for `runs/`). **No file that existed
before this session was edited, moved, or deleted.** `git diff --stat`
against every tracked file in the repository is empty; `git status`
shows only new, untracked paths under `experiments/` and the
gitignored `runs/` output directory. Nothing under `src/`, `scripts/`,
`config/`, `data/`, or any checkpoint directory was touched.

## Why this README exists

This package was built inside a sandboxed cloud session with a bridged,
read/write connection to the user's Mac folder, but **no working PyTorch,
no Blender, and no network access to install either**. Every script here
is written so that its torch-free / Blender-free parts run and are
verified for real in that sandbox, and its torch-dependent / Blender-
dependent parts are syntax-checked (`py_compile`) but **not executed**.
The "Verified in this session" vs "Requires local execution" split below
is load-bearing: treat anything in the second bucket as reviewed code,
not as validated results, until you run it yourself.

## Prerequisites for local execution

- macOS with the `mpm-dino-poc` conda environment (PyTorch with MPS
  support, `transformers`, `numpy`, `Pillow`; CPU float32 fallback for
  DINOv2 feature extraction is required by the plan — MPS is not used for
  DINO).
- Blender reachable at `/Applications/Blender.app/Contents/MacOS/Blender`
  (overridable via `--blender` on `run_test_appearance_intervention.py`)
  for Experiment A's material-override renders and baseline/boundary
  visual renders.
- The repo's existing checkpoints, manifest, and dataset files at the
  paths already registered in `common.DEFAULT_ARTIFACTS` — this package
  reads them but never writes to them.
- Run everything from this directory, or with this directory importable
  (`sys.path` handling is already done at the top of every script).

## Files

Torch-free (importable, and unit-tested, without PyTorch):

- `common.py` — shared path constants, provenance/hashing, atomic
  JSON/NPZ I/O, a `CaseLedger` for resumable runs, and a library of
  torch-free geometry/statistics metrics (SO(3) geodesic distance,
  Kabsch alignment, radius-normalised point error, boundary-plane
  helpers, etc). The torch-dependent model-loading/inference section
  (`Harness`, `predict_rich`, ...) is lower in the same file behind a
  clearly marked banner comment and lazy `import torch`.
- `select_test_uids.py` — deterministic seeded selection
  (`random.Random(20260828)`) of the 6 sealed-test UIDs (3 soft, 3 rigid)
  and their 2 rollout indices each (rollout_01 and rollout_06 — reduced
  from 4 per user request), per the plan's 8-step procedure.
  **Already run for real** (see "Frozen selection" below).
- `appearance_materials.py` — the 6 material-condition presets
  (`original`, `neutral_matte_grey`, `metal`, `wood`, `fabric_leather`,
  `rubber`) used by Experiment A.
- `summarize_test_results.py` — aggregates ledgers/provenance JSON from
  all four experiments into `runs/evaluation_generalisation_stress_test_v1/{summary.json,INDEX.md}`.
- `tests/` — the unit test suite (see "Tests" below).

Torch-dependent (need the `mpm-dino-poc` environment to run):

- `run_test_baseline_visuals.py` — Experiment 0: one-shot prediction +
  rendered visual evidence for all 24 base cases (6 UIDs x 2 environments
  x 2 rollouts, after the rollout-count reduction below).
- `run_test_boundary_intervention.py` — Experiment B: floor/box plane
  interventions. Two condition families per case: single-wall
  radius-relative nudges (floor: 5 conditions; box: 6 conditions) and,
  new for box cases only, symmetric box-rescale (`box_scaled_0.75x`,
  `box_scaled_1.25x`). This file was revised after a real local run
  surfaced two bugs — see "Boundary intervention bugfixes and the new
  box-rescale conditions" below.
- `run_test_autoregressive_rollout.py` — Experiment C: 5-frame chunked
  autoregressive rollout, compared against one-shot, teacher-forced,
  fixed-reference, and re-anchored-reference variants.
- `dino_regen.py` — thin wrapper around
  `DINO_VLM_sim_dataset_gen/run_dinov3_features.py`'s own
  `load_model`/`prepare_images`/`forward_patch_features`/`sample_points`,
  used to regenerate per-view DINO features from re-rendered PBR images.

Torch-free but needs Blender (its `bpy` import only resolves inside
Blender's own Python — `py_compile` succeeds because `bpy` calls aren't
executed at compile time, but nothing in this file has been run):

- `blender_appearance_pbr_and_projection.py` — a new
  `blender --background --python` worker for Experiment A. It does not
  modify `pbr_four_views.py`; it reuses that script's exact
  scene/camera/lighting setup, then adds material override
  (Principled BSDF swap) and a from-scratch point→pixel correspondence
  reconstruction (see "Experiment A's correspondence gap" below).

Torch-dependent orchestrator:

- `run_test_appearance_intervention.py` — Experiment A: for each of the
  6 selected UIDs, renders all 6 material conditions via the Blender
  worker above, regenerates DINO features per condition, overrides
  `batch["dino"]`/`batch["dino_valid"]`, and re-runs inference across all
  8 (environment × rollout) cases per condition.

## Exact commands (run from this directory, in order)

```bash
cd experiments/generalisation_stress_test_v1

# 1. Selection is already frozen (see below). To regenerate from scratch
#    you must pass --force; this refuses to silently overwrite it.
python3 select_test_uids.py               # no-ops: prints "already frozen"
python3 select_test_uids.py --force        # only if you deliberately want a new draw

# 2. Experiment 0 — baseline visual evidence (24 cases: 6 UIDs x 2 envs x 2 rollouts)
python3 run_test_baseline_visuals.py --device mps --mode overlay --resolution 512
#   add --skip-render for a fast NPZ/metrics-only pass, --limit N to smoke-test

# 3. Experiment B — boundary intervention
python3 run_test_boundary_intervention.py --device mps --mode overlay --resolution 512
#   If you ran this experiment before this file was revised, that output is
#   stale (see the bugfix section below) — re-run with --overwrite to replace it:
#   python3 run_test_boundary_intervention.py --device mps --mode overlay --resolution 512 --overwrite

# 4. Experiment C — autoregressive rollout
python3 run_test_autoregressive_rollout.py --device mps

# 5. Experiment A — appearance intervention (needs Blender)
python3 run_test_appearance_intervention.py --device mps \
    --blender /Applications/Blender.app/Contents/MacOS/Blender

# 6. Aggregate everything into summary.json / INDEX.md
python3 summarize_test_results.py
```

All four experiment runners are resumable: each writes to a JSONL
`CaseLedger` per case and skips already-completed cases unless
`--overwrite` is passed. If a run is interrupted (e.g. MPS OOM, a Blender
crash on one UID), just re-run the same command.

Per the plan, DINO feature extraction is forced to CPU/float32
regardless of `--device` (`dino_regen.regenerate` raises `ValueError` if
asked for anything else); `--device mps` only controls the physical
trunk / deformation reader / experts. If MPS is unavailable or unstable
for a given op, pass `--device cpu` to fall back everywhere.

## Frozen selection

`select_test_uids.py` has already been run for real in this session
against the live manifest
(`data/manifests/rigid_multiboundary_v2.json`), producing the genuine
frozen file at
`runs/evaluation_generalisation_stress_test_v1/selection.json`:

| family | uid | selected_rollouts |
|---|---|---|
| soft | `b1e50932b5bc496daa1f52837c844556` | [1, 6] |
| soft | `e311e426540d43f0805638bcad1763f3` | [1, 6] |
| soft | `9403a721317a46a8ba05f76c9ffb86c6` | [1, 6] |
| rigid | `4f19436380134ceeb370bb0eb0b7a41d` | [1, 6] |
| rigid | `8c60faca6152405e9d35784efa8b9aa1` | [1, 6] |
| rigid | `a6136acac74a4288a110ee36219ec00d` | [1, 6] |

`selected_rollouts` was reduced from 4 rollouts (`[0, 1, 2, 3]`) to 2
(`[1, 6]`) per user request, to shrink per-experiment wall-clock. This is
a fixed pair of indices (matching this codebase's own `rollout_{index:02d}`
directory naming), not simply "the first 2" — `select_test_uids.py`'s
`uid_record()` now raises a clear `ValueError` if a selected uid's common
rollouts do not include both 1 and 6, rather than silently substituting a
different pair. **The UID draw itself (`selected_uids`) is unchanged** —
the eligibility filter and the seeded `random.Random(20260828)` draw that
pick the 6 UIDs were not touched, only how `selected_rollouts` is derived
from an already-eligible UID's common rollouts; regenerating with `--force`
was verified to produce the identical 6 UIDs before and after this change.

`selection_seed = 20260828`, drawn with a single `random.Random` instance
(soft sampled first, then rigid, from a lexicographically sorted eligible
pool of all 12 test-split UIDs per cohort — every test-split UID happened
to be eligible, i.e. every UID has both floor and box environments
sharing ≥4 common `retained_rollouts`, which also happens to be enough
for all 6 selected UIDs to include rollout indices 1 and 6 specifically).
This selection was frozen before
any trajectory payload, checkpoint, or prediction was loaded — see
`selection.json`'s own `confirmation` field and `select_test_uids.py`'s
`validate_manifest_content_hash` check, which refuses to run against a
manifest whose declared `manifest_content_sha256` doesn't match its
actual content.

**This selection must not be regenerated** for the real experiment runs;
re-running `select_test_uids.py` without `--force` is a no-op by design.

## Experiment A's correspondence gap — design and limitation

The plan calls for re-rendering each selected object under 6 material
conditions and regenerating DINO features per condition, using the exact
per-point pixel correspondence that produced the *original* stored DINO
features. That correspondence artifact
(`points_and_views.npz`-equivalent) does not exist in this repo's
existing outputs — `render_selected_pbr.py` / `pbr_four_views.py` write
rendered images but not a saved point→pixel mapping.

`blender_appearance_pbr_and_projection.py` reconstructs this
correspondence from scratch rather than editing the existing renderer:
it re-derives the same camera/normalization transform
`pbr_four_views.py` uses, applies the object's own
`source_to_rollout_matrix_4x4` (inverted) to map trajectory-space points
back into GLB source space, then projects into each of the 4 camera views
with `bpy_extras.object_utils.world_to_camera_view` plus a `ray_cast`
occlusion test. Two things follow from this being a reconstruction rather
than a replay:

1. **Reproduction check, not bit-exact replay.** Cycles renders in
   `pbr_four_views.py` have no fixed RNG seed, so re-rendering the
   `original` material condition will not byte-match the stored image.
   `dino_regen.reproduction_check()` therefore gates on a similarity
   threshold (mean pointwise cosine distance ≤ 0.10 between regenerated
   and stored DINO features for the `original` condition) rather than
   exact equality. A case that fails this gate is *not* hard-aborted —
   it's flagged `"reproduction_check_failed"` in its `provenance.json`
   and must be excluded from any trusted quantitative aggregation of
   that UID's appearance-intervention results.
2. **Assumed render settings.** Per-object samples/elevation/device/
   background aren't separately recorded anywhere the plan's data
   exposes; `detect_original_render_settings()` only recovers resolution
   from the stored image via PIL and assumes samples=64, elevation=15.0,
   device=GPU, background=flat, matching `render_selected_pbr.py`'s
   documented defaults. If the real per-object settings differed, the
   reproduction check is the safety net that will catch it (via a low
   cosine-similarity failure), not a guarantee of correctness.

This entire path — the Blender worker, DINO regeneration, and the
reproduction-check gate — was designed and code-reviewed but had **never
been executed even once** before the user's first real local run, because
no Blender was reachable anywhere in this session. That first run
surfaced two real bugs (below); both are now fixed, but this path is
genuinely first-of-its-kind execution and should be treated with
more scrutiny than the other three experiments, all of which had a
working, previously-exercised code path to build on. Check the
`reproduction_check_failed` count in `summary.json`, and spot-check a
few `correspondence.json` files' `visible` arrays for a plausible
fraction of `True` per view (not 0%, not 100%), before trusting any of
this experiment's comparison metrics.

### Bug: correspondence points collapsed to the mesh centroid (0% visible)

The first real run failed every UID with `KeyError('HF_HOME')` (see
"Appearance-intervention bugfix" above); after fixing that, one UID got
further and failed differently, with `ValueError('query has no valid
DINO')` raised deep inside `dino_mechanics_memory.memory.retrieve_uids`.
Inspecting that UID's `correspondence.json` showed `visible` was `False`
for all 2048 points across all 4 camera views, for every material
condition including `original` — not an occlusion result, a total
failure of the correspondence reconstruction.

Root cause, confirmed by hand-decoding the GLB's own glTF node-transform
chain and comparing extents: `blender_appearance_pbr_and_projection.py`
inverted `source_to_rollout_matrix_4x4` to get `points_source_raw`, then
fed those points straight into `normalize_object()`'s `(center, scale)` —
but `normalize_object()` (adapted from `pbr_four_views.py`) derives that
`(center, scale)` from the RAW, as-imported mesh's own Blender world-space
bounding box. For this UID (a Sketchfab/FBX-sourced GLB with a baked-in
~100x export scale factor in its node hierarchy), the raw mesh's bounding
box is roughly two orders of magnitude larger than `points_source_raw`'s
own extent. `source_to_rollout_matrix_4x4`'s "source" space is a
unit-normalized convention specific to the physics pipeline, not the same
coordinate frame as the raw GLB's own as-imported geometry — treating them
as interchangeable silently collapsed every correspondence point down to a
tiny cluster near the object's centroid, buried inside the mesh surface
and therefore occluded from every camera angle.

`render_trajectory_video.py` (external, used by every other experiment's
renders) already solves exactly this problem for its own mesh-binding
step, via `--mesh-coordinate-mode fit`: rather than trusting any single
analytical "source space" convention, it empirically fits the mesh's
raw bounding box to the point cloud's own bounding box (`point_extent /
mesh_extent` ratio) before doing anything else. Fixed
`blender_appearance_pbr_and_projection.py` by adding `raw_world_vertices()`
and `fit_points_to_mesh_frame()`, replicating that exact technique (in the
opposite direction: points fitted into raw mesh space, so the existing
`normalize_object()` call can then be applied uniformly to both) instead
of reimplementing new, unproven math. `correspondence.json` now also
records the fit parameters (`point_to_mesh_frame_fit`: scale, extents,
centers) for auditing.

**This fix has not been executed yet** (same constraint as the rest of
this path — no Blender reachable in this session): the diagnosis is
confirmed from real output data and hand-verified geometry, and the fix
reuses an already-working technique from this same codebase, but it
still needs a real local run to confirm `visible` comes back non-degenerate
(neither 0% nor suspiciously 100%) before trusting this experiment's output.

## A correctness fix worth knowing about

While writing `predict_rich()` (in `common.py`), I found that the first
draft stored `post_projection_future` / `projection_displacement`
unconditionally from the soft non-penetration projection step. That's
wrong: the model only applies that soft projection to non-rigid routes —
confident-rigid routes bypass it entirely
(`future = torch.where(route == 0, future_pre, future_post)` in the
production exporter). The fixed version stores route-conditional
`effective_post_projection_future` / `effective_projection_displacement`
that match what the model actually delivers as its final trajectory.
`minimum_signed_distance` / `mean_projection_fraction` are deliberately
left unconditional, matching the production exporter's own (also
unconditional) audit semantics for those two fields. This affects the
correctness of Experiment B and Experiment C's projection-related
metrics; it was caught and fixed during this session's own code review,
not by running anything, since no torch is available here.

## Render-speed bugfix: predicted videos rendered ~30x too slow (affects all experiments)

The user reported that a 60-frame rendered video ran over a minute, which
is far slower than the ~2 seconds a 61-frame trajectory should take at this
dataset's real 30 fps. Checking what fps the ground-truth video actually
renders at (vs. the predicted-trajectory video) found the root cause: a real
bug in `common.py`, not a renderer configuration issue.

The external Blender renderer infers playback fps from the `"times"` array
stored in the trajectory `.npz` file: `render_fps = round(1 / median(diff(times)))`.
`common.save_renderer_npz()` (used for every **ground-truth** video) correctly
scales `times` by the case's real per-frame `dt` (`arange(T) * dt`, ≈0.0333 s
at this dataset's 30 fps) — so GT videos render at their real, correct
30 fps, taking about 2 seconds. But `RichPrediction.to_npz_arrays()` (used
for every **predicted**-trajectory video, in Experiment 0, B, and A) instead
emitted unit-spaced frame indices — `arange(T)`, i.e. `[0, 1, 2, ..., 60]`
with no `dt` scaling at all. The renderer's own fps-inference formula reads
that spacing as exactly **1 fps**, so a 61-frame predicted trajectory
rendered as a ~61-second video — roughly 30x slower than it should be, and
30x slower than the ground-truth video of the same case.

Fixed by giving `to_npz_arrays()` a `dt` parameter (default `1/30`, matching
this dataset's actual fps as a safety net) that scales `times` the same way
`save_renderer_npz()` already did, and updating every call site to pass the
case's own `batch["dt"]`:

- `run_test_baseline_visuals.py` — `dt` was already computed for the
  radius-normalised point error metric; now also passed to `to_npz_arrays()`.
- `run_test_boundary_intervention.py` — `run_condition()` and
  `run_box_rescale_condition()` both extract `dt` from `batch_original["dt"]`.
- `run_test_appearance_intervention.py` — `dt` is captured per
  `{environment}/rollout_{index:02d}` key alongside each condition's
  prediction, then looked up at npz-save time (material appearance doesn't
  change the physics timestep, so the same `dt` is reused across all 6
  material conditions for a given case).
- `run_test_autoregressive_rollout.py` needed **no change** — it already
  saves its predicted trajectories via `save_renderer_npz()` with the real
  `dt`, not via `to_npz_arrays()`, so its rendered videos were never affected
  by this bug.

Guarded by 3 new tests in `tests/test_metrics.py` that construct a
torch-free `RichPrediction` directly (its fields are plain numpy arrays; no
`import torch` happens at module scope in `common.py`, so this doesn't need
a loaded model) and assert the renderer's own fps-inference formula recovers
30 fps from the fixed `times`, and recovers exactly the buggy 1 fps from the
old unit-spaced `times` — demonstrating the bug mechanism directly, not just
its fix.

**This affects every experiment's predicted-trajectory video.** Any
predicted-trajectory video rendered before this fix plays back ~30x too
slow; ground-truth videos were never affected and need no changes.

## Appearance-intervention bugfix: missing HF_HOME crashed every case

The first real local run of Experiment A failed for all 6 UIDs with
`KeyError('HF_HOME')`, raised from
`DINO_VLM_sim_dataset_gen/run_dinov3_features.py`'s `load_model()`, which
reads `os.environ["HF_HOME"]` unconditionally to locate the Hugging Face
model cache. That script's own `main()` normally sets this (and about a
dozen other cache/home env vars) via
`inference_common.configure_inference_environment()` before calling
`load_model()` — but `dino_regen.py` (this package's wrapper, which reuses
`load_model`/`prepare_images`/`forward_patch_features`/`sample_points`
directly rather than going through that `main()`) never called it, so
`HF_HOME` was simply unset whenever this experiment ran standalone.

Fixed with a narrow, additive `_ensure_hf_home()` in `dino_regen.py` that
sets `HF_HOME` to the standard Hugging Face default location
(`~/.cache/huggingface`, or under `$XDG_CACHE_HOME` if set) only if it
isn't already set — respecting an operator's own `HF_HOME` if they have one
(e.g. pointing at an existing model cache) and creating the default
directory otherwise. This deliberately does **not** call the full
`configure_inference_environment()`, which also rewrites `HOME`/`TMPDIR`/etc.
for the whole process — that would risk side effects on this same process's
later Blender subprocess calls for rendering, which is more disruption than
this fix needs. Only `dino_regen.py` (part of this package) was changed;
`run_dinov3_features.py`/`inference_common.py` (external) are untouched.

This means the very first case may take longer than expected (and needs
network access) to download `facebook/dinov2-small` into that cache if it
isn't already cached somewhere `HF_HOME` can be pointed at; subsequent cases
and UIDs reuse the same cache.

## Boundary intervention bugfixes and the new box-rescale conditions

After a real local run of Experiment B, the user reported that the
`nearest_wall_..._outward_0.25r` and `..._outward_0.50r` conditions looked
visually identical in the rendered videos. Investigating the actual run
output (not assuming user error) turned up two real bugs in the original
`run_test_boundary_intervention.py`, plus a design change requested by the
user once the bugs were understood.

**Bug #1 — metrics computed against the wrong (un-shifted) plane.**
`build_modified_batch()` correctly shifted the plane fed to the model, but
returned the original, un-shifted point for downstream metric computation.
Every plane-relative metric in `run_condition()` for every non-`original`
condition was therefore computed against the wrong plane, even though the
model's own input was shifted correctly. Confirmed empirically: in the
buggy run's `provenance.json` files, `minimum_signed_distance_pre_projection`
came out numerically **equal to `delta` itself** (e.g. both
`-0.14777353405952454` for `floor_lowered_0.25r`, and both
`-0.2955470681190491` — exactly double — for `floor_lowered_0.50r`), which
is the signature of computing distance-to-plane against a plane that never
moved. Fixed by returning the shifted point from `build_modified_batch()`.

**Bug #2 — the rendered video never showed the moved wall.**
`common.render_case()` always passed the original, un-patched
`metadata.json` to the external Blender renderer for every condition. The
renderer draws the box walls entirely from
`metadata["coordinate_system"]["normalization_cube_bounds_m"]`, with no
per-condition override channel, so every condition's video showed the
identical, un-moved box — confirmed by direct pixel-diffing of two staged
keyframe strips (`original` vs `nearest_wall_x_min_outward_0.50r`): box
outlines were pixel-identical across all 8 keyframes
(mean_abs_diff for the box region ≈ 0, vs. mean_abs_diff ≈ 4.8–4.9 for the
frames overall once the object itself starts moving differently). Fixed by
writing a new, per-condition `metadata_override.json` inside each
condition's own output directory (via `patched_metadata_for_single_wall`
for wall-nudge conditions, `patched_metadata_for_box_rescale` for the new
box-rescale conditions) and passing *that* file to the renderer instead of
the original. **This never modifies the original dataset `metadata.json`
or the external `render_trajectory_video.py`** — it only adds a new,
condition-scoped JSON file, consistent with this package's isolation
guarantee.

**Known limitation, not fixed:** the external renderer draws the floor
plane via a hardcoded `bpy.ops.mesh.primitive_plane_add(location=(0,0,0))`
that never reads `floor_z_m` from metadata. Floor-intervention conditions'
*metrics* are correct after the Bug #1 fix, and their metadata override
does update `floor_z_m` / the cube's lower z-bound for data hygiene, but
the rendered video's floor visual will not move. This is a limitation of
the external renderer, out of scope to patch here, and is called out so it
isn't mistaken for a still-open bug.

**Structural factor (not a bug):** across all 46 cases in the original
run, the most dramatic condition (`nearest_wall_..._inward_0.50r`) was
rejected in the majority of cases by `check_rejection()`, correctly, since
moving that wall inward by half the object's own radius frequently already
overlaps the object at the observed frames. Many surviving conditions also
register `predicted_first_contact_frame: -1` (no contact within the
61-frame window). This — combined with the two bugs above — is why the
originally-reported conditions looked so similar.

**New contrast group, per the user's request:** rather than (or in
addition to) nudging a single wall by a fraction of the object's own
radius, `box_scaled_0.75x` and `box_scaled_1.25x` rescale **all four side
walls symmetrically about the box's own horizontal (x, y) center**,
leaving the floor and ceiling untouched — the semantics the user
explicitly chose. These run alongside the existing radius-relative wall
conditions for every box case (not as a replacement), per the user's
second explicit choice. The multi-wall metrics reuse the existing,
already-unit-tested `common.min_boundary_distance()` rather than new,
untested math.

**Everything above only affects Experiment B.** If you already ran
`run_test_boundary_intervention.py` before pulling this fix, that run's
`provenance.json` metrics and rendered videos are stale and should not be
used — re-run with `--overwrite` (see "Exact commands" above) to get
correct output.

## Tests

`tests/` holds a torch-free unit test suite covering everything in this
package that doesn't need PyTorch, Blender, or the real dataset:

- `test_metrics.py` — 19 tests for `common.py`'s geometry/statistics
  metrics (SO(3) geodesic distance, Kabsch alignment recovers a known
  rotation, masked COM, boundary-plane distance, cosine distance, Pearson
  correlation, radius-normalised point error, plane-shift/intersection
  helpers), plus 3 new tests for the render-speed fix:
  `RichPrediction.to_npz_arrays(dt=...)` produces `times` that scale with
  `dt` and that the renderer's own fps-inference formula recovers 30 fps
  from them (and recovers the old buggy 1 fps from unit-spaced times,
  demonstrating the bug mechanism directly).
- `test_selection.py` — 6 tests for `select_test_uids.build_selection()`
  against a synthetic manifest fixture: eligibility filtering (both
  environments present AND ≥4 common `retained_rollouts`), the exact
  seeded draw order (independently verified against a standalone
  `random.Random(20260828)` computation), `selected_rollouts` equals the
  fixed pair `[1, 6]` (not simply "the first 2"), a `ValueError` when a
  uid's common rollouts don't include index 6, content-hash tamper
  rejection, and the insufficient-eligible-UIDs error path.
- `test_interventions.py` — 21 tests for
  `run_test_boundary_intervention.py`'s torch-free parts:
  `floor_conditions`/`box_conditions` schedules (names, signs, nearest-
  vs-irrelevant wall substitution), `plane_index` lookup,
  `min_signed_distance_series` cross-checked against `common.shift_plane`
  / `common.plane_intersects_points`, plus 14 new tests for the box-rescale
  bugfix work: `box_rescale_conditions` naming, `rescaled_wall_points`
  (shrink/grow/identity/off-center-pivot cases), `patched_metadata_for_
  single_wall` and `patched_metadata_for_box_rescale` (each wall, floor,
  deep-copy-not-mutate, missing-bounds no-crash), and a regression test for
  the Bug #1 fix to `build_modified_batch` (torch-guarded: exercised for
  real once torch is importable, skipped in the torch-free sandbox).
- `test_autoregressive_windows.py` — 10 tests for
  `run_test_autoregressive_rollout.py`'s chunk/restart scheduling:
  `chunk_takes()` tiles the 59 future frames as eleven 5-frame chunks
  plus one 4-frame remainder, `restart_frame_indices()` starts at frame 2
  (after the observed x0/x1 context) and tiles without gaps, and the
  summary frame-bands (`2-10`/`11-30`/`31-60`) cover frames 2..60 exactly
  once each.

**All 56 tests pass**, run for real in this session via the standalone
runner (pytest itself is not installed anywhere reachable this session):

```bash
python3 tests/_run_without_pytest.py tests/test_metrics.py tests/test_selection.py \
    tests/test_interventions.py tests/test_autoregressive_windows.py
# -> 56 passed, 0 failed
```

The same files also run under real `pytest -q` once available locally —
`tests/conftest.py` puts this package's root on `sys.path` the way
pytest's own fixture discovery expects.

One of these tests caught a real bug in its own fixture during
development (a shape-broadcast mistake in a `test_min_boundary_distance`
setup, not in `common.py` itself) — fixed and re-verified before moving
on; documented here as evidence the suite is actually being exercised,
not rubber-stamped.

**Not covered by any test in this session**, because they require torch,
a loaded model, or Blender: `Harness.load`/`predict_rich` and everything
downstream of them, `build_modified_batch`/`check_rejection` (need live
tensors), `run_chunked_rollout`/`compute_method_metrics`, the Blender
worker's rendering/projection functions, and `dino_regen.regenerate`.
These are syntax-checked (`python3 -m py_compile`) but not exercised.

## What "verified" means throughout this package

- **Verified for real in this session**: `select_test_uids.py` (produced
  the actual frozen `selection.json` against the live manifest),
  `appearance_materials.py` (`validate()` run), all 56 unit tests,
  `summarize_test_results.py` (run twice — once against the real empty
  run directories, correctly reporting all 24 baseline cases as
  `not_run`; once against a fabricated synthetic result set, correctly
  computing per-family/per-environment aggregates end to end).
- **Syntax-checked only** (`python3 -m py_compile`, imports resolve,
  logic reviewed by hand, but never executed): every torch-dependent
  script, `dino_regen.py`, and `blender_appearance_pbr_and_projection.py`.
- **Not yet run at all**: the 24 baseline cases, all boundary-
  intervention conditions, all autoregressive-rollout methods, and all
  appearance-intervention conditions. `runs/evaluation_generalisation_stress_test_v1/`
  currently contains only `selection.json` and the two dry-run aggregation
  artifacts (`summary.json`, `INDEX.md`) from the synthetic/empty test
  passes described above — no real experiment output yet.

## Next step

**Any output from before this revision is stale and should be re-run with
`--overwrite`** — three independent things changed since: (1) every
predicted-trajectory video rendered ~30x too slow (render-speed bugfix,
affects all four experiments), (2) Experiment B's metrics and box-wall
renders were wrong (the two boundary-intervention bugs), and (3)
`selected_rollouts` changed from `[0, 1, 2, 3]` to `[1, 6]`, so any run
directories under the old rollout indices no longer correspond to the
current `selection.json` at all and can simply be deleted or ignored.
Run the six commands
under "Exact commands" above, in order, in the
`mpm-dino-poc` conda environment on this Mac (Terminal, or a local Claude
Code session with native macOS access). Each experiment runner prints
progress per case and is safe to interrupt and resume. Once all four
experiments have real ledger/provenance output,
`python3 summarize_test_results.py` will regenerate `summary.json` and
`INDEX.md` from the real results, and that output is the basis for the
final written report (implementation summary, exact commands run, files
created, validation evidence, CPU/MPS comparison if both were used,
completed/failure counts, compact result tables, limitations, and
confirmation nothing pre-existing was modified).
