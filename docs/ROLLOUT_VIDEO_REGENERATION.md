# Rollout video regeneration

Queued work for `video/material_routed_directional_mvp_v4_multibounce_projected`.
Nothing here has been run beyond a four-rollout verification. Every command is
resumable: an artifact that already exists is skipped unless `--overwrite`.

## Prerequisite

Apply the renderer patch once:

```bash
cd ../coderepos/DINO_VLM_sim_dataset_gen
git apply /path/to/dino-mechanics-memory/scripts/patches/render_trajectory_video_shared_camera.patch
```

It adds three optional flags and changes nothing when they are absent:
`--camera-target`, `--camera-scale` and `--container-bounds`. The batch refuses
to start without them unless `--camera independent` is passed.

## Approach: keep the existing videos

The 557 prediction videos each frame themselves, and every one recorded its
camera in the JSON beside it. Rather than re-render them so a shared camera can
be imposed, the ground-truth and mesh-only renders **adopt the framing the
prediction video already has** (`--camera prediction`, the default). The
prediction videos are then never touched and the pair still lines up frame for
frame.

The exception is a rollout whose solver trajectory would fall outside that
frame, which happens when the prediction diverges badly. There the batch widens
to the union of both and re-renders that one prediction as well, recording it as
`predicted:reframed`. Measured over the current set: **535 of 557 rollouts fit
the existing frame; 22 need widening.**

## Outstanding work

| Item | Renders |
| --- | --- |
| Mesh-only prediction, no point cloud | 557 |
| Ground truth, with point cloud | 557 |
| Ground truth, mesh only | 557 |
| Soft box redo, container now drawn | 140 |
| Predictions needing a widened frame | 22 |
| First frame and force-annotated frame | free, lifted from the mesh render |

Roughly 1830 renders, about 9 hours at the measured ~18 s per render.

## Run it

Soft box first, so the container fix lands before anything adopts those frames:

```csh
/opt/anaconda3/envs/mpm-dino-poc/bin/python scripts/batch_render_material_routed_v4.py \
  --splits train validation test --families soft --boundaries box \
  --stages predicted --overwrite --camera independent --device cpu \
  --report batch_report_soft_box.json
```

Then everything else, adopting the prediction framing:

```csh
/opt/anaconda3/envs/mpm-dino-poc/bin/python scripts/batch_render_material_routed_v4.py \
  --splits train validation test --device cpu \
  --report batch_report_full.json
```

## Afterwards

```csh
# Re-score; manual verdicts in the file are carried forward automatically.
/opt/anaconda3/envs/mpm-dino-poc/bin/python scripts/analyse_rollout_video_quality.py

# Refresh the review site catalog.
cd visualisation && node scripts/export_rollout_video_catalog.mjs
```

Do not run the analysis while someone is saving verdicts on the review site:
both rewrite `rollout_quality_metadata.json` whole, and the last writer wins.

## Notes

- `--device cpu`: this machine has no CUDA, and MPS would make the predictions
  numerically different from the 557 already rendered.
- Rigid box videos already draw their container from dataset metadata. Passing
  `--container-bounds` gives them the identical cube, so nothing changes there.
- Training-split videos are a memorization view, not held-out evidence.
