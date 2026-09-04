# Renderer patches

`render_trajectory_video_shared_camera.patch` applies to
`../../../coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py`.

It adds two optional flags, `--camera-target x y z` and `--camera-scale s`,
which override the framing that the renderer otherwise derives from the
bounding box of the trajectory it was handed. Nothing changes when the flags
are omitted, so every existing invocation renders byte-identically.

The flags exist because a prediction and its solver ground truth have different
bounding boxes, so the default rule gives them different cameras and the two
videos cannot be compared frame for frame.
`batch_render_material_routed_v4.py` computes one framing over the union of both
trajectories and passes it to every render of that rollout.

That repository had uncommitted local edits to this file when the patch was
prepared, so it was verified against a copy rather than applied. Apply it with:

```bash
cd ../coderepos/DINO_VLM_sim_dataset_gen
git apply /path/to/dino-mechanics-memory/scripts/patches/render_trajectory_video_shared_camera.patch
```

`batch_render_material_routed_v4.py` checks that the renderer advertises
`--camera-target` and stops with this instruction if it does not.
