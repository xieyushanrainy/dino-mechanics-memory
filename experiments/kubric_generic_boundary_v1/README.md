# Kubric generic-boundary / multi-object diffusion v1

This experiment extends the selected floor-support diffusion model with:

- a variable set of analytic plane tokens for static boundaries;
- the observed point clouds of every moving object in the scene;
- point-order and object-order invariant hierarchical pooling;
- a frozen copy of the selected floor/rest denoiser;
- a gated residual restricted to tangential COM increments.

The selected G7 checkpoint disables moving-object proxy tokens.  Moving objects
enter only through their point clouds; the collider-token path is reserved for
analytic static boundaries.

## Selected artifacts

- checkpoint: `runs/kubric_generic_boundary_v1/G7_full_best.pt`
- cache: `runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt`
- audit: `runs/kubric_generic_boundary_v1/A0_dataset_audit.json`
- four rollout reports: `runs/kubric_generic_boundary_v1/G7_rollout_seed*.json`

## Reproduce training

```bash
PYTHONPATH=src:scripts:. /opt/anaconda3/envs/mpm-dino-poc/bin/python \
  -m experiments.kubric_generic_boundary_v1.train_protected_residual \
  --tangential-only --disable-object-proxies \
  --output runs/kubric_generic_boundary_v1/G7_full.json --device mps
```

## Deployable validation inference

```bash
PYTHONPATH=src:scripts:. /opt/anaconda3/envs/mpm-dino-poc/bin/python \
  -m experiments.kubric_generic_boundary_v1.evaluate_scene_adapter \
  --generic runs/kubric_generic_boundary_v1/G7_full_best.pt \
  --output runs/kubric_generic_boundary_v1/G7_rollout_seed1042.json \
  --samples 16 --seed 1042 --device mps
```

This uses nearest support face, kinematic support onset, four-vote consensus and
plurality/lowest-score fallback.  It uses no oracle inference modes.

## Boundary contract

Each plane represents the admissible half-space
`(x - boundary_point) dot boundary_normal >= 0`.  An axis-aligned box is six
inward-facing plane tokens; a convex polytope is its plane set.  Plane order is
irrelevant.  G7 was trained only with Kubric's implicit horizontal floor, so the
representation accepts boxes but the checkpoint has **not learned or validated
wall/box collision response**.  Such a claim requires trajectories containing
those boundaries.

## Tests

```bash
PYTHONPATH=src:scripts:. /opt/anaconda3/envs/mpm-dino-poc/bin/python \
  -m pytest tests/test_kubric_generic_boundary.py -q
```

Tests cover point/object/plane permutation invariance, exact warm-start parity,
channel protection, support-onset masking, scene-cache construction and six-plane
box compatibility.
