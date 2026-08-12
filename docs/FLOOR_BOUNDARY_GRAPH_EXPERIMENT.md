# Explicit floor-boundary graph matched ablation

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-08-12
- Verification Status: UNVERIFIED
- Version Label: floor_boundary_graph_v1

## Question and hypothesis

Does representing the floor as an explicit graph interaction improve global
motion prediction over an otherwise identical adapter without boundary
messages?

The hypothesis is that analytic point-to-plane edges provide a more usable
boundary representation than treating floor-relative height as an ordinary
feature. The expected benefit is greatest near contact, especially for rigid
objects whose COM and rotation must jointly keep their support geometry above
the floor.

## Matched design

The experiment runs seeds 42 and 123. Both arms load and freeze the matching
external-force global and weighted-Kabsch checkpoints. Both train an identically
initialized COM/Kabsch correction adapter on the same mixed rigid/soft-solid
samples, batches, optimizer and objective.

- `control`: boundary messages are exactly zero;
- `boundary`: dynamic analytic floor-edge messages are enabled.

Each provisional rigid point is connected to one analytic plane node. Edge
features contain frozen physical features, normalized reference coordinates,
predicted point velocity and signed point-to-floor distance. A differentiable
proximity weight makes edges stronger near or below the plane. Point messages
condition Kabsch motion evidence; their graph aggregate conditions COM.

The graph uses only causally predicted provisional motion. It does not use
ground-truth future contact, deformation, trajectory or family labels at
inference.

## Training and scope

```text
loss = standard COM trajectory loss + 2 * Kabsch geodesic rotation loss
```

There is deliberately no penetration, floor-gap or contact auxiliary loss.
This prevents the previous upward-clearance shortcut from confounding whether
the representation itself helps. Training uses both rigid and soft-solid
samples so the experiment remains aligned with the intended shared model.

- Maximum epochs per arm: 25
- Early stopping patience: 7
- Learning rate: `1e-4`, reduce on plateau
- Draws per epoch: 120
- Sealed test trajectories: never loaded
- Expected RTX 4060 runtime: approximately 0.5–1.5 hours for all four runs

## Pre-registered evaluation

The primary comparison is `boundary` versus its matching `control`, separately
for both seeds and then as a two-seed mean.

Primary rigid metrics:

1. radius-normalized COM error;
2. SO(3) rotation error;
3. hard rigid-envelope floor-gap MAE.

Guardrails:

1. penetrating-frame rate and penetration depth;
2. floating-at-target-contact rate;
3. contact-clearance velocity error and excess-bounce rate;
4. soft-solid COM and rotation must also be reported.

The representation is considered promising only if the rigid two-seed mean
improves COM and floor-gap MAE, the direction is reproduced in both seeds, and
floating does not increase by more than one percentage point. With two seeds,
this remains a directional MVP rather than a significance claim.

## Lab command

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/floor_boundary_graph_v1

nohup csh -f scripts/train_floor_boundary_graph.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/floor_boundary_graph_v1/console.log &

echo $! >! runs/floor_boundary_graph_v1/launcher.pid
```

Monitor with:

```csh
tail -f runs/floor_boundary_graph_v1/console.log
```

Expected checkpoints:

```text
runs/floor_boundary_graph_v1/control/seed42/best.pt
runs/floor_boundary_graph_v1/boundary/seed42/best.pt
runs/floor_boundary_graph_v1/control/seed123/best.pt
runs/floor_boundary_graph_v1/boundary/seed123/best.pt
```
