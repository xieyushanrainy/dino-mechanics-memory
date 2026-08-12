# Generic plane-boundary architecture and two-seed pipeline

## Scope

The architecture accepts a padded, unordered set of planar boundaries:

```text
boundary_point     [B,M,3]
boundary_normal    [B,M,3]
boundary_velocity  [B,M,3]
boundary_mask      [B,M]
```

Current `realistic_1k` samples expose their floor as `M=1`, with point
`(0,0,floor_z)`, inward normal `(0,0,1)`, zero velocity and a valid mask. A
future dataset may supply floors, walls, ceilings or sloped/moving planes in
any order without changing model dimensions. The nearest `k=2` valid planes
are selected for each point, so learned edge cost is independent of a larger
total boundary count after the cheap distance calculation.

## Model contract

The generic edge representation contains plane-relative quantities:

- signed distance;
- inward normal;
- normal approach velocity;
- tangential velocity;
- shared physical point features.

Messages are proximity weighted and permutation-invariantly summed over the
selected boundaries. Pointwise messages condition the integrated weighted
Kabsch rotation path; their point aggregate conditions COM. The interaction
stage uses nearest-plane signed distance rather than a world-axis floor scalar.
Memory retrieval and the post-retrieval deformation reader are unchanged.

The new configs use contracts `v5_generic_boundary_kabsch_physical_v1` and
`v5_generic_boundary_interaction_v1`. Legacy configs and checkpoints retain the
V3 contracts. Boundary residual projections are zero initialized, but the new
global stage is trained from random weights as requested; no old global or
Kabsch checkpoint initializes it.

The current data validates only the single horizontal floor special case. The
interface supports multiple planes, but multi-wall collision performance must
not be claimed until trajectories generated with those walls are available.
Current contact/event labels and memory phases also remain floor-derived.

## Sequential two-seed training

The launcher completes all three stages for seed 42 before starting seed 123:

```text
seed42 global -> seed42 interaction -> seed42 deformation
seed123 global -> seed123 interaction -> seed123 deformation
```

Each stage is capped at 120 epochs with early stopping. Global training uses
`1x` COM and `2x` direct geodesic Kabsch rotation supervision and reduce-on-
plateau scheduling. The sealed test split is not loaded.

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/generic_boundary_kabsch_v1

nohup csh -f scripts/train_generic_boundaries.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/generic_boundary_kabsch_v1/console.log &

echo $! >! runs/generic_boundary_kabsch_v1/launcher.pid
```

Monitor with:

```csh
tail -f runs/generic_boundary_kabsch_v1/console.log
```

Expected outputs:

```text
runs/generic_boundary_kabsch_v1/global/seed42/best.pt
runs/generic_boundary_kabsch_v1/interaction/seed42/best.pt
runs/generic_boundary_kabsch_v1/deformation/seed42/best.pt
runs/generic_boundary_kabsch_v1/global/seed123/best.pt
runs/generic_boundary_kabsch_v1/interaction/seed123/best.pt
runs/generic_boundary_kabsch_v1/deformation/seed123/best.pt
runs/generic_boundary_kabsch_v1/bank/training_bank.pt
```
