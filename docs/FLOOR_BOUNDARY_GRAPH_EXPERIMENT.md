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

## Selected training use

The boundary-conditioned global model is the first stage of the selected rigid
path. The complete launcher runs the following sequence for each seed:

```text
global COM + weighted Kabsch
    -> Gaussian linear contact correction
    -> SO(3) angular contact correction
```

Global training uses `1x` COM and `2x` direct geodesic Kabsch rotation
supervision with reduce-on-plateau scheduling. The sealed test split is not
loaded.

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/official_rigid_path_v1

nohup csh -f scripts/train_official_rigid_path.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/official_rigid_path_v1/console.log &

echo $! >! runs/official_rigid_path_v1/launcher.pid
```

Monitor with:

```csh
tail -f runs/official_rigid_path_v1/console.log
```

Expected outputs:

```text
runs/official_rigid_path_v1/global/seed*/best.pt
runs/official_rigid_path_v1/linear_contact/seed*/best.pt
runs/official_rigid_path_v1/angular_contact/seed*/best.pt
runs/official_rigid_path_v1/stage_timings.tsv
```
