# Boundary response versus non-penetration projection

Is the trajectory change seen in the boundary-intervention experiment a genuine
model response to the moved plane, or an artefact of the deterministic
non-penetration projection clamping the same underlying prediction against a
plane that happens to be in a different place?

The question matters because the two are indistinguishable from the rendered
video. Both produce an object that stops at the wall wherever the wall is put.
Only the first supports the claim that the frozen model conditions on boundary
geometry.

Measured on `boundary_contact_intervention_v3`: 38 cases, 204 conditions, the
selected checkpoint with no retraining.

## Conclusion

The rigid response is genuine and cannot be projection. The soft floor response
is also genuine, though it coexists with projection. The soft box group shows
essentially no response at all and should not be used to argue either way.

## 1. The rigid path is never projected

Architecture v4 bypasses non-penetration projection on the confident-rigid
route. `export_material_routed_deformation_trajectory.py` keeps the unprojected
reconstruction wherever `route == 0`:

```python
future = torch.where(routed.route[:, None, None, None].eq(0), future, projected)
```

The experiment records this per condition. Across every rigid condition:

| Group | Conditions | Route | Mean projection fraction | Max |
|---|---:|---|---:|---:|
| `rigid_floor` | 60 | rigid | `0.0000` | `0.0000` |
| `rigid_box` | 72 | rigid | `0.0000` | `0.0000` |
| `soft_floor` | 60 | soft | `0.0554` | `0.4548` |
| `soft_box` | 12 | soft | `0.0650` | `0.0713` |

`maximum_penetration_depth_pre_projection` is likewise `0.00000` throughout the
rigid groups: nothing ever penetrated, so there was nothing to clamp. The 132
rigid conditions are raw model output. Whatever differs between them was
produced by the model.

## 2. The response begins before any contact

If the projection were responsible, trajectories would coincide until the object
reached the moved plane and diverge only where clamping bites.

The median first frame at which the centre of mass departs from the original
condition is **frame 2** in all four groups — the first predicted frame, since
frames 0 and 1 are the observed inputs. The prediction is different from the
moment it is free to be.

The effect also appears in conditions where contact never occurs at all. On
`rigid/ac48d3cc29.../box/rollout_00`, moving the wall *outward* by `0.50r`
leaves the object `0.101r` clear of it for the whole rollout, yet shifts the
centre of mass by a mean of `0.916r`. A clamp cannot move a trajectory away
from a plane it never touches.

## 3. The magnitude scales with the intervention

`rigid/ac48d3cc29.../box/rollout_00`, wall `y_min`:

| Wall shift | Mean COM change | Closest approach | Contact frame |
|---|---:|---:|---:|
| outward `0.50r` | `0.916r` | `0.101r` | none |
| outward `0.25r` | `0.522r` | `0.074r` | none |
| original | — | `0.031r` | none |
| inward `0.25r` | `0.571r` | `0.000r` | 8 |
| inward `0.50r` | `1.142r` | `0.000r` | 2 |

Monotone in both directions, and roughly symmetric about the original.

The unrelated-wall control is close to null. Over all 14 control conditions the
largest COM change is `0.0102r`, mean `0.0012r` — one to two orders of magnitude
below the relevant-wall response in the same cases. The model is not simply
reacting to any change in its boundary input.

## 4. The soft box group is the exception

| Group | Intervention conditions | Median mean COM change |
|---|---:|---:|
| `rigid_floor` | 48 | `0.511r` |
| `soft_floor` | 48 | `0.452r` |
| `rigid_box` | 48 | `0.244r` |
| `soft_box` | 8 | `0.0008r` |

`soft_floor` responds at nearly the rigid magnitude despite carrying projection,
so projection is not a precondition for the response and does not explain it.
`soft_box` is three orders of magnitude smaller, registers no contact in any
condition, and comes from a single object. It carries no wall-contact
conclusion, which matches the note already in
`CURRENT_STRESS_TEST_ARTIFACTS.md`.

## 5. The contact threshold

`predicted_first_contact_frame` is the first frame at which the minimum
pre-projection signed distance to the moved plane falls to `0.01 * radius`,
otherwise `-1`.

That threshold is tighter than the point sampling. The rendered mesh is fitted
around the 2048 sampled points and extends beyond them, so a condition can look
like contact while the nearest sampled point is still clear — `0.031r`, or
12.1 mm, in the case above. The same gap appears in the frozen dataset: of 397
solver rollouts at rest, 221 had no point within `0.01r` of the floor, while
only 1 had none within `0.10r`.

Loosening the threshold does not fix this, because floor cases start near a
raised floor. On `rigid/8a417cb6d9.../floor/rollout_00`:

| Condition | `0.01r` | `0.02r` | `0.03r` | `0.05r` |
|---|---:|---:|---:|---:|
| lowered `0.50r` | 38 | 38 | 38 | 38 |
| lowered `0.25r` | 20 | 20 | 20 | 20 |
| original | 8 | 8 | 8 | 8 |
| raised `0.25r` | 6 | 6 | 6 | 6 |
| raised `0.50r` | **5** | **1** | **0** | **0** |

At `0.03r` the raised condition reports frame 0: the metric stops measuring when
contact happens and starts reporting that the object began close, destroying the
timing sweep. Meanwhile the box near-miss above only registers at `0.05r`. No
single threshold does both jobs.

Globally the choice is not load-bearing — 119 of 204 conditions register contact
at `0.01r` against 122 at `0.03r`. The threshold is therefore left at `0.01r`,
and the gallery reports the closest approach alongside, so a near-miss reads as
`no contact · closest 0.031r` rather than as absent data.

## Reproducing

All figures come from the recorded `provenance.json` of each case, except the
threshold sweep, which recomputes signed distance to the moved plane directly
from `predicted_trajectory.npz`. Fields used:

- `mean_projection_fraction`, `maximum_penetration_depth_pre_projection`
- `minimum_signed_distance_pre_projection`, `predicted_first_contact_frame`
- `com_trajectory_change_by_frame`, normalised by the case `radius`

The moved plane is the manifest `boundary_planes` entry for the condition's
`plane`, offset by its `delta` along the plane normal.

## Limitations

These are predictions, not solver runs; this document says the model responds to
the boundary, not that it responds correctly. Whether the response is physically
right is the separate contact-timing result. The control is near-null rather
than exactly null. And `soft_box` rests on one object and two cases.
