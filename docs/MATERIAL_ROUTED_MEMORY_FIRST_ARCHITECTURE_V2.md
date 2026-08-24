# Material-routed Memory-first architecture v2

## Decision status

This is the authoritative material-routed architecture. It replaces the
single corrected-rigid path documented in
`archive/MEMORY_FIRST_ARCHITECTURE.md`. Frozen run artifacts still require
local hash verification when transferred between machines.

The selected design prioritizes validation evidence, causal simplicity and a
stable handoff to deformation training. Failed angular and joint-soft variants
remain experimental evidence only.

The selected downstream deformation realization is now the successful
directional MVP v2:

```text
runs/material_routed_deformation_directional_mvp_v2/seed42/best.pt
architecture: v5_material_routed_causal_directional_memory_first_v2
selected epoch: 60
validation loss: 0.00996843
```

It preserves the frozen routing and pose branches described below. Freshly
initialized interaction and memory-first deformation layers are trained only
on pure-soft examples. The success designation means that validation and
visual inspection confirm non-collapsed 5%-radius magnitude, inward
compression, outward restoration velocity, high causal-envelope correlation,
pre-impact suppression, and no expansion beyond the configured tolerance. It
is not a claim of sealed-test promotion or final contact/penetration handling.

## Corrected component selection

### Material gate: select DINO-only v3

Selected artifact:

```text
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt
```

The gate uses only masked mean and standard deviation of observed DINO point
features. It receives no radius, bounding box, static geometry, physical hidden
state, force, future trajectory, boundary response or expert output.

Validation evidence reported from the lab run:

- UID AUROC: `1.0`;
- balanced accuracy at the generic 0.5 threshold: `0.9615`;
- Brier score: `0.02013`;
- conservative all-rollout routing: zero rigid-to-soft and zero soft-to-rigid
  errors across 416 validation rollouts;
- validation routing coverage: `1.0`;
- calibrated thresholds: rigid at or below `0.63059`, soft at or above
  `0.81913`.

The gate is trained independently before either expert. Rigid/soft labels are
training supervision only and are unavailable at inference. DINO can still
encode source-domain or family shortcuts, so the sealed test and future
same-pipeline material data remain necessary external-validity checks.

### Rigid expert: select staged V3 linear-only

Selected artifacts:

```text
runs/official_rigid_multiboundary_v2/global/seed42/best.pt
runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
```

The global trunk supplies COM, weighted-Kabsch rotation and physical features.
The V3 linear-only expert corrects COM/velocity and applies deterministic
multi-plane non-penetration projection. It does not apply a learned angular
residual.

Validation comparison:

| Metric | V3 linear-only | V3 after joint refinement |
|---|---:|---:|
| point error | **0.50779** | 0.50824 |
| rotation error | 48.2145 deg | 48.1997 deg |
| angular-velocity error | **0.045009** | 0.045020 |
| false-floating rate | 0.03362 | 0.03362 |
| rest COM speed | **0.008579** | 0.008581 |

Joint refinement changes rotation by only `0.015` degrees while slightly
worsening point and angular-velocity error. Linear-only therefore wins on
simplicity and is at least equivalent on the important contact metrics.

### Soft path: select global pass-through, not a learned soft expert

The best completed learned soft checkpoint is:

```text
runs/material_routed_contact_mvp_v1/soft_expert/seed42/best.pt
```

It is the best stable learned soft corrector tested, but it plateaued at epoch
1. Across dedicated-soft validation it changed performance only slightly:

| Metric | Frozen global | Learned soft expert | Relative improvement |
|---|---:|---:|---:|
| combined COM error | 0.40596 | 0.40274 | 0.80% |
| combined point error | 0.49591 | 0.49348 | 0.49% |
| floor COM error | 0.45852 | 0.45838 | 0.03% |
| box COM error | 0.35341 | 0.34709 | 1.79% |

This is not enough evidence to justify an additional learned recurrent module
in the final path. The final soft “expert” is therefore a parameter-free
identity policy: preserve the frozen global COM and weighted-Kabsch rotation.
This also preserves more of the global soft rebound than the rigid rest
corrector.

The learned soft expert is archived as experimental evidence, not a deployed
dependency. If a later same-domain experiment produces a clear
rebound/contact improvement, it may replace the pass-through behind the same
router interface without changing the deformation architecture.

## Final architecture

```text
observed frames + graph/physical inputs + planar boundaries
                              |
                              v
              frozen shared global physical trunk
                 |             |              |
              global COM   weighted Kabsch   physical features
                 |             |
                 +--- global rigid proposal --+
                              |
observed DINO points -> frozen DINO-only material gate
                              |
                   +----------+-----------+
                   |                      |
            confident rigid       soft or uncertain
                   |                      |
          frozen V3 linear         identity/pass-through
          contact corrector        global proposal
                   |                      |
                   +------ routed causal pose ------+
                                      |
                   causal interaction encoder v2
                        |         |
                     latent   contact*
                        |
 routed COM + floor -> deterministic envelope/phase clock
                        |
       top-3 memory retrieval and causal phase interpolation
                        |
                 Memory-first deformation reader
                                      |
                         canonical deformation

* Diagnostic/training head only; never an inference input. The learned
  interaction event-time head is not used by selected directional MVP v2.
```

Routing is object-level and deterministic for one rollout:

```text
if p_soft <= rigid_threshold:
    routed pose = V3 linear-only rigid correction
else:
    routed pose = frozen global proposal
```

The calibrated abstention interval intentionally falls through to the global
proposal. This avoids applying a rigid rest policy to an uncertain soft object
and avoids applying an unproven learned soft correction to an uncertain rigid
object.

Global weighted-Kabsch rotation is retained on both branches. No angular
contact corrector, staged angular branch or joint SE(3) soft expert is deployed.

### Selected deformation policy

For soft and uncertain routes, the routed global COM height above the floor
defines a normalized compression envelope. The selected deformation reader
targets a peak RMS displacement of `0.05 * object radius`. The same envelope
drives an ordered memory clock: `-1 -> 0` during compression and `0 -> +1`
only during restoration observed inside the predicted horizon.

The loss combines causal-envelope and peak-band matching, floor-facing inward
compression, outward restoration velocity, pre-impact suppression,
conditional terminal restoration, temporal and graph smoothness, a 2%
no-expansion strain cap, and a minimum 25% floor-band deformation-energy share.
No ground-truth future deformation, COM, or rotation is used by this objective.

At the selected epoch, validation envelope correlation is `0.9873`, peak
deformation is `0.04999` radius, compression and restoration direction losses
are `0.00109` and `0.00158`, mean contact energy is `0.280`, and pre-contact
deformation is `0.000925` radius. The median per-UID envelope loss is `0.00449`;
the worst UID remains `6c901e2` at `0.02462`.

The principal remaining deformation limitation is an early, broad
near-maximum plateau on some objects. Contact localization also remains weaker
on the hardest UID. The deterministic clock also maps the routed-COM minimum
to interpolation coordinate zero while the third stored bank phase retains its
historical peak-deformation label; the jointly trained reader adapts to that
mapping, but phase-token semantics still require ablation. These limitations
are recorded so later refinements do not silently replace the successful v2
baseline.

## Changes from `MEMORY_FIRST_ARCHITECTURE.md`

| Original architecture | Material-routed v2 |
|---|---|
| one global -> Gaussian linear -> angular rigid path for every object | DINO routes rigid objects to V3 linear-only and soft/uncertain objects to global pass-through |
| DINO used only for memory retrieval | DINO is used independently for material routing and memory retrieval |
| separate Gaussian angular corrector deployed | angular corrector removed |
| corrected path always ends in learned angular SO(3) residual | both routes retain global weighted-Kabsch rotation |
| one `SelectedRigidPath` feeds interaction | a new material-routed causal-pose interface feeds interaction |
| no rigid/soft classifier | explicit supervised DINO-only material gate |

The memory reader and canonical-deformation representation do not otherwise
change in this architectural revision.

## Deformation handoff contract

The causal interaction encoder must consume the routed pose, not the raw global
pose and not the historical global-linear-angular pose. Its inputs are:

- normalized reference geometry;
- routed causal COM/rotation/rigid point trajectory;
- frozen global physical point features;
- active planar boundaries and masks.

For the selected directional MVP v2, memory interpolation additionally consumes
the deterministic phase clock derived from routed COM and floor height. The
interaction encoder's learned event-time output is not the deployed memory
clock. This distinction is part of the checkpoint and inference contract.

The material probability and route ID should be logged for audit. For the first
deformation run they should not be additional interaction or deformation-reader
features, and they should not directly multiply deformation amplitude. This
isolates the benefit of correcting the causal pose input from a second use of
the classifier.

Because its rigid-trajectory input changes, the historical interaction
checkpoint is incompatible and must be retrained. Any downstream deformation
checkpoint trained with the historical interaction path is likewise
incompatible. Checkpoint loading must protect hashes for:

- the frozen global trunk;
- the DINO-only gate;
- the V3 linear-only rigid expert;
- the routing thresholds and routing contract;
- the newly trained interaction encoder;
- the selected memory bank where applicable.

The mechanical bank's stored target deformation is conceptually independent of
the route, but its dataset scope and content hash must still match the final
deformation plan. Reuse is allowed only after that separate bank audit; this
draft does not silently approve a historical mixed bank.

## Training and evaluation rules

1. Freeze the global trunk, DINO-only gate and rigid expert during interaction
   and deformation training.
2. Never provide family/material labels at inference.
3. Never load the sealed test during training, calibration, debugging or model
   selection.
4. Report routing, rigid-motion and deformation metrics separately for rigid
   versus soft and floor versus box.
5. Include an oracle-routing validation diagnostic to distinguish gate errors
   from expert errors; oracle labels remain evaluation-only.
6. Preserve the existing six-plane boundary contract and `boundary_top_k=3`.
7. Retrain interaction from random initialization on the frozen routed pose.
8. Treat all angular-corrector and joint-soft checkpoints as archived
   experiments rather than fallback inference stages.
9. For directional MVP v2, use the deterministic causal phase clock identically
   in training, validation, visualization, and packaged inference.

## Deployment prerequisites

- download and hash-verify the DINO-only gate checkpoint;
- use `load_final_material_routed_path`, whose soft and abstaining branches are
  frozen-global pass-through;
- add route, threshold, hash and causal-input contract tests;
- run validation panels for rigid/soft x floor/box and held-out boundaries;
- freeze a new interaction/deformation run version after retraining interaction;
- reserve the sealed test for the final one-time evaluation.
