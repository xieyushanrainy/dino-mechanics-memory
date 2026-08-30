# Angular contact expert v1

## Material passport

- Recorded: 2026-08-30
- Addresses: P0.4 (router discards expert rotation) and P1.6 / C4 (no static
  stability objective)
- Verification status: implemented and smoke-tested locally; **not yet trained**
- Sealed test used: no
- Promotion status: experimental only
- Deployed `src/`, `scripts/`, `config/` and manifests: unmodified

## The lock this removes

The selected V3 rigid expert is trained linear-only. `train_final_rigid_linear_v2.py`
re-enables `input`, `linear_recurrent`, `velocity_delta`, `linear_activation`
and leaves the angular modules frozen at their zero initialisation. Verified in
the deployed checkpoint:

```text
axis_angle.weight  absmax = 0.000e+00
axis_angle.bias    absmax = 0.000e+00
```

So `angle_delta = angular_gate * max_angle * tanh(0) = 0` and
`R_expert == R_global` for every frame. The router then returns
`rotation=global_output.rotation` unconditionally
(`material_routed_contact.py:116`), and the non-penetration safeguard is a pure
translation. Nothing downstream of the trunk can alter orientation, so the body
is lifted clear of the plane at whatever orientation the trunk produced.

## Measured baseline of the symptom

Validation, rigid cohort, deployed linear-only expert
(`evaluate.py`, reproduced below by the launcher):

| metric | linear-only |
|---|---:|
| rotation | 48.2145 deg |
| late rotation | 56.8172 deg |
| angular velocity error | 0.0450 |
| false floating | 0.0336 |
| penetration | 0.0000 |
| support margin | 1.7519 |
| **unstable rest fraction** | **0.4661** |

| panel | rotation |
|---|---:|
| floor only | 41.97 |
| box single plane | 43.57 |
| box edge two plane | 58.79 |
| box corner three plane | 90.03 |

The first five reproduce `ROTATION_FAILURE_DIAGNOSIS_V1.md` section 4.3 to five
significant figures, which cross-validates the evaluator. The last two rows are
new: **on 47% of resting frames the centre of mass projects outside the contact
footprint.** That is the "balances at an implausible angle" symptom measured
rather than described.

## What this experiment changes

1. **`train.py`** resumes the selected linear checkpoint and unfreezes *only*
   `angular_recurrent`, `axis_angle`, `angular_activation` (8 tensors). The
   linear path stays frozen, verified bit-identical after training, so COM
   behaviour is preserved and any regression is attributable to rotation alone.
2. **`stability.py`** adds the static-stability objective the repository lacks.
   `unified_contact_loss` already covers touching (`support_gap`) and not
   intersecting (`penetration`); neither asks whether the pose is *supportable*.
   The term is a smooth surrogate for the support polygon: in-plane distance
   from the COM projection to the contact-weighted centroid, over the
   contact-weighted spread. Values above 1 mean the COM is outside the
   footprint. Applied only to frames the ground truth has at rest, per section
   4.4's caution against penalising frames that are still moving.
3. **`routed_path.py`** routes rotation with position and com instead of
   hardcoding global, and asserts the three describe one pose. This is required
   for promotion, not optional: once `angle_delta` is nonzero, returning the
   expert's `position` beside the global `rotation` is a correctness bug.

## This has failed once before

From `runs/official_rigid_multiboundary_v2/angular_contact/seed42/`, the removed
angular corrector bought `2.36` deg of post-contact rotation while raising false
floating from `3.97%` to `15.39%`, and made the corner panel worse
(`96.095 -> 98.674`). **Watch false floating and the corner panel as closely as
rotation.** The difference this time is the stability objective, which that
attempt did not have; the hypothesis is that rotation-only supervision is what
drove the body off its support.

## Promotion gates

All must hold, on validation, before this replaces anything:

- `unstable_rest_fraction` improves materially from `0.4661`;
- `support_margin` moves toward `1.0` from `1.7519`;
- `false_floating_rate` no worse than `0.0336`;
- `penetration_fraction` stays `0.0000`;
- `rotation_degrees` does not regress from `48.2145`;
- no boundary panel regresses by more than 2 deg;
- the corner panel improves rather than repeating the earlier regression;
- repeats on a second seed.

Passing promotes the expert **and** requires the router change. Every downstream
consumer of the routed rotation must then be re-validated.

## Run

```csh
csh -f experiments/angular_contact_expert_v1/lab/train_angular_contact_expert.csh \
  /path/to/new_datasets 120 42 2.0
```

Arguments: dataset root, epochs, seed, stability weight. The launcher migrates
the frozen global trunk for the 20-input encoder at HEAD (commit `2633b68`),
audits the dataset contract, trains, evaluates against the deployed linear-only
expert, and writes `runs/angular_contact_expert_v1_results.tgz`.

`setenv DMM_DEVICE mps` for a local dry run.

## Known blocker this exposed

Commit `2633b68` narrowed the initial node encoder from 22 to 20 inputs, so the
**deployed global trunk cannot be loaded at HEAD** — and neither can any
checkpoint downstream of it. The launcher migrates it automatically
(`probes/migrate_input_mask_checkpoint.py`, folds the two removed duplicate mask
columns into the bias, exactly equivalent on masked output, verified to
`4.8e-07`). This affects the whole V4 stack on this branch, not just this
experiment.
