# Rigid-prior two-pass physical trunk v1

## Material Passport

- Origin mode: experiment plan and implementation
- Recorded: 2026-08-26
- Verification status: implementation pending training
- Sealed test used: no
- Promotion status: experimental only

## Purpose

This is an isolated from-scratch replacement experiment for the shared physical
trunk. It repairs the two severe rotation failures confirmed in
`docs/ROTATION_FAILURE_DIAGNOSIS_V1.md` without modifying the deployed source,
launchers, configurations, run directories or checkpoints.

The experiment has its own architecture contract and cannot load the selected
global checkpoint.

## Repairs under test

### A1: rigid future geometry

The deployed trunk extrapolates every point independently and constructs future
graph edges from the resulting sheared cloud. This experiment instead computes:

```text
observed Kabsch step rotation = R(x0 -> x1)
COM prior[t]                  = ballistic COM[t]
rotation prior[t]             = Exp(t * Log(R(x0 -> x1)))
point prior[t]                = COM prior[t] + reference_shape @ rotation prior[t]
```

The constant-angular-velocity rotation is an input prior, not the final
prediction. Pairwise distances remain invariant at every horizon, even when
the prior becomes inaccurate after contact.

### A2: pose-consistent boundary reasoning

The model performs two explicit rotation passes:

```text
rigid-prior trunk features
        -> supervised provisional weighted Kabsch pose
        -> boundary graph evaluated at that provisional pose
        -> boundary-conditioned final weighted Kabsch pose
```

Both Kabsch heads receive direct rotation loss. The boundary graph no longer
depends on the discarded internal 6D rotation head.

## Training isolation

Outputs are written only under:

```text
runs/rotation_rigid_prior_twopass_physical_v1/seed<seed>/
```

The launcher does not accept an initialization checkpoint and uses a distinct
stage and architecture contract. Existing `runs/official_*`, material-router
and deformation artifacts are never read or overwritten.

## Launch

```csh
csh -f experiments/rotation_rigid_prior_twopass_v1/train.csh \
  /path/to/new_datasets 42
```

The run trains on the balanced rigid and soft-inclusive training cohorts,
selects on validation only, and then writes `validation_metrics.json`. The
sealed test remains inaccessible.

## Promotion gates

Compare the new seed-42 validation report with the frozen global baseline.
Continue to seed 123 only if all of the following hold:

- rigid rotation error improves by at least 15% from `48.2145` degrees;
- rigid late-rotation error improves by at least 15% from `56.8172` degrees;
- rigid predicted/target magnitude ratio improves materially and does not
  achieve that gain by increasing direction error;
- angular-velocity error improves by at least 15% from `0.045009`;
- rigid false-floating rate is no worse than 5%;
- no boundary panel regresses by more than 2 degrees;
- the three-plane corner panel improves rather than repeating the removed
  angular corrector's regression;
- `rigid_prior_radius_error` remains below `1e-5`.

Passing these gates promotes only the physical-trunk candidate. Gate, rigid
contact and deformation layers must then be retrained against its new protected
hash; no existing downstream checkpoint may be reused.
