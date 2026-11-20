# E12a: C1-constrained E11d selection

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Does the existing 16-sample E11b bank already contain candidates that recover
C1's stable support, low terminal motion and low jitter, while E11d retains its
learned deformation preference?

## Method

The frozen E11b generator and frozen E11d candidate-only ranker are unchanged.
Every generated path is decoded and assigned deployment-available diagnostics:

- tail COM speed and angular step;
- minimum boundary gap and penetration;
- maximum angular step;
- persistent terminal rest;
- nearest stable convex-hull face, support margin and relative face area.

E12a first restricts selection to candidates within a small energy margin of
the best C1-style candidate, then lets E11d rank inside that trust region.  It
does not alter or project a generated trajectory and reads no recorded future
during selection.

## Validation result

The unchanged bank contains at least one persistent-rest, nonpenetrating
candidate for 67.31% of the 208 validation episodes, and at least one candidate
meeting the support criterion for 55.29%.

| Selector | Physics valid | Support valid | Tail speed | Max angular step | Soft direction |
|---|---:|---:|---:|---:|---:|
| E11d learned | 46.63% | 32.69% | 0.01587 | 11.83 deg | **0.0883** |
| Physics only | 60.58% | 50.00% | **0.01121** | **8.37 deg** | 0.0547 |
| E12a, margin 0.01 | **67.31%** | **53.85%** | 0.01193 | 9.23 deg | 0.0495 |

Penetration was zero for all compared selections.  The 0.01 trust region also
raised rigid physics validity from 85.58% to 97.12% and rigid support validity
from 63.46% to 88.46%.

## Interpretation

The C1 properties are recoverable for rigid objects from the existing sample
bank, but a hard universal rest gate is not the final solution.  Only 12.5% of
recorded soft validation trajectories reach a kinematic rest within the
59-frame horizon, and their labelled rest rate is zero.  Consequently, forcing
the rigid rest criterion onto soft objects suppresses valid rebound modes and
reduces deformation direction from 0.0883 to 0.0495.

E12a is retained as a diagnostic and rigid-safe fallback, not as the mixed
model.  E12b should make terminal-state preference observation-conditioned:
penetration and jitter apply universally, while persistent rest and stable-face
support become strong objectives only when the observed material/dynamics
indicate settling within the forecast horizon.

## Reproduction

```bash
PYTHONPATH=src:. python -m experiments.dino_soft_diffusion_v1.audit_e12a_physics_selector \
  --rebuild-physics --device mps
```

Artifacts:

- `runs/dino_soft_diffusion_v1/E12_physics_cache.pt`;
- `runs/dino_soft_diffusion_v1/E12a_physics_selector.json`;
- `runs/dino_soft_diffusion_v1/E12a_physics_selector.log`.
