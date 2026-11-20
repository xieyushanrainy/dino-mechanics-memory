# E12b: state-aware C1 physics for E11d ranking

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Decision

E12b is the selected mixed rigid/soft candidate selector.  It keeps the frozen
E11d deformation ranker and adds a small DINO-conditioned settling head plus
C1-style candidate diagnostics.  The selected validation weights are 0.05 for
universal jitter and 1.0 for settling physics.

## Motivation from E12a

Applying persistent rest to every material restored rigid support but reduced
soft deformation direction from 0.0883 to 0.0495.  This was not the right
physical objective: only 12.5% of recorded soft validation trajectories reach
a kinematic rest within the 59-frame window, compared with 74.0% of rigid
trajectories.  Soft objects are often still rebounding at the horizon.

E12b therefore separates two kinds of physics:

1. penetration and isolated angular jitter are undesirable for every object;
2. persistent rest, low tail motion, low floating and stable-face support are
   weighted by the probability that this observation should already have
   settled by the forecast horizon.

## Architecture

```text
E11b: 16 joint path/contact/deformation candidates
                   |
        +----------+-------------------+
        |                              |
        v                              v
frozen E11d deformation score    C1 candidate diagnostics
                                 gap, speed, angular step,
                                 rest, support margin/area
        |                              |
        |                    universal jitter energy
        |                    + settling energy
        |                              ^
        |                              |
        +------ global DINO --> settling head
                               p(settled by horizon)
                                      |
                                      v
 score = standardized E11d score
       - 0.05 * universal jitter energy
       - 1.00 * p(settle) * settling energy
                                      |
                                      v
                           highest-scoring candidate
```

The settling head is a 32-to-64-to-64-to-1 MLP.  It is trained on the recorded
terminal rest state, but at inference receives only the observation-derived
global DINO descriptor.  On UID-disjoint validation it obtains 90.87% accuracy
and 0.960 AUC.  There is no material label or oracle future at inference.

The selector changes only which generated candidate is returned.  It performs
no pose projection, clearance correction or seated-energy descent.

## Validation result

| Metric | E11d learned | E12b selected | Change |
|---|---:|---:|---:|
| rigid persistent-rest validity | 85.58% | **96.15%** | +10.57 points |
| rigid stable-support validity | 63.46% | **87.50%** | +24.04 points |
| rigid tail speed / radius | 0.01025 | **0.00956** | -6.7% |
| all stable-support validity | 32.69% | **45.19%** | +12.50 points |
| maximum angular step | 11.83 deg | **11.60 deg** | -1.9% |
| soft deformation direction | **0.08825** | 0.08521 | -3.4% |
| rigid false deformation / radius | **0.000598** | 0.000604 | +0.000006 |
| penetration rate | 0% | 0% | unchanged |

The predeclared selection gate required retaining at least 95% of E11d's soft
direction score; E12b retains 96.5%.  A second training seed selected the same
weights and reproduced rigid validity/support at 96.15%/87.50%, with soft
direction 0.08452.

## Interpretation

The missing C1 behaviour was recoverable mostly at ranking time.  The crucial
change was not a universal rest penalty, but an observation-conditioned
estimate of whether rest is appropriate within the prediction horizon.  This
lets rigid objects prefer low-motion, broad-support candidates without forcing
soft trajectories to discard legitimate rebound.

E12b is a better selector for the current E11b distribution.  It does not solve
missing modes: only 67.31% of validation episodes contain any C1-valid rest
candidate in the 16-sample bank.  Candidate generation must improve to exceed
that coverage ceiling.  In addition, support is measured on the undeformed
physics proxy; a future soft-contact version should evaluate the generated
deformed terminal surface when the object is predicted to settle.

## Reproduction

```bash
PYTHONPATH=src:. python -m experiments.dino_soft_diffusion_v1.train_e12b_state_aware_ranker \
  --device mps
```

Artifacts:

- `runs/dino_soft_diffusion_v1/E12b_state_aware_ranker_best.pt`;
- `runs/dino_soft_diffusion_v1/E12b_state_aware_ranker.json`;
- `runs/dino_soft_diffusion_v1/E12b_state_aware_ranker_seed1203.json`.
