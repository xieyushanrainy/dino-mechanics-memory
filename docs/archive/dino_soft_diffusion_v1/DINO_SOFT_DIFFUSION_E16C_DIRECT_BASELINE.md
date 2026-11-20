# E16c: full-data direct-joint baseline

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run, validate, diagnose, and stop
- Origin Date: 2026-10-21
- Verification Status: VERIFIED on the 208-episode UID-disjoint validation split
- Version Label: E16c

## Question

Does ordinary one-step diffusion training of the consolidated direct generator
match E15d in full reverse sampling?

## Training behavior

E16c was trained from random initialization; no E16b weights were reused.  Its
3,000-step embedded codec reproduced the representation result:

- soft direction cosine: 0.788;
- soft RMSE: 0.00943 radii;
- rigid leakage: 0.000258 radii.

The deterministic high-noise joint-state validation error improved from 1.022
at step 500 to 0.962 at step 2,000.  Step 2,500 worsened slightly to 0.963,
with patch/wrench error already flat.  The run was stopped rather than spending
the remaining budget on a plateaued objective.

## Full reverse result at step 2,000

| Metric | E15d | E16c | Gate | Result |
|---|---:|---:|---:|---|
| COM RMSE / radius | 0.5355 | 0.5785 | <= 0.59 | pass |
| Rotation error | 54.67 deg | 57.02 deg | <= 60 deg | pass |
| Pressure-centre error / radius | 0.5686 | 0.5714 | <= 0.63 | pass |
| Soft deformation direction | 0.0619 | **0.0830** | >= 0.055 | pass |
| Contact F1 | 0.9299 | 0.8647 | >= 0.91 | fail |
| Patch-area ratio | 2.9457 | 3.6359 | <= 3.25 | fail |
| Rigid leakage / radius | 0.001351 | 0.007782 | <= 0.0015 | fail |

## Diagnosis

The direct architecture preserves path quality and improves soft deformation
direction, so the missing frozen generative prior is not the main problem.
The failures align with three training choices:

1. contact activity is one channel inside an unweighted state MSE, producing
   high recall but only 0.800 precision;
2. the point decoder is fine-tuned on noisy generated latents, allowing the
   excellent rigid representation ceiling to drift; and
3. patch area receives weak supervision and the model never trains on states
   produced by its own long reverse chain.

## Decision

E16c is rejected as the final checkpoint but validates the simplified direct
architecture.  E16d will freeze the trained codec, add explicit contact and
stronger patch/rigid objectives, and finish with generated-state roll-in.  It
will still train from scratch in one command and retain no intermediate
checkpoint dependency.

Checkpoint retained for diagnosis:
`runs/dino_soft_diffusion_v1/E16c_full_best.pt`.
