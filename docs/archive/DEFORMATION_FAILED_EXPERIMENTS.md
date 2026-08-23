# Deformation failed and superseded experiments

## Material Passport

- Origin workflow: experiment-agent, validation/documentation mode
- Recorded: 2026-08-23
- Verification status: `ANALYZED_FROM_SAVED_RUN_SUMMARIES`
- Scope: deformation experiments preceding the retained Stage-1 checkpoint
- Retained checkpoint: `runs/deformation_direction_curriculum_v1/stage1_direction/seed42/best.pt`
- Sealed test used by the recorded experiments: no

## Purpose and terminology

This ledger documents deformation branches removed from the active code path.
“Failed” does not always mean that an experiment produced no useful result.
Several runs were deliberately diagnostic and successfully answered a narrow
question, but their model or training intervention was not retained. The table
below distinguishes:

- **failed intervention**: did not solve the target failure;
- **diagnostic success**: supplied evidence but was never a candidate runtime;
- **superseded**: useful intermediate design replaced by a better controlled
  version;
- **rejected refinement**: improved one metric while regressing the visible
  deformation behavior that motivated the work.

The active Stage-1 architecture and reproduction contract are documented in
`../STAGE1_DEFORMATION_WORKING_CHECKPOINT.md`. Historical code remains under
`../../archive/experimental_code/`; it has no compatibility guarantee.

## Summary ledger

| Experiment | Question | Main result | Disposition |
|---|---|---|---|
| Single-0 versus Multi-mean | Does averaging many source rollouts improve the bank enough to justify its cost? | No saved comparison artifact establishes a sufficient gain from Multi-mean | Multi-mean removed; Single-0 retained |
| Shared rigid-loss rebalance | Can a smaller rigid deformation weight preserve soft motion while suppressing false rigid deformation? | Rigid error fell sharply, but soft and rigid objectives still competed | Superseded by oracle bypass |
| Oracle rigid gate | Is the shared rigid/soft objective a principal source of compromise? | Rigid output became numerically exact zero without destroying soft loss | Diagnostic success; oracle retained only as control |
| Single-object overfits | Can the decoder learn individual deformation patterns? | One UID fit strongly; the failure probe fit only partially | Diagnostic success; not a deployable mode |
| Four-object compute-matched overfit | Is zero collapse simply insufficient decoder capacity? | Mean memorization loss 0.0849; three of four objects memorized well | Diagnostic success; capacity alone not the main explanation |
| UID-balanced hard-quartile training | Can sampling/weighting hard objects remove collapse? | Vector loss improved, but validation amplitude remained 0.131 and five UIDs were near zero | Failed intervention |
| Anti-collapse amplitude/direction loss | Can explicit shape losses restore visible deformation? | Amplitude rose to 0.385 and no validation UID remained near zero, but vector/direction targets were unmet | Superseded by Stage 1 |
| Stage-2 vector refinement | Can auxiliary weights be reduced while preserving Stage-1 amplitude? | Vector loss improved, but amplitude and cosine regressed | Rejected refinement |
| Rigidity gate v1 | Can the oracle be replaced using DINO, geometry, and interaction features? | Near-perfect validation separation, but cohort/source shortcuts were not ruled out and integration was not tested | Not integrated; superseded for the authoritative router |
| FiLM/counterfactual retrieval MVP | Can stronger source-specific conditioning force meaningful bank use? | Branch did not become the chosen anti-collapse solution and remained outside the retained attention reader | Removed from active path |

## 1. Single-0 versus Multi-mean bank

### Intervention

- Single-0 stores rollout zero for every soft bank UID.
- Multi-mean encodes all retained clean rollouts and averages corresponding
  phase tokens.

### Outcome

The decision was to retain Single-0 because Multi-mean did not justify its
additional bank construction time, source processing, and storage complexity.
The current repository does not contain a numerical Single-0/Multi-mean
comparison JSON, so no quantitative advantage or equivalence should be claimed
from this archive.

### Retained evidence

Rollout zero is sufficient for the current working reference. This is an
engineering selection, not proof that rollout diversity can never help.

## 2. Shared rigid-loss rebalancing

Source: `runs/deformation_single0_rebalanced_v1/comparison.json`.

### Intervention

The shared decoder was trained with objective
`soft loss + lambda * rigid loss`, using lambda values 0, 0.1, and 0.25.

| Rigid weight | Soft validation loss | Rigid validation loss | Best epoch |
|---:|---:|---:|---:|
| 0.00 | 0.857880 | 0.431638 | 8 |
| 0.10 | 0.864828 | 0.035051 | 22 |
| 0.25 | 0.867374 | 0.023875 | 22 |

### Why it was rejected

Increasing the rigid penalty reduced false rigid deformation by more than an
order of magnitude, but slightly worsened the soft loss. The result is evidence
of a shared-objective compromise: the same parameters are asked both to produce
nonzero soft deformation and suppress deformation to zero for rigid objects.
Choosing a lambda merely moves along that compromise.

### Retained evidence

Rigid suppression should be handled by routing rather than by allowing abundant
near-zero rigid targets to shape the soft deformation decoder.

## 3. Oracle-gated soft-only deformation

Source: `runs/deformation_single0_oracle_gate_v1/comparison.json`.

| Arm | Soft validation loss | Rigid validation loss |
|---|---:|---:|
| Shared, lambda 0 | 0.857880 | 0.431638 |
| Shared, lambda 0.1 | 0.864828 | 0.035051 |
| Oracle soft-only | 0.858538 | `5.31e-10` |

### Interpretation

The oracle gate cleanly isolated the two regimes. Rigid queries bypassed the
memory predictor and received exact zero, while soft loss remained comparable
to the shared lambda-zero arm. This strongly supports rigid/soft loss conflict
as one cause of false rigid deformation.

### Why it is not a final solution

The gate uses the ground-truth cohort label, which is unavailable at deployment.
It remains in Stage 1 as an experimental control, not a learned routing system.

## 4. Single-object overfits

Source: `runs/deformation_single_object_overfit_v1/summary.json`.

The same rollout-zero query was used for training and evaluation, and its UID
was forced into all three retrieval positions.

| UID/role | Memorization loss | Outcome |
|---|---:|---|
| `88aade98...`, known-good control | 0.014026 | Decoder can memorize |
| `fca96798...`, failure probe | 0.124901 | Partial memorization |

### Interpretation

The strong control fit shows that the decoder can generate a nonzero,
object-specific deformation field. The weaker failure-probe fit shows unequal
object difficulty or representational/optimization limits. The experiment does
not test generalization, retrieval quality, or multi-object learning.

### Disposition

Diagnostic success. Forced self-retrieval and same-sample evaluation were
removed from the active code path.

## 5. Four-object compute-matched overfit

Source: `runs/deformation_micro_overfit4_compute_matched_v1/summary.json`.

- 64 balanced draws per epoch;
- 16 draws per UID;
- one example of each UID per four-sample optimizer accumulation;
- best epoch 146.

| Statistic | Memorization loss |
|---|---:|
| Mean over four UIDs | 0.084925 |
| Worst UID | 0.177575 |

Three UIDs were classified as memorized and one as partially memorized.

### Interpretation

This rules out the strongest version of the “decoder cannot represent
deformation” hypothesis. The gap between micro-overfit and full-dataset behavior
instead points toward multi-object gradient interference, conditioning
ambiguity, averaging, unequal difficulty, or temporal representation mismatch.

### Disposition

Diagnostic success. The repeated four-object loader, forced self-retrieval, and
micro-overfit checkpoint contracts were removed.

## 6. UID balancing and hard-quartile sampling

Source: `runs/deformation_soft_uid_balanced_hardq_v1/summary.json`.

### Intervention

- Soft-only training;
- 320 draws per epoch;
- 256 UID-uniform draws;
- 64 additional draws from 16 hard UIDs;
- per-UID, median, p90, and worst-object monitoring.

### Outcome

| Metric | Result |
|---|---:|
| Soft validation vector loss | 0.843833 |
| Validation amplitude fraction | 0.131120 |
| Near-zero validation UIDs | 5 of 13 |
| Train self-retrieval loss | 0.804105 |
| Train leave-one-out loss | 0.804120 |

### Why it failed

The aggregate vector loss improved, but visible deformation remained collapsed
for several objects. Nearly identical self and leave-one-out losses also showed
that the model was only weakly sensitive to which source was retrieved. Sampling
alone did not make nonzero amplitude an optimization requirement.

### Retained evidence

UID-uniform sampling and per-UID/worst-object monitoring were retained. The
hard-quartile oversampling intervention was removed.

## 7. Oracle anti-collapse objective

Source: `runs/deformation_oracle_anticollapse_v1/summary.json`.

### Intervention

Added an amplitude Smooth-L1 auxiliary with weight 0.5 and a global direction
cosine auxiliary with weight 0.1 to the oracle-gated soft objective.

| Metric | Result |
|---|---:|
| Soft vector loss | 0.877173 |
| Amplitude fraction | 0.384920 |
| Direction cosine | 0.227332 |
| Near-zero validation UIDs | 0 of 13 |
| Rigid deformation loss | `5.31e-10` |
| Retrieval source sensitivity | 0.004090 |

### Interpretation

This was the first run to visibly solve zero collapse across the validation
UIDs. It did not meet the planned amplitude >= 0.5 or cosine >= 0.5 criteria,
and its vector loss was worse than the oracle-only baseline. Retrieval source
sensitivity was also very small.

### Disposition

Superseded, not discarded: its amplitude loss, direction loss, exact-zero rigid
branch, and per-UID monitoring are direct ancestors of Stage 1.

## 8. Stage-2 vector refinement

Source: `runs/deformation_direction_curriculum_v1/summary.json`.

Stage 2 initialized from Stage 1, decayed amplitude/direction weights from 0.25
to 0.05, and added a one-sided amplitude-floor penalty below 0.4.

| Metric | Stage 1 retained | Stage 2 rejected |
|---|---:|---:|
| Soft vector loss | 0.871110 | 0.862391 |
| Amplitude fraction | 0.382539 | 0.332300 |
| Direction cosine | 0.234122 | 0.221501 |
| Rigid loss | `5.31e-10` | `5.31e-10` |

### Why it was rejected

Stage 2 improved vector loss by about 1.0% relative to Stage 1, but lost about
13.1% relative amplitude and about 5.4% relative cosine. It moved back toward
the low-motion compromise. Neither stage met the formal amplitude >= 0.4 and
cosine >= 0.35 checkpoint constraints, but Stage 1 was the better visible and
directional balance.

### Disposition

The Stage-2 initialization, scheduled auxiliary weights, amplitude-floor hinge,
launcher segment, and tests were removed from the active code path.

## 9. Rigidity gate v1

Source: `runs/rigidity_gate_v1/summary.json`.

### Outcome

On the current validation cohort, DINO-only, geometry, interaction, and combined
arms all achieved UID AUROC 1.0 and UID balanced accuracy 1.0. The combined arm
reported validation BCE 0.00707; DINO-only reported BCE 0.07113.

### Why it was not integrated

The result is unusually separable on a small, constructed pure cohort. Geometry
and interaction inputs can encode dataset source, scale, trajectory, or other
cohort-correlated shortcuts. The experiment did not demonstrate robustness to
new object sources, mixed materials, boundary changes, or joint integration
with the anti-collapse deformation checkpoint. Therefore the result cannot yet
replace the oracle gate safely.

### Disposition

Not part of retained Stage 1. The broader authoritative architecture later
selected a separately controlled DINO-only routing design; that router must not
be silently treated as compatible with this old deformation checkpoint.

## 10. FiLM/counterfactual retrieval MVP

### Intervention

The branch decoded one source-conditioned candidate per neighbour, learned a
gate over those candidates, and added a ranking objective requiring DINO top-3
sources to outperform bottom-3 counterfactual sources.

### Why it was removed

The main project objective had shifted from proving retrieval semantics to
preventing zero deformation. The branch added architectural and objective
complexity without becoming the selected anti-collapse solution. The retained
Stage-1 model uses the simpler attention reader. Adjacent retrieval evaluations
still showed very low source sensitivity, so meaningful mechanics transfer
remains an open question rather than a validated claim.

No standalone saved summary for this MVP is present in the current run tree;
the archive therefore records its design and disposition without invented
metrics.

## Cross-experiment conclusions

The experiment sequence supports the following bounded conclusions:

1. A shared rigid/soft regression objective creates a measurable compromise,
   but removing rigid gradients alone does not prevent soft zero collapse.
2. The decoder has enough capacity to memorize several individual objects;
   full-data failure is not explained by decoder incapacity alone.
3. UID balancing and hard-object weighting improve coverage and aggregate loss
   monitoring but do not explicitly reward visible deformation.
4. Amplitude and direction auxiliaries are the interventions that restored
   visible deformation across validation UIDs.
5. Lower vector loss is not a sufficient checkpoint criterion because it can
   reward small or averaged predictions.
6. DINO retrieval remains useful as the current bank lookup mechanism, but the
   saved experiments do not yet prove that retrieved mechanics strongly control
   Stage-1 output.
7. The oracle rigid/soft gate remains the principal deployment gap.

## What was removed from the active tree

- Multi-mean bank construction and reader support;
- lambda-weighted rigid deformation objectives;
- micro-overfit and single-object query loaders;
- hard-quartile sampling;
- FiLM source gating and counterfactual ranking;
- Stage-2 scheduled auxiliary weights and amplitude-floor loss;
- failed-experiment configs, UID manifests, and active tests.

The run directories and archived launchers remain available for audit and plot
reproduction. They must not be imported by the supported Stage-1 launcher.

## Evidence locations

```text
runs/deformation_single0_rebalanced_v1/comparison.json
runs/deformation_single0_oracle_gate_v1/comparison.json
runs/deformation_single_object_overfit_v1/summary.json
runs/deformation_micro_overfit4_compute_matched_v1/summary.json
runs/deformation_soft_uid_balanced_hardq_v1/summary.json
runs/deformation_oracle_anticollapse_v1/summary.json
runs/deformation_direction_curriculum_v1/summary.json
runs/rigidity_gate_v1/summary.json
archive/experimental_code/scripts/
```
