# V5 removed experiment record

## Purpose and interpretation

This document preserves the architectures and results of V5 branches removed
after selecting Memory-first. It is a historical record, not a description of
supported code. All scores are best validation event-normalized deformation
MSE; lower is better. A zero-deformation prediction scores approximately 1.0.

The comparison references are:

- previous V4 causal mean: `0.91098`;
- non-deployable V4.3 oracle-memory mean: `0.7025`;
- selected V5 Memory-first mean: `0.93057189`.

“Observed” statements below follow directly from metrics or controlled model
contracts. “Interpretation” statements identify the most plausible mechanism
but were not independently proven by a complete ablation.

## Results summary

| Removed branch | Seed 42 | Seed 123 | Seed 456 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Frozen-trunk deformation decoder | 1.113990 | 1.029744 | 1.025458 | 1.056397 | 0.049923 |
| Deformation with trunk gradient scale 0.1 | 1.019511 | 0.997813 | 0.994341 | 1.003889 | 0.013641 |
| Joint interaction + deformation decoder | 0.989248 | 0.992119 | 0.990857 | 0.990741 | 0.001439 |
| **Causal-amplitude deformation** | **0.980807** | **0.813421** | **0.980678** | **0.924968** | **0.096603** |
| Global-gate memory on joint base | 0.988561 | 0.987532 | 0.990113 | 0.988736 | 0.001299 |
| Global-gate memory on amplitude base | 0.979818 | 0.813548 | 0.981584 | 0.924983 | 0.096510 |
| Dynamic-gate memory on joint base | 0.985231 | 0.987108 | 0.986955 | 0.986431 | 0.001042 |
| Dynamic-gate memory on amplitude base | 0.980744 | 0.815972 | 0.981703 | 0.926140 | 0.095409 |
| Explicit source-amplitude correction | 0.980745 | 0.816036 | 0.981787 | 0.926189 | 0.095397 |
| Direct mechanics | 0.994983 | 0.994085 | 0.970411 | 0.986493 | 0.013935 |

None of the removed branches met the three-seed causal target `≤ 0.91098` or
the success target `≤ 0.7025`.

## Frozen-trunk deformation decoder

### Architecture

```text
frozen shared physical trunk -> rigid reference trajectory
                              -> frozen interaction encoder -> causal latent
reference geometry + latent + physical point features
                              -> deformation decoder -> deformation
```

The interaction checkpoint and physical trunk were frozen. A pointwise residual
decoder predicted complete zero-mean canonical deformation. No memory was used.

### Result and failure

Mean `1.056397`, worse than predicting zero deformation.

Observed: the decoder failed to extract a useful deformation field from the
fixed representation. Interpretation: the frozen interaction representation had
been optimized for contact/time auxiliaries rather than for reconstructing the
full deformation field, leaving the new decoder with an unsuitable interface.

## Shared-trunk fine-tuning at gradient scale 0.1

### Architecture

This retained the preceding decoder but allowed deformation gradients into the
shared physical trunk at scale `0.1`, while protecting the global heads.

### Result and failure

Mean `1.003889`. It recovered most of the degradation but remained equivalent
to zero deformation.

Observed: limited trunk adaptation did not create a useful deformation
representation. Interpretation: the bottleneck was not merely that the trunk
was frozen; weak downstream deformation supervision was unable to reorganize
the physical representation without losing the stable global pathway.

## Joint interaction and deformation decoder

### Architecture

```text
frozen physical trunk -> rigid trajectory
                    -> interaction encoder -> deformation decoder
```

The physical trunk remained frozen. The interaction encoder and deformation
decoder were trained jointly from the Stage-2 interaction checkpoint.

### Result and failure

Mean `0.990741` with very low seed variance. This consistently learned only a
small improvement over zero deformation.

Observed: allowing deformation loss to reshape the interaction latent was
insufficient. Interpretation: the causal query representation and conventional
decoder converged to a low-amplitude conservative solution under the normalized
objective.

## Causal-amplitude deformation

This was the strongest removed base architecture and the most important failed
branch.

### Architecture

```text
frozen physical trunk -> rigid reference trajectory
                    -> interaction encoder -> causal pointwise latent
                                             |               |
                                             v               v
                                  deformation decoder   pooled latent
                                  spatial direction     + predicted event time
                                             |               |
                                             |       causal amplitude head
                                             |       one scalar per frame
                                             \               /
                                                multiply
                                                   |
                                          final deformation
```

It initialized the interaction encoder and deformation decoder from the
matching-seed joint-deformation checkpoint. The physical trunk was frozen;
interaction, direction decoder, and new amplitude head were jointly optimized.

The decoder output was converted to unit RMS direction. A causal amplitude head
pooled the per-point interaction latent, concatenated predicted event-relative
time, and produced a positive scalar amplitude fraction for every frame:

```text
direction_unit = direction / RMS(direction)
amplitude = softplus(MLP(pooled_latent, predicted_event_time)) * object_radius
deformation = direction_unit * amplitude
```

No ground-truth query contact, stage, or event time was used at inference.

### Metrics

| Seed | Joint base | Causal-amplitude | Change |
|---:|---:|---:|---:|
| 42 | 0.989248 | 0.980807 | -0.008441 |
| 123 | 0.992119 | 0.813421 | **-0.178698** |
| 456 | 0.990857 | 0.980678 | -0.010180 |

The three-seed mean was `0.924968 ± 0.096603`. Seed 123 beat the previous V4
causal score, but seeds 42 and 456 stayed close to zero prediction. The mean
therefore failed the required `0.91098` threshold.

### Main failure reason

Observed: the factorization had enough capacity to learn a strong solution in
one seed, but did not learn it reliably. This is primarily a reproducibility and
optimization failure rather than proof that direction/amplitude factorization
is incapable in principle.

The most plausible contributing mechanisms were:

1. **Scale-invariant direction path.** Dividing the decoder output by its own
   RMS removes its absolute scale. Near a small or poorly structured direction
   field, normalization can make gradients sensitive while leaving the model no
   incentive to preserve a naturally calibrated direction magnitude.
2. **Global amplitude bottleneck.** The amplitude head emits one scalar for the
   entire object per frame. It can correct when deformation is globally too weak
   or strong, but cannot correct different amplitudes at different contact
   regions.
3. **Coupled optimization.** The interaction latent, spatial direction, event
   time, and amplitude were optimized together. A useful direction and a useful
   amplitude had to emerge in a compatible basin; two seeds converged to the
   conservative near-zero regime.
4. **Weak rigid reference and timing signal.** The head depends on the predicted
   rigid trajectory and predicted event time. Errors in those causal signals can
   suppress or mistime amplitude, although the available runs did not isolate
   their individual contribution.

Only the seed instability and near-zero behaviour are directly established by
the results. The four mechanisms are evidence-based interpretations and should
not be presented as separately proven causal facts.

## Memory corrections on the causal-amplitude base

Three memory variants were trained on frozen causal-amplitude checkpoints.

### Global scalar residual memory

Top-3 DINO sources were compressed into 32 tokens per phase. Query-to-memory
attention predicted a bounded residual added to the frozen amplitude-base
deformation, controlled by one learned global scalar gate.

Mean `0.924983`, effectively unchanged from base `0.924968`.

### Dynamic per-frame/per-point residual memory

The global gate was replaced by a query-conditioned gate at every frame and
point. Mean `0.926140`, slightly worse than the amplitude base.

### Explicit source-amplitude correction

This combined dynamic spatial residual memory with source deformation amplitudes
computed from each retrieved phase. A learned reader multiplicatively corrected
the frozen base amplitude using the top-3 source amplitudes.

Mean `0.926189`, also slightly worse than base.

### Shared conclusion

The per-seed pattern was almost perfectly inherited from the causal-amplitude
base: seed 123 remained good while seeds 42 and 456 remained near zero. The
memory modules did not rescue a poor frozen base.

Observed: adding gates or explicit source amplitude produced no meaningful
three-seed improvement. Interpretation: the bounded correction readers could
not replace an incorrect or missing base deformation direction, and deformation
loss alone did not teach them to exploit source amplitude reliably. This result
motivated testing memory as the complete predictor rather than as a correction
to a frozen causal-amplitude base.

## Memory corrections on the joint base

### Global scalar gate

The compact memory reader added a bounded residual to the frozen joint decoder
through one learned global scalar. Mean `0.988736`, only `0.002006` better than
the joint base.

### Dynamic per-frame/per-point gate

The residual gate became query-conditioned for every point and frame. Mean
`0.986431`, `0.004310` better than the joint base but still close to zero
prediction.

Observed: greater gating flexibility gave a small consistent gain, but the weak
base remained dominant. Interpretation: a bounded residual architecture could
not supply the missing full deformation field.

## Direct mechanics

### Architecture

This removed the deformation base and restricted post-retrieval interpretation.
Source geometry/contact formed attention keys; spatially averaged source
deformation vectors were the values. Query attention copied those vectors and a
learned scalar rescaled them. No general post-retrieval XYZ decoder was present.

Zero source deformation therefore guaranteed exactly zero output.

### Result and failure

Mean `0.986493`. It proved that literal source deformation transfer contained a
small signal, but performed much worse than Memory-first.

Observed: copying and scalar rescaling were insufficient. Interpretation: the
reader could not adequately rotate, remap, or reinterpret source deformation
for different query geometry, so removing the expressive post-retrieval reader
was too restrictive.

## Why Memory-first was retained

Memory-first removed the pre-memory deformation base while retaining a learned
post-retrieval attention/decoder. Its mean `0.930572` did not beat the prior V4
causal mean, but it was substantially better than the stable joint-base and
direct-mechanics branches. It also achieved `0.861646` in seed 42, demonstrating
that mandatory memory can predict a substantial full deformation field.

Its remaining seed instability is documented in the architecture record and is
not resolved by the failed experiments above.

## External-force floor-aware COM/Kabsch fine-tuning

This removed seed-42 experiment initialized from the retained global and
weighted-Kabsch checkpoints. It froze the physical trunk and fine-tuned only
the COM residual head and Kabsch adapter. The original COM and geodesic
rotation objectives were augmented with rigid-envelope floor-gap matching, an
asymmetric penetration penalty, and contact-phase clearance-velocity matching.

The best composite validation checkpoint occurred at epoch 5 (`0.823112`), and
training stopped at epoch 11. Full unsealed validation evaluation over 120
trajectories gave:

| Metric | Retained Kabsch | Floor-aware | Relative change |
|---|---:|---:|---:|
| Radius-normalized COM error | 0.472029 | 0.479915 | +1.67% |
| SO(3) rotation error | 29.361 degrees | 29.396 degrees | +0.12% |
| Rigid-envelope floor-gap MAE | 0.133200 | 0.138595 | +4.05% |
| Penetrating-frame rate | 53.77% | 47.84% | -11.03% |
| Mean penetration over all frames | 0.085920 | 0.074218 | -13.62% |
| Floating-at-target-contact rate | 26.74% | 34.63% | +29.52% |

Observed: penetration frequency and average penetration decreased, but COM and
gap accuracy worsened and floating increased substantially. The loss therefore
encouraged an upward-clearance shortcut rather than better contact dynamics.
The checkpoint was not promoted and the implementation was removed. Run
artifacts may remain under `runs/floor_aware_kabsch_v1/` as historical evidence.

## External-force prospective-contact matched ablation

This removed two-seed experiment tested whether causal contact predictions
could improve COM and weighted-Kabsch rotation. A prospective encoder consumed
only observations, geometry, frozen physical features, ballistic rollout and
floor information. For each seed, identically initialized motion adapters were
trained with either the predicted contact features (`contact`) or exactly zero
in the same channels (`control`).

On the rigid validation cohort, the two-seed means were:

| Metric | Zero-contact control | Prospective contact | Contact minus control |
|---|---:|---:|---:|
| Radius-normalized COM error | 0.778828 | 0.778807 | -0.000021 |
| SO(3) rotation error | 41.730 degrees | 41.735 degrees | +0.005 degrees |
| Rigid-envelope floor-gap MAE | 0.111839 | 0.111720 | -0.000120 |
| Penetrating-frame rate | 67.966% | 67.924% | -0.042 percentage points |
| Floating-at-target-contact rate | 14.189% | 14.189% | unchanged |
| Excess-bounce rate | 7.502% | 7.549% | +0.047 percentage points |

Both motion arms selected epoch 1. Their composite validation scores were
nearly identical: `0.923043` versus `0.923049` for seed 42, and `0.930378`
versus `0.929984` for seed 123. The predictor retained weak ranking signal on
rigid point contact (approximate AUC `0.723` and `0.669`) but produced no
probability above `0.5`; best pointwise F1 was only `0.113` and `0.060`.

Observed: the contact treatment produced no meaningful or reproducible rigid
motion improvement over the parameter-matched control. Interpretation: the
weak, imbalanced auxiliary contact representation provided no effective
mechanism for changing momentum or state transitions. This result rejects this
specific conditioning implementation, not every possible structured contact
or boundary model. The implementation was removed; historical checkpoints may
remain under `runs/prospective_contact_ablation_v1/`.

## Frozen explicit floor-boundary adapter

This removed matched ablation placed an analytic point-to-floor graph after
the frozen global and weighted-Kabsch predictors. The boundary graph was active
but produced negligible rigid improvements over its parameter-matched control:
two-seed COM `0.779082 -> 0.779079`, rotation `41.564 -> 41.549` degrees,
floor-gap MAE `0.111747 -> 0.111723`, and penetration rate `66.886% -> 66.758%`.
Every run selected epoch 1. The result showed that a post-hoc frozen correction
interface was insufficient; that implementation was replaced by the generic
boundary capability integrated into the from-scratch global pipeline.
