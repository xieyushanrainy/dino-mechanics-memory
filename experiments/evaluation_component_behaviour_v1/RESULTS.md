# PhysTrace component evaluation statistics

These statistics were generated from the selected seed-42 system by
`evaluate.py`. Rollouts were first averaged within each UID. Reported variation
is the sample standard deviation across UIDs. The sealed test split was opened
only for this final evaluation.

## Material routing

| Split | UIDs | AUROC | Balanced accuracy | Brier | TN / FP / FN / TP | Confident coverage |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 26 | 1.0000 | 0.9615 | 0.02013 | 12 / 1 / 0 / 13 | 92.3% |
| Test | 24 | 1.0000 | 1.0000 | 0.00018 | 12 / 0 / 0 / 12 | 100.0% |

The confusion matrix uses a probability threshold of 0.5. The deployed router
instead uses conservative thresholds of 0.630594 for rigid and 0.819128 for
soft. On validation, it produced 12 confident-rigid, 12 confident-soft and two
uncertain UIDs, with no hard cross-material routes. The uncertain cases were
rigid UID `8bde490c80444157b4545471d067423c` and soft UID
`7abbc9d2c78a41ff92cf173c1ca9aaea`; both lie at a learned threshold. All 24
test UIDs were routed confidently and correctly. Results are identical between
floor and box because routing is object-level and uses the same observed DINO
descriptor for all rollouts and environments of a UID.

## Rigid contact behaviour

The table compares the frozen global proposal with the final routed rigid path.
Errors and speeds are normalised by object radius. Values are mean ± standard
deviation across UIDs.

| Split / setting | Path | Point error | COM error | Penetrating frames | False floating | False rebound | Rest moving frames | Rest sliding frames |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation / floor | Global | 0.919 ± 0.153 | 0.808 ± 0.138 | 0.671 ± 0.256 | 0.175 ± 0.193 | 0.170 ± 0.191 | 0.933 ± 0.052 | 0.893 ± 0.088 |
| Validation / floor | Final | 0.525 ± 0.185 | 0.386 ± 0.128 | 0.076 ± 0.273 | 0.021 ± 0.023 | 0.018 ± 0.021 | 0.385 ± 0.178 | 0.333 ± 0.146 |
| Validation / box | Global | 1.552 ± 0.251 | 1.463 ± 0.231 | 0.846 ± 0.053 | 0.061 ± 0.057 | 0.039 ± 0.033 | 0.988 ± 0.021 | 0.854 ± 0.125 |
| Validation / box | Final | 0.681 ± 0.408 | 0.503 ± 0.422 | 0.071 ± 0.256 | 0.045 ± 0.054 | 0.025 ± 0.027 | 0.307 ± 0.220 | 0.176 ± 0.138 |
| Test / floor | Global | 0.850 ± 0.213 | 0.755 ± 0.198 | 0.573 ± 0.277 | 0.230 ± 0.276 | 0.225 ± 0.277 | 0.872 ± 0.154 | 0.827 ± 0.227 |
| Test / floor | Final | 0.494 ± 0.123 | 0.367 ± 0.099 | 0.000 ± 0.000 | 0.012 ± 0.023 | 0.008 ± 0.018 | 0.315 ± 0.136 | 0.283 ± 0.130 |
| Test / box | Global | 1.417 ± 0.329 | 1.326 ± 0.314 | 0.782 ± 0.120 | 0.101 ± 0.109 | 0.087 ± 0.108 | 0.959 ± 0.064 | 0.834 ± 0.228 |
| Test / box | Final | 0.533 ± 0.143 | 0.361 ± 0.091 | 0.000 ± 0.000 | 0.045 ± 0.036 | 0.035 ± 0.033 | 0.262 ± 0.088 | 0.179 ± 0.077 |

On test, point error falls by 41.9% for floor trajectories and 62.4% for box
trajectories. The corresponding COM reductions are 51.4% and 72.8%. The gains
are concentrated around contact: contact-frame point error falls by 43.1% on
the floor and 63.8% in boxes, compared with 10.5% and 8.1% during non-contact
frames. Rotation error is unchanged because the selected corrector retains the
global weighted-Kabsch rotation. Validation penetration is not exactly zero
because the uncertain rigid UID uses global pass-through. All test rigid UIDs
take the confident-rigid route and have zero measured penetrating frames.

### Sealed-test panels

| Panel | UIDs | Global → final point error | Global → final penetrating frames | Global → final rest sliding frames |
|---|---:|---:|---:|---:|
| Floor | 12 | 0.850 → 0.494 | 0.573 → 0.000 | 0.827 → 0.283 |
| Box, single plane | 12 | 1.238 → 0.496 | 0.700 → 0.000 | 0.802 → 0.209 |
| Box, edge | 12 | 1.532 → 0.569 | 0.817 → 0.000 | 0.885 → 0.177 |
| Box, corner | 5 | 1.383 → 0.667 | 0.866 → 0.000 | 0.415 → 0.018 |

No rigid box rollout belongs to the no-contact panel, so that panel cannot be
reported for this cohort. A UID can contribute to more than one box panel.

## Soft deformation behaviour

These diagnostics evaluate the selected canonical offsets against the causal
multi-bounce target constructed from routed COM height. They are not direct
errors against simulated material deformation.

| Metric | Validation (13 UIDs) | Test (12 UIDs) |
|---|---:|---:|
| Full objective | 0.006712 ± 0.004981 | 0.005835 ± 0.002229 |
| Causal envelope loss | 0.004436 ± 0.004873 | 0.003453 ± 0.002038 |
| Peak deformation / radius | 0.05035 ± 0.00318 | 0.05028 ± 0.00284 |
| Peak timing error (frames) | 0.067 ± 0.166 | 0.042 ± 0.144 |
| Envelope correlation | 0.9674 ± 0.0414 | 0.9764 ± 0.0155 |
| Compression-direction loss | 0.000521 ± 0.000266 | 0.000677 ± 0.000595 |
| Restoration-direction loss | 0.000893 ± 0.000564 | 0.001259 ± 0.000764 |
| Contact energy fraction | 0.3610 ± 0.0709 | 0.3604 ± 0.0800 |
| Pre-impact loss | 0.0000448 ± 0.0000269 | 0.0000338 ± 0.0000153 |
| Temporal smoothness loss | 0.007531 ± 0.000788 | 0.007743 ± 0.000676 |
| Spatial smoothness loss | 0.000780 ± 0.000296 | 0.001104 ± 0.000278 |

The validation objective reproduces the checkpoint record of 0.00671194. At
UID level, the validation objective has median 0.004416 and range
0.003305--0.017880; the test median is 0.005497 with range
0.003416--0.010827. The stable peak magnitude, high envelope correlation and
low timing error support temporally aligned, bounded deformation under this
causal objective. Contact-energy and direction diagnostics support localisation
and inward/outward behaviour, but do not establish recovery of simulator
material parameters or exact ground-truth deformation.

## Metric thresholds

- Ground-truth contact: minimum point-to-plane distance at most 0.02 radii.
- Penetrating frame: predicted minimum distance below -0.005 radii.
- False floating: predicted minimum distance above 0.05 radii during
  ground-truth contact.
- False rebound: false floating during contact that persists from the previous
  frame.
- Ground-truth rest: contact with COM speed at most 0.01 radii per frame.
- Sliding: predicted COM velocity projected into the tangent subspace of the
  active ground-truth contact planes during rest; a sliding frame exceeds 0.01
  radii per frame.

## Validation cautions

- Only seed 42 is evaluated, so variation across optimisation seeds is unknown.
- The routing sample is balanced by construction; prevalence-dependent claims
  should not be made from these results.
- Panel sizes differ and the corner test panel contains five UIDs. Panel values
  are descriptive rather than inferential.
- Multiple diagnostics are reported without hypothesis tests; they should be
  interpreted jointly rather than selected post hoc.
- Soft metrics test conformity to a causal plausibility objective, not physical
  material identification.
