# Soft canonical ground-truth evaluation

This evaluation applies the selected seed-42 deformation checkpoint to all
retained floor rollouts for 13 validation and 12 sealed-test soft UIDs. It uses
the same reference-centred weighted-Kabsch gauge for the predicted and
simulated trajectories. Rollouts are averaged within UID before cohort
statistics are calculated.

## Direct comparison

| Metric | Validation | Sealed test |
|---|---:|---:|
| Predicted peak deformation / radius | 0.0504 ± 0.0032 | 0.0503 ± 0.0028 |
| Simulated peak deformation / radius | 0.0515 ± 0.0083 | 0.0435 ± 0.0201 |
| Absolute peak-magnitude error / radius | 0.0099 ± 0.0053 | 0.0175 ± 0.0108 |
| Magnitude-trajectory correlation | -0.160 ± 0.161 | -0.138 ± 0.201 |
| Canonical deformation RMSE / radius | 0.0270 ± 0.0051 | 0.0239 ± 0.0081 |
| Phase-aligned peak-field cosine | 0.094 ± 0.120 | 0.117 ± 0.098 |
| Peak top-quartile Jaccard overlap | 0.188 ± 0.070 | 0.189 ± 0.088 |
| Absolute contact-energy fraction error | 0.107 ± 0.072 | 0.119 ± 0.073 |

Values are mean ± sample standard deviation across UIDs. The magnitude
correlation is the Pearson correlation between the predicted and simulated RMS
canonical-deformation traces over frames 2--60. Phase-aligned field measures
compare each trajectory at its own maximum-deformation frame. Contact energy is
the fraction of squared displacement in the lowest geometric quartile.

## Interpretation

The predicted peak remains close to the fixed 5% envelope on both splits,
whereas the simulated peak varies more widely. Validation and test therefore
show a similar overall pattern, but this pattern is weak agreement with the
simulated temporal and spatial deformation rather than accurate transfer of an
object-specific deformation field.

## Integrity checks

- The run completed for 104 validation and 96 sealed-test rollouts.
- All reported numeric fields are finite.
- Predicted peak magnitudes agree with the existing component evaluation to a
  maximum absolute difference of 2.24e-8 across all 200 rollouts.
- The published success example (`c39a2b...`, floor rollout 3) reproduces a
  simulated peak of 0.0628 radii and a predicted peak of 0.0478 radii at frame
  9.
- The published failure figure uses COM-derived phase frames rather than the
  absolute maximum-deformation frame; its thesis wording was updated
  accordingly.

Generated artifacts are under
`runs/evaluation_soft_ground_truth_v1/soft_ground_truth_cases.csv`,
`soft_ground_truth_uid.csv`, and `summary.json`.
