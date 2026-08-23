# Deformation pure-cohorts v1 candidate

## Material Passport

- Artifact type: dataset and retrieval audit.
- Verification status: `APPROVED_FOR_EXPERIMENT`.
- Source: frozen `rigid_multiboundary_v2` UID assignments and clean-rollout ledger.
- Payload scope: training floor episodes only for the DINO/deformation analysis.
- Validation payloads opened: no.
- Sealed-test payloads opened: no.
- Candidate manifest: `data/manifests/deformation_pure_cohorts_v1_candidate.json`.
- Analysis: `data/audits/deformation_pure_cohorts_v1_candidate/dino_deformation_train122.json`.
- Candidate manifest content SHA-256: `30845f361fecd12fbebd43f698b76195ccfedbb2ed1d48baf7b16019f5e00f54`.

## Candidate contract

The candidate excludes hybrid `realistic_1k` soft-inclusive objects. It retains
separate object-level cohorts:

| Split | Packaged pure soft | Pure rigid | Total |
|---|---:|---:|---:|
| Train | 61 | 61 | 122 |
| Validation | 13 | 13 | 26 |
| Sealed test | 12 | 12 | 24 |

Only floor episodes are referenced. Training bank candidates are the 122 train
UIDs. `Single-0` uses clean rollout zero; `Multi-mean` uses every retained clean
floor rollout and averages corresponding valid token slots. Both variants have
the same deployed token shape.

The manifest is marked `approved_for_experiment`. The locally validated
training-only banks are available; the GPU training run has not yet been
launched.

## Training DINO versus deformation amplitude

Deformation amplitude is the maximum, over retained clean floor rollouts and
future frames, of object-level Kabsch-canonical point RMS divided by radius.
DINO retrieval uses the L2-normalized mean valid point descriptor.

| Metric | Result |
|---|---:|
| Pure-soft median amplitude | 5.55% radius |
| Pure-soft maximum amplitude | 41.10% radius |
| Pure-rigid amplitude range | 0.000003%--0.000013% radius |
| Nominally rigid UIDs above 1% | 0 / 61 |
| DINO distance vs amplitude-gap Spearman, all pairs | 0.021 |
| DINO distance vs amplitude-gap Spearman, same-cohort pairs | -0.279 |
| DINO PC1 vs log amplitude within pure soft | 0.056 |
| DINO PC2 vs log amplitude within pure soft | -0.084 |
| Leave-one-UID-out top-3 amplitude MAE, pure soft | 3.60% radius |
| Soft queries retrieving three rigid sources | 1 / 61 |
| Soft queries retrieving a rigid majority | 4 / 61 |
| Rigid queries retrieving three soft sources | 4 / 61 |
| Rigid queries retrieving a soft majority | 13 / 61 |

The apparent overall PCA relationship is primarily cohort separation. Within
the pure-soft cohort, neither of the first two DINO PCs has a meaningful
monotonic relationship with deformation amplitude. DINO remains a semantic
retrieval key, not a mechanics-scale estimate.

## Rigid-control correction

The original provisional selection contained multi-structural-group rigid
objects. Their object-level Kabsch residual measured relative motion between
rigid components, rather than soft material deformation. The revised train
selection explicitly excludes all nine such rigid candidates and retains 61
single-structural-group rigid controls. Every selected control is below 1%
radius and numerically near zero (maximum `1.337e-7` radius).

This resolves the control-target mismatch and the manifest is approved for the
paired experiment.

## Statistical interpretation and fallacy scan

This is an exploratory, filtered training-cohort audit. Pairwise observations
are not independent, so the very small pairwise-correlation p-values must not be
read as strong evidence; effect magnitudes are the relevant result. PCA captures
only 11.4% of point-DINO variance in its first two axes. Maximum-over-rollouts is
sensitive to extremes, although its rank correlation with median rollout
maximum is 0.947.

Fallacy coverage: 11/11 checked. Simpson/cohort confounding is present in the
aggregate PCA association; selection effects and researcher degrees of freedom
remain cautions because this is a quality-filtered candidate cohort. No causal
claim is made. Ecological inference, base-rate neglect, regression-to-mean,
survivorship, look-elsewhere, collider, reverse-causality and individual-level
mechanics claims are not supported by this audit.

## Visualization preparation

The candidate manifest stores deterministic train and validation representative
UIDs by cohort. Sealed-test representatives are listed separately and require
an explicit visualization-only flag. The analysis JSON stores every training
object's DINO PCA coordinates, amplitude, cohort, top-three neighbors and review
groups for plotting and trajectory inspection.
