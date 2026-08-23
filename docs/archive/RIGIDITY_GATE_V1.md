# Rigidity Gate V1

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-22
- Verification Status: IMPLEMENTED_NOT_RUN
- Version Label: rigidity_gate_v1

## Objective

Train and validate `p_soft = G(DINO, geometry, interaction)` independently of
the deformation decoder. This prevents the degenerate downstream solution
`p_soft -> 0` and allows the gate to be attached to the oracle anti-collapse
checkpoint after that checkpoint finishes.

## Data contract

- Manifest: `data/manifests/deformation_pure_cohorts_v1_candidate.json`
- Train: 61 pure-rigid and 61 pure-soft UIDs.
- Validation: 13 pure-rigid and 13 pure-soft UIDs.
- Test: 12 + 12 UIDs, sealed and not loaded by this experiment.
- All examples are floor-only. Hybrid soft objects are excluded.
- Episode losses are inverse-rollout weighted, so every UID has equal total
  training and validation weight.

## Frozen inputs

The feature cache is generated with the official corrected global -> linear ->
angular rigid path and the existing frozen interaction encoder. It contains:

- DINO: valid-point mean and standard deviation.
- Geometry: frozen physical-feature mean/std, normalized bounding box, radius.
- Interaction: frozen interaction-latent mean/std, contact and event summaries.

No future ground-truth trajectory is used to construct a gate input.

## Arms

`constant`, `dino`, `geometry`, `interaction`, and `combined` are evaluated.
Each learned family is projected to 64 dimensions; the combined classifier is
`192 -> 64 -> 1`. Inactive families are zeroed so arms share one architecture.

## Calibration and reporting

The threshold is selected using validation UID-mean probabilities, requiring at
most one rigid false positive and at least ten soft true positives when
feasible. Reports include episode- and UID-level AUROC, balanced accuracy,
recall, false-positive rate, precision, Brier score, ECE, and per-UID scores.

The test split remains sealed. A later explicit test workflow is required after
the architecture and threshold are locked.

## Run

```console
csh -f scripts/train_rigidity_gate_v1.csh /absolute/path/to/new_datasets
```

The launcher is resumable. Frozen features are cached once in
`runs/rigidity_gate_v1/frozen_features.pt`; each arm has independent `latest.pt`
and `best.pt` checkpoints. The combined gate is at
`runs/rigidity_gate_v1/combined/best.pt`.

## Promotion targets

- UID AUROC >= 0.85
- UID balanced accuracy >= 0.80
- rigid false positives <= 1/13 at the calibrated threshold
- soft true positives >= 10/13
- UID Brier score <= 0.15

These are gate-only targets. End-to-end deformation preservation is tested only
after integration with the completed anti-collapse checkpoint.
