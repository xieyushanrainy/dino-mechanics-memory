# Deformation Direction Curriculum V1

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-22
- Verification Status: IMPLEMENTED_NOT_RUN
- Version Label: deformation_direction_curriculum_v1

## Architecture and initialization

The deformation architecture is unchanged: compact memory is still the complete
soft deformation predictor. There is no query deformation base or older
deformation design.

Stage 1 starts from the official frozen corrected global -> linear -> angular
rigid path, the existing interaction checkpoint, the existing Single-0 soft
bank, and a freshly initialized memory-first deformation decoder. The
oracle cohort gate retains exact-zero rigid output.

Stage 2 alone transfers weights, strictly loading the complete selected Stage-1
memory-first state.

## Stage 1: direction acquisition

- amplitude weight: 0.5.
- direction weight: 0.5.
- maximum 24 epochs, 320 equal rigid/soft UID-balanced draws per epoch.
- feasible checkpoint requires amplitude fraction >= 0.4 and cosine >= 0.35.
- among feasible epochs, minimum soft vector loss wins.
- before feasibility, minimum normalized constraint shortfall wins.

## Stage 2: vector refinement

- initialize from the selected Stage-1 checkpoint.
- amplitude and direction weights each decay linearly from 0.25 to 0.05.
- a squared hinge penalty of weight 1.0 applies below amplitude fraction 0.4.
- the hinge does not reward amplitude growth above 0.4.
- the same checkpoint feasibility constraints remain active.
- among feasible epochs, minimum soft vector loss wins.

## Run and resume

```console
csh -f scripts/train_deformation_direction_curriculum_v1.csh /absolute/path/to/new_datasets
```

Each stage has an independent `latest.pt` and resumes at an epoch boundary. The
sealed test split is not loaded. Expected runtime is approximately two hours on
the same lab GPU used for the oracle anti-collapse run.
