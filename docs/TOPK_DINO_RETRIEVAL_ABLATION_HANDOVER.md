# Top-k and DINO retrieval ablation handover

## Objective

Determine whether the selected deformation system benefits from retrieving
three sources rather than one, and whether DINO nearest-neighbour selection
affects the output of the trained model. Do not use the sealed test split.

This experiment supports the PhysTrace MSc thesis. It must not modify or
overwrite the selected seed-42 epoch-77 checkpoint or its frozen bank.

## Authoritative selected system

- Architecture: `docs/MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`
- Selected checkpoint:
  `runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt`
- Validation objective: `0.00671194`
- Bank:
  `runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt`
- Manifest: `data/manifests/deformation_pure_cohorts_v1_candidate.json`
- Config: `config/deformation_stage1_v1.json`
- Training launcher: `scripts/train_material_routed_deformation_multibounce_v4.csh`
- Relevant implementation: `src/dino_mechanics_memory/memory.py` and
  `src/dino_mechanics_memory/training.py`
- Interaction ablation record: `docs/archive/INTERACTION_ABLATION_V4.md`

The selected implementation currently enforces `top_k == 3` in both the
configuration and retrieval bank. Preserve top-3 as the production default.
Generalise the value only through an explicitly named experimental path.

## Required experiment

### A. Matched training comparison

Train top-1 and top-3 arms from fresh, initialization-matched seed-42 weights.
Keep the dataset, bank, routed pose, interaction encoder, loss, optimiser,
schedule, draws, early-stopping rule, and checkpoint selection identical. The
reader already supports a variable number of source objects without changing
parameter shapes, but verify this with tests. Do not initialize either arm from
the selected deformation checkpoint.

Report UID-balanced validation metrics for both arms:

- selected validation objective;
- envelope loss and correlation;
- peak deformation fraction and timing error;
- compression and restoration terms;
- contact-energy share and top-region term;
- temporal and spatial terms;
- per-UID paired differences and the number of UIDs favouring each arm.

Treat a single-seed result as evidence for this training run only.

### B. Fixed-checkpoint DINO attribution

Using the unchanged selected top-3 checkpoint, evaluate the validation cohort
under:

1. normal nearest-DINO retrieval;
2. deterministic random train-bank sources;
3. farthest-DINO sources;
4. a deterministic permutation of query descriptors before nearest-neighbour
   lookup.

All interventions must retain three sources and change no model weights. Use a
fixed mapping per UID so every rollout of an object receives the same sources.
Report the same metrics as above, plus RMS change in predicted canonical
deformation and the retrieved UIDs. This is an attribution test, not a new
checkpoint-selection procedure.

## Integrity requirements

- Keep validation and test logic separate; assert `sealed_test_used: false`.
- Preserve leave-one-UID-out retrieval for training queries.
- Retrieve only from the 61 permitted pure-soft training UIDs.
- Record checkpoint, bank and manifest hashes.
- Add tests for top-1/top-3 retrieval, deterministic interventions, same-UID
  exclusion, unchanged default top-3 behaviour, and protected upstream hashes.
- Write new outputs under `runs/topk_dino_retrieval_ablation_v1/`.
- Do not edit thesis numerical claims until the experiment has completed and
  its artifacts have been checked.

## Deliverables

Implement an explicit launcher:

```text
scripts/run_topk_dino_retrieval_ablation_v1.csh
```

It should accept an optional dataset root and run/resume the two training arms,
then run the fixed-checkpoint interventions and write a consolidated
`summary.json`, per-UID results, configs, histories, completion markers, and a
short `RESULTS.md` stating what the comparisons do and do not establish.

After implementation, the lab command should be:

```console
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
nohup csh -f scripts/run_topk_dino_retrieval_ablation_v1.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets \
  >& runs/topk_dino_retrieval_ablation_v1/console.log &
```

Before giving that command to the user, run unit tests and one-batch CPU smoke
tests for both training arms and every fixed-checkpoint intervention.
