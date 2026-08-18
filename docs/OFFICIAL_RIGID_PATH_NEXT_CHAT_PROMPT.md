# Prompt for the next chat context

Work in:

```text
/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory
```

Lab location:

```text
/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
```

Read first, in order:

1. `docs/OFFICIAL_RIGID_PATH_HANDOVER.md`
2. `README.md`
3. `docs/NEW_DATASET_COMPATIBILITY.md`
4. `docs/FAILED_EXPERIMENTS.md`
5. `config/generic_boundary_default.json`
6. `scripts/train_official_rigid_path.csh`
7. `scripts/train_contact_corrector.py`
8. `scripts/train_angular_contact_corrector.py`
9. `src/dino_mechanics_memory/model.py`
10. `src/dino_mechanics_memory/contact_corrector.py`
11. `src/dino_mechanics_memory/training.py`
12. `docs/MEMORY_FIRST_ARCHITECTURE.md`
13. `config/generic_boundary_memory.json`
14. `src/dino_mechanics_memory/memory.py`
15. `src/dino_mechanics_memory/bank_builder.py`

The selected best-performing rigid-path strategy is fixed for this official
run:

```text
random-initialized shared global COM + integrated weighted Kabsch
    -> frozen Gaussian linear contact corrector
    -> frozen separate angular contact corrector
```

The user visually confirmed that linear + angular is better than linear only.
Do not substitute the joint Gaussian or balanced-joint experiments.

The official launcher is `scripts/train_official_rigid_path.csh`. It runs seeds
42 and 123 sequentially and trains each stage until validation plateau, with
large epoch values used only as safety ceilings. It writes to
`runs/official_rigid_path_v1/` and records stage timings.

Scope for now:

- concentrate on the rigid path;
- retain the existing mixed population for global training;
- retain rigid-only linear/angular corrector training and selection;
- keep soft deformation, interaction and the deformation bank KIV and
  unchanged;
- never load the sealed test split;
- preserve matching seeds and frozen-stage protection;
- do not propose another architecture unless explicitly asked.

The handover also records the deferred deformation strategy. In summary, it is
the retained mandatory Memory-first path: a causal interaction encoder predicts
the pointwise latent and event-relative time; mean pooled DINO retrieves three
training-only source UIDs from a mixed rigid/soft bank; three source phases are
compressed into 32 tokens each and time-interpolated; the post-retrieval reader
predicts the entire zero-mean canonical deformation using query-only
subtraction. DINO selects objects but is not an input to the mechanical source
encoder. Family/material labels remain audit-only.

Do not start that deformation path yet. The current deformation code consumes
the raw global rigid trajectory rather than the selected linear-plus-angular
corrected trajectory. The dataset audit also found that multi-structural-group
rigid motion can contaminate the current deformation measurement, while pooled
DINO does not predict deformation scale. Read the full deferred-deformation
section of the handover before making any later bank or integration change.

Initial task in the next context: inspect the repository and the official
launcher, confirm the handover understanding, run the existing tests, and then
help start or monitor the official two-seed training when requested.
