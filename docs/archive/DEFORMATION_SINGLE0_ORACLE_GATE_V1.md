# Single-0 oracle deformation gate v1

## Material Passport

- Status: `READY_TO_RUN`.
- Hypothesis: rigid-query gradients and rigid bank entries cause the shared decoder's near-zero compromise.
- Intervention: a pure-soft Single-0 bank plus an oracle cohort gate.
- Soft query: retrieve top three pure-soft sources and train the memory-first deformation decoder.
- Rigid query: bypass interaction, retrieval, source encoding and memory; return exact zero deformation.
- Rigid examples remain in training/validation only to exercise and report the oracle branch.
- Initialization: the same frozen rigid path and interaction checkpoint as the λ=0.1 arm.
- Seed and optimization: seed 42, 80 epochs, 40 draws, identical optimizer and stopping policy.
- Sealed test used: no.

## Interpretation gate

The oracle is deliberately unavailable at deployment. It isolates whether loss
and bank-cohort conflict is responsible for deformation collapse. Compare raw
pure-soft validation loss with λ=0.1. The reported pure-rigid loss measures the
error of the exact-zero output against solver residual deformation; it is not
part of checkpoint selection.

If soft deformation improves materially against both λ=0 and λ=0.1, proceed to a learned global
deformability gate. If it does not, investigate the memory decoder, event loss,
deformation scaling and source-query alignment before adding a classifier.

## Execution

```csh
nohup csh -f scripts/train_deformation_single0_oracle_gate_v1.csh \
  >& runs/deformation_single0_oracle_gate_v1/console.log &
```

The launcher is resumable, builds the 61-object soft-only bank once, exports
deployment tokens, and writes a comparison against the completed λ=0 and λ=0.1 arms.
