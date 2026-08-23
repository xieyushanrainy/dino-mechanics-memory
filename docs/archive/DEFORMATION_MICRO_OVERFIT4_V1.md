# Four-object deformation memorization diagnostic

## Material Passport

- Status: `READY_TO_RUN`.
- Data: the four strongest pure-soft training objects by rollout-zero canonical deformation amplitude.
- Evaluation: deliberately the same four rollout-zero samples; this is not a generalization result.
- Retrieval: each query receives its own Single-0 source three times, preserving the reader's top-three tensor contract.
- Rigid samples: absent.
- Sealed test used: no.

## Decision boundary

- Memorization loss below `0.1`: the decoder/loss can represent strong deformation; investigate leave-one-object-out retrieval and cross-object averaging.
- Loss from `0.1` to `0.5`: partial capacity or optimization limitation.
- Loss at or above `0.5`: treat the decoder, event loss, target scaling, or phase-token representation as the primary defect.

The threshold is diagnostic rather than a publication statistic. Prediction
amplitude and visual trace should be checked after training before accepting a
loss-only conclusion.

## Execution

```csh
nohup csh -f scripts/train_deformation_micro_overfit4_v1.csh \
  >& runs/deformation_micro_overfit4_v1/console.log &
```

The launcher is restart-safe and should complete substantially faster than the
full 122-object experiment.
