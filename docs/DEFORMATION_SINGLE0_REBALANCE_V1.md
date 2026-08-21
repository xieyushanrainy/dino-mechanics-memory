# Single-0 deformation cohort rebalancing v1

## Material Passport

- Status: `READY_TO_RUN`.
- Seed: 42.
- Bank: frozen Single-0 bank from `deformation_single0_multimean_v1`.
- Upstream: frozen official rigid multi-boundary v2 global, linear and angular checkpoints.
- Interaction initialization: shared seed-42 interaction checkpoint from the completed Single-0/Multi-mean experiment.
- Data: approved floor-only pure-cohort manifest; validation is 13 pure-soft and 13 pure-rigid UIDs with eight retained rollouts each.
- Sealed test used: no.

## Question

Can prioritizing pure-soft deformation learning prevent the near-zero solution
without causing unacceptable false deformation on rigid controls?

## Paired arms

All arms use the same seed, initialization, sampler, bank, optimizer and stopping
policy. Only the rigid deformation coefficient changes:

| Arm | Rigid coefficient |
|---|---:|
| `lambda_0` | 0.00 |
| `lambda_0p1` | 0.10 |
| `lambda_0p25` | 0.25 |

Training weights are normalized to have mean one across the balanced cohorts,
preserving the approximate gradient scale. Checkpoint selection uses the exact
validation objective:

```text
pure-soft deformation loss + lambda * pure-rigid deformation loss
```

Every epoch additionally records the raw pure-soft and pure-rigid validation
losses. Arm comparison must use those two components, not the scalar selection
scores alone because the scalar definition changes with lambda.

## Execution

```csh
nohup csh -f scripts/train_deformation_single0_rebalanced_v1.csh \
  >& runs/deformation_single0_rebalanced_v1/console.log &
```

The launcher is stage-resumable and refuses resume when the stored options do
not match the requested coefficient. It writes a final `comparison.json` and a
compact deployed-token export for every completed arm.
