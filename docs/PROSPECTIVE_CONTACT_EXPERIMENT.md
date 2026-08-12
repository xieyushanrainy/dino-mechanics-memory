# Prospective-contact matched ablation

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-08-12
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1

## Experiment overview

- **Objective:** test whether a causal prediction of future floor contact helps
  subsequent COM and weighted-Kabsch rotation prediction.
- **Hypothesis:** exposing predicted contact features will improve COM and hard
  floor-clearance metrics relative to a parameter-matched zero-contact control.
- **Type:** two-seed PyTorch training ablation.

The prospective encoder may consume the two observations, reference geometry,
observed displacement, gravity/floor-aware frozen physical features, and a
ballistic rollout. It never consumes learned final COM/rotation or future query
trajectory as an inference condition. Ground-truth contact and event time are
training labels only.

## Design

For seeds 42 and 123:

1. Load and freeze the matching `shared_global` checkpoint.
2. Train a 32-dimensional prospective-contact encoder for at most 15 epochs.
3. Load the matching weighted-Kabsch checkpoint.
4. Train two identically initialized motion adapters for at most 20 epochs:
   - `control`: prospective-contact channels are exactly zero;
   - `contact`: predicted prospective-contact latent and probability are used.
5. Keep data, sampling, optimizer, loss, epoch budget, and initialization equal.

The motion objective is identical in both arms:

```text
COM trajectory + 2 * geodesic Kabsch rotation
+ 2 * symmetric gap matching + 0.5 * penetration
+ 0.5 * contact-clearance velocity
```

The smaller penetration weight and stronger symmetric terms are intentional:
the earlier fine-tune showed that a dominant asymmetric penalty can reduce
penetration by producing floating.

## Runtime and outputs

- Hardware target: NVIDIA RTX 4060.
- Expected duration from measured adapter-stage throughput: approximately
  1.5–2.5 hours; hard planning budget 4 hours.
- Training split: 120 UIDs / 960 trajectories.
- Validation split: 15 UIDs / 120 trajectories.
- Sealed test split: never loaded.
- Outputs: `runs/prospective_contact_ablation_v1/{predictor,control,contact}/seed*/`.

## Analysis plan fixed before training

Contact prediction is first checked for non-degenerate validation precision,
recall/F1 and event-time error. The causal-benefit comparison is then treatment
minus matched control, reported independently for each seed and family.

Primary metrics:

1. radius-normalized COM error;
2. hard rigid-envelope floor-gap MAE.

Guardrails:

1. penetration-frame rate and penetration depth;
2. floating-at-target-contact rate;
3. contact-clearance velocity error and excess bounce;
4. SO(3) rotation error.

Evidence that prospective contact helps requires the `contact` arm to improve
both primary metrics in the two-seed mean, with the direction reproduced in
both seeds, while not increasing floating by more than one percentage point or
rotation error by more than one degree. With only two seeds this is a rapid
directional screen, not a statistical significance claim.

## Lab command

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/prospective_contact_ablation_v1

nohup csh -f scripts/train_prospective_contact_ablation.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/prospective_contact_ablation_v1/console.log &

echo $! >! runs/prospective_contact_ablation_v1/launcher.pid
```

Monitor with:

```csh
tail -f runs/prospective_contact_ablation_v1/console.log
```
