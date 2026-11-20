# Kubric shared support diffusion consolidation v1 — results

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-12
- Verification Status: VERIFIED
- Version Label: kubric_shared_support_diffusion_v1
- Sealed Test Used: no

## Experiment result

- **ID:** kubric-shared-support-v1
- **Type:** training and four-seed validation
- **Status:** completed; stopped on declared validation plateau
- **Working directory:** `/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory`
- **Training data:** all 4,289 Kubric training episodes
- **Validation data:** all 1,193 asset-disjoint validation episodes
- **Device:** local Apple MPS
- **Duration:** 3.68 minutes through step 3,500
- **Selected checkpoint:** step 1,500
- **Anomalies:** none
- **Reproducibility:** an independent seed-1042 evaluation rerun matched the
  recorded JSON exactly

Training command:

```bash
PYTHONPATH=src:scripts:. /opt/anaconda3/envs/mpm-dino-poc/bin/python \
  -m experiments.kubric_clearance_diffusion_v1.train_shared_support \
  --output runs/kubric_shared_support_diffusion_v1/full_plateau.json \
  --steps 12000 --check-every 500 --minimum-steps 3000 --patience 4 \
  --batch 64 --device mps
```

## Architecture outcome

The separate base SE(3), K2 clearance and S2b denoisers are replaced by one S2b
denoiser used twice with shared weights:

1. null-plan sampling proposes a trajectory;
2. generated kinematics and orientation infer rest timing and support face;
3. support-conditioned sampling with the same weights produces the final path.

Training randomly replaces half of settled oracle plans with a null plan and
disables the support chart on those rows.  This exposes one set of weights to
both deployed roles.  The final support/clearance decoder and sixteen-sample,
four-vote selector are unchanged.

| Resource | S7 three-model | Shared v1 | Change |
|---|---:|---:|---:|
| denoiser parameters | 5,664,786 | 1,888,902 | **-66.7%** |
| checkpoint bytes | 22,745,222 | 7,583,276 | **-66.7%** |
| reverse denoiser evaluations | 90 | 60 | **-33.3%** |
| distinct denoiser checkpoints | 3 | 1 | **-66.7%** |

The proposal and final passes remain sequential because the latter consumes a
support plan inferred from the former.  The duplicated parameter sets are gone.

## Plateau

The fixed oracle/null validation x0 objective improved from 0.26217 at step 500
to **0.26056 at step 1,500**.  It then measured 0.26211, 0.26356, 0.26246 and
0.26275 at steps 2,000--3,500.  Four consecutive non-improving checks triggered
the declared plateau stop.  Falling training loss during this interval did not
override held-out checkpoint selection.

## Four-seed end-to-end validation

All values below use nearest generated stable face, kinematic rest inference,
sixteen samples, four consensus votes and the unchanged spike-aware selector.

| Metric (mean over seeds 1042/7/99/2026) | S7 control | Shared v1 | Outcome |
|---|---:|---:|---|
| terminal support failure | 17.11% | **12.37%** | improved 4.74 pp |
| penetration | **0%** | **0%** | retained |
| selected floating | 4.287% | 4.317% | +0.030 pp; immaterial |
| best-of-16 rotation | **48.55°** | 48.89° | +0.34°; immaterial |
| selected rotation | 79.32° | **79.19°** | improved 0.13° |
| selected rest speed | 0.00362 | **0.00311** | improved 14.1% |
| selected spike rate | 8.11% | **5.13%** | improved 2.98 pp |

Per-seed terminal support failure is 12.63%, 12.63%, 11.58% and 12.63%.
Selected floating is 4.60%, 3.78%, 4.58% and 4.32%, always below the fixed 5%
gate.  Penetration is zero on every seed.  The shared model's worst floating
increase against the matching control seed is 0.43 percentage points; its
four-seed mean changes by only 0.03 points while support and spike performance
improve materially.

## Decision

**Promote the shared model.**  Consolidation removes two-thirds of denoiser
parameters and one-third of reverse evaluations without a material quality
degradation.  Support stability, selected rest speed, selected rotation and
spike rate improve; penetration remains zero.  Best-of-set rotation changes by
only 0.34 degrees and mean floating by only 0.03 percentage points, both far
inside the preregistered gates and seed variation.

This promotion is limited to the established single-object, dense-geometry,
known-floor Kubric setting.  It does not validate partial observations or
multi-plane contact.

## Artifacts

- `runs/kubric_shared_support_diffusion_v1/full_plateau.json`
- `runs/kubric_shared_support_diffusion_v1/full_plateau_best.pt`
- `runs/kubric_shared_support_diffusion_v1/eval_seed{1042,7,99,2026}.json`
