# Realistic floor shared-support diffusion v1 — transfer results

## Material Passport

- Origin Skill: academic-research-suite experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-13
- Verification Status: VERIFIED ON VALIDATION
- Version Label: realistic_floor_support_diffusion_v1
- Sealed Test Used: no

## Question and decision

The best Kubric floor-only architecture **does transfer** to the pure-rigid
realistic-1k cohort. The deployable model preserves zero penetration, low
floating and stable terminal support while its sample set improves rotation
coverage over the frozen deterministic trunk. It does not improve the committed
single future or COM RMSE, so the result supports distributional forecasting,
not point-prediction superiority.

The generic-boundary and multi-object line is archived/deferred. No code or
results from that line were deleted or used in this experiment.

## Data audit

The source catalog contains 525 assets. Although 437 assets contain at least one
rigid material region, 75 of those also deform and cannot be represented by one
SE(3) trajectory. There are 362 pure-rigid assets and 342 after requiring a
verified solver contract, zero VLM repair, at least 512 valid DINO points and no
overlap with legacy splits.

The deterministic manifest assigns 274/34/34 object-disjoint assets to
train/validation/sealed test, giving 2,192/272/272 rollouts. The sealed test was
never loaded. Validation contains floor contact in 272/272 rollouts and
persistent rest in 268/272. Persistent rest covers 55.84% of valid validation
frames.

Same-cache frozen-trunk validation reference:

- mean rotation error: 36.03 degrees;
- mean COM RMSE: 0.162 m.

## Preserved architecture

The deployed artifact is one 1,897,158-parameter temporal denoiser used twice
with shared weights:

1. two observed dense point-cloud frames and DINO features pass through the
   frozen rigid trunk to form a 128-D condition;
2. a null-plan diffusion pass proposes a 59-frame clean trajectory;
3. proposal kinematics infer a stable face and terminal rest onset;
4. the same denoiser receives the inferred five-value support plan and samples
   the final trajectory;
5. each token jointly represents a three-axis rotation increment, two
   tangential COM increments and one nonnegative clearance latent;
6. the rotation-dependent clearance/support-chart decoder reconstructs SE(3)
   without post-hoc projection, energy descent or target-time information.

Inference draws 16 samples. Four-vote consensus and a generated-physics score
select one trajectory; plurality is available as fallback. In this dataset all
272 validation episodes reached consensus, so fallback was unused.

## Training

### R1 — clearance transfer

R1 fine-tuned the existing realistic 59-frame SE(3) weights into the clearance
token representation. Validation selected step 3,000. It achieved zero
penetration, 0.51% floating, 0.0055 rest speed and 42.92-degree best-of-four
rotation. This was a physics-safe initialization but did not beat the trunk.

### R2 — oracle support capability

R2 trained the joint rotation/tangential support chart for a fixed 2,000 steps.
At the endpoint, oracle-conditioned best-of-eight rotation was 26.94 degrees,
floating 0.59%, terminal support failure 0.37% and penetration zero. The hard
oracle transition had a 53.31% spike rate; this is an explicit limitation, not a
hidden success metric.

### R3 — shared null/support model

R3 randomly trained the same weights in null-plan and oracle-plan roles. The
fixed validation objective selected step 1,000 (`validation_x0=0.671413`). Four
stale checks triggered the declared plateau stop at step 3,000 while training
loss continued to fall.

## Fully deployable four-seed validation

These results use nearest generated stable face, kinematic onset, 16 samples,
four votes, spike-aware ranking and no oracle inference inputs.

| Metric | Mean over seeds 1042/7/99/2026 | Seed range |
|---|---:|---:|
| best-of-16 rotation | **28.94°** | 28.54–29.29° |
| first-sample rotation | 60.73° | 59.41–61.44° |
| selected rotation | 51.09° | 49.78–52.32° |
| first-sample COM RMSE | 0.221 m | 0.216–0.224 m |
| penetration | **0.00%** | 0.00–0.00% |
| selected floating | **0.57%** | 0.52–0.60% |
| selected rest speed | **0.00517** | 0.00449–0.00592 |
| selected spike rate | 9.83% | 8.09–11.76% |
| selected terminal support failure | **0.19%** | 0.00–0.37% |
| consensus acceptance | **100%** | 100–100% |

The seed-1042 oracle face/onset ceiling is 24.19-degree best-of-16 rotation and
44.31-degree first-sample rotation. The 4.75-degree best-of-set gap indicates
remaining headroom in deployable support-plan inference, but the deployable
model already beats the 36.03-degree trunk reference in sample-set coverage.

## Interpretation and limitations

The architecture learned a useful conditional distribution on unseen realistic
objects: across four random sampling seeds, at least one of 16 futures is about
7.1 degrees closer than the deterministic trunk while selected trajectories are
almost always seated, non-floating and non-penetrating. This is the appropriate
success criterion for a multimodal two-frame forecast.

The result does **not** show that physics-only selection recovers the hidden
ground-truth future. Selected rotation remains 51.09 degrees and first-sample
COM RMSE remains worse than the trunk. The selector can reject implausible
futures but cannot distinguish several physically valid futures that differ
from the particular recorded rollout. Temporal spikes are greatly reduced from
the unselected support-chart population (52.30% mean) but remain 9.83% after
selection. Dense geometry, a known upward floor and a frozen pretrained trunk
remain required. Mixed deformable assets, partial observations, generic
boundaries and object-object interaction are outside this result.

## Artifacts

- `data/manifests/realistic_floor_rigid_v1.json`
- `runs/realistic_floor_support_diffusion_v1/physics_cache.pt`
- `runs/realistic_floor_support_diffusion_v1/R1_clearance_step3000.pt`
- `runs/realistic_floor_support_diffusion_v1/R2_oracle_support_chart_step2000.pt`
- `runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt`
- `runs/realistic_floor_support_diffusion_v1/R3_deployable_seed{1042,7,99,2026}.json`
- `runs/realistic_floor_support_diffusion_v1/R3_oracle_ceiling_seed1042.json`

