# Kubric support-mode diffusion probe v1: results

**Date:** 2026-10-12  
**Status:** active iterative probe  
**Dataset:** Kubric single-object, 4,289 train / 1,193 validation  
**Sealed test:** unused

## Material Passport

- Verification Status: **VERIFIED**
- Evidence: deterministic fixed-seed full-validation evaluation
- Current stage: S0 support audit complete
- Inference boundary: no projection, energy descent, guidance, or oracle selection

## S0 — exact support-polygon audit

The earlier K5b metrics established nonpenetration, low floating, and low rest
speed, but did not test whether gravity could actually be supported by the contact
patch.  S0 evaluates the exact convex-hull criterion: a resting pose is stable only
when the vertical through COM lies inside a non-degenerate polygon formed by points
within 0.05 radius of the lowest point.

Only the 95 validation episodes with labelled rest frames are included in support
metrics.  Rotation remains evaluated on all 1,193 validation episodes with eight
DDIM samples and seed 1042.

| Trajectory | Unstable rest frames | Degenerate contact | Terminal unstable | Stable sample in best-of-8 |
|---|---:|---:|---:|---:|
| ground truth | **5.49%** | **0.00%** | **5.26%** | — |
| K2 joint rotation/tangent/clearance | 97.40% | 18.42% | 98.03% | 13.68% |
| K5b frozen rotation + K2 motion | 96.82% | 18.57% | 96.58% | **21.05%** |

K5b's committed sample is terminally unstable in **98.95%** of resting episodes.
Its mean support margin is +0.657 radii, against ground truth's -0.441; negative is
inside the support polygon.  Thus K5b often places a geometrically seated, slowly
moving object on an unsupported vertex/edge or on a contact patch whose polygon
does not contain COM.

This does not contradict the previous 92.5% `joint_sample` result.  That metric
required nonpenetration, low false floating and low rest speed, but did not include
static equilibrium.

### Stable-face representation ceiling

The canonical point cloud has a median of eight statically stable support modes.
On the same 95 episodes, the stable face nearest the ground-truth terminal body-up
direction has:

- 7.04 degrees mean and 7.24 degrees median tilt error;
- 98.95% coverage within 20 degrees.

This reproduces the previous cross-dataset stable-face observation on the exact
physics cache used by K5b.  The representation has ample oracle headroom; the
generated rotation distribution almost never enters it.

### Rotation control

- K2 best-of-eight rotation: 55.32 degrees in this fixed sampling sequence.
- K5b best-of-eight rotation: 56.67 degrees, exactly reproducing the selected run.

## Decision after S0

Proceed to oracle support-conditioned diffusion.  Do not optimize another generic
rest-speed or clearance loss: those metrics are already good while exact stability
fails.  The next representation must expose the object-side support basin to the
joint rotation/tangential/clearance denoiser and oversample the 307/4,289 training
episodes that settle.

Artifact: `runs/kubric_support_diffusion_v1/S0_support_audit.json`.

## S1 — oracle support-conditioned joint diffusion

S1 initialized exactly from K2, appended the oracle stable-face normal, a settles
flag and normalized rest onset to the condition, oversampled settled training
episodes to 50% of each batch, and jointly fine-tuned all six generated channels.
It retained the native clearance decoder.  A body-up loss on labelled rest frames
allowed the generated pose to learn the measured residual from the exact hull face
rather than snapping to it.

| Step | Best rotation | Penetration | Floating | Committed terminal unstable | Episode has stable sample |
|---:|---:|---:|---:|---:|---:|
| 500 | 57.11° | 0% | 3.92% | 95.79% | 25.26% |
| 1,000 | **56.72°** | 0% | 4.50% | **95.79%** | **29.47%** |
| 1,500 | 58.19° | 0% | 4.27% | 96.84% | 20.00% |
| 2,000 | 57.62° | 0% | 4.68% | 95.79% | 27.37% |

The branch preserved rotation and boundary quality, and lowered its body-up
training loss, but did not enter the stable set reliably.  Oracle identity raises
best-of-eight terminal support coverage only from K5b's 21.05% to 29.47%; the
committed result remains almost always unsupported.  Two later checkpoints did not
exceed the step-1,000 joint result.

**Decision:** reject face conditioning plus a soft angular objective.  This repeats
the earlier contact-token lesson in a narrower setting: naming the desired contact
does not make it a generated coordinate.  The next approach must parameterize the
terminal/resting rotation relative to the selected support mode, rather than leave
the denoiser free to miss its narrow basin.

Artifact: `runs/kubric_support_diffusion_v1/S1_oracle_support_2000.json` and its
four checkpoints.

## S2 — oracle support-relative rotation chart

S2 changes the output coordinate rather than adding another penalty.  On labelled
rest frames, the decoder uses the selected exact coplanar hull face as the generated
body-up axis and the diffusion rotation's first column as heading.  It rebuilds a
proper SO(3) frame before using that rotation to compute support height and decode
COM.  Non-rest frames remain unchanged.  This is the rotation analogue of native
clearance decoding: no completed trajectory is projected or optimized.

The earlier 10-degree face grouping was also isolated as too coarse for exact
support.  Exact coplanar hull faces give 6 median stable modes and a 1.93-degree
mean / 0.42-degree median oracle tilt on the 95 resting validation episodes, while
retaining 98.95% coverage within 20 degrees.

| Metric | K5b | S2 oracle support chart |
|---|---:|---:|
| best-of-8 rotation | 56.67° | **56.28°** |
| penetration | 0% | **0%** |
| floating | 3.68% | **3.68%** |
| committed terminal instability | 98.95% | **0%** |
| unstable rest frames | 96.82% | **0%** |
| mean support margin | +0.657r | **-0.481r** |
| rest speed | 0.0069r/frame | 0.0159r/frame |
| rest angular motion | 0.77°/frame | 2.94°/frame |
| spike rate | 12.74% | 16.09% |

The representation gate passes decisively: support stability, penetration,
floating and rotation coexist.  The remaining failure is temporal.  A frozen free
rotation path enters the support chart abruptly at oracle rest onset, increasing
angular motion and spikes.  The next branch will train the joint diffusion path
through this decoder, with pre-onset preservation and rest-transition smoothness,
rather than weakening the support constraint.

Artifact: `runs/kubric_support_diffusion_v1/S2_oracle_support_chart.json`.

## S2b — joint diffusion trained through the chart

S2b initializes from K2, uses the exact support chart during every noisy x0
training decode, oversamples settled episodes, and jointly optimizes rotation,
tangential motion and clearance.  A rest-transition angular loss asks the path to
approach the support chart smoothly.  The support axis remains structural; it is
not weakened to buy temporal metrics.

| Step | Best rotation | Floating | Rest speed | Rest angular | Spike | Support unstable |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | **55.47°** | 4.33% | 0.0142 | 1.92°/frame | **6.04%** | **0%** |
| 1,000 | 55.72° | **4.19%** | 0.0140 | 1.94°/frame | 7.29% | **0%** |
| 1,500 | 56.73° | 4.72% | 0.0138 | 1.91°/frame | 7.12% | **0%** |
| 2,000 | 56.28° | 4.79% | **0.0136** | **1.86°/frame** | 7.46% | **0%** |

Penetration is 0% at every checkpoint.  Step 500 is selected: it improves the
untrained chart's 16.09% spike rate to 6.04%, preserves/improves rotation against
K5b's 56.67°, keeps floating below the 5% gate, and retains exact support.  Later
training slowly trades boundary and spike quality for small rest-motion changes.

This passes the oracle representation gate.  The remaining inference problem is
now isolated to predicting (a) whether the trajectory settles in the horizon,
(b) its onset, and (c) which exact support face it occupies.

Selected checkpoint:
`runs/kubric_support_diffusion_v1/S2b_oracle_chart_joint_2000_step500.pt`.

## S3 — generated nearest-face plan, oracle onset

The oracle face is removable without a learned classifier.  Each base diffusion
sample's own terminal body-up direction selects the nearest exact stable face; the
selected face then conditions S2b and defines its support chart.  This is a discrete
generative coordinate decoder, not an energy search or completed-pose correction.

With oracle rest timing, the S2b step-500 checkpoint gives 55.22-degree best-of-eight
rotation, 0% penetration, 4.39% floating, 7.54% spike rate and 0% unstable support.
Thus object-side face identity is sufficiently encoded by the rotation sample.  The
remaining oracle is only the settle/no-settle event and its onset.

Artifact: `runs/kubric_support_diffusion_v1/S3_nearest_face_conditioned_oracle_onset.json`.

## S4 — standalone support-plan diffusion

S4 diffuses a five-channel episode plan: support-up direction, a settle-within-
horizon variable, and normalized onset.  Settled episodes were oversampled to 50%
because they are only 307/4,289 training rows.

The plan distribution learns diversity but not a deployable committed decision.
At step 2,500 and a 0.9 committed threshold:

- settle recall is 67.4%, but false-positive rate is 28.9% and precision only 16.8%;
- all-eight agreement reduces false positives to 1.9%, but recall to 9.5%;
- generated face direction has about 54 degrees committed tilt error;
- nearest-face selection from the base rotation is substantially better than the
  standalone generated direction.

**Decision:** reject the standalone episode plan as the end-to-end controller.  Two
observed frames and the pooled condition do not identify whether the sampled future
has settled.  The next controller will derive contact/rest state from each sampled
trajectory's own generated clearance and velocities, so the decision is coupled to
that sample rather than predicted independently beside it.

Artifact: `runs/kubric_support_diffusion_v1/S4_support_plan_3000.json`.

## S5 — infer rest from each generated trajectory

S5 removes the final oracle.  For every diffusion sample it decodes the clean
trajectory, recomputes floor clearance, translational speed and SO(3) angular
speed, and activates the native support chart only for a persistent terminal run
that is simultaneously near the floor and slow.  Face identity remains the exact
stable face nearest to that sample's generated terminal body-up direction.  The
conditioned denoiser is then sampled again with this sample-coupled plan.

A conservative 0.02 radius/frame, 2 degree/frame, three-frame rule detected too
few genuine rests: committed support instability remained 91.6%.  Threshold
sweeps exposed a clean trade-off.  Raising the speed threshold to 0.05 and angle
threshold to 10 degrees with a two-frame terminal persistence captures the rest
transition, but applying every detected event increases rotation spikes.  This
motivated consensus selection rather than making a single ambiguous contact bit
control the rollout.

## S6 — consensus-gated diffusion selection

Inference draws independent trajectories, infers rest/contact separately for
each, and permits a support-chart trajectory only when multiple samples agree
that the object settles.  Among permitted samples it ranks the generated tail by
speed, angular motion, clearance and maximum angular spike.  If consensus is not
reached, it leaves the ordinary first diffusion sample untouched.  This is
sampling from the learned diffusion model plus a generated-trajectory likelihood;
it does not project, optimize or energy-minimize a completed pose.

With eight samples and a three-vote gate, terminal instability falls to 17.9–24.2%
over four seeds.  Penetration remains 0%, selected floating remains below 4.8%,
and selected spikes are 8.5–12.5%.  The result is robust but still leaves too many
resting episodes unsupported.

## S7 — scale the learned sample pool

Sixteen samples with a four-vote gate is the selected configuration.  It increases
the chance of finding a plausible joint rotation/contact/tangential trajectory
while retaining consensus against one-off false contact detections.

| Seed | Best-of-16 rotation | Selected rotation | Penetration | Selected floating | Selected rest speed | Selected spike | Terminal support failure |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1042 | 48.53° | 79.09° | 0% | 4.17% | 0.00375 | 7.71% | 17.89% |
| 7 | 48.73° | 79.43° | 0% | 4.16% | 0.00307 | 8.47% | 17.89% |
| 99 | 48.41° | 79.61° | 0% | 4.27% | 0.00345 | 7.80% | **14.74%** |
| 2026 | 48.53° | 79.14° | 0% | 4.55% | 0.00419 | 8.47% | 17.89% |

For comparison, K5b's first sample has 88.0–90.1% committed terminal support
failure, 3.53–3.68% floating, 0% penetration, 12.7–14.2% spikes and about
56.4–57.3 degrees best-of-eight rotation over these seeds.  S7 therefore resolves
most of the contact/rest failure, improves sample-set rotation and temporal
smoothness, and pays a modest 0.5–0.9 percentage-point floating increase.  The
selected rollout's average rotation error remains high because physical selection
cannot know which equally plausible future matches the hidden ground truth.

## Final interpretation and limitations

The successful ingredient is not another soft boundary loss.  It is a coupled
generative representation:

1. diffusion jointly generates rotation increments and tangential/clearance motion;
2. each generated clean trajectory supplies its own contact timing from pose and
   velocity, rather than an independently predicted contact label;
3. its generated terminal orientation chooses an exact stable support mode;
4. the support-relative SO(3) chart makes a resting orientation and nonnegative
   clearance representable by construction inside the decoder;
5. the denoiser was trained through that chart so rotation and tangential motion
   approach support together; and
6. consensus across stochastic samples handles future multimodality without a
   deterministic post-hoc correction.

This does not fully solve the task.  Ground-truth terminal instability is 5.26%,
whereas S7 is 14.74–17.89%.  The evaluator currently covers the Kubric single-object
floor case, not walls/corners or the realistic multi-plane set.  Contact timing is
an inference from generated kinematics rather than a jointly diffused latent, and
selection costs sixteen rollouts.  Finally, chosen-sample rotation cannot be
evaluated as an oracle; its roughly 79-degree error mostly reflects future ambiguity,
but could also conceal mode-selection bias.  The next defensible extension is to
train the kinematic event and stable-face mode as trajectory-coupled discrete
latents and generalize the chart to simultaneous active planes, while keeping the
same no-projection evaluation gates.

Artifacts: `runs/kubric_support_diffusion_v1/S6_aggressive_votes3.json` and
`runs/kubric_support_diffusion_v1/S7_samples16_votes4*.json`.
