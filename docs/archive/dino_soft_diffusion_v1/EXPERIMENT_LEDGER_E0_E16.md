# Archived DINO-conditioned soft trajectory diffusion ledger

> Historical E0--E16 chronology. E15d is the current winner. E16g was later
> rejected after matched renders exposed reduced soft rebound and visible
> floating/contact degradation. See `../../FINAL_DIFFUSION_ARCHITECTURE_V1.md`.

This experiment series extends the C1 rigid trajectory generator to mixed
rigid/soft floor interactions.  Material-family labels are used only to build
balanced splits and to report diagnostics.  They are never model inputs.

The protected reference is the C1 rigid stack documented in
`docs/REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`.  Every learned extension must
report both soft-body improvement and rigid-path regression.

## Sequence

1. **E0 — DINO/dynamics audit.** Test whether an object-level DINO descriptor
   predicts the cohort, rebound, settling, and deformation amplitude on
   UID-disjoint validation objects.
2. **E1 — protected path diffusion.** Freeze C1 and learn a zero-initialized,
   directly DINO-conditioned residual denoiser for the joint COM/rotation path.
3. **E2 — joint path/deformation diffusion.** Diffuse path tokens and compact
   deformation tokens together, then decode deformation with an implicit
   point-conditioned field.  There is no material gate or retrieval bank.
4. **E3 — high-noise generative refinement.** Correct the gap between ordinary
   denoising validation and full reverse sampling by emphasizing the initial,
   near-pure-noise diffusion steps.
5. **E4 — clean-path conditioning.** Give the deformation branch the path
   denoiser's current clean estimate at every reverse step.
6. **E5 — pose/contact geometry.** Decode that estimate into point-to-floor
   gaps, approach motion, contact proximity, and time, then feed these features
   back to the learned deformation denoiser.
7. **E6 — world-frame deformation.** Test whether expressing deformation in a
   fixed contact frame makes the sampled spatial mode easier to learn.
8. **E7a — compact deformation autoencoder.** Test whether one continuous
   trajectory latent can represent a coherent deformation mode before trying
   to generate that latent from noise.
9. **E7b — compact latent diffusion.** Freeze E7a and diffuse its trajectory
   latent jointly with the protected E1b path, then audit complete reverse
   samples and a path-first sampling ablation.
10. **E7c — velocity prediction.** Replace direct clean-latent regression with
    diffusion velocity prediction to improve terminal-noise conditioning.
11. **E7d — per-frame normalization.** Normalize impact, rebound, and rest
    latent frames separately rather than mixing their distributions.
12. **E8a — contact-centred representation.** Decode the compact deformation
    latent using an oracle surface contact patch and rotation-dependent local
    contact normal, without deformation-bank retrieval.
13. **E8b — predicted contact.** Learn surface-contact identity and timing from
    path geometry and DINO, then feed the prediction to the frozen E8a decoder.
14. **E8c — contact-conditioned latent diffusion.** Feed predicted activation,
    contact anchor, and local boundary normal into every latent denoising step.
15. **E8d — oracle-contact ablation.** Replace predicted contact with recorded
    contact identity/timing/normal to measure the maximum available signal.
16. **E8e — contact-relative physics losses.** Fine-tune predicted-contact
    diffusion with soft inward-compression and event-amplitude objectives.
17. **E9a — explicit contact state.** Factor deformation into normal,
    tangential, and spread coefficients plus a compact residual latent before
    attempting joint diffusion.
18. **E9a2 — rigid suppression.** Fine-tune the explicit representation with a
    stronger rigid zero-target loss before authorizing diffusion.
19. **E9a3 — strong rigid suppression.** Establish the best attainable mixed
    reconstruction tradeoff before the oracle coefficient-diffusion probe.
20. **E9b — explicit-state diffusion.** Jointly diffuse normal, tangent, spread,
    and residual propagation variables under oracle contact.
21. **E10a — multiscale graph representation.** Propagate contact-seeded
    messages over short- and long-range surface graphs before compressing and
    decoding a deformation trajectory latent.
22. **E10a2 — residual graph refiner.** Freeze E8a and learn only a
    zero-initialized short-/long-range graph residual over its decoded field.
23. **E10b--E10e — graph generation gates.** Audit the graph under oracle,
    predicted, and sampled-pose contact, then fine-tune the deployable latent
    denoiser on sampled-pose contact.
24. **E11a — coupled candidate ranking.** Rank complete path/contact/deformation
    samples using candidate dynamics, global observed DINO, and contact-local
    pointwise DINO ablations.
25. **E11b — coupled generation.** Jointly diffuse rigid path, contact patch,
    and graph deformation latent in one shared temporal state while retaining
    E1b as a zero-initialized path prior.
26. **E11c — amplitude-preserving fine-tune.** Add direct soft amplitude,
    stronger reconstruction, and direction supervision to the selected E11b
    checkpoint, then audit early and selected checkpoints.
27. **E11d — joint-candidate ranking.** Freeze E11b, generate sixteen coupled
    candidates, and repeat the candidate/global/local evidence ranking
    ablation on the improved distribution.
28. **E12a — C1-constrained mixed selection.** Decode C1-style rest, jitter,
    gap and stable-support diagnostics from the unchanged E11b candidates,
    then restrict E11d ranking to a physics-quality trust region.  This
    restores rigid support but shows that a universal rest gate incorrectly
    suppresses soft trajectories that are still rebounding at the horizon.
29. **E12b — state-aware physics ranking.** Keep E11d's learned deformation
    score, predict from DINO whether the trajectory should have settled by the
    horizon, and apply C1 rest/support energy in proportion to that probability
    while retaining a universal jitter term.  This restores most rigid C1
    behaviour while preserving 96.5% of E11d's soft direction gain.
30. **E13a — dissipative generator fine-tune.** Fine-tune E11b through its
    decoded clean path and deformation with robust successive-apex decay,
    terminal motion relaxation, and deformed contact-patch support losses.
    No correction is applied to sampled poses.  Full reverse validation
    improves all three physics losses, but weakens first-sample deformation
    direction; retain it as a model-side physics improvement pending E13b.
31. **E13b — physics-head-only adaptation.** Freeze E11b's shared temporal
    representation and deformation-latent head, then adapt only path and
    contact outputs with the E13a losses.  This preserves more first-sample
    deformation direction and nearly matches E13a's apex/support gains, but
    does not improve terminal relaxation.
32. **E13c — intrinsic admissibility plus candidate ranking.** Generate sixteen
    E13a futures, require nonpenetration and robust apex decay, require a valid
    deformed support patch only when a candidate has actually settled, and
    retrain the candidate-only ranker inside that admissible set.  A small
    terminal-relaxation tie-break replaces the E12b DINO settle-probability
    head.
33. **E13 contact-geometry audit.** Compare the exact E13a+E13c selections
    against recorded validation trajectories using deformed point contact
    area, contact-centroid offset, COM height, and post-contact flight
    rotation.  The audit confirms that E13 overuses small offset pivots and
    remains too tall despite passing its earlier support proxy.
34. **E14 — contact-patch wrench generation.** Jointly diffuse patch covariance,
    pressure-centre seed, and impulse; feed their derived wrench back into the
    path in the same denoising step. E14c is the strongest compact-patch
    version. E14e shows that uniform geometric contact masks are not valid
    pressure supervision.
35. **E15a — inverse-wrench audit.** Infer pressure-centre targets from recorded
    COM and angular motion. 74.80% of active validation contact frames pass the
    reliability gate.
36. **E15b — dynamic point pressure.** Predict a normalized nonnegative pressure
    field from current pose-to-floor geometry, point DINO, contact, and wrench;
    derive centroid, covariance, and torque and feed them back into the path.
37. **E15c — truncated reverse training.** Differentiate through three
    consecutive DDIM steps so mechanics feedback consumes its own state.
38. **E15d — generated-state roll-in.** Run 27 reverse steps without gradients,
    then differentiate through steps 2, 1, and 0. This is the selected balanced
    E15 pressure/wrench checkpoint.
39. **E15e — self-consistency ablation.** Reduce recorded pressure supervision
    and emphasize generated path/wrench consistency. Path mechanics improve,
    but patch localization and soft direction regress, so E15e is rejected as
    the balanced winner.
40. **E16 — single-checkpoint consolidation.** Remove the B4/E1b path prior,
    E10a2 graph-refiner checkpoint, support-plan input, and all other
    intermediate checkpoint dependencies.  Train one direct joint diffusion
    artifact on the non-generative GNN-trunk feature, DINO, point cloud, and
    masked boundary-plane set.  E16a passes its dependency/resource smoke gate;
    representation and full-data parity remain to be validated.
41. **E16g — selected consolidated model.** Train the embedded deformation
    codec and direct 49-channel joint denoiser from scratch in one command,
    followed by generated-state roll-in and a short path-emphasis phase.  The
    resulting checkpoint depends only on the non-generative GNN trunk and
    passes all seven predeclared validation parity gates.

The approved balanced floor-only manifest is
`data/manifests/deformation_pure_cohorts_v1_candidate.json`.  Test remains
sealed until an architecture has been selected on validation.

## Current selection

- **Mixed candidate selection:** E12b replaces plain E11d selection when final
  physics matters.  It raises rigid persistent-rest validity from 85.58% to
  96.15% and stable-support validity from 63.46% to 87.50%, while soft
  deformation direction changes from 0.0883 to 0.0852.  Inference uses DINO
  and generated-candidate geometry only; there is no oracle or pose projection.

- **Path dynamics:** E1b is retained. It learns DINO-dependent soft rebound
  while preserving the C1 rigid path.
- **Deformation research checkpoint:** E5 is retained. It learns material-
  dependent deformation magnitude with low rigid false deformation and low
  penetration, but its sampled spatial deformation direction remains weak.
- **Rejected:** E6. World-frame targets reduce penetration slightly but
  degrade direction, spatial error, rigid preservation, and path calibration.
- **E7a feasibility:** a 24-channel per-frame latent reconstructs validation
  soft deformation with 0.782 direction cosine and 0.00068-radii rigid false
  deformation. This authorizes the E7b latent-diffusion experiment; it is not
  itself a generative result.
- **E7b partial result:** best-of-4 direction improves to 0.113 and spatial
  error, rigid leakage, and penetration all improve over E5, but first-sample
  direction remains 0.043 and amplitude is too low. Path-first sampling does
  not resolve the gap.
- **Rejected:** E7c raises first-sample direction to 0.056 but worsens spatial
  error, rigid leakage, rebound calibration, and best-of-4 diversity.
- **Rejected:** E7d is effectively tied with E7b; it slightly improves
  best-of-4 RMSE and penetration but does not improve deformation direction or
  amplitude.
- **E8a feasibility:** explicit contact coordinates preserve E7a reconstruction
  quality (0.774 direction cosine, 0.00976 RMSE) and reduce rigid leakage, but
  do not raise the target-derived representation ceiling.  Contact is retained
  as conditioning; a hard maximum-deformation-at-contact rule is rejected.
- **E8b feasibility:** under a teacher-forced clean path, learned contact reaches
  0.868 F1 and retains 0.756 deformation direction with 0.00053 rigid leakage.
  Proceed to full reverse latent diffusion with predicted contact.
- **Rejected:** E8c does not improve full reverse generation over E7b.  Its
  first/best-of-4 direction is 0.040/0.100 versus E7b's 0.043/0.113, with worse
  rigid leakage.  An oracle-contact diffusion ablation is required before
  deciding whether contact or hidden propagation mode is the bottleneck.
- **E8d diagnostic success:** oracle contact raises first/best-of-4 direction to
  0.125/0.186 and best-of-4 RMSE to 0.01630.  Contact is predictive, but the
  remaining gap to the 0.774 reconstruction ceiling shows that contact alone
  does not identify material-dependent deformation propagation.
- **E8e physical improvement, balanced rejection:** contact-normal compression
  improves 47% and contact-frame amplitude 24% without inference correction,
  but RMSE, rigid leakage, and penetration regress.  Keep the loss finding, not
  the checkpoint, as the path forward.
- **E9a soft representation success, rigid failure:** the explicit coefficient
  plus 16-channel residual representation reaches 0.793 soft direction and
  0.00952 RMSE, but rigid leakage rises to 0.00293.  A rigid-suppression
  fine-tune is required before diffusion.
- **E9a2 partial repair:** five-times rigid suppression improves soft direction
  to 0.807 and lowers leakage to 0.00221, but remains above the 0.00050 E8a
  reference.  Test stronger suppression before diffusion.
- **E9a3 diagnostic decoder:** 20-times suppression reaches 0.809 direction,
  0.00911 RMSE, and 0.00164 rigid leakage.  It authorizes only an oracle-contact
  diffusion diagnostic, not a deployable replacement.
- **Rejected:** E9b oracle-contact diffusion reaches 0.105/0.176 first/best-of-4
  direction and 0.01183 amplitude, but worsens E8d spatial error and rigid
  leakage.  Explicit-only deformation is clean but carries too little energy.
  Do not proceed to predicted-contact E9c.
- **Rejected:** E10a trains stably but reaches only 0.327 validation
  reconstruction direction and 0.456 amplitude fraction versus E8a's
  0.774/0.856.  Graph messages do not restore spatial phase after global
  pooling.  Test a zero-initialized graph residual around the proven E8a
  decoder rather than replacing its representation.
- **E10a2 representation success:** a zero-initialized multiscale graph
  residual improves E8a direction from 0.774 to 0.779, RMSE from 0.00976 to
  0.00967, and amplitude fraction from 0.856 to 0.860 while retaining 0.00051
  rigid leakage.  Proceed to an oracle-contact full-reverse generative gate.
- **E10b oracle diagnostic success:** on identical E8d samples, the graph raises
  first/best-of-four direction from 0.125/0.186 to 0.130/0.190 and slightly
  improves amplitude, best RMSE, and rigid leakage.
- **Rejected:** E10c--E10e do not solve non-oracle mode selection.  The best
  deployable graph result is 0.043/0.105 first/best-of-four direction, below
  E7b's 0.113 best-of-four.  Contact timing is learnable, but the sampled or
  predicted contact anchor remains about half a radius from the recorded mode.
- **E11a partial success:** deployable global-DINO ranking raises selected
  best-of-16 direction from 0.043 to 0.062.  Candidate-only ranking also lowers
  RMSE and halves rigid leakage.  Contact-local DINO reaches 0.059 direction
  and worsens RMSE, so local appearance pooling does not resolve the detailed
  contact/deformation phase.  Test a shared path/contact/deformation diffusion
  state rather than adding another ranker feature.
- **E11b generative success:** shared path/contact/deformation diffusion raises
  first/best-of-four direction from E10e's 0.043/0.105 to 0.054/0.118, improves
  first/best RMSE to 0.01663/0.01607, raises contact F1 from 0.790 to 0.917,
  lowers anchor error, and reduces rigid leakage.  Its remaining regression is
  conservative soft amplitude (0.00631 versus 0.00872), so test a targeted
  amplitude-preserving fine-tune before selection.
- **Rejected:** E11c raises amplitude to 0.0094--0.0100 and slightly improves
  contact/rigid metrics, but the direction gain collapses to 0.035--0.038 and
  first-sample RMSE worsens beyond 0.018.  The tradeoff is already present at
  step 250.  Retain E11b and rank its diverse coupled samples instead of
  forcing their mean amplitude upward.
- **Selected E11 result:** E11b plus E11d candidate-only ranking raises
  best-of-16 selected direction from a 0.055 first sample to 0.088, raises
  amplitude from 0.00655 to 0.00739, and reduces rigid leakage from 0.00086 to
  0.00060, at a small RMSE cost.  Global and contact-local DINO rankers are
  weaker because E11b already incorporates DINO inside joint generation.  The
  stack is deployable and uses no oracle future or point projection.
- **E13a model-side physics success with a shape trade-off:** on a matched
  four-sample full-reverse audit, successive-apex loss falls 40.0%, terminal
  relaxation loss 6.8%, and deformed-support loss 7.0% relative to E11b.
  Soft/rigid rebound also falls.  First-sample deformation direction drops
  from 0.0536 to 0.0469, while best-of-four remains nearly unchanged
  (0.1181 to 0.1170).  Next test physics-only path/contact-head adaptation so
  the deformation representation cannot drift.
- **E13b conservative generator:** path/contact-head-only adaptation reduces
  successive-apex loss 39.2% and deformed-support loss 6.2% versus E11b while
  retaining 93.9% of first-sample direction.  Terminal relaxation is 8.0%
  worse, so E13a remains the better settling model and E13b is the safer
  deformation-preserving ablation.
- **Selected physics-aware E13 result:** E13a plus E13c selects an admissible
  candidate in 98.56% of validation episodes, with 99.52% apex validity, 100%
  nonpenetration, and 99.04% valid deformed support whenever the candidate is
  settled.  The admissibility-aware ranker recovers 0.0642 soft direction
  (versus 0.0539 with the old ranker inside the same gate) and keeps rigid
  false deformation at 0.00053.  It uses generated geometry and motion only,
  with no oracle, pose correction, or learned settle-probability gate.  Its
  remaining limitation is timing: only 48.08% of selected rigid candidates
  meet the strict terminal-settled threshold because unsupported pseudo-rests
  are now rejected.
- **E13 geometry limitation confirmed:** in paired late-contact episodes, the
  selected model has 0.0275 versus 0.0658 contact-point fraction, 0.019 versus
  0.178 projected patch area, and 0.406 versus 0.257-radii pivot offset.  Its
  late contact COM is 0.180 radii higher than ground truth.  Rigid post-contact
  flights rotate 10.9 degrees less and fail to reduce vertical extent.  These
  directions are robust to contact-patch tolerances from 0.01 to 0.05 radii.
- **Selected E15 research checkpoint:** E15d step 50 is the balanced
  point-pressure/wrench generator. Against the matched E15c predecessor it
  improves patch area, pressure-centre error, COM, rotation, angular
  consistency, contact F1, and soft direction while rigid leakage is unchanged
  at reported precision. Step 100 is retained for stronger path/wrench metrics.
    E15d is not yet the project-wide deployed winner because it has not been
  integrated with and revalidated under E13c's sixteen-candidate selector.
- **Selected consolidated mixed rigid/soft checkpoint:** E16g replaces the E15
  checkpoint chain for the floor-only mixed model.  It is a single 3.06M-
  parameter post-trunk artifact and requires no intermediate generative,
  contact, graph, or pressure checkpoint.  Its matched full reverse audit is
  documented in `docs/FINAL_CONSOLIDATED_DIFFUSION_ARCHITECTURE_V1.md`.

The final E15 structure is documented in
`docs/FINAL_DIFFUSION_ARCHITECTURE_V1.md`; the full E14/E15 evidence is in
`docs/DINO_SOFT_DIFFUSION_E14_PATCH_WRENCH.md` and
`docs/DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md`.

This is therefore a successful bank-free material-conditioned path model and
a promising, but not deployment-ready, point-deformation model. The sealed
test split has not been used.
