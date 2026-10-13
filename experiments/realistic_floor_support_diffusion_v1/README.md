# Realistic floor shared-support diffusion v1

This experiment tests whether the best Kubric floor-only architecture transfers
to the realistic-1k single-rigid-body cohort. The generic-boundary and
multi-object branches are archived as completed exploratory work and are not
part of this transfer.

The architecture is held fixed: dense observed geometry and the frozen rigid
trunk produce a 128-D condition; one temporal denoiser is used for a null-plan
proposal and a support-conditioned second pass; the rotation-dependent
clearance/support-chart decoder enforces the learned floor coordinate; and
deployable inference uses nearest stable face, kinematic rest onset, 16 samples,
consensus, and plurality fallback. Oracle support is evaluated only as a ceiling.

The source audit finds 525 realistic-1k objects, 362 pure rigid objects, and 342
pure-rigid objects after excluding repaired/low-DINO/legacy-overlap cases. The
manifest uses object-disjoint 274/34/34 train/validation/sealed-test splits,
corresponding to 2,192/272/272 impulse rollouts. Mixed rigid-soft assets are
excluded because a single SE(3) trajectory is not a valid target for them.

Development never loads the sealed test split. Model selection uses validation
only. Each completed training stage and its interpretation will be committed
separately.

Status: completed on local Apple MPS. The final validation-selected checkpoint
is `runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt`.
Results are documented in `docs/REALISTIC_FLOOR_SUPPORT_DIFFUSION_RESULTS_V1.md`.
