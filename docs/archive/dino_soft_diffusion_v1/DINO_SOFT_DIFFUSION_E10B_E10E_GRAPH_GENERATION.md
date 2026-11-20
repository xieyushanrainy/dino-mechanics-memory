# E10b--E10e: multiscale graph deformation generation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E10b--E10e

## Question

Does the E10a2 contact-rooted graph refiner improve complete reverse diffusion,
and can sampled-pose geometry replace oracle contact without projection?

## Controlled sequence

All audits use four samples for each of 208 validation rollouts.  E1b remains
frozen.  The sealed test split is not used.

1. **E10b:** swap E10a2 into the existing E8d oracle-contact diffusion while
   preserving identical latent samples.
2. **E10c:** swap E10a2 into E8c predicted-contact diffusion.
3. **E10d:** replace the learned contact anchor with a soft closest-surface
   patch recomputed from the sampled E1b pose.  This is conditioning only and
   never moves points.
4. **E10e:** fine-tune only the latent denoiser on sampled-pose contact, keeping
   E1b, E8a, DINO encoders, and E10a2 frozen.

## Results

| Model | Contact | First direction | Best-of-4 direction | First RMSE | Best RMSE | Amplitude | Rigid leakage |
|---|---|---:|---:|---:|---:|---:|---:|
| E8d | oracle | 0.125 | 0.186 | **0.01727** | 0.01630 | 0.00904 | 0.00062 |
| E10b | oracle + graph | **0.130** | **0.190** | 0.01728 | **0.01629** | **0.00920** | **0.00061** |
| E8c | predicted | 0.040 | 0.100 | 0.01765 | 0.01669 | 0.00810 | 0.00134 |
| E10c | predicted + graph | **0.043** | **0.103** | **0.01764** | **0.01667** | 0.00810 | 0.00135 |
| E10d | sampled-pose geometry + graph | 0.043 | 0.099 | 0.01777 | 0.01673 | 0.00838 | 0.00140 |
| E10e | fine-tuned sampled-pose + graph | 0.043 | **0.105** | 0.01784 | 0.01681 | **0.00872** | **0.00115** |

E10e stopped after step 1,000 by the registered patience rule; step 250 was
selected.  Its contact calculation uses no recorded material, contact, target
validity, or future trajectory, and inference applies no projection.

## Interpretation

The graph refiner is causally useful when contact is correct: E10b improves
direction, amplitude, best-of-four RMSE, and rigid leakage under an otherwise
identical oracle diffusion sample.  The improvement is small because the graph
can propagate a chosen mode but cannot choose that mode from ambiguous input.

Non-oracle generation remains limited by contact/path mode disagreement.  The
learned contact predictor has 0.864 timing F1, but its anchor differs from the
recorded deformation contact by about 0.51 radii.  Sampled-pose contact is
internally consistent but still differs from the recorded future by about 0.50
radii.  Fine-tuning adapts amplitude and rigid leakage but does not improve
first-sample direction or beat E7b's 0.113 best-of-four direction.

## Decision

Retain E10a2 as a validated graph decoder refinement and E10b as evidence that
contact-rooted propagation helps.  Reject E10c--E10e as replacements for E5 or
E7b.  The next work should jointly generate the path/contact/deformation mode,
or use observation-aligned local image evidence to rank those coupled modes;
more decoder-only propagation is unlikely to resolve selection.

Artifacts:

- `runs/dino_soft_diffusion_v1/E10b_oracle_graph_sample_audit.json`
- `runs/dino_soft_diffusion_v1/E10c_predicted_graph_sample_audit.json`
- `runs/dino_soft_diffusion_v1/E10d_self_contact_graph_sample_audit.json`
- `runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt`
- `runs/dino_soft_diffusion_v1/E10e_self_contact_graph_sample_audit.json`
