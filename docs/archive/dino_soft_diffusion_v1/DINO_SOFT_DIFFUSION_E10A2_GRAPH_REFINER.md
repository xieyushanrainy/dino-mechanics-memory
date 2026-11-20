# E10a2: residual contact-rooted graph refiner

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E10a2

## Question

Can multiscale contact propagation improve the proven E8a deformation latent
without relearning or degrading its spatial representation?

## Method

E10a2 freezes the complete E8a contact-centred autoencoder.  Its decoded point
field, canonical point coordinates, pointwise DINO, and contact coordinates are
fed to three residual graph blocks.  Each block aggregates signed and absolute
messages over eight-neighbour and 24-neighbour canonical-space graphs.  A
temporal head predicts a point residual that is added to the E8a field and
zero-centred.

The residual output layer is initialized to zero, so the untrained E10a2 model
is exactly E8a.  Only the graph refiner is optimized.  Oracle contact is used
to measure the representation ceiling; deformation targets are not used to
construct contact features.

## Result

Training completed 2,000 steps on local MPS in 10.8 minutes.  The best combined
validation objective occurred at step 1,250.

| Validation reconstruction metric | E8a | E10a2 step 1,250 |
|---|---:|---:|
| Soft deformation RMSE / radius | 0.00976 | **0.00967** |
| Soft amplitude fraction | 0.856 | **0.860** |
| Soft direction cosine | 0.774 | **0.779** |
| Rigid false deformation / radius | **0.00050** | 0.00051 |

## Interpretation and decision

Multiscale graph propagation adds a small but consistent spatial improvement
without materially changing rigid leakage.  This validates the graph as a
decoder refinement, not as a replacement for the compact contact latent.

E10a2 passes the representation gate.  The next experiment may diffuse its
latent under oracle contact to test whether the graph also improves complete
reverse samples.  Only then should sampled-path self-contact be tested.

Checkpoint:
`runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt`

Metrics:
`runs/dino_soft_diffusion_v1/E10a2_graph_refiner.json`
