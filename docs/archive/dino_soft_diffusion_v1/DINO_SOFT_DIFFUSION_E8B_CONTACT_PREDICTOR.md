# E8b: learned contact patch and timing

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Can a deployable contact head replace E8a's recorded contact identity and timing
without destroying detailed deformation direction?

## Method

The frozen E8a autoencoder is paired with a small learned contact head.  For
each future frame and point, the head receives:

- the clean normalized path token;
- rigid point-to-floor gap and gap relative to the lowest surface point;
- canonical point coordinates and rotation-dependent local floor normal;
- pointwise and global DINO features; and
- normalized time.

It predicts a soft surface-contact distribution and a frame-level contact
activation.  Supervision is the E8a geometry-derived patch and the dataset's
contact label.  The frozen E8a decoder consumes only the predicted patch at
validation time.

The predictor's point mask is the observed point-cloud mask repeated over time;
future target-point validity is not an input.  A corrected 1,000-step rerun was
numerically unchanged at the reported precision (direction 0.755784 versus
0.755784, F1 0.867694 versus 0.867694).

This experiment is teacher-forced on the recorded clean path.  It removes
oracle contact, but does not yet test contact prediction under a generated
diffusion path.

## Result

Training stopped at step 2,000 under the predeclared patience rule.  The
combined contact-F1 plus deformation-direction selector retained step 1,000.
Test remained sealed.

| Validation metric | E8a oracle contact | E8b predicted contact |
|---|---:|---:|
| Contact precision | -- | 0.860 |
| Contact recall | -- | 0.876 |
| Contact F1 | -- | **0.868** |
| Contact anchor error / radius | -- | **0.076** |
| Soft deformation RMSE / radius | 0.00976 | 0.01012 |
| Soft amplitude fraction | 0.856 | **0.860** |
| Soft direction cosine | **0.774** | 0.756 |
| Rigid false deformation / radius | **0.00050** | 0.00053 |

At step 2,000, anchor error improved to 0.065 radii and direction reached
0.760, but the combined selection score was slightly lower because contact F1
fell to 0.862.

## Decision

Predicted contact retains about 98% of the oracle-contact reconstruction
direction and keeps rigid leakage low.  The contact-head capacity is sufficient
for the next generative test.

E8c should freeze the contact head, compute contact from the current generated
clean-path estimate, and condition compact latent diffusion on contact
activation, anchor, and local normal.  Full reverse sampling—not teacher-forced
reconstruction—will determine whether contact makes deformation direction
identifiable from terminal noise.

Checkpoint:
`runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt`
