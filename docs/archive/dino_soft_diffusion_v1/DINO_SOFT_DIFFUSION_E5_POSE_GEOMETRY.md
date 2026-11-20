# E5: pose-decoded point/contact geometry

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

At every diffusion step E5 converts the predicted clean path into physical COM
and rotation, transforms the sampled object points, and supplies four features
to the point deformation denoiser:

- normalized signed floor gap;
- normalized vertical approach step;
- smooth contact proximity; and
- normalized time.

This is deterministic feature construction inside the denoiser.  The resulting
deformation remains a learned diffusion output.  E5 resumes E2 and uses the
same high-noise training protocol as E3/E4.

## Result

Step 500 was selected.  Complete four-sample validation results:

| Metric | E4 | E5 |
|---|---:|---:|
| Soft first deformation RMSE / radius | 0.01905 | **0.01904** |
| Soft best-of-4 deformation RMSE / radius | **0.01853** | 0.01853 |
| Soft first direction cosine | 0.041 | **0.042** |
| Soft best-of-4 direction cosine | 0.055 | **0.057** |
| Soft amplitude / radius | 0.01113 | 0.01113 |
| Rigid false deformation / radius | **0.00107** | 0.00108 |
| Soft rebound / radius | 0.359 | **0.347** (target 0.340) |
| Penetrating point-frames | 0.022% | **0.015%** |

Explicit predicted contact geometry improves physical validity and rebound
calibration, but only marginally improves the spatial deformation direction.
The remaining direction failure is not explained by a lack of floor-gap or
contact-timing features.

### Causal DINO control

The matched and scene-shuffled DINO conditions were also compared with the
same two-sample reverse-diffusion protocol and random seed:

| Metric | Matched DINO | Scene-shuffled DINO |
|---|---:|---:|
| Soft rebound / radius | **0.331** | 0.226 |
| Soft target rebound / radius | 0.340 | 0.340 |
| Rigid false deformation / radius | **0.00107** | 0.00247 |
| Soft deformation RMSE / radius | **0.01906** | 0.01962 |
| Soft deformation direction cosine | 0.041 | 0.049 |

The large rebound loss and 2.3x rise in rigid false deformation establish
that the joint model uses the matched visual descriptor to choose broad
material behaviour. DINO does not, however, determine the correct detailed
deformation direction; that metric remains near zero in both conditions.

## Next change

Canonical deformation rotates with the object.  The same world-normal
compression can therefore appear in different canonical coordinate directions
over time.  E6 will diffuse deformation in the world/contact frame and add it
to the predicted rigid position after rotation.  This changes the target
coordinate system, not the model's access to material labels.

Test remained sealed.
