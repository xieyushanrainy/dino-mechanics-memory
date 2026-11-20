# E9b: oracle-contact explicit-state diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Does diffusing contact-normal compression, two tangential coefficients, and
spread as first-class variables improve generative deformation when jointly
sampled with a compact residual propagation latent?

## Method

E9b freezes E1b, the E9a3 decoder, and the visual/contact encoders.  Its
20-channel state contains:

```text
normal compression       1
tangential deformation   2
spatial spread            1
residual propagation     16
```

All variables are diffused jointly.  The explicit coefficients are converted
into a point field in the oracle contact frame and added to the learned
residual field.  This is a diagnostic upper bound; contact remains oracle.

## Training diagnosis

At the retained step 2,500 terminal-noise checkpoint:

- coefficient x0 MSE: 0.228;
- residual-latent x0 MSE: 0.723;
- soft direction cosine: 0.167;
- soft amplitude fraction: 0.285;
- rigid false deformation: 0.00201 radii.

The explicit variables are easier to denoise than propagation, but contain
only a small part of the trajectory energy.

## Full reverse audit

Four samples were generated for all 208 UID-disjoint validation rollouts. Test
remained sealed.

| Metric | E8d oracle contact | E9b explicit + residual | E9b explicit only |
|---|---:|---:|---:|
| First RMSE / radius | **0.01727** | 0.01866 | **0.01556** |
| Best-of-4 RMSE / radius | **0.01630** | 0.01748 | **0.01552** |
| First direction cosine | **0.125** | 0.105 | 0.047 |
| Best-of-4 direction cosine | **0.186** | 0.176 | 0.060 |
| Amplitude / radius | 0.00904 | **0.01183** | 0.00130 |
| Rigid false deformation / radius | 0.00062 | 0.00285 | **0.00027** |
| Contact-normal compression / radius | -- | **0.01692** | 0.01066 |
| Penetrating point-frames | 0.031% | 0.036% | **0.001%** |

## Decision

Reject E9b as a generative improvement and do not proceed to predicted-contact
E9c.  Even with oracle contact, E9b underperforms E8d on direction, spatial
error, rigid preservation, and penetration.  It improves amplitude and makes
contact coefficients easier to learn, but those coefficients explain only
1.67% of total deformation energy.

The explicit-only ablation confirms the division of responsibility: contact
coefficients are clean but insufficient; the residual propagation field
contains nearly all detailed shape information and remains multimodal.

The next useful change is not another coefficient loss.  It should improve the
propagation representation itself, for example a contact-rooted multiscale
graph or spectral deformation basis conditioned on pointwise visual evidence.

Checkpoint:
`runs/dino_soft_diffusion_v1/E9b_oracle_explicit_state_diffusion_best.pt`

Audits:

- `runs/dino_soft_diffusion_v1/E9b_oracle_explicit_state_sample_audit.json`
- `runs/dino_soft_diffusion_v1/E9b_oracle_explicit_only_sample_audit.json`
