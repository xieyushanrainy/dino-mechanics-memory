# Realistic floor support diffusion: R2 oracle support chart

## Question

Given the same support-relative decoder and joint rotation/tangential diffusion
used by the Kubric model, can the realistic model learn accurate stable resting
poses? Oracle support identity and rest timing are used only to isolate this
capability; this stage is not deployable.

## Protocol

- Initial checkpoint: validation-selected R1 step 3,000
- Architecture: 1.90M-parameter temporal denoiser with five support-plan inputs
- Training: 2,000 fixed steps, batch 64, balanced resting/moving sampling
- Validation: eight samples, fixed RNG, 272 rollouts / 34 unseen objects
- Support chart: enabled; support scalar loss disabled; angular-rest loss weight 1
- Sealed test: never loaded

## Results

| step | best-of-8 rotation | committed rotation | COM RMSE | floating | rest speed | terminal unstable | spike |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 26.35° | 46.93° | 0.249 m | 0.55% | 0.0203 | 0.37% | 56.25% |
| 1,000 | 26.72° | 45.45° | 0.232 m | 0.62% | 0.0187 | 0.37% | 58.09% |
| 1,500 | **26.10°** | 42.96° | 0.217 m | 0.59% | 0.0176 | 0.37% | 52.21% |
| 2,000 | 26.94° | **42.71°** | **0.209 m** | 0.59% | **0.0170** | 0.37% | 53.31% |

Penetration is zero at every checkpoint. At the fixed 2,000-step endpoint,
93.38% of episodes have at least one jointly non-floating/slow sample and 99.63%
of resting episodes have at least one statically stable terminal sample.

## Verdict

The main capability transfers: oracle-conditioned best-of-eight rotation is
26.94 degrees versus the 36.03-degree deterministic trunk, with physically
seated terminal poses. The fixed 2,000-step endpoint is retained for the shared
stage because committed rotation, COM and rest speed continue improving.

The failure signal is the 53.31% spike rate. This is concentrated at the hard
support-chart transition and is not evidence that the sampled final pose is
unstable. The deployable shared-model evaluation must therefore report spike
rate explicitly and use the existing spike-aware consensus score rather than
hiding this limitation.
