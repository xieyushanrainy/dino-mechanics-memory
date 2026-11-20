# E13c: intrinsic dissipative selection

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

**Date:** 2026-10-18  
**Generator:** E13a, 16 candidates  
**Split:** training and validation only; test remains sealed  
**Inference oracle / projection:** none / none

## Goal

Retain E13a's model-side apex and support improvements while preventing the
selector from choosing a penetrating, energy-increasing, or unsupported
terminal candidate. This experiment replaces E12b's learned DINO
"should-settle" probability with candidate-intrinsic state.

## Candidate-intrinsic gate

Every sampled candidate is decoded into its COM, rotation, and deformed point
cloud. The inference-time gate uses only generated quantities:

1. no point may penetrate the floor by more than 0.01 object radii;
2. successive flight apices, after closing contact flicker of at most two
   frames, may not increase by more than 0.02 radii;
3. terminal rest is detected from low COM, angular, and deformation velocity;
4. only a candidate that claims terminal rest must place its COM projection
   inside a soft support extent computed from the deformed contact patch.

If at least one candidate passes, ranking is restricted to that set. The 1.44%
of episodes without a passing candidate use a graded fallback that preserves
nonpenetration and apex decay before support. No pose or deformation is
modified.

## Ranking iteration

The frozen E11d ranker was trained on the E11b candidate distribution. Inside
the E13a admissible set it produced only 0.0539 soft direction. E13c therefore
retrained the same candidate-only network on E13a candidates, with recorded
deformation utility used only as a training label. The selected checkpoint is
step 2,000. A 0.1 standardized terminal-relaxation tie-break lowers residual
motion without introducing a material or settle classifier.

## Validation result

| Metric | E13a first | ungated learned ranker | E13c |
|---|---:|---:|---:|
| admissible | 43.27% | 47.60% | **98.56%** |
| apex-valid | 72.60% | 78.85% | **99.52%** |
| nonpenetrating | 87.50% | 86.54% | **100.00%** |
| support valid if settled | 73.56% | 73.56% | **99.04%** |
| terminal relaxation | 0.02600 | 0.02373 | **0.02297** |
| soft deformation direction | 0.0574 | **0.0745** | 0.0642 |
| rigid false deformation | 0.000628 | **0.000528** | 0.000529 |

Candidate coverage is strong: 98.56% of validation episodes contain at least
one admissible candidate, and 86.54% contain a candidate with valid deformed
support. E13c recovers substantially more deformation quality than the old
ranker inside the hard gate (0.0642 versus 0.0539 direction), although the
physics constraint still costs direction versus ungated ranking.

## Interpretation and limitation

E13a is the successful model-side improvement: its full-reverse apex,
terminal-motion, and deformed-support losses all improve over E11b. E13c is the
deployment safeguard and selector improvement. Together they solve increasing
bounce apices and unsupported *declared* rests much more reliably without a
deterministic correction.

The remaining problem is rest timing. Only 48.08% of selected rigid candidates
meet the strict terminal-settled threshold, compared with 61.54% for ungated
ranking. The reduction is intentional in the short term: many of the extra
ungated rests are unsupported. A future generator should raise the coverage of
supported, low-motion terminal modes, rather than weakening the gate or forcing
an unstable sample to rest.

## Artifacts

- `runs/dino_soft_diffusion_v1/E13c_candidates.pt`
- `runs/dino_soft_diffusion_v1/E13c_admissible_ranker_best.pt`
- `runs/dino_soft_diffusion_v1/E13c_admissible_ranker.json`
- `runs/dino_soft_diffusion_v1/E13c_final_selector_audit.json`
