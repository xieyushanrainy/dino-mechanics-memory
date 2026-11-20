# Kubric shared support diffusion consolidation v1

**Date:** 2026-10-12  
**Scope:** full Kubric train/validation split; sealed test remains unused

## Question

Can one shared support-conditioned denoiser replace the base SE(3), K2 clearance,
and S2b denoisers without losing the selected S7 boundary, rotation, temporal, or
support result?

## Consolidated architecture

Use the S2b six-channel denoiser twice with shared weights:

1. sample a provisional trajectory with a null support plan;
2. infer settle timing and nearest stable face from that generated trajectory;
3. sample the same denoiser with the inferred support plan;
4. decode through the native support/clearance chart and apply the unchanged
   sixteen-sample, four-vote selector.

Training starts from the selected S2b checkpoint.  Oracle support plans are
randomly replaced by a null plan, and the support chart is disabled for those
rows.  This trains the first-pass distribution and support-conditioned final
distribution in one parameter set.  No completed-pose projection or energy
optimization is introduced.

## Data and stopping

- all 4,289 Kubric training episodes;
- all 1,193 asset-disjoint validation episodes;
- settled episodes remain class-balanced within minibatches;
- fixed validation noising for a reproducible plateau signal;
- validation checks every 500 updates;
- stop after four checks without a material validation improvement, after a
  minimum 3,000 updates, with a 12,000-update safety cap.

## Frozen control

S7 uses three stored denoisers and gives, over seeds 1042, 7, 99 and 2026:

- terminal support failure: 14.74--17.89%;
- penetration: 0%;
- selected floating: 4.16--4.55%;
- selected spike rate: 7.71--8.47%;
- best-of-16 rotation: 48.41--48.73 degrees;
- selected rotation: 79.09--79.61 degrees;
- selected rest speed: 0.00307--0.00419 radius/frame.

## Promotion gate

The shared model is promoted only if the four-seed validation rerun retains zero
penetration and does not materially worsen any of support failure, floating,
best-of-set rotation, selected rotation, rest speed, or spike rate.  Parameter
count, checkpoint size and denoiser evaluations are reported separately; a
smaller model is not accepted merely for being cheaper.

Every completed training/evaluation approach receives a results entry and commit.
