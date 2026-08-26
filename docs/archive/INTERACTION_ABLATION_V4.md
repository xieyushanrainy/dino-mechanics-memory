# V4 interaction ablation record

Date: 2026-08-26

## Question

Does causal V4 deformation need a learned interaction representation between
the frozen routed physical path and DINO memory, and are its old auxiliary
contact/event-time heads needed?

## Controlled inputs

Both experiments used the selected V4 frozen material-routed rigid path,
pure-soft cohort, DINO Single-0 bank, deterministic causal multi-bounce COM
clock and V4 plausibility loss. Neither used sealed test data.

| Run | Best validation loss | Best epoch | Interpretation |
| --- | ---: | ---: | --- |
| Selected V4 | 0.00671 | 77 | Reference |
| Headless interaction | 0.00827 | 80 | Inconclusive auxiliary-head control |
| Direct context | 0.01127 | 79 | Learned interaction removal is harmful |

Direct context preserved raw canonical position, routed rigid position,
boundary distance, their product, and frozen physical features, but removed
the learned residual interaction transform. It degraded envelope quality,
contact-localised energy, inward compression and the top-no-down behaviour.
The learned interaction trunk is therefore retained.

## Design decision

The contact and learned event-time heads were not consumed by selected V4 and
received no V4 loss. They were pruned. V4 now uses only the interaction latent
and the deterministic COM-derived multi-bounce phase clock.

The headless run does not imply those heads were useful: omitting them changed
the random-number sequence before memory initialisation and used a shorter
schedule, so it was not initialization-matched. Old selected checkpoints may
still be loaded; their obsolete head tensors are ignored at load time.

The direct-context experiment and launcher were removed from the active code
path. Its downloaded results remain research evidence only.
