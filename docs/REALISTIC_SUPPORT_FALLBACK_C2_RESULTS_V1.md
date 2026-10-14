# C2 support-first consensus with small-support fallback

## Requested behavior

The deployable selector now follows an explicit hierarchy:

1. select among candidates satisfying the new support criterion;
2. if fewer than four exist, use plurality among the available support-valid
   candidates;
3. if none exists but an older physics-valid candidate exists, select the best
   such candidate and label the episode `small_support_fallback`;
4. use `invalid_fallback` only when no old-valid candidate exists.

The learned ranker is constrained to the same candidate pool, so it cannot
silently replace a support-valid physics choice with a weak-support candidate.

## Validation audit

Using B4 step 500, 16 samples, seed 1042, support depth 0.02r, minimum relative
face area 0.05, and support score weight 0.1:

| selection mode | episodes |
|---|---:|
| support approved (>=4 candidates) | 181 |
| support plurality (1-3 candidates) | 13 |
| small-support fallback | 14 |
| invalid fallback | 0 |

All 208 selected trajectories remain old-physics-valid.  The selected trajectory
is support-valid in 194/208 episodes (93.27%), exactly matching candidate
coverage; the remaining 14 are explicit compatibility fallbacks rather than
hidden weak-support selections.

For box episodes, 101/104 selections are support-valid and three use the
small-support fallback.  One rendered fallback has COM depth 0.0171r and face
area 12.8%: it misses only the 0.02r depth threshold while remaining
nonpenetrating, feasible, and at persistent rest.

## Trade-off

Support-first selection is much stricter than the C1 soft rescoring policy.
Compared with C1 on box validation, selected support validity rises from
77/104 to 101/104, but selected rotation changes from 68.67 to 76.67 degrees
and spike from 10.58% to 22.12%.  This is the expected cost of always choosing
a support-valid candidate whenever one exists.  The fallback itself is not the
cause; it prevents the remaining 3 box episodes from being rejected.

The hierarchy is implemented as requested, but C1 remains the better
accuracy/plausibility compromise.  C2 should be used when support validity is a
hard product preference.

## Rendered examples

Three official textured GLB comparisons were exported with visible box planes,
shadows, exact point overlays, and ground truth alongside the selected result:

- support approved, depth 0.167r, relative area 100%;
- small-support fallback, depth 0.017r, relative area 12.8%;
- support approved, depth 0.034r, relative area 67.7%.

Artifacts are under
`exports/realistic_box_support_diffusion_v1/support_consensus_c2/`.

