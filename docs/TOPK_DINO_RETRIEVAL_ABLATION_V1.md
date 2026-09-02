# Top-k and DINO retrieval ablation record

Date: 2026-09-03

## Question

Does the selected deformation system benefit from retrieving three sources
rather than one, and does DINO nearest-neighbour selection affect the output of
the trained model?

## Controlled inputs

Both parts used the selected V4 frozen material-routed rigid path, the pure-soft
cohort, the DINO Single-0 bank, the deterministic causal multi-bounce COM clock
and the V4 plausibility loss. Retrieval drew only from the 61 permitted pure-soft
training UIDs under leave-one-UID-out. Neither part used sealed test data;
protected input hashes were recorded before and after the run and were unchanged.

Part A trained two seed-42 arms from fresh, initialization-matched weights
(interaction and memory weight hashes identical before optimization), differing
only in the number of retrieved sources. Reduced but matched budget: 320
draws/epoch over 40 epochs, 12,800 draws per arm against the production recipe's
38,400. Part B evaluated the unchanged selected top-3 checkpoint under four
retrieval interventions, each retaining three sources and changing no weight,
with a source set fixed per UID. Metrics are UID-balanced over 13 validation
objects and 104 rollouts.

Neither part compares against the selected checkpoint's own recorded objective.
The arms are freshly initialized, and the current code prunes two interaction
heads that the selected checkpoint still carries, which changed the seed-42
initialization; the arms cannot reproduce that run and their numbers are not
comparable to it.

## Result A: the scalar objective cannot separate top-1 from top-3

| Arm | Validation objective | Best epoch | UIDs favouring |
| --- | ---: | ---: | ---: |
| top-1 | 0.007852 | 35 | 9 / 13 |
| top-3 | 0.008194 | 39 | 4 / 13 |

The 0.000343 difference is not resolvable: Wilcoxon p = 0.146, paired t
p = 0.258, sign test p = 0.267, and the 95% bootstrap CI on the mean difference
[-0.000873, +0.000215] spans zero. The gap is 0.37x the within-arm
epoch-to-epoch standard deviation (0.000917), so its sign is not stable against
the choice of stopping epoch. Both arms ran the full cap without early stopping
and neither peaked at its final epoch, so both remain budget-limited.

This is a null result, not evidence that top-1 is better.

## Result B: three sources do carry a benefit, on the regularity terms

The arms differ systematically in behaviour even though the objective cannot
separate them. Comparing every reported metric per object, with each metric's
own polarity, gives two coherent and mutually exclusive families.

**Favouring top-3 — regularity**

| Metric | top-1 | top-3 | Relative | Objects | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| temporal smoothness | 0.007616 | 0.007037 | -7.6% | 13 / 13 | 0.0002 |
| spatial smoothness | 0.000769 | 0.000687 | -10.6% | 13 / 13 | 0.0002 |
| pre-impact suppression | 0.000151 | 0.000120 | -20.5% | 11 / 13 | 0.0012 |
| terminal zeroing | 0.000119 | 0.000112 | -6.0% | 11 / 13 | 0.0215 |

**Favouring top-1 — envelope fidelity and direction**

| Metric | top-1 | top-3 | Relative | Objects | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| envelope correlation | 0.961138 | 0.957447 | -0.4% | 13 / 13 | 0.0002 |
| compression direction | 0.000571 | 0.000753 | +31.8% | 12 / 13 | 0.0005 |
| envelope loss | 0.005308 | 0.005732 | +8.0% | 10 / 13 | 0.0171 |

Three sources produce smoother, better-regularised, better-zeroed deformation
fields. One source tracks the bounce envelope more sharply and compresses more
decisively inward. Neither family is a single-object effect; both are unanimous
or near-unanimous across the cohort, and far more consistent than anything
visible in the aggregate objective.

Two further terms nominally favour top-3 but are excluded from the claim. The
strain cap improves 54% in relative terms but its absolute magnitude is ~1e-6.
The peak-band term improves 67% in the mean while only 2 of 13 objects favour
top-3 (p = 0.75), so that mean is outlier-driven; the same threshold artefact is
described in Result C.

### Why the selection objective is blind to it

Decomposing the objective difference by the V4 loss weights:

| Term | Weight | Weighted difference | Share |
| --- | ---: | ---: | ---: |
| envelope loss | 1.00 | +0.000424 | +124% |
| peak-band term | 1.00 | -0.000107 | -31% |
| compression direction | 0.50 | +0.000091 | +27% |
| temporal smoothness | 0.10 | -0.000058 | -17% |
| spatial smoothness | 0.03 | -0.000002 | -1% |
| all other terms | | -0.000005 | -2% |
| **total** | | **+0.000343** | |

The weighted term deltas reproduce the measured objective difference exactly.
The terms top-1 wins carry weight 1.00; the terms top-3 wins unanimously carry
0.10 and 0.03 and contribute -0.000060 combined. They cannot move the selection
metric however consistently they win.

V4's stated objective is visual plausibility, and temporal smoothness, spatial
smoothness and the strain cap are its plausibility regularisers. The axis on
which three sources win is therefore the axis the scalar objective under-weights
by roughly an order of magnitude.

## Result C: the trained model is largely invariant to which sources it gets

| Condition | Objective | Mean change | Median change | Objects worse | p | Shared with nearest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nearest | 0.006712 | reference | reference | — | — | 3.00 / 3 |
| random | 0.006828 | +1.7% | +0.000043 | 7 / 13 | 0.635 | 0.31 / 3 |
| farthest | 0.007375 | +9.9% | -0.000060 | 6 / 13 | 1.000 | 0.00 / 3 |
| permuted query | 0.006754 | +0.6% | -0.000076 | 5 / 13 | 0.893 | 0.38 / 3 |

The `nearest` condition reproduces the selected checkpoint's recorded validation
objective bit-exactly, confirming the harness evaluates the same objective under
the same retrieval as the original training run.

Retrieval was genuinely changed — `farthest` shares no sources at all with
`nearest` for any object — and the model does read its memory, since predicted
deformation shifts by 5-7% relative RMS (0.06-0.09% of object radius). But no
condition significantly changes the objective, the medians are approximately
zero, and the counts of objects made worse are at chance.

The apparent +9.9% penalty is a threshold artefact. `L_peak_band` is a hinge
with a dead zone, so objects inside the +/-10% band absorb an amplitude change
for free; the term is bit-identical between conditions for 9 of 13 objects. Only
the two objects already at the band edge convert the change into a loss change,
and they move in opposite directions. One object supplies 111% of the net change
(+123% on its own objective); removing it makes every intervention effect vanish
(random -0.9%, farthest -1.2%, permuted +2.2%, all p > 0.6). Sensitivity is not
explained by how well an object is matched in the bank.

## Design decision

Top-3 is retained as the production default.

The justification is Result B, not the objective. Three sources give a
systematic, near-unanimous improvement in exactly the regularity behaviours V4
exists to optimise, and the scalar objective under-weights those terms by an
order of magnitude, so its marginal preference for top-1 is not informative. The
`top_k == 3` constraint in the configuration and retrieval bank stays in force;
variable top-k remains reachable only through the named experimental path
(`MemoryConfig.experimental_variable_top_k`), which production never sets.

Result C should temper any claim that DINO retrieval performs object-specific
mechanical lookup. On this cohort the trained model behaves as though retrieval
supplies generic conditioning on a soft-deformation prior rather than an
object-specific memory. The existing limitation recorded in the architecture
document — that DINO routing and retrieval can encode dataset-family shortcuts —
stands, and this experiment sharpens it.

## Limitations

- **Single seed per arm.** The per-object unanimity in Result B shows the
  difference is systematic across objects for these two models; it is not
  evidence that a different seed would reproduce the direction. This limitation
  is shared with the rest of the evaluation programme and was accepted rather
  than resolved.
- **Budget-limited.** Both arms stopped at 12,800 draws against the production
  recipe's 38,400, while still improving.
- **Neither part tests whether retrieval is needed at all.** Part A varies the
  source count with both arms using DINO-nearest retrieval; Part C intervenes
  only at evaluation on a model trained with nearest retrieval. A null in C
  therefore remains ambiguous between "retrieval unused" and "the reader learned
  to be robust to it". Training without informative retrieval is the missing
  control.
- **Validation only.** The sealed test split was not opened; no claim about
  held-out performance follows.
- **Power.** 13 objects and one seed. Effects of the size measured here could
  not have been detected reliably by this design.
- **Attribution, not selection.** Part C is an attribution test. The selected
  seed-42 epoch-77 checkpoint and its bank are unmodified.

## Artifacts and reproduction

```text
runs/topk_dino_retrieval_ablation_v1/
  RESULTS.md                    full report, regenerated from the artifacts
  RESULTS.launcher-original.md  the launcher's first-pass report
  summary.json                  aggregate metrics, hashes, provenance
  per_uid_results.json          per-object metrics, retrieved UIDs, paired differences
  arms/light/top{1,3}/          checkpoints, configs, histories, completion markers
```

Launcher, defaulting to the reduced matched budget; pass `full` as the third
argument for the production recipe:

```csh
csh -f scripts/run_topk_dino_retrieval_ablation_v1.csh <dataset_root>
```

Rebuild the report from the artifacts without re-running the experiment:

```console
python scripts/analyze_topk_dino_retrieval_ablation_v1.py
```

Every figure in this record is derived by that script from `summary.json` and
`per_uid_results.json`. The originating handover is
`TOPK_DINO_RETRIEVAL_ABLATION_HANDOVER.md`; the earlier interaction ablation is
`archive/INTERACTION_ABLATION_V4.md`.
