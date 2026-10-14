# C1 support-aware consensus: validation and sealed-test audit

## Change

The deployable physics selector now adds a bounded, candidate-relative support
preference to its existing motion score:

```text
support_badness = 0.7 * (1 - percentile(COM depth inside support polygon))
                + 0.3 * (1 - percentile(relative support-face area))

selection_score = existing_physics_score + 0.1 * support_badness
```

Penetration, chart feasibility, and persistent predicted rest remain validity
requirements.  Support is a soft preference rather than the hard gate rejected
in B5.  The default deployable checkpoint is B4 step 500, which contains the
diffusion-native anti-slide losses.

Both `evaluate.py` and `export_selector_examples.py` use the same support score.
Export metadata now records support margin, relative face area, and whether the
selected candidate passes the support criterion.

## Validity definitions

`physics valid` means:

- no proxy penetration below -1e-5 object radii;
- the boundary-native chart is feasible for every frame;
- a persistent rest event is predicted.

`support valid` additionally requires:

- COM depth inside the support polygon >= 0.02 object radii;
- selected support-face area >= 5% of the object's largest candidate face.

The audit reports final-selection validity, whether any of 16 samples is
support-valid, and whether at least four support-valid samples exist.

## Validation selection

Weights `{0.01, 0.025, 0.05, 0.1}` were compared on the 208 validation episodes
using the same 16 samples and seed 1042.  Weight 0.1 was fixed before the full
test cache was evaluated.  On box validation it raised support-valid selections
from 70/104 to 77/104 while improving selected rotation from 69.35 to 68.67
degrees.  Rest speed improved from 0.00846 to 0.00806, spike changed from 9.62%
to 10.58%, and consensus remained 100%.

## Final audit counts

| split/panel | episodes | selected physics-valid | selected support-valid | >=1 support-valid sample | >=4 support-valid samples |
|---|---:|---:|---:|---:|---:|
| validation all | 208 | **208** | **147** | 194 | 181 |
| validation floor | 104 | **104** | **70** | 93 | 88 |
| validation box | 104 | **104** | **77** | 101 | 93 |
| sealed test all | 188 | **187** | **155** | 180 | 170 |
| sealed test floor | 94 | **94** | **78** | 91 | 84 |
| sealed test box | 94 | **93** | **77** | 89 | 86 |

Thus the final selected trajectory passes all support criteria in 70.67% of
validation and 82.45% of test episodes.  At least one qualifying candidate is
available in 93.27% of validation and 95.74% of test episodes.  The gap between
candidate coverage and selected validity is 47 validation episodes and 25 test
episodes, leaving clear room for ranking improvements without retraining the
generator.

The only physics-invalid test selection is row 128,
`92713f04988a4bada3b72b7db87fe058__box__impulse_0`: none of its 16 samples
predicts a persistent rest event, so it uses the zero-rest fallback.

## Effect of rescoring

| split/panel | support-valid before | support-valid after | change |
|---|---:|---:|---:|
| validation all | 136/208 | **147/208** | +11 |
| validation floor | 66/104 | **70/104** | +4 |
| validation box | 70/104 | **77/104** | +7 |
| test all | 145/188 | **155/188** | +10 |
| test floor | 72/94 | **78/94** | +6 |
| test box | 73/94 | **77/94** | +4 |

On the sealed test set, overall selected rotation changes from 63.56 to 64.49
degrees (+0.93), rest speed from 0.00542 to 0.00553, and spike improves from
7.98% to 7.45%.  Box rotation changes by +0.39 degrees and box spike is
unchanged.  These trade-offs satisfy the validation-fixed promotion thresholds.

## Limitations

Support is still measured on the compact 512-point proxy.  The dense-GLB audit
showed that this proxy can miss visible extrema, so these counts are proxy-valid,
not a guarantee of exact mesh contact.  The proper diffusion fix remains the
explicit support-face/contact-plan model documented in
`SUPPORT_AWARE_CONSENSUS_AND_DIFFUSION_FIX_V1.md`.

The sealed test split was explicitly authorized for this audit and is now used;
it must not be reused to tune the support weight or thresholds.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/C1_support_score_w0.1.json`
- `runs/realistic_box_support_diffusion_v1/C1_support_score_test.json`
- `runs/realistic_box_support_diffusion_v1/C1_support_score_test_baseline.json`
- `runs/realistic_box_support_diffusion_v1/test_audit_cache.pt`

