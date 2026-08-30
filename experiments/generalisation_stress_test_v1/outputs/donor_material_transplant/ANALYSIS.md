# Donor-material transplant: statistics and analysis

## Experiment contract

Ten rigid/soft test-UID pairs were selected without inspecting intervention outcomes. For each pair, donor GLB material node graphs and image references were applied bidirectionally using generated-coordinate box projection. Geometry, physics inputs, cameras, sampled points, visibility and point/pixel correspondence remained target-specific and fixed. DINO features were regenerated from the new renders before frozen PhysTrace V4 inference.

Gate thresholds: `p_soft <= 0.630594` is confident rigid; `p_soft >= 0.819128` is soft; the interval between them is uncertain and uses the soft-safe deformation path.

## Aggregate result

- 10 bidirectional pairs / 20 target interventions
- 15 reproduction checks passed; 5 failed
- 20/20 interventions preserved correspondence exactly
- Soft geometry + rigid material: 6 soft->rigid, 1 soft->uncertain, 3 soft->soft
- Rigid geometry + soft material: 1 rigid->soft, 9 rigid->rigid
- Among reproduction-passed targets: soft geometry gives 5 soft->rigid and 2 soft->soft; rigid geometry gives 1 rigid->soft and 7 rigid->rigid

## Per-target statistics

| target | family | donor | repro | DINO distance | p_soft original -> donor | route | mean/max trajectory change / radius |
|---|---|---|---:|---:|---:|---|---:|
| `01703db2...` | rigid | `5072de46...` | pass (0.0556) | 0.2637 | 0.004352 -> 0.007296 | rigid->rigid | 0.0000 / 0.0000 |
| `2517de83...` | rigid | `761f243d...` | FAIL (0.1584) | 0.2058 | 0.000087 -> 0.009841 | rigid->rigid | 0.0000 / 0.0000 |
| `3ab23db8...` | rigid | `85979776...` | pass (0.0249) | 0.3167 | 0.100555 -> 0.976281 | rigid->soft | 0.6119 / 1.5444 |
| `4534e0b8...` | rigid | `940e2e9c...` | FAIL (0.1164) | 0.3216 | 0.013484 -> 0.011799 | rigid->rigid | 0.0000 / 0.0000 |
| `4f194363...` | rigid | `b1e50932...` | pass (0.0207) | 0.1989 | 0.000002 -> 0.000011 | rigid->rigid | 0.0000 / 0.0000 |
| `6b00b593...` | rigid | `bb7f1005...` | pass (0.0544) | 0.2548 | 0.000671 -> 0.001481 | rigid->rigid | 0.0000 / 0.0000 |
| `8a417cb6...` | rigid | `c39a2b00...` | pass (0.0566) | 0.2938 | 0.000008 -> 0.001853 | rigid->rigid | 0.0000 / 0.0000 |
| `8c60faca...` | rigid | `e311e426...` | pass (0.0378) | 0.4104 | 0.007217 -> 0.134100 | rigid->rigid | 0.0000 / 0.0000 |
| `92713f04...` | rigid | `c4723331...` | pass (0.0489) | 0.2999 | 0.000105 -> 0.000233 | rigid->rigid | 0.0000 / 0.0000 |
| `a6136aca...` | rigid | `9403a721...` | pass (0.0844) | 0.2886 | 0.030273 -> 0.110125 | rigid->rigid | 0.0000 / 0.0000 |
| `5072de46...` | soft | `01703db2...` | FAIL (0.1763) | 0.3186 | 0.971744 -> 0.709313 | soft->uncertain | 0.0003 / 0.0010 |
| `761f243d...` | soft | `2517de83...` | pass (0.0534) | 0.3980 | 0.976680 -> 0.086796 | soft->rigid | 0.0374 / 0.0846 |
| `85979776...` | soft | `3ab23db8...` | pass (0.0217) | 0.4436 | 0.990276 -> 0.876598 | soft->soft | 0.0003 / 0.0018 |
| `9403a721...` | soft | `a6136aca...` | FAIL (0.2273) | 0.6278 | 0.997996 -> 0.001112 | soft->rigid | 0.1044 / 0.2444 |
| `940e2e9c...` | soft | `4534e0b8...` | pass (0.0267) | 0.3112 | 0.993714 -> 0.345212 | soft->rigid | 0.1312 / 0.2137 |
| `b1e50932...` | soft | `4f194363...` | pass (0.0318) | 0.5066 | 0.999541 -> 0.339701 | soft->rigid | 0.0570 / 0.1328 |
| `bb7f1005...` | soft | `6b00b593...` | pass (0.0336) | 0.3651 | 0.996545 -> 0.096413 | soft->rigid | 0.0746 / 0.1587 |
| `c39a2b00...` | soft | `8a417cb6...` | FAIL (0.1005) | 0.4805 | 0.998670 -> 0.960015 | soft->soft | 0.0001 / 0.0002 |
| `c4723331...` | soft | `92713f04...` | pass (0.0782) | 0.3960 | 0.999033 -> 0.246463 | soft->rigid | 0.0394 / 0.0711 |
| `e311e426...` | soft | `8c60faca...` | pass (0.0304) | 0.4147 | 0.995259 -> 0.994009 | soft->soft | 0.0000 / 0.0000 |

## Interpretation

The intervention is strongly asymmetric. Rigid-donor appearance frequently overrides soft geometry, while soft-donor appearance rarely overrides rigid geometry. This is evidence that the DINO-only gate is appearance-sensitive but still retains strong geometry, silhouette and shading cues.

Per-point DINO changes do not guarantee trajectory changes. The gate collapses point descriptors to masked mean and standard deviation. If a target remains confidently rigid, V4 explicitly sets deformation to zero, so retrieval changes cannot alter the delivered trajectory. If a target remains soft, routed COM, the deterministic multi-bounce envelope and the physical interaction query constrain the memory reader; different retrieval can therefore produce only a small change.

The clearest trusted opposite-direction crossover is rigid `3ab23db8...` with soft donor `85979776...`: `p_soft` 0.100555 -> 0.976281 and mean/max trajectory change 0.6119/1.5444 radii. Five reproduction-passed soft targets cross to confident rigid under rigid-donor appearance.

## Validity limits

Five targets fail the original-render reproduction threshold and must not be used as trusted quantitative evidence: `2517de83...`, `4534e0b8...`, `5072de46...`, `9403a721...`, and `c39a2b00...`. The transfer preserves donor material graphs and images but uses generated-coordinate box projection because unrelated meshes do not share UV correspondence. DINOv2 encodes shape and context as well as texture, so this is an appearance intervention rather than a pure physical-material measurement.

`statistics.json` is the machine-readable source for every value in this report.
