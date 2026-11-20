# G7 — point-cloud-only moving-object interactions

## Experiment

G7 repeats the selected G5 architecture while disabling all moving-object proxy
tokens.  The analytic boundary set contains only the floor plane.  Every moving
neighbour is represented exclusively by its observed point cloud, grouped by
object and pooled with the hierarchical point/object set encoder.  This directly
tests the required multi-object input contract and removes a duplicate path.

Training plateaued at step 500.  Four full validation runs used seeds 7, 99,
1042 and 2026 with the same deployable 16-sample selector.

## Four-seed mean result

| Metric | shared floor | G7 point-cloud-only | change |
|---|---:|---:|---:|
| selected COM RMSE | 1.34882 | 1.33340 | -1.14% |
| contact selected COM RMSE | 1.26926 | 1.25931 | -0.78% |
| no-contact selected COM RMSE | 1.41113 | 1.39144 | -1.40% |
| multi-neighbour selected COM RMSE | 1.33929 | 1.32550 | -1.03% |
| best-of-16 COM RMSE | 0.69545 | 0.68070 | -2.12% |
| contact-frame COM RMSE | 0.83514 | 0.82837 | -0.81% |
| selected rotation | 77.554 deg | 77.650 deg | +0.097 deg |
| multi-neighbour interaction rotation | 50.363 deg | 50.131 deg | -0.232 deg |
| spike rate | 5.60% | 5.39% | -0.21 points |
| floor floating | 2.196% | 2.283% | +0.087 points |
| normalized rest speed | 0.002215 | 0.002391 | +0.000176 |
| consensus approved episodes | 33.50 | 38.25 | +4.75 |

G7 and G5 differ by less than 0.01% on the principal COM metrics.  G7 is
preferred because it removes the redundant sphere-summary route and therefore
establishes that the interaction gain survives when moving objects are supplied
only as point clouds.

## Selection

Selected checkpoint:
`runs/kubric_generic_boundary_v1/G7_full_best.pt`

Required cache:
`runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt`

The checkpoint records `disable_object_proxies=true`; evaluation and inference
must retain only analytic static-boundary tokens and use scene point clouds for
moving objects.
