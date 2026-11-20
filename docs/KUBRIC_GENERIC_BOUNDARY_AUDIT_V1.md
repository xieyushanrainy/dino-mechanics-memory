# Kubric generic-boundary audit v1

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-12
- Verification Status: VERIFIED
- Version Label: kubric_generic_boundary_audit_v1
- Sealed Test Used: no prediction targets

## Dataset evidence

The complete local Kubric copy contains 1,000 scenes and 6,499 objects.  Scenes
contain 2--10 objects (median 7).  The HDF5 files contain no boundary, collider,
wall or floor arrays; the only defensible static boundary is the implicit
horizontal floor at `z=0` already used by the single-object loader.

Contact is audited over prediction frames 8--23.  Object contact means the
minimum sampled surface gap is at most 10% of the smaller object radius.  Floor
contact means minimum point height is at most 2% of target radius.  Sparse
surface sampling makes object contact a conservative proxy rather than exact
simulator collision truth.

| Validation target category | Count/fraction |
|---|---:|
| all eligible targets | 1,193 |
| future object contact | 43.92% |
| floor contact | 92.62% |
| floor and object contact | 40.82% |
| object contact only | 3.10% |
| floor contact only | 51.80% |
| neither | 4.27% |
| future object contact absent from observed pair | 25.48% |
| simultaneous contact with two or more neighbours | 6.12% |

Object contact occupies 11.68% of future target frames.  Across scenes, 77.5%
contain at least one future object interaction.  Validation targets contact one
neighbour in 381 cases, two in 116, three in 22, four in four, and five in one.

## Decision

Prioritise moving object colliders.  They are common, causal, and directly
available in the dataset.  Do not claim learned wall, box or corner behaviour:
the data provide none.  The representation should nevertheless admit plane
tokens so a box can be expressed as six planes and later fine-tuned when box
data exist.

The current asset split is target-based, while scenes mix assets from train,
validation and sealed-test hashes.  A target can therefore contact an object
from another split.  The first probe will expose only generic observed
kinematics and radius for neighbours—not asset IDs, DINO features or future
poses—and will report this limitation.  A definitive multi-object benchmark
needs a new scene-level split or a frozen scene/asset-component policy.

## Artifact

- `runs/kubric_generic_boundary_v1/A0_dataset_audit.json`
