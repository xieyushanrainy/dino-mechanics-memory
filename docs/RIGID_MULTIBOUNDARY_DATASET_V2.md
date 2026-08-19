# Frozen rigid multi-boundary dataset v2

## Decision

`data/manifests/rigid_multiboundary_v2.json` is the frozen floor/box dataset
for the next rigid-path run. It combines paired trajectories from:

- `realistic_1k` and `realistic_1k_cube_colliders`;
- `v4_resimulation_runs_150_floor_only_packaged` and
  `v4_resimulation_runs_150_packaged`.

The manifest references payloads in place. It does not copy or modify raw data,
and it is independent of the deferred deformation bank.

## Frozen cohorts

| Split | Soft-inclusive | Pure rigid | Total |
|---|---:|---:|---:|
| Train | 99 | 99 | 198 |
| Validation | 13 | 13 | 26 |
| Sealed test | 12 | 12 | 24 |

The global stage samples the two cohorts 1:1. The linear and angular correctors
use only the pure-rigid view. Every retained UID has paired floor and box
environments and at least six clean force rollouts in each environment.
The official model configuration uses `boundary_top_k=3`, covering simultaneous
floor--wall--wall contact without adding boundary-specific parameters. The
weighted-Kabsch adapter uses minimum inward signed distance across all active
planes; a one-plane floor remains exactly backward-compatible.

The visually reviewed heavy offenders
`c100d8b9e4684e6e9be20c16c74cc257` and
`e3e4e5d289b145039a895bab2465308a` are explicitly excluded. The third reviewed
UID, which had one flagged rollout, remains eligible because that rollout is
quarantined and at least six clean paths survive in both environments.

Material categories are used only for deterministic representative sampling
and reporting. They are not model inputs. All variants of one UID remain in
one split, and the test loader remains sealed.

Validation reports five ground-truth contact panels separately:

- floor-only;
- box with no boundary contact;
- box single-plane contact;
- box two-plane edge contact;
- box three-plane corner contact.

The frozen data contain one axis-aligned box layout. These panels measure
unseen objects and force paths, not held-out wall geometry.

## Reproduction and review

The paired audits and final summary are under
`data/audits/rigid_multiboundary_v2/`. Rebuild the final manifest with
`scripts/prepare_rigid_multiboundary_dataset.py` for each source pair, followed
by `scripts/freeze_final_rigid_multiboundary_manifest.py`.

Validate the frozen contract with:

```text
PYTHONPATH=src python -m dino_mechanics_memory.cli audit \
  data/manifests/rigid_multiboundary_v2.json
python -m pytest -q
```

After reviewing the audit artifacts, the new training command is:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
nohup csh -f scripts/train_official_rigid_multiboundary.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets \
  >& runs/official_rigid_multiboundary_v2/console.log &
```

Dataset preparation does not launch this command.

The launcher runs seed 42 completely before seed 123, and executes the global,
linear-contact, and angular-contact stages in order. Each stage writes an
atomic `latest.pt` checkpoint after every epoch plus `history.json` and
`complete.json`; rerunning the same command resumes an incomplete stage and
skips completed stages. Existing checkpoints without a resumable `latest.pt`
are rejected instead of being overwritten. The dataset argument is optional
when run on the lab host (the launcher uses the canonical lab path by default).
