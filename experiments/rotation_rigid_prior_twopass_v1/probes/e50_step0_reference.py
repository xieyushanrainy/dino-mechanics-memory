"""E50: the step-0 reference both training arms start from.

The turn ratio is new to `mixture_metrics`, so the A/B curve had no origin for
it: a ratio of 0.641 at step 500 says nothing without the trunk's own. This
scores the arm-A trunk on the EXACT 64 validation episodes the curve uses --
e15's `subset` striding is replicated verbatim rather than re-derived, because a
different 64 episodes would make the comparison meaningless.

Measured: error 40.08 deg, turn ratio 0.554. The ratio independently corroborates
E39, which measured 0.541 over all frames by a different route, so the new metric
is reading what it is meant to read.

ONE CAVEAT on the error. This runs on CPU; the training arms validate on MPS, and
the two differ by a few tenths of a degree on the kabsch path. Use this number to
anchor the TURN RATIO and the rough error level, and compare arm against arm --
both measured on MPS -- for anything finer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, targets_and_stages
from dino_mechanics_memory.training import seed_all
from experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head import (
    build, to_device, mixture_metrics,
)

device = torch.device("cpu")
config = V5Config.from_dict(json.loads(Path("experiments/rotation_rigid_prior_twopass_v1/config.json").read_text()))
pool = dataset("new_datasets", load_manifest("data/manifests/rigid_multiboundary_v3.json"),
               "validation", families=("rigid",), seed=42)

def subset(p, count):                 # verbatim from e15's main()
    total = len(p)
    if count >= total:
        return [p[i] for i in range(total)]
    stride = total / count
    return [p[int(i * stride)] for i in range(count)]

batches, targets = [], []
for sample in subset(pool, 64):
    b = to_device(sample, device)
    batches.append(b)
    targets.append(targets_and_stages(b)[0])
print(f"  validation held at {len(batches)} episodes", flush=True)

seed_all(42)
model = build(config, device, 1, config.model.blocks, "kabsch")
model.load_state_dict(torch.load("runs/plan_v3/seed_armA.pt", map_location=device,
                                 weights_only=False)["model"], strict=True)
committed, best, spread, profile, turn = mixture_metrics(model, batches, targets)
out = {"validation_error_degrees": committed, "validation_min_error_degrees": best,
       "turn_ratio": turn, "episodes": len(batches), "step": 24750}
print(f"\n  STEP-0 REFERENCE (arm-A trunk, 64 validation episodes)")
print(f"    error      {committed:.2f} deg")
print(f"    turn ratio {turn:.3f}")
Path("runs/plan_v3/step0_reference.json").write_text(json.dumps(out, indent=2))
print(f"\n  wrote runs/plan_v3/step0_reference.json")
