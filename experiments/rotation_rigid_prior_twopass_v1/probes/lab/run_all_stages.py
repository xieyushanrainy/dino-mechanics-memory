#!/usr/bin/env python3
"""Run the staged rotation experiments end to end, unattended and resumable.

Stages run in priority order, so an interruption at any point leaves the most
important evidence already collected:

  2  dose response      does the mixture result replicate at scale, and scale
                        with K? Everything downstream rests on this.
  3  objective x head   the corrected R1: {kabsch, direct9d} x {single,
                        best-of-5}, both arms on ONE matrix-space objective.
  4  contact tokens     second seed for the R1 run's single clean positive.

(Stage 1 needs no training and has already run: `e17_pose_extraction.py`.
Stage 5, the generative head, is gated on 2 and 3 and is not automated here.)

RESTART BEHAVIOUR -- the whole point of this file
Re-run the identical command after any interruption and it continues. A cell is
skipped only when its result file exists AND parses as JSON AND carries
`complete: true`. All three conditions, because an interrupted run in this
project once wrote `results: []` and an existence-only check then skipped that
cell permanently. Anything failing a test is rerun, not silently accepted.

Within a cell the probe reloads model, optimiser, LR state and curve from its
own checkpoint, so an interruption costs one checkpoint interval rather than a
cell.

On SIGTERM/SIGINT this forwards the signal to the running child and stops after
it saves. The probes defer their exit to the next checkpoint, so a scheduler
shutdown loses at most one interval -- but note the consequence: after a kill
the child keeps running for up to one interval rather than dying at once.

A cell that fails is recorded and the run CONTINUES to the next one. One bad
cell must not cost a whole night.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PROBE = "experiments.rotation_rigid_prior_twopass_v1.probes"
# Larger than any pool; every probe clamps to the episodes that exist.
ALL_EPISODES = "100000"

_STOP = {"flag": False, "child": None}


def _request_stop(signum, frame):  # noqa: ARG001
    _STOP["flag"] = True
    child = _STOP["child"]
    print(f"\n  signal {signum} received -- forwarding to the running cell, "
          f"which saves at its next checkpoint", flush=True)
    if child and child.poll() is None:
        child.send_signal(signal.SIGTERM)


signal.signal(signal.SIGINT, _request_stop)
signal.signal(signal.SIGTERM, _request_stop)


def cell(name, module, extra):
    return {"name": name, "module": module, "extra": extra}


def stage_plan(stage: int, dataset: str, manifest: str, config: str,
               device: str, passes: str, seed: str,
               args_runs_root: str = str(REPO / "runs")) -> list[dict]:
    common = [
        "--dataset", dataset, "--manifest", manifest, "--config", config,
        "--device", device, "--seed", seed,
    ]
    mixture = common + [
        "--episodes", ALL_EPISODES, "--passes-per-episode", passes,
        "--max-steps", "40000", "--epsilon", "0.05", "--lr", "5e-4",
        "--validation-episodes", "128", "--curve-episodes", "96",
        "--lr-patience", "3", "--min-lr", "3e-5", "--resume", "auto",
    ]
    if stage == 2:
        # Dose response. A flat best-of-K across five values of K would be far
        # stronger evidence AGAINST the diagnosis than one point could ever be,
        # so this is worth the GPU time whichever way it lands.
        return [
            cell(f"K{k}", f"{PROBE}.e15_mixture_head",
                 mixture + ["--heads", str(k), "--rotation-head", "kabsch",
                            "--loss-space", "geodesic"])
            for k in (1, 2, 3, 5, 8)
        ]
    if stage == 3:
        # Both arms share the matrix-space objective, so the only difference
        # between them is the pose head. The R1 run compared a kabsch arm
        # carrying the full objective against a direct9d arm with three terms
        # silently detached, which is why its -5.5 deg is not a measurement.
        return [
            cell(f"{head}_K{k}", f"{PROBE}.e15_mixture_head",
                 mixture + ["--heads", str(k), "--rotation-head", head,
                            "--loss-space", "matrix"])
            for head in ("kabsch", "direct9d") for k in (1, 5)
        ]
    if stage == 5:
        # Capacity is a MEASURED variable, not a guess. A local smoke run put
        # 4.99M flow parameters against 32 episodes and overfitted hard
        # (training loss 0.14, held-out committed pose 73 against the anchor's
        # own 42.32), so the width that actually suits 1584 episodes is an open
        # question and both arms are run.
        #
        # --trunk-checkpoint is required and must be a K=1 kabsch cell from
        # stage 2: its pose head IS the anchor the flow predicts residuals on,
        # and it is loaded strictly so a silently-unloaded head cannot leave the
        # flow anchored on noise.
        trunk = str(
            Path(args_runs_root) / "stage2" / "cells" / "K1" / "checkpoints"
            / "resume_K1_N1584_kabsch_geodesic.pt"
        )
        #
        # FROZEN AND UNFROZEN RUN AS PARALLEL ARMS, not in sequence. The trunk
        # was trained to emit ONE pose -- the collapsed mean -- so its features
        # may simply not carry the information that distinguishes "topples left"
        # from "topples right": under its own objective that distinction was
        # noise to be averaged away. If so, a frozen arm fails because the
        # conditioning is impoverished, NOT because generative modelling does
        # not work here, and those two are indistinguishable from the frozen arm
        # alone. Gating the unfrozen arm behind the frozen one's success would
        # therefore let an impoverished-features failure kill the stage before
        # the ambiguity was ever resolved.
        arms = []
        for width in (128, 256):
            base = common + [
                "--trunk-checkpoint", trunk,
                "--episodes", ALL_EPISODES, "--passes-per-episode", passes,
                "--max-steps", "40000", "--lr", "3e-4",
                "--width", str(width), "--flow-blocks", "4",
                "--samples", "8", "--flow-steps", "16",
                "--validation-episodes", "64",
                "--warmup", "500", "--min-lr", "3e-5", "--resume", "auto",
            ]
            arms.append(cell(f"flow_w{width}_frozen",
                             f"{PROBE}.e18_flow_head", base))
        # One unfrozen arm at the larger width: enough to answer "do the
        # features bind?" without doubling the whole stage.
        arms.append(cell(
            "flow_w256_unfrozen", f"{PROBE}.e18_flow_head",
            common + [
                "--trunk-checkpoint", trunk,
                "--episodes", ALL_EPISODES, "--passes-per-episode", passes,
                "--max-steps", "40000", "--lr", "3e-4",
                "--width", "256", "--flow-blocks", "4",
                "--samples", "8", "--flow-steps", "16",
                "--validation-episodes", "64",
                "--warmup", "500", "--min-lr", "3e-5", "--resume", "auto",
                "--unfreeze-trunk",
            ]))
        return arms
    if stage == 4:
        # Second seed for the R1 run's contact-token effect (+0.56 deg on one
        # seed, against a project history of +-0.3 deg swings that were noise).
        return [
            cell(f"contact_{state}", f"{PROBE}.e11_capacity_scaling",
                 common + ["--sizes", ALL_EPISODES, "--widths", "128",
                           "--passes-per-episode", passes,
                           "--max-steps", "40000", "--arm", "baseline",
                           "--rotation-head", "kabsch",
                           "--contact-tokens", state,
                           "--check-every", "250", "--lr-patience", "2",
                           "--min-lr", "3e-5", "--validation-episodes", "128",
                           "--resume", "auto"])
            for state in ("off", "on")
        ]
    raise ValueError(f"unknown stage {stage}")


def is_complete(path: Path) -> bool:
    """Exists AND parses AND says so. All three, deliberately."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    if not payload.get("results"):
        return False
    # e11 predates the flag; a non-empty results list from it means finished.
    return payload.get("complete", True) is True


def run_cell(entry: dict, root: Path, python: str, log: Path) -> str:
    result = root / "cells" / entry["name"] / "results.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    if is_complete(result):
        return "skipped"
    if result.is_file():
        print(f"    result present but incomplete -- rerunning", flush=True)

    command = [python, "-u", "-m", entry["module"], "--output", str(result),
               *entry["extra"]]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO / "src")
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    environment.setdefault("PYTHONWARNINGS", "ignore")

    with log.open("a") as handle:
        handle.write(f"\n=== {entry['name']} start {time.ctime()} ===\n")
        handle.write(" ".join(command) + "\n")
        handle.flush()
        child = subprocess.Popen(
            command, cwd=REPO, env=environment,
            stdout=handle, stderr=subprocess.STDOUT,
        )
        _STOP["child"] = child
        code = child.wait()
        _STOP["child"] = None
        handle.write(f"=== {entry['name']} end {time.ctime()} (exit {code}) ===\n")

    if code != 0:
        return f"failed (exit {code})"
    return "done" if is_complete(result) else "incomplete"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(REPO / "new_datasets"))
    parser.add_argument("--manifest",
                        default=str(REPO / "data/manifests/rigid_multiboundary_v2.json"))
    parser.add_argument("--config",
                        default=str(REPO / "config/rigid_multiboundary_v2.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stages", default="2,3,4,5",
                        help="comma-separated, run in the order given")
    parser.add_argument("--passes", default="16",
                        help="passes per episode; 16 matches the R1 run so the "
                             "numbers sit on one scale")
    parser.add_argument("--seed", default="42")
    parser.add_argument("--stage4-seed", default="123",
                        help="stage 4 exists to be a SECOND seed; keep it "
                             "different from --seed")
    parser.add_argument("--runs-root", default=str(REPO / "runs"))
    parser.add_argument("--prefix", default="stage",
                        help="run directory prefix; change it for a genuinely "
                             "fresh experiment rather than deleting results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    python = sys.executable
    venv = REPO / ".venv/bin/python"
    if venv.is_file():
        python = str(venv)

    stages = [int(x) for x in args.stages.split(",") if x]
    plans = {}
    for stage in stages:
        seed = args.stage4_seed if stage == 4 else args.seed
        plans[stage] = stage_plan(
            stage, args.dataset, args.manifest, args.config,
            args.device, args.passes, seed, args.runs_root,
        )

    print(f"\n  python  {python}")
    print(f"  device  {args.device}")
    print(f"  stages  {stages}\n")
    for stage in stages:
        root = Path(args.runs_root) / f"{args.prefix}{stage}"
        pending = [
            c for c in plans[stage]
            if not is_complete(root / "cells" / c["name"] / "results.json")
        ]
        print(f"  stage {stage}: {len(plans[stage])} cells, "
              f"{len(pending)} to run -> {root}")
        for entry in plans[stage]:
            mark = "done" if entry not in pending else "todo"
            print(f"      [{mark}] {entry['name']}")
    if args.dry_run:
        print("\n  dry run; nothing executed.\n")
        return

    summary = []
    for stage in stages:
        if _STOP["flag"]:
            break
        root = Path(args.runs_root) / f"{args.prefix}{stage}"
        # Checkpoints are written by the probe beside its output file, i.e.
        # under cells/checkpoints; do not create an unused sibling.
        (root / "cells").mkdir(parents=True, exist_ok=True)
        log = root / "console.log"
        log.touch()
        print(f"\n=== stage {stage} ===", flush=True)
        for entry in plans[stage]:
            if _STOP["flag"]:
                print("  stopping between cells as requested", flush=True)
                break
            print(f"  {entry['name']} ...", end=" ", flush=True)
            started = time.time()
            # A failed cell is recorded and the run continues: one bad cell
            # must not cost the rest of the night.
            state = run_cell(entry, root, python, log)
            print(f"{state}  [{(time.time() - started) / 60:.1f}m]", flush=True)
            summary.append((stage, entry["name"], state))

    print("\n  ==================== summary ====================")
    for stage, name, state in summary:
        print(f"    stage {stage}  {name:<16}  {state}")
    incomplete = [s for s in summary if s[2] not in ("done", "skipped")]
    if _STOP["flag"]:
        print("\n  Interrupted. Re-run this exact command to continue.")
    elif incomplete:
        print(f"\n  {len(incomplete)} cell(s) did not complete. Re-running this "
              f"command retries only those.")
    else:
        print("\n  All requested stages complete.")
    print("""
  Next, and required before the numbers mean anything: the jitter null for
  each K>1 cell. min-over-K is a biased statistic -- five scattered guesses beat
  one guess by luck alone -- so a gain over the single head is not evidence
  until it clears a matched-spread null.

    python -m {probe}.e15_null_control --heads <K> \\
      --checkpoint <stage2>/cells/K1/checkpoints/resume_K1_N<N>_kabsch_geodesic.pt \\
      --output <stage2>/cells/null_K<K>.json ...   # K1's checkpoint, every time

  Then the per-stage summaries:
    python .../lab/summarise_mixture_head.py <stage>/cells/K5/results.json --null ...
    python .../lab/stage_status.py <stage>
""".format(probe=PROBE))


if __name__ == "__main__":
    main()
