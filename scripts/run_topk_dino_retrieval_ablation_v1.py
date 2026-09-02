"""Driver for the top-k and DINO retrieval ablation (see docs handover).

Part A trains initialization-matched top-1 and top-3 arms from fresh seed-42
weights. Part B evaluates the unchanged selected top-3 checkpoint under four
deterministic retrieval interventions. Nothing here opens the sealed test split
and nothing here writes outside the ablation output directory.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest
from dino_mechanics_memory.provenance import file_sha256
from dino_mechanics_memory.topk_dino_ablation import (
    ABLATION_NAME,
    BUDGETS,
    DEFAULT_BUDGET,
    INTERVENTIONS,
    SELECTED_STAGE,
    SelectedInputs,
    arm_config,
    build_stage,
    evaluate_condition,
    load_bank,
    load_stage_weights,
    paired_uid_comparison,
    run_fixed_checkpoint_interventions,
    train_arm,
    validation_loader,
    _truncated,
)
from dino_mechanics_memory.training import leave_one_uid_out_selector


ARMS = (1, 3)


def atomic_json(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")
    temporary.replace(path)


def evaluate_arm(
    root, arm: dict, inputs: SelectedInputs, seed: int, device: str,
    max_batches: int | None,
) -> dict:
    """Validation metrics for one trained arm under its own retrieval rule."""
    checkpoint = Path(arm["output"]) / "best.pt"
    digest = file_sha256(checkpoint)
    cached = Path(arm["output"]) / "evaluation.json"
    if cached.exists() and max_batches is None:
        previous = json.loads(cached.read_text())
        if previous.get("checkpoint_sha256") == digest:
            return previous
    manifest = load_manifest(inputs.manifest)
    base = V5Config.from_dict(json.loads(Path(inputs.config).read_text()))
    config = arm_config(base, arm["retrieval_top_k"])
    bank = load_bank(inputs, root, manifest, config, seed)
    loader = validation_loader(root, manifest, seed)
    if max_batches is not None:
        loader = _truncated(loader, max_batches)
    stage, routed_path, interaction, memory, _ = build_stage(config, inputs, device)
    state = load_stage_weights(stage, checkpoint, (SELECTED_STAGE,), device)
    result = evaluate_condition(
        stage, routed_path, interaction, memory, bank, config, loader,
        leave_one_uid_out_selector(bank, config), device,
    )
    result.update({
        "arm": arm["arm"],
        "retrieval_top_k": arm["retrieval_top_k"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "checkpoint_recorded_validation": float(state.get("validation", float("nan"))),
        "sealed_test_used": False,
    })
    if max_batches is None:
        atomic_json(result, cached)
    return result


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def results_markdown(summary: dict) -> str:
    comparison = summary["training_comparison"]
    arms = comparison["arms"]
    paired = comparison["paired_objective"]
    budget = comparison["budget"]
    schedule = comparison["budget_options"]
    budget_draws = schedule["epochs"] * schedule["draws_per_epoch"]
    full = BUDGETS["full"]
    full_draws = full.epochs * full.draws_per_epoch
    conditions = summary["dino_attribution"]["conditions"]
    metrics = (
        ("objective", "selected validation objective"),
        ("causal_envelope", "envelope loss"),
        ("envelope_correlation", "envelope correlation"),
        ("peak_deformation_fraction", "peak deformation / radius"),
        ("peak_timing_error_frames", "peak timing error (frames)"),
        ("compression_direction", "compression term"),
        ("restoration_direction", "restoration term"),
        ("contact_energy_share_shortfall", "contact-energy shortfall"),
        ("contact_energy_fraction", "contact-energy fraction"),
        ("top_no_down", "top-region term"),
        ("temporal_smoothness", "temporal term"),
        ("spatial_smoothness", "spatial term"),
    )
    lines = [
        f"# {ABLATION_NAME}",
        "",
        "## What was run",
        "",
        "A. Two initialization-matched seed-42 arms trained from fresh weights,",
        "   differing only in the number of retrieved sources (top-1 vs top-3).",
        "B. The unchanged selected top-3 checkpoint evaluated under four",
        "   deterministic retrieval interventions, each retaining three sources.",
        "",
        "Both parts use only the pure-soft validation cohort. The sealed test",
        f"split was not opened (`sealed_test_used: {json.dumps(summary['sealed_test_used'])}`).",
        "",
        "## A. Matched training comparison",
        "",
        f"Budget `{budget}`, shared by both arms: {schedule['draws_per_epoch']} "
        f"draws/epoch over at most {_plural(schedule['epochs'], 'epoch')} "
        f"({budget_draws:,} draws per arm), early stopping after "
        f"{_plural(schedule['patience'], 'non-improving selection')}.",
        "",
        "UID-balanced validation metrics: each UID's rollouts are averaged",
        "first, then averaged across UIDs.",
        "",
        "| Metric | top-1 | top-3 |",
        "| --- | ---: | ---: |",
    ]
    for key, label in metrics:
        row = [f"| {label} "]
        for arm in arms:
            row.append(f"| {arm['evaluation']['metrics'][key]:.6g} ")
        lines.append("".join(row) + "|")
    lines.append(
        "| best validation objective (training loop, rollout mean) "
        + "".join(f"| {arm['best_validation_objective']:.6g} " for arm in arms)
        + "|"
    )
    lines += [
        "",
        f"Initialization matched: `{summary['training_comparison']['initialization_matched']}`",
        f"(interaction and memory weight hashes are identical before optimization).",
        "",
        f"Per-UID paired difference (top-1 minus top-3) over "
        f"{paired['uids']} validation UIDs: mean `{paired['mean_difference']:.6g}`, "
        f"median `{paired['median_difference']:.6g}`; "
        f"{paired['uids_favouring_left']} UIDs favour top-1, "
        f"{paired['uids_favouring_right']} favour top-3, "
        f"{paired['uids_tied']} tied.",
        "",
        "## B. Fixed-checkpoint DINO attribution",
        "",
        "UID-balanced metrics on the unchanged selected top-3 checkpoint.",
        "",
        "| Condition | objective | envelope | correlation | RMS change vs nearest (m) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in INTERVENTIONS:
        condition = conditions[mode]
        change = condition.get("rms_change_vs_baseline_m")
        change_text = "reference" if change is None else f"{change:.6g}"
        lines.append(
            f"| {mode} | {condition['metrics']['objective']:.6g} "
            f"| {condition['metrics']['causal_envelope']:.6g} "
            f"| {condition['metrics']['envelope_correlation']:.6g} "
            f"| {change_text} |"
        )
    lines += [
        "",
        "Every condition supplied exactly three sources and changed no model",
        "weight. Retrieved UIDs per query and per-UID metrics are in",
        "`per_uid_results.json` and `summary.json`.",
        "",
        "## What these comparisons do and do not establish",
        "",
        "They establish, for this single seed-42 training run and this",
        "validation cohort only:",
        "",
        "- the validation objective a top-1 arm reaches relative to a top-3 arm",
        "  trained from identical initial weights, data order and schedule;",
        "- how far the selected checkpoint's predicted canonical deformation",
        "  moves when its three retrieved sources are replaced by deterministic",
        "  random, farthest or mismatched-query sources.",
        "",
        "They do not establish:",
        "",
        "- a seed-robust conclusion: one seed per arm cannot separate a",
        "  retrieval effect from initialization and sampling noise;",
        "- held-out generalisation: the sealed test split was not used, so no",
        "  claim about test performance follows;",
        "- that retrieval is or is not causally necessary at training time. Part",
        "  B intervenes only at evaluation on a model trained with nearest-DINO",
        "  retrieval, so a small change there is consistent both with retrieval",
        "  being unused and with the reader having learned to be robust to the",
        "  particular sources it sees;",
        "- anything about the selected checkpoint's ranking. This is an",
        "  attribution test, not a checkpoint-selection procedure, and the",
        "  selected seed-42 epoch-77 checkpoint and its bank are unmodified.",
    ]
    if budget != "full":
        lines += [
            f"- a converged comparison: the `{budget}` budget trains each arm on "
            f"at most {budget_draws:,} draws against the production",
            f"  recipe's {full_draws:,}. It answers whether top-1 and top-3 differ",
            "  under an equal reduced budget, not whether a gap survives training",
            "  to convergence. Re-run with `--budget full` to test that.",
        ]
    lines += [
        "",
        "## Protected inputs",
        "",
        "| Artifact | SHA-256 |",
        "| --- | --- |",
    ]
    for name, digest in summary["protected_input_sha256"].items():
        lines.append(f"| `{name}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=ABLATION_NAME)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default=f"runs/{ABLATION_NAME}")
    parser.add_argument("--seed", type=int, default=42, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--budget", choices=sorted(BUDGETS), default=DEFAULT_BUDGET,
        help="training budget shared by both arms (default: %(default)s)",
    )
    # Schedule flags default to None so the chosen budget supplies them and an
    # explicitly passed flag still wins.
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--lr-plateau-patience", type=int)
    parser.add_argument("--lr-plateau-factor", type=float)
    parser.add_argument("--min-lr", type=float)
    parser.add_argument(
        "--max-batches", type=int,
        help="CPU smoke testing only: cap batches per epoch and per evaluation",
    )
    args = parser.parse_args(argv)

    inputs = SelectedInputs()
    missing = [
        path for path in inputs.paths().values() if not Path(path).is_file()
    ]
    if missing:
        raise SystemExit(f"required inputs missing: {missing}")
    before = inputs.hashes()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    selected_directory = Path(inputs.selected_checkpoint).parent.resolve()
    if output.resolve() == selected_directory or selected_directory in output.resolve().parents:
        raise SystemExit("the ablation must not write into the selected run directory")
    atomic_json({
        "experiment": ABLATION_NAME,
        "inputs": inputs.paths(),
        "protected_input_sha256": before,
        "sealed_test_used": False,
    }, output / "inputs.json")

    overrides = {
        "epochs": args.epochs, "draws_per_epoch": args.draws,
        "learning_rate": args.lr, "patience": args.patience,
        "accumulation": args.accumulation,
        "lr_plateau_patience": args.lr_plateau_patience,
        "lr_plateau_factor": args.lr_plateau_factor,
        "min_learning_rate": args.min_lr,
    }
    # One options object for both arms: the budget is never a confound.
    options = replace(
        BUDGETS[args.budget], max_batches=args.max_batches,
        **{key: value for key, value in overrides.items() if value is not None},
    )

    arms = []
    for k in ARMS:
        arm_output = output / "arms" / args.budget / f"top{k}"
        print(f"[{ABLATION_NAME}] training arm top{k} -> {arm_output}", flush=True)
        arm = train_arm(
            args.dataset, arm_output, k, args.seed, inputs, options, args.device,
        )
        atomic_json(arm["config"], arm_output / "config.json")
        atomic_json(arm, arm_output / "arm.json")
        arms.append(arm)

    matched = len({
        json.dumps(arm["initial_parameter_sha256"], sort_keys=True) for arm in arms
    }) == 1
    if not matched and all(arm["initial_parameter_sha256"] for arm in arms):
        raise SystemExit("the two arms did not start from identical weights")

    for arm in arms:
        print(f"[{ABLATION_NAME}] evaluating arm {arm['arm']}", flush=True)
        arm["evaluation"] = evaluate_arm(
            args.dataset, arm, inputs, args.seed, args.device, args.max_batches,
        )

    by_k = {arm["retrieval_top_k"]: arm for arm in arms}
    paired = paired_uid_comparison(
        by_k[1]["evaluation"], by_k[3]["evaluation"], "objective",
    )

    print(f"[{ABLATION_NAME}] fixed-checkpoint DINO interventions", flush=True)
    attribution = run_fixed_checkpoint_interventions(
        args.dataset, inputs, args.seed, args.device, args.max_batches,
    )

    after = inputs.hashes()
    if before != after:
        raise SystemExit("a protected upstream artifact changed during the run")

    summary = {
        "experiment": ABLATION_NAME,
        "seed": args.seed,
        "device": args.device,
        "budget": args.budget,
        "dataset_root": str(args.dataset),
        "smoke_max_batches": args.max_batches,
        "training_comparison": {
            "procedure": "matched_fresh_initialization_top1_vs_top3",
            "budget": args.budget,
            "budget_options": dict(options.__dict__),
            "initialization_matched": bool(matched),
            "initialization_parameter_sha256": {
                arm["arm"]: arm["initial_parameter_sha256"] for arm in arms
            },
            "arms": [
                {
                    key: arm[key] for key in (
                        "arm", "retrieval_top_k", "seed", "output",
                        "best_validation_objective", "initialization_policy",
                        "retrieval_policy", "bank_content_sha256",
                        "config", "options",
                    )
                } | {"evaluation": {
                    key: value for key, value in arm["evaluation"].items()
                    if key != "per_uid_metrics"
                }}
                for arm in arms
            ],
            "paired_objective": {
                key: value for key, value in paired.items()
                if key != "per_uid_difference"
            },
        },
        "dino_attribution": {
            key: value for key, value in attribution.items()
            if key != "conditions"
        } | {"conditions": {
            mode: {
                key: value for key, value in condition.items()
                if key != "per_uid_metrics"
            }
            for mode, condition in attribution["conditions"].items()
        }},
        "protected_input_sha256": after,
        "sealed_test_used": False,
    }
    atomic_json(summary, output / "summary.json")
    atomic_json({
        "experiment": ABLATION_NAME,
        "arms": {
            arm["arm"]: arm["evaluation"]["per_uid_metrics"] for arm in arms
        },
        "paired_objective_top1_minus_top3": paired["per_uid_difference"],
        "interventions": {
            mode: condition["per_uid_metrics"]
            for mode, condition in attribution["conditions"].items()
        },
        "retrieved_uids": {
            mode: condition["retrieved_uids"]
            for mode, condition in attribution["conditions"].items()
        },
        "sealed_test_used": False,
    }, output / "per_uid_results.json")
    (output / "RESULTS.md").write_text(results_markdown(summary))
    atomic_json({
        "experiment": ABLATION_NAME,
        "status": "complete",
        "seed": args.seed,
        "budget": args.budget,
        "arms": {arm["arm"]: arm["best_validation_objective"] for arm in arms},
        "interventions": list(INTERVENTIONS),
        "sealed_test_used": False,
    }, output / "complete.json")
    print(json.dumps({
        "experiment": ABLATION_NAME,
        "budget": args.budget,
        "arms": {arm["arm"]: arm["best_validation_objective"] for arm in arms},
        "initialization_matched": bool(matched),
        "intervention_objectives": {
            mode: condition["metrics"]["objective"]
            for mode, condition in attribution["conditions"].items()
        },
        "sealed_test_used": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
