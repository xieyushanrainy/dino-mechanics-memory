from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bank_builder import build_training_bank, export_deployed_tokens
from .config import V5Config
from .data import load_manifest
from .provenance import file_sha256
from .training import (
    TrainOptions,
    train_shared_global,
    train_shared_interaction,
    train_shared_memory_first,
)


def _read_config(path: str | None) -> V5Config:
    return V5Config() if path is None else V5Config.from_dict(json.loads(Path(path).read_text()))


def _options(args) -> TrainOptions:
    return TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience,
        accumulation=args.accumulation, max_batches=args.max_batches,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_plateau_factor=args.lr_plateau_factor,
        min_learning_rate=args.min_lr,
        global_com_weight=args.global_com_weight,
        global_rotation_weight=args.global_rotation_weight,
        rigid_deformation_weight=args.rigid_deformation_weight,
        oracle_deformation_gate=args.oracle_deformation_gate,
        micro_overfit_uid_file=args.micro_overfit_uid_file,
        micro_overfit_query_uid_file=args.micro_overfit_query_uid_file,
        soft_only_deformation=args.soft_only_deformation,
        hard_uid_file=args.hard_uid_file,
        hard_uid_fraction=args.hard_uid_fraction,
        film_gated_memory=args.film_gated_memory,
        counterfactual_margin=args.counterfactual_margin,
        counterfactual_weight=args.counterfactual_weight,
        soft_amplitude_weight=args.soft_amplitude_weight,
        soft_direction_weight=args.soft_direction_weight,
        soft_amplitude_end_weight=args.soft_amplitude_end_weight,
        soft_direction_end_weight=args.soft_direction_end_weight,
        soft_amplitude_floor=args.soft_amplitude_floor,
        soft_amplitude_floor_weight=args.soft_amplitude_floor_weight,
        checkpoint_min_soft_amplitude_fraction=args.checkpoint_min_soft_amplitude_fraction,
        checkpoint_min_soft_direction_cosine=args.checkpoint_min_soft_direction_cosine,
        memory_first_initial_checkpoint=args.initial_checkpoint,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="V5 Memory-first causal deformation")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init-config")
    init.add_argument("output")
    audit = sub.add_parser("audit")
    audit.add_argument("manifest")
    bank = sub.add_parser("build-bank")
    bank.add_argument("--dataset", required=True)
    bank.add_argument("--manifest", required=True)
    bank.add_argument("--output", required=True)
    bank.add_argument("--seed", type=int, default=42, choices=(42, 123, 456))
    bank.add_argument("--variant", required=True, choices=("single_0", "multi_mean"))
    bank.add_argument("--soft-only", action="store_true")
    bank.add_argument("--uids-json")
    export = sub.add_parser("export-deployed-tokens")
    export.add_argument("--bank", required=True)
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--config", required=True)

    train = sub.add_parser("train")
    train.add_argument("stage", choices=("shared-global", "shared-interaction", "shared-memory-first"))
    train.add_argument("--dataset", required=True)
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--seed", type=int, choices=(42, 123, 456), required=True)
    train.add_argument("--config")
    train.add_argument("--device", default="cpu")
    train.add_argument("--epochs", type=int, default=120)
    train.add_argument("--draws", type=int, default=40)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--patience", type=int, default=20)
    train.add_argument("--accumulation", type=int, default=4)
    train.add_argument("--max-batches", type=int)
    train.add_argument("--lr-plateau-patience", type=int)
    train.add_argument("--lr-plateau-factor", type=float, default=0.5)
    train.add_argument("--min-lr", type=float, default=1e-6)
    train.add_argument("--global-com-weight", type=float, default=1.0)
    train.add_argument("--global-rotation-weight", type=float, default=2.0)
    train.add_argument("--rigid-deformation-weight", type=float)
    train.add_argument("--oracle-deformation-gate", action="store_true")
    train.add_argument("--micro-overfit-uid-file")
    train.add_argument("--micro-overfit-query-uid-file")
    train.add_argument("--soft-only-deformation", action="store_true")
    train.add_argument("--hard-uid-file")
    train.add_argument("--hard-uid-fraction", type=float, default=0.2)
    train.add_argument("--film-gated-memory", action="store_true")
    train.add_argument("--counterfactual-margin", type=float, default=0.05)
    train.add_argument("--counterfactual-weight", type=float, default=0.2)
    train.add_argument("--soft-amplitude-weight", type=float, default=0.0)
    train.add_argument("--soft-direction-weight", type=float, default=0.0)
    train.add_argument("--soft-amplitude-end-weight", type=float)
    train.add_argument("--soft-direction-end-weight", type=float)
    train.add_argument("--soft-amplitude-floor", type=float)
    train.add_argument("--soft-amplitude-floor-weight", type=float, default=0.0)
    train.add_argument("--checkpoint-min-soft-amplitude-fraction", type=float)
    train.add_argument("--checkpoint-min-soft-direction-cosine", type=float)
    train.add_argument("--initial-checkpoint")
    train.add_argument("--global-checkpoint")
    train.add_argument("--linear-checkpoint")
    train.add_argument("--angular-checkpoint")
    train.add_argument("--interaction-checkpoint")
    train.add_argument("--bank")

    args = parser.parse_args(argv)
    if args.command == "init-config":
        Path(args.output).write_text(json.dumps(V5Config().to_dict(), indent=2) + "\n")
        return 0
    if args.command == "audit":
        manifest = load_manifest(args.manifest)
        uid_counts = {
            name: len(
                manifest["splits"][name].get("uids", [])
                if isinstance(manifest["splits"][name], dict)
                else manifest["splits"][name]
            )
            for name in ("train", "validation", "test")
        }
        print(json.dumps({
            "status": "pass",
            "canonical_manifest_content_sha256": manifest["manifest_content_sha256"],
            "physical_manifest_file_sha256": file_sha256(args.manifest),
            "uid_counts": uid_counts,
            "test_trajectories_loaded": False,
        }, indent=2))
        return 0
    if args.command == "build-bank":
        manifest = load_manifest(args.manifest)
        permitted_uids = None
        if args.uids_json:
            uid_payload = json.loads(Path(args.uids_json).read_text())
            permitted_uids = uid_payload["uids"] if isinstance(uid_payload, dict) else uid_payload
        built = build_training_bank(
            args.dataset, manifest, args.output, args.seed, args.variant,
            soft_only=args.soft_only, permitted_uids=permitted_uids,
        )
        print(json.dumps(built.manifest(), indent=2))
        return 0
    if args.command == "export-deployed-tokens":
        config = _read_config(args.config)
        print(json.dumps(export_deployed_tokens(
            args.bank, args.checkpoint, args.output,
            config.model.hidden_dim, config.model.heads,
        ), indent=2))
        return 0

    config = _read_config(args.config)
    manifest = load_manifest(args.manifest)
    if manifest["manifest_content_sha256"] != config.training.split_content_sha256:
        parser.error("config split_content_sha256 does not match the manifest")
    common = (args.dataset, manifest, args.output, args.seed)
    keyword = {"config": config, "options": _options(args), "device": args.device}
    if args.stage == "shared-global":
        score = train_shared_global(*common, **keyword)
    elif args.stage == "shared-interaction":
        if not all((args.global_checkpoint, args.linear_checkpoint, args.angular_checkpoint)):
            parser.error("shared-interaction requires global, linear and angular checkpoints")
        score = train_shared_interaction(
            *common, args.global_checkpoint, args.linear_checkpoint,
            args.angular_checkpoint, **keyword,
        )
    else:
        if not all((args.global_checkpoint, args.linear_checkpoint, args.angular_checkpoint, args.interaction_checkpoint, args.bank)):
            parser.error("shared-memory-first requires global, linear, angular and interaction checkpoints plus a bank")
        score = train_shared_memory_first(
            *common, args.global_checkpoint, args.linear_checkpoint,
            args.angular_checkpoint, args.interaction_checkpoint, args.bank,
            **keyword,
        )
    print(json.dumps({"stage": args.stage, "seed": args.seed, "best_validation": score}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
