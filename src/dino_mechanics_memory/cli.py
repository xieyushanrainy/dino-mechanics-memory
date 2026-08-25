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
    train_deformation_stage1,
    train_material_routed_deformation,
    train_shared_global,
)


def _read_config(path: str | None) -> V5Config:
    return V5Config() if path is None else V5Config.from_dict(json.loads(Path(path).read_text()))


def _options(
    args, deformation_stage1: bool = False, causal_envelope: bool = False,
    causal_directional: bool = False, causal_directional_v2: bool = False,
    causal_directional_v3: bool = False, phase_aware_gt_guidance: bool = False,
    phase_aligned_gt_scalar: bool = False,
    top_no_down: bool = False,
    causal_multi_bounce: bool = False,
    multi_bounce_gt_incremental: bool = False,
) -> TrainOptions:
    return TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience,
        accumulation=args.accumulation, max_batches=args.max_batches,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_plateau_factor=args.lr_plateau_factor,
        min_learning_rate=args.min_lr,
        global_com_weight=args.global_com_weight,
        global_rotation_weight=args.global_rotation_weight,
        soft_amplitude_weight=(0.5 if deformation_stage1 else 0.0),
        soft_direction_weight=(0.5 if deformation_stage1 else 0.0),
        checkpoint_min_soft_amplitude_fraction=(
            0.4 if deformation_stage1 else None
        ),
        checkpoint_min_soft_direction_cosine=(
            0.35 if deformation_stage1 else None
        ),
        causal_envelope_peak_fraction=(0.05 if causal_envelope else None),
        causal_envelope_temporal_weight=(0.1 if causal_directional else 0.05),
        causal_envelope_spatial_weight=(
            0.01 if causal_directional_v3
            else 0.03 if causal_directional_v2
            else 0.1 if causal_directional else 0.01
        ),
        causal_directional_mvp=causal_directional,
        causal_directional_mvp_v2=causal_directional_v2,
        causal_directional_mvp_v3=causal_directional_v3,
        phase_aware_gt_guidance_weight=(0.1 if phase_aware_gt_guidance else 0.0),
        phase_aligned_gt_scalar_weight=(0.1 if phase_aligned_gt_scalar else 0.0),
        top_no_down_tolerance=(0.03 if top_no_down else None),
        causal_multi_bounce=causal_multi_bounce,
        multi_bounce_gt_incremental_weight=(
            0.1 if multi_bounce_gt_incremental else 0.0
        ),
    )


def _material_options(args) -> TrainOptions:
    return _options(
        args,
        deformation_stage1=args.stage == "material-routed-deformation",
        causal_envelope=args.stage in {
            "material-routed-deformation-mvp",
            "material-routed-deformation-directional-mvp",
            "material-routed-deformation-directional-mvp-v2",
            "material-routed-deformation-directional-mvp-v3",
            "material-routed-deformation-directional-mvp-v3-gt-guided",
            "material-routed-deformation-directional-mvp-v3-1-gt-scalar",
            "material-routed-deformation-directional-mvp-v3-2-top-no-down",
            "material-routed-deformation-directional-mvp-v4-multibounce",
            "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
        },
        causal_directional=args.stage in {
            "material-routed-deformation-directional-mvp",
            "material-routed-deformation-directional-mvp-v2",
            "material-routed-deformation-directional-mvp-v3",
            "material-routed-deformation-directional-mvp-v3-gt-guided",
            "material-routed-deformation-directional-mvp-v3-1-gt-scalar",
            "material-routed-deformation-directional-mvp-v3-2-top-no-down",
            "material-routed-deformation-directional-mvp-v4-multibounce",
            "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
        },
        causal_directional_v2=args.stage in {
            "material-routed-deformation-directional-mvp-v2",
            "material-routed-deformation-directional-mvp-v3",
            "material-routed-deformation-directional-mvp-v3-gt-guided",
            "material-routed-deformation-directional-mvp-v3-1-gt-scalar",
            "material-routed-deformation-directional-mvp-v3-2-top-no-down",
            "material-routed-deformation-directional-mvp-v4-multibounce",
            "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
        },
        causal_directional_v3=args.stage in {
            "material-routed-deformation-directional-mvp-v3",
            "material-routed-deformation-directional-mvp-v3-gt-guided",
        },
        phase_aware_gt_guidance=(
            args.stage == "material-routed-deformation-directional-mvp-v3-gt-guided"
        ),
        phase_aligned_gt_scalar=(
            args.stage in {
                "material-routed-deformation-directional-mvp-v3-1-gt-scalar",
                "material-routed-deformation-directional-mvp-v3-2-top-no-down",
            }
        ),
        top_no_down=(
            args.stage in {
                "material-routed-deformation-directional-mvp-v3-2-top-no-down",
                "material-routed-deformation-directional-mvp-v4-multibounce",
                "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
            }
        ),
        causal_multi_bounce=args.stage in {
            "material-routed-deformation-directional-mvp-v4-multibounce",
            "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
        },
        multi_bounce_gt_incremental=(
            args.stage == "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental"
        ),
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
    bank.add_argument("--uids-json")
    export = sub.add_parser("export-deployed-tokens")
    export.add_argument("--bank", required=True)
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--config", required=True)

    train = sub.add_parser("train")
    train.add_argument(
        "stage", choices=(
            "shared-global", "deformation-stage1", "material-routed-deformation",
            "material-routed-deformation-mvp",
            "material-routed-deformation-directional-mvp",
            "material-routed-deformation-directional-mvp-v2",
            "material-routed-deformation-directional-mvp-v3",
            "material-routed-deformation-directional-mvp-v3-gt-guided",
            "material-routed-deformation-directional-mvp-v3-1-gt-scalar",
            "material-routed-deformation-directional-mvp-v3-2-top-no-down",
            "material-routed-deformation-directional-mvp-v4-multibounce",
            "material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental",
        ),
    )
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
    train.add_argument("--global-checkpoint")
    train.add_argument("--linear-checkpoint")
    train.add_argument("--angular-checkpoint")
    train.add_argument("--interaction-checkpoint")
    train.add_argument("--bank")
    train.add_argument("--rigid-checkpoint")
    train.add_argument("--gate-checkpoint")
    train.add_argument("--gate-metrics")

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
            args.dataset, manifest, args.output, args.seed,
            permitted_uids=permitted_uids,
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
    if args.stage == "shared-global":
        keyword = {
            "config": config, "options": _options(args), "device": args.device,
        }
        score = train_shared_global(*common, **keyword)
    elif args.stage == "deformation-stage1":
        required = {
            "--global-checkpoint": args.global_checkpoint,
            "--linear-checkpoint": args.linear_checkpoint,
            "--angular-checkpoint": args.angular_checkpoint,
            "--interaction-checkpoint": args.interaction_checkpoint,
            "--bank": args.bank,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error(
                "deformation-stage1 requires " + ", ".join(missing)
            )
        score = train_deformation_stage1(
            *common,
            args.global_checkpoint,
            args.linear_checkpoint,
            args.angular_checkpoint,
            args.interaction_checkpoint,
            args.bank,
            config=config,
            options=_options(args, deformation_stage1=True),
            device=args.device,
        )
    else:
        required = {
            "--global-checkpoint": args.global_checkpoint,
            "--rigid-checkpoint": args.rigid_checkpoint,
            "--gate-checkpoint": args.gate_checkpoint,
            "--gate-metrics": args.gate_metrics,
            "--bank": args.bank,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error(
                "material-routed-deformation requires " + ", ".join(missing)
            )
        routing = json.loads(Path(args.gate_metrics).read_text())["routing"]
        score = train_material_routed_deformation(
            *common, args.global_checkpoint, args.rigid_checkpoint,
            args.gate_checkpoint, routing["rigid_threshold"],
            routing["soft_threshold"], args.bank,
            config=config,
            options=_material_options(args),
            device=args.device,
        )
    print(json.dumps({"stage": args.stage, "seed": args.seed, "best_validation": score}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
