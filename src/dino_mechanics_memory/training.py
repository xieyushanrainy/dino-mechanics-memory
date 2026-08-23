from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Sampler, Subset

from .physical_losses import compute_v42_global_losses
from .trajectory_dataset import UIDBalancedSampler

from .config import V5Config
from .contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
)
from .data import dataset, interaction_labels, model_inputs, targets_and_stages
from .losses import (
    deformation_amplitude_direction_loss,
    event_normalized_deformation_mse, event_stabilized_deformation_mse,
    interaction_auxiliary_loss,
)
from .memory import V5MemoryBank, V5MemoryFirstModule
from .model import V5InteractionEncoder, V5SharedPhysicalModel, centered_reference
from .provenance import file_sha256
from .rigid_path import SelectedRigidPath, UnifiedSelectedRigidPath
from .staging import assert_unchanged, freeze, module_sha256, snapshot
from .unified_contact_corrector import (
    UnifiedSE3ContactCorrector, UnifiedSE3ContactCorrectorV2,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def atomic_save(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json_save(value: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


@dataclass(frozen=True)
class TrainOptions:
    epochs: int = 120
    draws_per_epoch: int = 40
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 20
    accumulation: int = 4
    max_batches: int | None = None
    lr_plateau_patience: int | None = None
    lr_plateau_factor: float = 0.5
    min_learning_rate: float = 1e-6
    global_com_weight: float = 1.0
    global_rotation_weight: float = 2.0
    # None preserves the historical aggregate deformation loss.  A numeric
    # value enables the pure-soft + lambda * pure-rigid experiment.
    rigid_deformation_weight: float | None = None
    # Research control: cohort label chooses exact zero for rigid queries;
    # only pure-soft queries train/read the deformation memory.
    oracle_deformation_gate: bool = False
    # Diagnostic only: same four rollout-zero soft objects for train and
    # validation, with forced self retrieval.
    micro_overfit_uid_file: str | None = None
    # Optional diagnostic restriction: keep the four-object memory bank but
    # optimize/evaluate only these query UIDs.  This isolates cross-object
    # interference without changing the bank or retrieval contract.
    micro_overfit_query_uid_file: str | None = None
    # Full-dataset diagnostic: train and evaluate deformation only on the
    # pure-soft cohort while retaining normal leave-one-UID-out retrieval.
    soft_only_deformation: bool = False
    # Training-only hard-quartile sampling mixture.
    hard_uid_file: str | None = None
    hard_uid_fraction: float = 0.2
    # MVP architecture ablation: source-specific FiLM candidates and gating.
    film_gated_memory: bool = False
    # Top-three prediction must outperform bottom-three DINO counterfactual.
    counterfactual_margin: float = 0.05
    counterfactual_weight: float = 0.2
    # Pure-soft anti-collapse auxiliaries; rigid oracle branch bypasses them.
    soft_amplitude_weight: float = 0.0
    soft_direction_weight: float = 0.0
    # Optional linear end weights used by a curriculum stage. None keeps the
    # corresponding weight constant for backward compatibility.
    soft_amplitude_end_weight: float | None = None
    soft_direction_end_weight: float | None = None
    # Refinement-only hinge: penalize predicted amplitude fractions below this
    # floor without asking amplitudes above the floor to grow further.
    soft_amplitude_floor: float | None = None
    soft_amplitude_floor_weight: float = 0.0
    # Constrained checkpoint selection: feasible epochs minimize the soft
    # vector loss; before feasibility, normalized constraint shortfall wins.
    checkpoint_min_soft_amplitude_fraction: float | None = None
    checkpoint_min_soft_direction_cosine: float | None = None
    # Research-only initialization for a new memory-first curriculum stage.
    memory_first_initial_checkpoint: str | None = None


class HardQuartileUIDSampler(Sampler[int]):
    """Deterministic UID-uniform base plus a modest hard-UID mixture."""

    def __init__(self, source, draws: int, seed: int, hard_uids: list[str], hard_fraction: float):
        if draws < 1:
            raise ValueError("draws per epoch must be positive")
        if not 0 <= hard_fraction < 1:
            raise ValueError("hard UID fraction must lie in [0, 1)")
        if not hard_uids or len(set(hard_uids)) != len(hard_uids):
            raise ValueError("hard UID list must be non-empty and unique")
        unknown = sorted(set(hard_uids) - set(source.uids))
        if unknown:
            raise ValueError(f"hard UIDs are outside the training dataset: {unknown}")
        self.source, self.draws, self.seed = source, draws, seed
        self.hard_uids, self.hard_fraction = sorted(hard_uids), float(hard_fraction)
        self.epoch = 0

    def __len__(self):
        return self.draws

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @staticmethod
    def _balanced_order(uids: list[str], count: int, generator: torch.Generator) -> list[str]:
        result: list[str] = []
        while len(result) < count:
            order = torch.randperm(len(uids), generator=generator).tolist()
            result.extend(uids[index] for index in order)
        return result[:count]

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        hard_draws = round(self.draws * self.hard_fraction)
        base = self._balanced_order(
            list(self.source.uids), self.draws - hard_draws, generator,
        )
        hard = self._balanced_order(self.hard_uids, hard_draws, generator)
        labels = base + hard
        shuffled = torch.randperm(len(labels), generator=generator).tolist()
        occurrences: dict[str, int] = {}
        for position in shuffled:
            uid = labels[position]
            occurrence = occurrences.get(uid, 0)
            occurrences[uid] = occurrence + 1
            episodes = self.source.by_uid[uid]
            episode_generator = torch.Generator().manual_seed(
                self.seed + 1_000_003 * self.epoch + 97 * occurrence
                + sum(uid.encode())
            )
            yield episodes[int(torch.randint(
                len(episodes), (), generator=episode_generator,
            ))]


class CohortUIDBalancedSampler(Sampler[int]):
    """Deterministic equal-cohort, uniform-within-cohort sampler."""

    def __init__(self, source, draws: int, seed: int):
        if draws < 1:
            raise ValueError("draws per epoch must be positive")
        self.source, self.draws, self.seed, self.epoch = source, draws, seed, 0
        self.by_family: dict[str, list[str]] = {}
        for uid in source.uids:
            family = source.rows[source.by_uid[uid][0]]["family"]
            self.by_family.setdefault(family, []).append(uid)
        if len(self.by_family) < 2:
            raise ValueError("cohort-balanced sampler requires multiple families")

    def __len__(self):
        return self.draws

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        families = sorted(self.by_family)
        counts = {
            family: sum(index % len(families) == family_index for index in range(self.draws))
            for family_index, family in enumerate(families)
        }
        orders = {
            family: HardQuartileUIDSampler._balanced_order(
                self.by_family[family], counts[family], generator,
            )
            for family in families
        }
        positions = {family: 0 for family in families}
        occurrences: dict[str, int] = {}
        for draw in range(self.draws):
            family = families[draw % len(families)]
            uid = orders[family][positions[family]]
            positions[family] += 1
            occurrence = occurrences.get(uid, 0)
            occurrences[uid] = occurrence + 1
            episodes = self.source.by_uid[uid]
            episode_generator = torch.Generator().manual_seed(
                self.seed + 1_000_003 * self.epoch + 97 * occurrence
                + sum(uid.encode())
            )
            yield episodes[int(torch.randint(
                len(episodes), (), generator=episode_generator,
            ))]


def loaders(root, manifest, seed, families, options: TrainOptions):
    train = dataset(root, manifest, "train", families=families, seed=seed)
    validation = dataset(root, manifest, "validation", families=families, seed=seed)
    if options.oracle_deformation_gate:
        sampler = CohortUIDBalancedSampler(
            train, options.draws_per_epoch, seed,
        )
    elif options.hard_uid_file:
        payload = json.loads(Path(options.hard_uid_file).read_text())
        hard_uids = payload["uids"] if isinstance(payload, dict) else payload
        sampler = HardQuartileUIDSampler(
            train, options.draws_per_epoch, seed, hard_uids,
            options.hard_uid_fraction,
        )
    else:
        sampler = UIDBalancedSampler(
            train, options.draws_per_epoch, seed,
            family_balanced=manifest.get("name") not in {"dmm_external_force_v1", "dmm_deformation_pure_cohorts_v1_candidate"},
        )
    return (
        DataLoader(train, batch_size=1, sampler=sampler, num_workers=0),
        DataLoader(validation, batch_size=1, shuffle=False, num_workers=0),
    )


class _FixedRepeatSampler(Sampler[int]):
    def __init__(self, indices: list[int], draws: int, seed: int):
        self.indices, self.draws, self.seed, self.epoch = indices, draws, seed, 0

    def __len__(self):
        return self.draws

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        order: list[int] = []
        while len(order) < self.draws:
            permutation = torch.randperm(len(self.indices), generator=generator).tolist()
            order.extend(self.indices[index] for index in permutation)
        yield from order[:self.draws]


def micro_overfit_loaders(
    root, manifest, seed, uids: list[str], options: TrainOptions,
    query_uids: list[str] | None = None,
):
    if len(uids) != 4 or len(set(uids)) != 4:
        raise ValueError("micro-overfit experiment requires exactly four unique UIDs")
    selected_uids = uids if query_uids is None else query_uids
    if not selected_uids or len(set(selected_uids)) != len(selected_uids):
        raise ValueError("micro-overfit query UIDs must be non-empty and unique")
    unknown = sorted(set(selected_uids) - set(uids))
    if unknown:
        raise ValueError(f"micro-overfit query UIDs are not in the four-object bank: {unknown}")
    source = dataset(root, manifest, "train", families=("soft_body",), seed=seed)
    indices = []
    for uid in selected_uids:
        if uid not in source.by_uid:
            raise ValueError(f"micro-overfit UID is not a pure-soft training object: {uid}")
        rollout_zero = [
            index for index in source.by_uid[uid]
            if source.rows[index]["rollout"] == 0
        ]
        if len(rollout_zero) != 1:
            raise ValueError(f"micro-overfit UID must have exactly one rollout zero: {uid}")
        indices.append(rollout_zero[0])
    return (
        DataLoader(
            source, batch_size=1,
            sampler=_FixedRepeatSampler(indices, options.draws_per_epoch, seed),
            num_workers=0,
        ),
        DataLoader(
            Subset(source, indices), batch_size=1, shuffle=False, num_workers=0,
        ),
    )


def _optimizer(module: nn.Module, options: TrainOptions):
    if hasattr(module, "optimizer_parameter_groups"):
        groups = module.optimizer_parameter_groups(options.learning_rate)
        return torch.optim.AdamW(groups, weight_decay=options.weight_decay)
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("stage has no trainable parameters")
    return torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=options.weight_decay)


def deformation_cohort_scale(
    family: str, rigid_weight: float | None, training: bool,
) -> float:
    """Return a balanced training scale or exact validation-objective scale."""
    if rigid_weight is None:
        return 1.0
    if rigid_weight < 0:
        raise ValueError("rigid deformation weight must be non-negative")
    if family not in {"soft_body", "rigid"}:
        raise ValueError(f"unsupported deformation cohort: {family}")
    cohort_weight = rigid_weight if family == "rigid" else 1.0
    return (
        2.0 * cohort_weight / (1.0 + rigid_weight)
        if training else 2.0 * cohort_weight
    )


def oracle_deformation_scale(family: str) -> float:
    """Balanced oracle objective: soft regression, exact-zero rigid bypass."""
    if family == "soft_body":
        return 2.0
    if family == "rigid":
        return 0.0
    raise ValueError(f"unsupported deformation cohort: {family}")


def _run_batches(module, loader, device, step, optimizer=None, accumulation=4, max_batches=None):
    training = optimizer is not None
    module.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    total = 0.0
    count = 0
    metric_totals: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for raw in loader:
            batch = move(raw, device)
            result = step(batch)
            loss, metrics = result if isinstance(result, tuple) else (result, {})
            if training:
                (loss / accumulation).backward()
                if (count + 1) % accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach().cpu())
            for name, value in metrics.items():
                metric_totals[name] = metric_totals.get(name, 0.0) + float(value.detach().cpu())
                metric_counts[name] = metric_counts.get(name, 0) + 1
            count += 1
            if max_batches is not None and count >= max_batches:
                break
    if training and count % accumulation:
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total / max(count, 1), {
        name: value / metric_counts[name]
        for name, value in metric_totals.items()
    }


def _checkpoint_selection_key(
    validation_score: float, validation_metrics: dict[str, float],
    options: TrainOptions,
) -> tuple[float, float, float]:
    amplitude_min = options.checkpoint_min_soft_amplitude_fraction
    cosine_min = options.checkpoint_min_soft_direction_cosine
    if amplitude_min is None and cosine_min is None:
        return (0.0, float(validation_score), float(validation_score))
    amplitude = float(validation_metrics.get("soft_amplitude_fraction", -math.inf))
    cosine = float(validation_metrics.get("soft_direction_cosine", -math.inf))
    amplitude_shortfall = (
        max(0.0, amplitude_min - amplitude) / max(amplitude_min, 1e-8)
        if amplitude_min is not None else 0.0
    )
    cosine_shortfall = (
        max(0.0, cosine_min - cosine) / max(abs(cosine_min), 1e-8)
        if cosine_min is not None else 0.0
    )
    feasible = amplitude_shortfall == 0 and cosine_shortfall == 0
    vector = float(validation_metrics.get("soft_body_deformation", validation_score))
    return (
        0.0 if feasible else 1.0,
        vector if feasible else amplitude_shortfall + cosine_shortfall,
        float(validation_score),
    )


def _scheduled_weight(start: float, end: float | None, epoch: int, epochs: int) -> float:
    if end is None or epochs <= 1:
        return float(start)
    progress = (max(1, min(epoch, epochs)) - 1) / (epochs - 1)
    return float(start + progress * (end - start))


def _fit(stage: str, module: nn.Module, train_loader, validation_loader, device, step, output: Path, seed: int, config: V5Config, options: TrainOptions, protected=(), metadata=None, include_initial_checkpoint: bool = False):
    run_started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    optimizer = _optimizer(module, options)
    scheduler = None
    if options.lr_plateau_patience is not None:
        if options.lr_plateau_patience < 1:
            raise ValueError("LR plateau patience must be positive")
        if not 0 < options.lr_plateau_factor < 1:
            raise ValueError("LR plateau factor must lie in (0, 1)")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=options.lr_plateau_factor,
            patience=options.lr_plateau_patience,
            min_lr=options.min_learning_rate,
        )
    protected_hashes = snapshot(protected)
    best = float("inf")
    best_selection_key = (math.inf, math.inf, math.inf)
    bad_epochs = 0
    history = []
    start_epoch = 1
    latest_path = output / "latest.pt"
    if latest_path.exists():
        resume = torch.load(latest_path, map_location=device, weights_only=False)
        if resume.get("contract") != "v5_resumable_stage_v1":
            raise ValueError(f"unsupported resume checkpoint in {latest_path}")
        if resume.get("stage") != stage or resume.get("seed") != seed:
            raise ValueError("resume checkpoint stage/seed does not match this run")
        if resume.get("architecture_contract") != getattr(module, "contract_version", None):
            raise ValueError("resume checkpoint architecture does not match this stage")
        if resume.get("config") != config.to_dict():
            raise ValueError("resume checkpoint config does not match this run")
        resume_options = dict(resume.get("options", {}))
        resume_options.setdefault("rigid_deformation_weight", None)
        resume_options.setdefault("oracle_deformation_gate", False)
        resume_options.setdefault("micro_overfit_uid_file", None)
        resume_options.setdefault("micro_overfit_query_uid_file", None)
        resume_options.setdefault("soft_only_deformation", False)
        resume_options.setdefault("hard_uid_file", None)
        resume_options.setdefault("hard_uid_fraction", 0.2)
        resume_options.setdefault("film_gated_memory", False)
        resume_options.setdefault("counterfactual_margin", 0.05)
        resume_options.setdefault("counterfactual_weight", 0.2)
        resume_options.setdefault("soft_amplitude_weight", 0.0)
        resume_options.setdefault("soft_direction_weight", 0.0)
        resume_options.setdefault("soft_amplitude_end_weight", None)
        resume_options.setdefault("soft_direction_end_weight", None)
        resume_options.setdefault("soft_amplitude_floor", None)
        resume_options.setdefault("soft_amplitude_floor_weight", 0.0)
        resume_options.setdefault("checkpoint_min_soft_amplitude_fraction", None)
        resume_options.setdefault("checkpoint_min_soft_direction_cosine", None)
        resume_options.setdefault("memory_first_initial_checkpoint", None)
        if resume_options != options.__dict__:
            raise ValueError("resume checkpoint options do not match this run")
        if resume.get("protected", {}) != protected_hashes:
            raise ValueError("resume checkpoint protected-stage hashes do not match")
        if resume.get("metadata", {}) != dict(metadata or {}):
            raise ValueError("resume checkpoint metadata does not match this run")
        module.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        _optimizer_to_device(optimizer, device)
        if scheduler is not None and resume.get("scheduler") is not None:
            scheduler.load_state_dict(resume["scheduler"])
        best = float(resume["best"])
        best_selection_key = tuple(resume.get(
            "best_selection_key", (0.0, best, best),
        ))
        bad_epochs = int(resume["bad_epochs"])
        history = list(resume.get("history", []))
        start_epoch = int(resume["epoch"]) + 1
        if history:
            run_started -= float(history[-1].get("elapsed_seconds", 0.0))
        if resume.get("status") == "complete" or start_epoch > options.epochs:
            atomic_json_save({"stage": stage, "seed": seed, "best_validation": best}, output / "complete.json")
            return best
        print(f"[{stage} seed={seed}] resuming after epoch {start_epoch - 1}", flush=True)
    elif include_initial_checkpoint:
        validation_score, validation_metrics = _run_batches(
            module, validation_loader, device, step, None,
            options.accumulation, options.max_batches,
        )
        best = validation_score
        best_selection_key = _checkpoint_selection_key(
            validation_score, validation_metrics, options,
        )
        history.append({
            "epoch": 0, "train": None, "validation": validation_score,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_metrics": {}, "validation_metrics": validation_metrics,
            "epoch_seconds": 0.0, "elapsed_seconds": time.monotonic() - run_started,
            "checkpoint_selection": {
                "key": list(best_selection_key), "constraints_feasible": best_selection_key[0] == 0,
                "minimum_soft_amplitude_fraction": options.checkpoint_min_soft_amplitude_fraction,
                "minimum_soft_direction_cosine": options.checkpoint_min_soft_direction_cosine,
            },
        })
        atomic_save({
            "contract": "v5_random_initialization_stage_v1",
            "architecture_contract": getattr(module, "contract_version", None),
            "stage": stage, "seed": seed, "epoch": 0,
            "model": module.state_dict(), "validation": validation_score,
            "checkpoint_selection_key": list(best_selection_key),
            "checkpoint_constraints_feasible": best_selection_key[0] == 0,
            "config": config.to_dict(), "options": options.__dict__,
            "validation_metrics": validation_metrics,
            "protected": protected_hashes, "metadata": dict(metadata or {}),
        }, output / "best.pt")
        print(
            f"[{stage} seed={seed}] epoch=0 baseline validation={validation_score:.6f}",
            flush=True,
        )
    for epoch in range(start_epoch, options.epochs + 1):
        module.training_epoch = epoch
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch - 1)
        epoch_started = time.monotonic()
        train_score, train_metrics = _run_batches(module, train_loader, device, step, optimizer, options.accumulation, options.max_batches)
        validation_score, validation_metrics = _run_batches(module, validation_loader, device, step, None, options.accumulation, options.max_batches)
        assert_unchanged(protected, protected_hashes)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "train": train_score,
            "validation": validation_score, "learning_rate": learning_rate,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "epoch_seconds": time.monotonic() - epoch_started,
            "elapsed_seconds": time.monotonic() - run_started,
        })
        uid_losses = {
            name.removeprefix("uid_").removesuffix("_deformation"): value
            for name, value in validation_metrics.items()
            if name.startswith("uid_") and name.endswith("_deformation")
        }
        if uid_losses:
            ordered = sorted(uid_losses.values())
            p90_index = min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)
            worst_uid = max(uid_losses, key=uid_losses.get)
            history[-1]["validation_uid_summary"] = {
                "count": len(ordered),
                "mean": sum(ordered) / len(ordered),
                "median": float(np.median(ordered)),
                "p90": ordered[p90_index],
                "worst": uid_losses[worst_uid],
                "worst_uid": worst_uid,
            }
        print(
            f"[{stage} seed={seed}] epoch={epoch}/{options.epochs} "
            f"train={train_score:.6f} validation={validation_score:.6f} "
            f"lr={learning_rate:.3g} "
            f"epoch_seconds={history[-1]['epoch_seconds']:.1f} "
            f"elapsed_hours={history[-1]['elapsed_seconds'] / 3600:.2f}",
            flush=True,
        )
        selection_key = _checkpoint_selection_key(
            validation_score, validation_metrics, options,
        )
        history[-1]["checkpoint_selection"] = {
            "key": list(selection_key),
            "constraints_feasible": selection_key[0] == 0,
            "minimum_soft_amplitude_fraction": options.checkpoint_min_soft_amplitude_fraction,
            "minimum_soft_direction_cosine": options.checkpoint_min_soft_direction_cosine,
        }
        if selection_key < best_selection_key:
            best = validation_score
            best_selection_key = selection_key
            bad_epochs = 0
            atomic_save({
                "contract": "v5_random_initialization_stage_v1",
                "architecture_contract": getattr(module, "contract_version", None),
                "stage": stage,
                "seed": seed,
                "model": module.state_dict(),
                "validation": validation_score,
                "checkpoint_selection_key": list(selection_key),
                "checkpoint_constraints_feasible": selection_key[0] == 0,
                "config": config.to_dict(),
                "options": options.__dict__,
                "validation_metrics": validation_metrics,
                "validation_uid_summary": history[-1].get("validation_uid_summary"),
                "protected": protected_hashes,
                "metadata": dict(metadata or {}),
            }, output / "best.pt")
        else:
            bad_epochs += 1
        if scheduler is not None:
            scheduler.step(validation_score)
        atomic_save({
            "contract": "v5_resumable_stage_v1",
            "architecture_contract": getattr(module, "contract_version", None),
            "stage": stage, "seed": seed, "epoch": epoch,
            "model": module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best": best, "bad_epochs": bad_epochs, "history": history,
            "best_selection_key": list(best_selection_key),
            "config": config.to_dict(), "options": options.__dict__,
            "protected": protected_hashes, "metadata": dict(metadata or {}),
            "status": "running",
        }, latest_path)
        atomic_json_save(history, output / "history.json")
        if bad_epochs >= options.patience:
            break
    atomic_save({
        "contract": "v5_resumable_stage_v1",
        "architecture_contract": getattr(module, "contract_version", None),
        "stage": stage, "seed": seed, "epoch": history[-1]["epoch"] if history else 0,
        "model": module.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best": best, "bad_epochs": bad_epochs, "history": history,
        "best_selection_key": list(best_selection_key),
        "config": config.to_dict(), "options": options.__dict__,
        "protected": protected_hashes, "metadata": dict(metadata or {}),
        "status": "complete",
    }, latest_path)
    atomic_json_save(history, output / "history.json")
    atomic_json_save({"stage": stage, "seed": seed, "best_validation": best}, output / "complete.json")
    return best


def build_shared_modules(config: V5Config, device="cpu"):
    config.validate()
    values = config.model
    return (
        V5SharedPhysicalModel(
            values.hidden_dim, values.frames, values.dropout,
            values.blocks, values.heads, values.boundary_message_dim,
            values.boundary_top_k,
        ).to(device),
        V5InteractionEncoder(
            values.interaction_dim, values.blocks, values.dropout,
            physical_dim=values.hidden_dim,
        ).to(device),
    )


def build_interaction_module(config: V5Config, device="cpu"):
    config.validate()
    values = config.model
    return V5InteractionEncoder(
        values.interaction_dim, values.blocks, values.dropout,
        physical_dim=values.hidden_dim,
    ).to(device)


class SharedMemoryFirstStage(nn.Module):
    """The retained V5 deformation stage: no pre-memory deformation base."""

    contract_version = "v5_corrected_rigid_memory_first_stage_v1"

    def __init__(self, rigid_path, interaction, memory):
        super().__init__()
        self.rigid_path = rigid_path
        self.interaction = interaction
        self.memory = memory

    def train(self, mode: bool = True):
        super().train(mode)
        self.rigid_path.eval()
        return self


class OracleGatedMemoryFirstStage(SharedMemoryFirstStage):
    """Research-only exact cohort gate around a soft-only memory decoder."""

    contract_version = "v5_oracle_gated_soft_only_memory_first_stage_v1"


class MicroOverfitMemoryFirstStage(SharedMemoryFirstStage):
    """Four-object rollout-zero memorization diagnostic with self retrieval."""

    contract_version = "v5_micro_overfit4_self_retrieval_memory_first_stage_v1"


class FiLMGatedMemoryFirstStage(SharedMemoryFirstStage):
    """MVP source-specific FiLM candidates with learned neighbour gating."""

    contract_version = "v5_film_gated_counterfactual_memory_first_stage_v1"


def load_v5_stage(module: nn.Module, path: str | Path, expected_stage: str, device="cpu") -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("contract") != "v5_random_initialization_stage_v1" or state.get("stage") != expected_stage:
        raise ValueError(f"expected a V5 {expected_stage} checkpoint")
    required_contract = getattr(module, "contract_version", None)
    if required_contract is not None and state.get("architecture_contract") != required_contract:
        raise ValueError(
            f"incompatible {expected_stage} architecture: expected {required_contract}; "
            "the simplified V5 checkpoint must not be reused"
        )
    module.load_state_dict(state["model"], strict=True)
    return state


def load_selected_rigid_path(
    config: V5Config,
    global_checkpoint: str | Path,
    linear_checkpoint: str | Path,
    angular_checkpoint: str | Path,
    device="cpu",
) -> tuple[SelectedRigidPath, dict[str, dict]]:
    """Load and verify the frozen official global -> linear -> angular stack."""
    device = torch.device(device)
    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(
        physical, global_checkpoint, "shared_global", device,
    )
    linear = GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    linear_state = load_v5_stage(
        linear, linear_checkpoint, "contact_corrector", device,
    )
    angular = GaussianAngularContactCorrector(config.model.hidden_dim).to(device)
    angular_state = load_v5_stage(
        angular, angular_checkpoint, "angular_contact_corrector", device,
    )

    validate_selected_rigid_states(
        physical, linear, global_state, linear_state, angular_state,
    )

    path = SelectedRigidPath(physical, linear, angular).to(device)
    freeze(path)
    return path, {
        "global": global_state,
        "linear": linear_state,
        "angular": angular_state,
    }


def load_unified_selected_rigid_path(
    config: V5Config,
    global_checkpoint: str | Path,
    unified_checkpoint: str | Path,
    device="cpu",
) -> tuple[UnifiedSelectedRigidPath, dict[str, dict]]:
    """Load and verify the replacement global -> unified SE(3) rigid path."""
    device = torch.device(device)
    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(
        physical, global_checkpoint, "shared_global", device,
    )
    corrector = UnifiedSE3ContactCorrector(
        config.model.hidden_dim,
        boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    unified_state = load_v5_stage(
        corrector, unified_checkpoint, "unified_se3_contact_corrector", device,
    )
    if int(global_state.get("seed", -1)) != int(unified_state.get("seed", -2)):
        raise ValueError("global and unified checkpoints must use one matching seed")
    physical_hash = module_sha256(physical)
    if unified_state.get("protected", {}).get("shared_physical") != physical_hash:
        raise ValueError("unified checkpoint does not protect the selected global checkpoint")
    path = UnifiedSelectedRigidPath(physical, corrector).to(device)
    freeze(path)
    return path, {"global": global_state, "unified": unified_state}


def load_unified_v2_selected_rigid_path(
    config: V5Config,
    global_checkpoint: str | Path,
    unified_checkpoint: str | Path,
    device="cpu",
) -> tuple[UnifiedSelectedRigidPath, dict[str, dict]]:
    """Load and verify the v2 replacement rigid path."""
    device = torch.device(device)
    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(physical, global_checkpoint, "shared_global", device)
    corrector = UnifiedSE3ContactCorrectorV2(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    unified_state = load_v5_stage(
        corrector, unified_checkpoint, "unified_se3_contact_corrector_v2", device,
    )
    if int(global_state.get("seed", -1)) != int(unified_state.get("seed", -2)):
        raise ValueError("global and unified v2 checkpoints must use one matching seed")
    physical_hash = module_sha256(physical)
    if unified_state.get("protected", {}).get("shared_physical") != physical_hash:
        raise ValueError("unified v2 checkpoint does not protect the selected global checkpoint")
    path = UnifiedSelectedRigidPath(physical, corrector).to(device)
    freeze(path)
    return path, {"global": global_state, "unified": unified_state}


def validate_selected_rigid_states(
    physical: nn.Module,
    linear: nn.Module,
    global_state: dict,
    linear_state: dict,
    angular_state: dict,
) -> None:
    """Validate matching seeds and the corrector chain's recorded hashes."""
    seeds = {
        int(global_state.get("seed", -1)),
        int(linear_state.get("seed", -2)),
        int(angular_state.get("seed", -3)),
    }
    if len(seeds) != 1:
        raise ValueError("global, linear and angular checkpoints must use one matching seed")

    physical_hash = module_sha256(physical)
    linear_hash = module_sha256(linear)
    if linear_state.get("protected", {}).get("shared_physical") != physical_hash:
        raise ValueError("linear checkpoint does not protect the selected global checkpoint")
    angular_protected = angular_state.get("protected", {})
    if angular_protected.get("shared_physical") != physical_hash:
        raise ValueError("angular checkpoint does not protect the selected global checkpoint")
    if angular_protected.get("linear_corrector") != linear_hash:
        raise ValueError("angular checkpoint does not protect the selected linear checkpoint")


def train_shared_global(root, manifest, output, seed, config=V5Config(), options=TrainOptions(), device="cpu"):
    """Jointly update one trunk from both COM and rotation objectives."""
    seed_all(seed)
    device = torch.device(device)
    train_loader, validation_loader = loaders(
        root, manifest, seed, ("rigid", "soft_body"), options,
    )
    physical, _ = build_shared_modules(config, device)

    def step(batch):
        targets, _ = targets_and_stages(batch)
        output_value = physical(**model_inputs(batch))
        return compute_v42_global_losses(
            output_value, batch, targets,
            com_weight=options.global_com_weight,
            rotation_weight=options.global_rotation_weight,
        ).total

    return _fit(
        "shared_global", physical, train_loader, validation_loader, device,
        step, Path(output), seed, config, options,
    )


def train_shared_interaction(root, manifest, output, seed, global_checkpoint, linear_checkpoint, angular_checkpoint, config=V5Config(), options=TrainOptions(), device="cpu"):
    seed_all(seed)
    device = torch.device(device)
    families = (
        ("rigid", "soft_body")
        if manifest.get("name") in {"dmm_external_force_v1", "dmm_deformation_pure_cohorts_v1_candidate"}
        else ("soft_body",)
    )
    train_loader, validation_loader = loaders(root, manifest, seed, families, options)
    rigid_path, rigid_states = load_selected_rigid_path(
        config, global_checkpoint, linear_checkpoint, angular_checkpoint, device,
    )
    interaction = build_interaction_module(config, device)

    def step(batch):
        targets, stages = targets_and_stages(batch)
        with torch.no_grad():
            rigid_output = rigid_path(**model_inputs(batch))
            contact, event_time, event_valid = interaction_labels(batch, targets, stages)
        result = interaction(
            rigid_output.reference_shape, rigid_output.position,
            batch["input_mask"], batch["floor_z"],
            rigid_output.physical_hidden,
            batch.get("boundary_point"), batch.get("boundary_normal"),
            batch.get("boundary_mask"),
        )
        return interaction_auxiliary_loss(
            result.contact_logits, result.event_time, contact, event_time,
            batch["input_mask"], event_valid,
        ).total

    return _fit(
        "shared_interaction", interaction, train_loader, validation_loader,
        device, step, Path(output), seed, config, options,
        (("selected_rigid_path", rigid_path),),
        {
            "rigid_path_policy": "frozen_global_linear_angular_v1",
            "rigid_path_seed": rigid_states["global"]["seed"],
            "rotation_policy": "corrected_contact_gated_so3",
        },
    )


def train_shared_memory_first(root, manifest, output, seed, global_checkpoint, linear_checkpoint, angular_checkpoint, interaction_checkpoint, bank_path, config=V5Config(), options=TrainOptions(), device="cpu"):
    """Train mandatory compact memory as the complete deformation predictor."""
    if not config.memory.enabled:
        raise ValueError("memory-first training requires memory.enabled=true")
    if options.rigid_deformation_weight is not None and options.rigid_deformation_weight < 0:
        raise ValueError("rigid deformation weight must be non-negative")
    if options.oracle_deformation_gate and options.rigid_deformation_weight is not None:
        raise ValueError("oracle deformation gate must not be combined with a rigid deformation weight")
    if options.micro_overfit_uid_file and (
        options.oracle_deformation_gate or options.rigid_deformation_weight is not None
    ):
        raise ValueError("micro-overfit mode cannot be combined with cohort weighting or the oracle gate")
    if options.soft_only_deformation and (
        options.micro_overfit_uid_file or options.oracle_deformation_gate
        or options.rigid_deformation_weight is not None
    ):
        raise ValueError("soft-only deformation mode cannot be combined with other cohort controls")
    if options.hard_uid_file and not options.soft_only_deformation:
        raise ValueError("hard UID sampling requires soft-only deformation mode")
    if not 0 <= options.hard_uid_fraction < 1:
        raise ValueError("hard UID fraction must lie in [0, 1)")
    if options.film_gated_memory and not options.soft_only_deformation:
        raise ValueError("FiLM-gated memory MVP requires soft-only deformation mode")
    if options.counterfactual_margin < 0 or options.counterfactual_weight < 0:
        raise ValueError("counterfactual margin and weight must be non-negative")
    if options.soft_amplitude_weight < 0 or options.soft_direction_weight < 0:
        raise ValueError("soft amplitude and direction weights must be non-negative")
    for value in (options.soft_amplitude_end_weight, options.soft_direction_end_weight):
        if value is not None and value < 0:
            raise ValueError("soft auxiliary end weights must be non-negative")
    if options.soft_amplitude_floor is not None and not 0 <= options.soft_amplitude_floor <= 1:
        raise ValueError("soft amplitude floor must lie in [0, 1]")
    if options.soft_amplitude_floor_weight < 0:
        raise ValueError("soft amplitude floor weight must be non-negative")
    for value in (
        options.checkpoint_min_soft_amplitude_fraction,
        options.checkpoint_min_soft_direction_cosine,
    ):
        if value is not None and not -1 <= value <= 1:
            raise ValueError("checkpoint shape constraints must lie in [-1, 1]")
    if (
        options.soft_amplitude_weight or options.soft_direction_weight
    ) and not options.oracle_deformation_gate:
        raise ValueError("soft anti-collapse losses require the exact rigid oracle gate")
    seed_all(seed)
    device = torch.device(device)
    external_force = manifest.get("name") in {"dmm_external_force_v1", "dmm_deformation_pure_cohorts_v1_candidate"}
    micro_uids = None
    micro_query_uids = None
    if options.micro_overfit_uid_file:
        payload = json.loads(Path(options.micro_overfit_uid_file).read_text())
        micro_uids = payload["uids"] if isinstance(payload, dict) else payload
        if options.micro_overfit_query_uid_file:
            query_payload = json.loads(Path(options.micro_overfit_query_uid_file).read_text())
            micro_query_uids = (
                query_payload["uids"] if isinstance(query_payload, dict) else query_payload
            )
        train_loader, validation_loader = micro_overfit_loaders(
            root, manifest, seed, micro_uids, options, micro_query_uids,
        )
    elif options.micro_overfit_query_uid_file:
        raise ValueError("micro-overfit query restriction requires a micro-overfit bank UID file")
    else:
        families = (
            ("soft_body",) if options.soft_only_deformation else
            ("rigid", "soft_body") if external_force else ("soft_body",)
        )
        train_loader, validation_loader = loaders(
            root, manifest, seed, families, options,
        )
    rigid_path, rigid_states = load_selected_rigid_path(
        config, global_checkpoint, linear_checkpoint, angular_checkpoint, device,
    )
    interaction = build_interaction_module(config, device)
    interaction_state = load_v5_stage(
        interaction, interaction_checkpoint, "shared_interaction", device,
    )
    expected_rigid_hash = module_sha256(rigid_path)
    if interaction_state.get("protected", {}).get("selected_rigid_path") != expected_rigid_hash:
        raise ValueError(
            "interaction checkpoint does not protect the selected corrected rigid path"
        )
    bank_families = (
        ("soft_body",)
        if (options.oracle_deformation_gate or options.soft_only_deformation or micro_uids)
        else ("rigid", "soft_body")
    )
    bank_source = dataset(root, manifest, "train", families=bank_families, seed=seed)
    bank = V5MemoryBank.load(
        bank_path, micro_uids if micro_uids is not None else bank_source.uids,
    )
    if len(bank.permitted_uids) != config.memory.permitted_uids:
        raise ValueError(
            "memory bank UID count does not match config.memory.permitted_uids"
        )
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
        reader_variant="film_gated" if options.film_gated_memory else "attention",
    ).to(device)
    stage_class = (
        MicroOverfitMemoryFirstStage if micro_uids is not None else
        OracleGatedMemoryFirstStage if options.oracle_deformation_gate else
        FiLMGatedMemoryFirstStage if options.film_gated_memory else
        SharedMemoryFirstStage
    )
    stage = stage_class(rigid_path, interaction, memory).to(device)
    initialization_metadata = None
    if options.memory_first_initial_checkpoint:
        initial_path = Path(options.memory_first_initial_checkpoint)
        initial = torch.load(initial_path, map_location=device, weights_only=False)
        if initial.get("stage") != "shared_memory_first":
            raise ValueError("initial checkpoint is not a shared memory-first stage")
        if initial.get("config") != config.to_dict():
            raise ValueError("initial memory-first checkpoint config does not match")
        if initial.get("metadata", {}).get("bank_content_sha256") != bank.content_sha256:
            raise ValueError("initial memory-first checkpoint uses a different bank")
        if initial.get("protected", {}).get("selected_rigid_path") != module_sha256(rigid_path):
            raise ValueError("initial checkpoint does not protect the selected rigid path")
        if initial.get("architecture_contract") != stage.contract_version:
            raise ValueError("initial memory-first architecture does not match")
        stage.load_state_dict(initial["model"], strict=True)
        initialization_metadata = {
            "path": str(initial_path),
            "sha256": file_sha256(initial_path),
            "source_architecture_contract": initial.get("architecture_contract"),
            "transfer_policy": "strict_full_memory_first_state",
        }

    def step(batch):
        targets, stages = targets_and_stages(batch)
        family = batch["family"][0]
        loss_function = (
            event_stabilized_deformation_mse
            if external_force else event_normalized_deformation_mse
        )
        if options.oracle_deformation_gate and family == "rigid":
            predicted = torch.zeros_like(targets.displacement)
            primary = loss_function(
                predicted, targets.displacement, batch["target_mask"],
                targets.valid_rotation, stages.labels[:, 1:], targets.radius,
            )
            # The oracle branch is exactly zero and bypasses interaction,
            # retrieval, source encoding, and the deformation reader.
            exact_zero = next(stage.memory.parameters()).sum() * 0.0
            return exact_zero, {
                "deformation_unweighted": primary,
                "rigid_deformation": primary,
                "oracle_gate_output": primary.new_zeros(()),
            }
        with torch.no_grad():
            rigid_output = rigid_path(**model_inputs(batch))
            shape = rigid_output.reference_shape
            radius = rigid_output.radius
            contact, event_time, event_valid = interaction_labels(
                batch, targets, stages,
            )
            selected = (
                [[uid, uid, uid] for uid in batch["uid"]]
                if micro_uids is not None else
                [bank.retrieve_uids(
                    uid, batch["dino"][index],
                    batch["dino_valid"][index] & batch["input_mask"][index],
                    "train" if uid in bank.permitted_uids else "validation",
                ) for index, uid in enumerate(batch["uid"])]
            )
            counterfactual = (
                [bank.retrieve_farthest_uids(
                    uid, batch["dino"][index],
                    batch["dino_valid"][index] & batch["input_mask"][index],
                    "train" if uid in bank.permitted_uids else "validation",
                ) for index, uid in enumerate(batch["uid"])]
                if options.film_gated_memory else None
            )
        interaction_output = interaction(
            shape, rigid_output.position, batch["input_mask"], batch["floor_z"],
            rigid_output.physical_hidden,
            batch.get("boundary_point"), batch.get("boundary_normal"),
            batch.get("boundary_mask"),
        )
        q = (shape / radius[:, None, None])[:, None].expand(
            -1, config.model.frames, -1, -1,
        )
        query = torch.cat((q, interaction_output.latent), -1)
        predicted = memory(
            query, interaction_output.event_time, batch["input_mask"],
            radius, bank, selected,
        )
        primary = loss_function(
            predicted, targets.displacement, batch["target_mask"],
            targets.valid_rotation, stages.labels[:, 1:], targets.radius,
        )
        metrics = {
            "deformation_unweighted": primary,
            f"{family}_deformation": primary,
        }
        shape_auxiliary = None
        if family == "soft_body" and (
            options.soft_amplitude_weight or options.soft_direction_weight
            or options.soft_amplitude_end_weight or options.soft_direction_end_weight
            or options.soft_amplitude_floor is not None
            or options.checkpoint_min_soft_amplitude_fraction is not None
            or options.checkpoint_min_soft_direction_cosine is not None
        ):
            shape_auxiliary = deformation_amplitude_direction_loss(
                predicted, targets.displacement, batch["target_mask"],
                targets.valid_rotation, stages.labels[:, 1:], targets.radius,
            )
            metrics.update({
                "soft_amplitude_loss": shape_auxiliary.amplitude,
                "soft_direction_loss": shape_auxiliary.direction,
                "soft_amplitude_fraction": shape_auxiliary.amplitude_fraction,
                "soft_direction_cosine": shape_auxiliary.cosine,
            })
        counterfactual_rank = None
        if counterfactual is not None:
            counterfactual_prediction = memory(
                query, interaction_output.event_time, batch["input_mask"],
                radius, bank, counterfactual,
            )
            counterfactual_loss = loss_function(
                counterfactual_prediction, targets.displacement,
                batch["target_mask"], targets.valid_rotation,
                stages.labels[:, 1:], targets.radius,
            )
            valid_vectors = batch["target_mask"][..., None].expand_as(predicted)
            sensitivity = (
                (predicted - counterfactual_prediction).masked_select(valid_vectors).norm()
                / targets.displacement.masked_select(valid_vectors).norm().clamp_min(1e-12)
            )
            counterfactual_rank = torch.relu(
                options.counterfactual_margin + primary - counterfactual_loss
            )
            metrics.update({
                "counterfactual_deformation": counterfactual_loss,
                "source_sensitivity": sensitivity,
                "counterfactual_rank": counterfactual_rank,
            })
        if (
            micro_uids is not None or options.soft_only_deformation
            or options.oracle_deformation_gate
        ):
            # Validation has one batch per rollout-zero UID.  Persisting these
            # separately prevents the aggregate memorization score from hiding
            # an object-specific failure.  With draws divisible by four, the
            # same fields also audit sampler balance during training.
            metrics[f"uid_{batch['uid'][0]}_deformation"] = primary
            if counterfactual is not None:
                metrics[f"uid_{batch['uid'][0]}_source_sensitivity"] = sensitivity
        if options.oracle_deformation_gate:
            # Pure cohorts are balanced. Scaling soft batches by two preserves
            # the objective and gradient scale while rigid batches bypass it.
            weighted_primary = oracle_deformation_scale(family) * primary
            metrics["oracle_gate_output"] = primary.new_ones(())
        elif options.rigid_deformation_weight is None:
            weighted_primary = primary
        else:
            # Training normalization keeps the average gradient scale close to
            # the historical balanced objective.  Validation deliberately
            # reports soft + lambda * rigid, the checkpoint-selection score.
            scale = deformation_cohort_scale(
                family, options.rigid_deformation_weight, stage.training,
            )
            weighted_primary = scale * primary
        shape_weighted = primary.new_zeros(())
        if shape_auxiliary is not None:
            # Oracle validation averages equally sized rigid and soft cohorts.
            # Scaling by two preserves the pure-soft composite objective.
            shape_scale = 2.0 if options.oracle_deformation_gate else 1.0
            epoch = int(getattr(stage, "training_epoch", 1))
            amplitude_weight = _scheduled_weight(
                options.soft_amplitude_weight,
                options.soft_amplitude_end_weight, epoch, options.epochs,
            )
            direction_weight = _scheduled_weight(
                options.soft_direction_weight,
                options.soft_direction_end_weight, epoch, options.epochs,
            )
            floor_penalty = primary.new_zeros(())
            if options.soft_amplitude_floor is not None:
                floor_penalty = torch.relu(
                    primary.new_tensor(options.soft_amplitude_floor)
                    - shape_auxiliary.amplitude_fraction
                ).square()
            metrics.update({
                "soft_amplitude_weight": primary.new_tensor(amplitude_weight),
                "soft_direction_weight": primary.new_tensor(direction_weight),
                "soft_amplitude_floor_penalty": floor_penalty,
            })
            shape_weighted = shape_scale * (
                amplitude_weight * shape_auxiliary.amplitude
                + direction_weight * shape_auxiliary.direction
                + options.soft_amplitude_floor_weight * floor_penalty
            )
        if not stage.training:
            return weighted_primary + shape_weighted, metrics
        auxiliary = interaction_auxiliary_loss(
            interaction_output.contact_logits, interaction_output.event_time,
            contact, event_time, batch["input_mask"], event_valid,
        )
        metrics.update({
            "contact_auxiliary": auxiliary.contact,
            "event_time_auxiliary": auxiliary.event_time,
        })
        total = (
            weighted_primary + shape_weighted
            + 0.01 * auxiliary.contact + 0.05 * auxiliary.event_time
        )
        if counterfactual_rank is not None:
            total = total + options.counterfactual_weight * counterfactual_rank
        return total, metrics

    return _fit(
        "shared_memory_first", stage,
        train_loader, validation_loader, device, step, Path(output), seed,
        config, options, (("selected_rigid_path", rigid_path),),
        {
            "deformation_base": "none",
            "memory_policy": "mandatory_full_deformation_predictor",
            "zero_memory_policy": "exact_zero_deformation",
            "source_geometry_policy": "radius_normalized",
            "source_deformation_policy": "radius_normalized",
            "normalized_output_bound": 1.0,
            "bank_content_sha256": bank.content_sha256,
            "retrieval_top_k": 3,
            "rigid_path_policy": "frozen_global_linear_angular_v1",
            "rigid_path_seed": rigid_states["global"]["seed"],
            "rotation_policy": "corrected_contact_gated_so3",
            "interaction_policy": "joint_memory_finetune",
            "contact_auxiliary_weight": 0.01,
            "event_time_auxiliary_weight": 0.05,
            "deformation_loss": (
                "event_stabilized_radius_floor_0.01"
                if external_force else "event_normalized"
            ),
            "cohort_loss_policy": (
                "micro_overfit4_same_sample_memorization"
                if micro_uids is not None else
                "oracle_soft_only_regression_exact_zero_rigid"
                if options.oracle_deformation_gate else
                "soft_only_uid_uniform_plus_20pct_hard_quartile"
                if options.soft_only_deformation and options.hard_uid_file else
                "soft_only_uid_uniform"
                if options.soft_only_deformation else
                "historical_unweighted_episode_mean"
                if options.rigid_deformation_weight is None
                else "pure_soft_plus_lambda_pure_rigid"
            ),
            "rigid_deformation_weight": options.rigid_deformation_weight,
            "oracle_deformation_gate": options.oracle_deformation_gate,
            "micro_overfit_uid_file": options.micro_overfit_uid_file,
            "micro_overfit_uids": micro_uids,
            "micro_overfit_query_uid_file": options.micro_overfit_query_uid_file,
            "micro_overfit_query_uids": micro_query_uids or micro_uids,
            "soft_only_deformation": options.soft_only_deformation,
            "hard_uid_file": options.hard_uid_file,
            "hard_uid_fraction": options.hard_uid_fraction if options.hard_uid_file else None,
            "memory_reader": "film_gated_per_neighbour" if options.film_gated_memory else "attention",
            "counterfactual_policy": (
                "dino_top3_must_beat_bottom3"
                if options.film_gated_memory else None
            ),
            "counterfactual_margin": options.counterfactual_margin if options.film_gated_memory else None,
            "counterfactual_weight": options.counterfactual_weight if options.film_gated_memory else None,
            "source_sensitivity_normalization": (
                "prediction_change_over_ground_truth_deformation_norm"
                if options.film_gated_memory else None
            ),
            "soft_amplitude_weight": options.soft_amplitude_weight,
            "soft_direction_weight": options.soft_direction_weight,
            "soft_amplitude_end_weight": options.soft_amplitude_end_weight,
            "soft_direction_end_weight": options.soft_direction_end_weight,
            "soft_amplitude_floor": options.soft_amplitude_floor,
            "soft_amplitude_floor_weight": options.soft_amplitude_floor_weight,
            "checkpoint_min_soft_amplitude_fraction": options.checkpoint_min_soft_amplitude_fraction,
            "checkpoint_min_soft_direction_cosine": options.checkpoint_min_soft_direction_cosine,
            "curriculum_initialization": initialization_metadata,
            "soft_anticollapse_policy": (
                "oracle_soft_vector_plus_amplitude_plus_direction_exact_zero_rigid"
                if options.soft_amplitude_weight or options.soft_direction_weight
                else None
            ),
            "retrieval_policy": (
                "forced_self_uid_triplicate"
                if micro_uids is not None else "dino_top3_leave_one_uid_out"
            ),
            "deformation_bank_cohort": (
                "four_pure_soft_rollout_zero"
                if micro_uids is not None else
                "full_pure_soft_single_0"
                if options.soft_only_deformation else
                "pure_soft_only" if options.oracle_deformation_gate else
                "pure_soft_plus_pure_rigid"
            ),
            "query_sampling": (
                "single_rollout_zero_uid_repeated"
                if micro_query_uids is not None and len(micro_query_uids) == 1 else
                "four_rollout_zero_uids_repeated"
                if micro_uids is not None else
                "equal_rigid_soft_uniform_uid"
                if options.oracle_deformation_gate else
                "uid_uniform_80pct_plus_training_hard_quartile_20pct"
                if options.soft_only_deformation and options.hard_uid_file else
                "uid_uniform_soft_only"
                if options.soft_only_deformation else
                "uid_proportional_2_soft_to_1_rigid"
                if external_force else "legacy_family_balanced"
            ),
            "qualification_gate_override": "memory_first_research_branch",
            "test_data_used": False,
        },
    )
