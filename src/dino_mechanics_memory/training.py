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
from torch.utils.data import DataLoader, Sampler

from .physical_losses import compute_v42_global_losses
from .trajectory_dataset import UIDBalancedSampler

from .config import V5Config
from .contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
)
from .data import dataset, interaction_labels, model_inputs, targets_and_stages
from .losses import (
    causal_com_floor_envelope, causal_com_floor_multibounce_envelope,
    causal_envelope_phase_clock, multi_bounce_envelope_phase_clock,
    causal_visual_deformation_loss,
    deformation_amplitude_direction_loss,
    event_stabilized_deformation_mse,
    interaction_auxiliary_loss,
    multi_bounce_gt_incremental_guidance_loss,
    phase_aligned_gt_scalar_guidance_loss,
    phase_aware_gt_deformation_guidance_loss,
)
from .memory import V5MemoryBank, V5MemoryFirstModule
from .material_routed_contact import load_final_material_routed_path
from .model import V5InteractionEncoder, V5SharedPhysicalModel, centered_reference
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
    # Stage-1 deformation anti-collapse auxiliaries. The deformation trainer
    # always uses the exact-zero rigid oracle branch.
    soft_amplitude_weight: float = 0.0
    soft_direction_weight: float = 0.0
    # Constrained checkpoint selection: feasible epochs minimize the soft
    # vector loss; before feasibility, normalized constraint shortfall wins.
    checkpoint_min_soft_amplitude_fraction: float | None = None
    checkpoint_min_soft_direction_cosine: float | None = None
    causal_envelope_peak_fraction: float | None = None
    causal_envelope_temporal_weight: float = 0.05
    causal_envelope_spatial_weight: float = 0.01
    causal_directional_mvp: bool = False
    causal_directional_mvp_v2: bool = False
    causal_directional_mvp_v3: bool = False
    phase_aware_gt_guidance_weight: float = 0.0
    phase_aligned_gt_scalar_weight: float = 0.0
    top_no_down_tolerance: float | None = None
    causal_multi_bounce: bool = False
    multi_bounce_gt_incremental_weight: float = 0.0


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

    @staticmethod
    def _balanced_order(
        uids: list[str], count: int, generator: torch.Generator,
    ) -> list[str]:
        result: list[str] = []
        while len(result) < count:
            order = torch.randperm(len(uids), generator=generator).tolist()
            result.extend(uids[index] for index in order)
        return result[:count]

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        families = sorted(self.by_family)
        counts = {
            family: sum(index % len(families) == family_index for index in range(self.draws))
            for family_index, family in enumerate(families)
        }
        orders = {
            family: self._balanced_order(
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
    sampler = UIDBalancedSampler(
        train, options.draws_per_epoch, seed,
        family_balanced=manifest.get("name") not in {
            "dmm_external_force_v1", "dmm_deformation_pure_cohorts_v1_candidate",
        },
    )
    return (
        DataLoader(train, batch_size=1, sampler=sampler, num_workers=0),
        DataLoader(validation, batch_size=1, shuffle=False, num_workers=0),
    )


def deformation_stage1_loaders(
    root, manifest, seed, options: TrainOptions,
):
    """Balanced pure-soft/pure-rigid loaders for the retained Stage-1 path."""
    families = ("rigid", "soft_body")
    train = dataset(root, manifest, "train", families=families, seed=seed)
    validation = dataset(
        root, manifest, "validation", families=families, seed=seed,
    )
    sampler = CohortUIDBalancedSampler(
        train, options.draws_per_epoch, seed,
    )
    return (
        DataLoader(train, batch_size=1, sampler=sampler, num_workers=0),
        DataLoader(validation, batch_size=1, shuffle=False, num_workers=0),
    )


def _optimizer(module: nn.Module, options: TrainOptions):
    if hasattr(module, "optimizer_parameter_groups"):
        groups = module.optimizer_parameter_groups(options.learning_rate)
        return torch.optim.AdamW(groups, weight_decay=options.weight_decay)
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("stage has no trainable parameters")
    return torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=options.weight_decay)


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
        resume_options.setdefault("soft_amplitude_weight", 0.0)
        resume_options.setdefault("soft_direction_weight", 0.0)
        resume_options.setdefault("checkpoint_min_soft_amplitude_fraction", None)
        resume_options.setdefault("checkpoint_min_soft_direction_cosine", None)
        resume_options.setdefault("causal_envelope_peak_fraction", None)
        resume_options.setdefault("causal_envelope_temporal_weight", 0.05)
        resume_options.setdefault("causal_envelope_spatial_weight", 0.01)
        current_resume_options = {
            key: resume_options.get(key) for key in options.__dict__
        }
        if current_resume_options != options.__dict__:
            raise ValueError("resume checkpoint options do not match this run")
        if stage == "shared_memory_first":
            legacy_stage1 = {
                "rigid_deformation_weight": None,
                "oracle_deformation_gate": True,
                "micro_overfit_uid_file": None,
                "micro_overfit_query_uid_file": None,
                "soft_only_deformation": False,
                "hard_uid_file": None,
                "hard_uid_fraction": 0.2,
                "film_gated_memory": False,
                "counterfactual_margin": 0.05,
                "counterfactual_weight": 0.2,
                "soft_amplitude_end_weight": None,
                "soft_direction_end_weight": None,
                "soft_amplitude_floor": None,
                "soft_amplitude_floor_weight": 0.0,
                "memory_first_initial_checkpoint": None,
            }
            if any(
                resume_options.get(key, expected) != expected
                for key, expected in legacy_stage1.items()
            ):
                raise ValueError(
                    "resume checkpoint is not from the retained Stage-1 path"
                )
        if resume.get("protected", {}) != protected_hashes:
            raise ValueError("resume checkpoint protected-stage hashes do not match")
        expected_metadata = dict(metadata or {})
        resume_metadata = resume.get("metadata", {})
        if {
            key: resume_metadata.get(key) for key in expected_metadata
        } != expected_metadata:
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


class OracleGatedMemoryFirstStage(nn.Module):
    """Retained Stage-1 deformation model with exact-zero rigid routing."""

    contract_version = "v5_oracle_gated_soft_only_memory_first_stage_v1"

    def __init__(self, rigid_path, interaction, memory):
        super().__init__()
        self.rigid_path = rigid_path
        self.interaction = interaction
        self.memory = memory

    def train(self, mode: bool = True):
        super().train(mode)
        self.rigid_path.eval()
        return self


class MaterialRoutedSoftMemoryFirstStage(nn.Module):
    """Fresh deformation stack downstream of the frozen authoritative router."""

    contract_version = "v5_material_routed_soft_memory_first_stage_v1"

    def __init__(self, routed_path, interaction, memory):
        super().__init__()
        self.routed_path = routed_path
        self.interaction = interaction
        self.memory = memory

    def train(self, mode: bool = True):
        super().train(mode)
        self.routed_path.eval()
        return self


class CausalEnvelopeMemoryFirstStage(MaterialRoutedSoftMemoryFirstStage):
    """MVP visual deformation driven by the frozen path's causal envelope."""

    contract_version = "v5_material_routed_causal_envelope_memory_first_v1"


class CausalDirectionalMemoryFirstStage(MaterialRoutedSoftMemoryFirstStage):
    """Causal magnitude plus floor-facing compression/restoration direction."""

    contract_version = "v5_material_routed_causal_directional_memory_first_v1"


class CausalDirectionalMemoryFirstStageV2(MaterialRoutedSoftMemoryFirstStage):
    """Directional MVP with deterministic causal phase and localized energy."""

    contract_version = "v5_material_routed_causal_directional_memory_first_v2"


class CausalDirectionalMemoryFirstStageV3(MaterialRoutedSoftMemoryFirstStage):
    """V2 causal success plus localized bottom compression and top lift."""

    contract_version = "v5_material_routed_causal_directional_memory_first_v3"


class CausalDirectionalGTGuidedMemoryFirstStageV3(MaterialRoutedSoftMemoryFirstStage):
    """Causal directional v3 plus low-weight phase-aware GT guidance."""

    contract_version = "v5_material_routed_causal_directional_gt_guided_memory_first_v3"


class CausalDirectionalGTScalarMemoryFirstStageV31(MaterialRoutedSoftMemoryFirstStage):
    """V2 directional base plus causal-aligned scalar GT and top stability."""

    contract_version = "v5_material_routed_causal_directional_gt_scalar_memory_first_v3_1"


class CausalDirectionalGTScalarTopNoDownMemoryFirstStageV32(MaterialRoutedSoftMemoryFirstStage):
    """V3.1 scalar guidance with a top-only anti-downward-motion constraint."""

    contract_version = "v5_material_routed_causal_directional_gt_scalar_top_no_down_memory_first_v3_2"


class CausalDirectionalMultiBounceMemoryFirstStageV4(MaterialRoutedSoftMemoryFirstStage):
    """V3.2 plausibility terms driven by a causal per-bounce envelope."""

    contract_version = "v5_material_routed_causal_directional_multibounce_memory_first_v4"


class CausalDirectionalMultiBounceGTMemoryFirstStageV4(MaterialRoutedSoftMemoryFirstStage):
    """Causal multi-bounce envelope plus weak incremental GT guidance."""

    contract_version = "v5_material_routed_causal_directional_multibounce_gt_memory_first_v4"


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


def train_deformation_stage1(root, manifest, output, seed, global_checkpoint, linear_checkpoint, angular_checkpoint, interaction_checkpoint, bank_path, config=V5Config(), options=TrainOptions(), device="cpu"):
    """Train the retained Stage-1 compact-memory deformation predictor."""
    if not config.memory.enabled:
        raise ValueError("memory-first training requires memory.enabled=true")
    if options.soft_amplitude_weight < 0 or options.soft_direction_weight < 0:
        raise ValueError("soft amplitude and direction weights must be non-negative")
    for value in (
        options.checkpoint_min_soft_amplitude_fraction,
        options.checkpoint_min_soft_direction_cosine,
    ):
        if value is not None and not -1 <= value <= 1:
            raise ValueError("checkpoint shape constraints must lie in [-1, 1]")
    seed_all(seed)
    device = torch.device(device)
    if manifest.get("name") != "dmm_deformation_pure_cohorts_v1_candidate":
        raise ValueError("Stage-1 requires the balanced pure-cohort manifest")
    train_loader, validation_loader = deformation_stage1_loaders(
        root, manifest, seed, options,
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
    bank_source = dataset(
        root, manifest, "train", families=("soft_body",), seed=seed,
    )
    bank = V5MemoryBank.load(bank_path, bank_source.uids)
    if bank.variant != "single_0":
        raise ValueError("Stage-1 requires a pure-soft Single-0 bank")
    if len(bank.permitted_uids) != config.memory.permitted_uids:
        raise ValueError(
            "memory bank UID count does not match config.memory.permitted_uids"
        )
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
    ).to(device)
    stage = OracleGatedMemoryFirstStage(
        rigid_path, interaction, memory,
    ).to(device)

    def step(batch):
        targets, stages = targets_and_stages(batch)
        family = batch["family"][0]
        loss_function = event_stabilized_deformation_mse
        if family == "rigid":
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
            selected = [bank.retrieve_uids(
                uid, batch["dino"][index],
                batch["dino_valid"][index] & batch["input_mask"][index],
                "train" if uid in bank.permitted_uids else "validation",
            ) for index, uid in enumerate(batch["uid"])]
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
        shape_auxiliary = deformation_amplitude_direction_loss(
            predicted, targets.displacement, batch["target_mask"],
            targets.valid_rotation, stages.labels[:, 1:], targets.radius,
        )
        metrics.update({
            "soft_amplitude_loss": shape_auxiliary.amplitude,
            "soft_direction_loss": shape_auxiliary.direction,
            "soft_amplitude_fraction": shape_auxiliary.amplitude_fraction,
            "soft_direction_cosine": shape_auxiliary.cosine,
            "soft_amplitude_weight": primary.new_tensor(
                options.soft_amplitude_weight,
            ),
            "soft_direction_weight": primary.new_tensor(
                options.soft_direction_weight,
            ),
            f"uid_{batch['uid'][0]}_deformation": primary,
            "oracle_gate_output": primary.new_ones(()),
        })
        # Balanced soft/rigid validation averages halve the soft contribution.
        # Scaling by two preserves the pure-soft Stage-1 objective.
        weighted_primary = oracle_deformation_scale(family) * primary
        shape_weighted = 2.0 * (
            options.soft_amplitude_weight * shape_auxiliary.amplitude
            + options.soft_direction_weight * shape_auxiliary.direction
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
            "deformation_loss": "event_stabilized_radius_floor_0.01",
            "cohort_loss_policy": (
                "oracle_soft_only_regression_exact_zero_rigid"
            ),
            "oracle_deformation_gate": True,
            "memory_reader": "attention",
            "soft_amplitude_weight": options.soft_amplitude_weight,
            "soft_direction_weight": options.soft_direction_weight,
            "checkpoint_min_soft_amplitude_fraction": options.checkpoint_min_soft_amplitude_fraction,
            "checkpoint_min_soft_direction_cosine": options.checkpoint_min_soft_direction_cosine,
            "soft_anticollapse_policy": (
                "oracle_soft_vector_plus_amplitude_plus_direction_exact_zero_rigid"
            ),
            "retrieval_policy": "dino_top3_leave_one_uid_out",
            "deformation_bank_cohort": "pure_soft_only",
            "query_sampling": "equal_rigid_soft_uniform_uid",
            "qualification_gate_override": "memory_first_research_branch",
            "test_data_used": False,
        },
    )


def train_material_routed_deformation(
    root, manifest, output, seed, global_checkpoint, rigid_checkpoint,
    gate_checkpoint, rigid_threshold, soft_threshold, bank_path,
    config=V5Config(), options=TrainOptions(), device="cpu",
):
    """Train fresh interaction/deformation layers on routed soft examples only."""
    if not config.memory.enabled:
        raise ValueError("memory-first training requires memory.enabled=true")
    if manifest.get("name") != "dmm_deformation_pure_cohorts_v1_candidate":
        raise ValueError("material-routed deformation requires the pure-cohort manifest")
    if options.soft_amplitude_weight < 0 or options.soft_direction_weight < 0:
        raise ValueError("soft amplitude and direction weights must be non-negative")
    seed_all(seed)
    device = torch.device(device)
    train_source = dataset(root, manifest, "train", families=("soft_body",), seed=seed)
    validation_source = dataset(
        root, manifest, "validation", families=("soft_body",), seed=seed,
    )
    train_loader = DataLoader(
        train_source, batch_size=1,
        sampler=UIDBalancedSampler(
            train_source, options.draws_per_epoch, seed, family_balanced=False,
        ),
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_source, batch_size=1, shuffle=False, num_workers=0,
    )
    routed_path, routed_states = load_final_material_routed_path(
        config, global_checkpoint, rigid_checkpoint, gate_checkpoint,
        rigid_threshold, soft_threshold, device,
    )
    interaction = build_interaction_module(config, device)
    bank = V5MemoryBank.load(bank_path, train_source.uids)
    if bank.variant != "single_0":
        raise ValueError("material-routed deformation requires a pure-soft Single-0 bank")
    if len(bank.permitted_uids) != config.memory.permitted_uids:
        raise ValueError("memory bank UID count does not match config.memory.permitted_uids")
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
    ).to(device)
    causal_envelope = options.causal_envelope_peak_fraction is not None
    stage_class = (
        CausalDirectionalMultiBounceGTMemoryFirstStageV4
        if options.multi_bounce_gt_incremental_weight > 0
        else CausalDirectionalMultiBounceMemoryFirstStageV4
        if options.causal_multi_bounce
        else CausalDirectionalGTScalarTopNoDownMemoryFirstStageV32
        if options.top_no_down_tolerance is not None
        else CausalDirectionalGTScalarMemoryFirstStageV31
        if options.phase_aligned_gt_scalar_weight > 0
        else CausalDirectionalGTGuidedMemoryFirstStageV3
        if options.phase_aware_gt_guidance_weight > 0
        else CausalDirectionalMemoryFirstStageV3 if options.causal_directional_mvp_v3
        else CausalDirectionalMemoryFirstStageV2 if options.causal_directional_mvp_v2
        else CausalDirectionalMemoryFirstStage if options.causal_directional_mvp
        else CausalEnvelopeMemoryFirstStage if causal_envelope
        else MaterialRoutedSoftMemoryFirstStage
    )
    stage = stage_class(
        routed_path, interaction, memory,
    ).to(device)

    def step(batch):
        if any(family != "soft_body" for family in batch["family"]):
            raise RuntimeError("material-routed deformation received a non-soft example")
        with torch.no_grad():
            routed = routed_path(**model_inputs(batch))
            if torch.any(routed.route == 0):
                raise RuntimeError(
                    "the frozen material gate routed a labelled soft training example "
                    "to the rigid expert; refusing to train deformation across that route"
                )
            if (
                not causal_envelope
                or options.phase_aware_gt_guidance_weight > 0
                or options.phase_aligned_gt_scalar_weight > 0
                or options.multi_bounce_gt_incremental_weight > 0
            ):
                targets, stages = targets_and_stages(batch)
            if not causal_envelope:
                contact, event_time, event_valid = interaction_labels(
                    batch, targets, stages,
                )
            selected = [bank.retrieve_uids(
                uid, batch["dino"][index],
                batch["dino_valid"][index] & batch["input_mask"][index],
                "train" if uid in bank.permitted_uids else "validation",
            ) for index, uid in enumerate(batch["uid"])]
        interaction_output = interaction(
            routed.reference_shape, routed.position, batch["input_mask"],
            batch["floor_z"], routed.physical_hidden,
            batch.get("boundary_point"), batch.get("boundary_normal"),
            batch.get("boundary_mask"),
        )
        q = (routed.reference_shape / routed.radius[:, None, None])[:, None].expand(
            -1, config.model.frames, -1, -1,
        )
        memory_event_time = interaction_output.event_time
        if options.causal_directional_mvp_v2:
            with torch.no_grad():
                if options.causal_multi_bounce:
                    causal_envelope_value, causal_peak, _, _ = (
                        causal_com_floor_multibounce_envelope(
                            routed.com, routed.radius, batch["floor_z"],
                        )
                    )
                    memory_event_time = multi_bounce_envelope_phase_clock(
                        causal_envelope_value,
                    )
                else:
                    causal_envelope_value, causal_peak = causal_com_floor_envelope(
                        routed.com, routed.radius, batch["floor_z"],
                    )
                    memory_event_time = causal_envelope_phase_clock(
                        causal_envelope_value, causal_peak,
                    )
        predicted = memory(
            torch.cat((q, interaction_output.latent), -1),
            memory_event_time, batch["input_mask"], routed.radius,
            bank, selected,
        )
        route_metrics = {
            "soft_route_fraction": (routed.route == 1).float().mean(),
            "uncertain_route_fraction": (routed.route == 2).float().mean(),
        }
        if causal_envelope:
            plausible = causal_visual_deformation_loss(
                predicted, routed.com, batch["input_mask"], routed.radius,
                batch["floor_z"], batch["neighbour_indices"],
                batch["neighbour_mask"],
                peak_fraction=options.causal_envelope_peak_fraction,
                temporal_weight=options.causal_envelope_temporal_weight,
                spatial_weight=options.causal_envelope_spatial_weight,
                reference_shape=routed.reference_shape,
                rotation=routed.rotation,
                directional_mvp=options.causal_directional_mvp,
                conditional_terminal=options.causal_directional_mvp_v2,
                contact_energy_min_fraction=(
                    0.25 if options.phase_aligned_gt_scalar_weight > 0
                    else 0.35 if options.causal_directional_mvp_v3
                    else 0.25 if options.causal_directional_mvp_v2 else None
                ),
                top_lift_fraction=(
                    0.15 if options.causal_directional_mvp_v3 else None
                ),
                top_stability_margin=(
                    0.15 if (
                        options.phase_aligned_gt_scalar_weight > 0
                        and options.top_no_down_tolerance is None
                    ) else None
                ),
                top_no_down_tolerance=options.top_no_down_tolerance,
                multi_bounce=options.causal_multi_bounce,
                object_extent_cap=(
                    options.causal_directional_mvp_v3
                    or options.phase_aligned_gt_scalar_weight > 0
                ),
                edge_expansion_tolerance=(
                    0.05 if (
                        options.causal_directional_mvp_v3
                        or options.phase_aligned_gt_scalar_weight > 0
                    ) else None
                ),
            )
            metrics = {
                "causal_envelope": plausible.envelope,
                "temporal_smoothness": plausible.temporal,
                "spatial_smoothness": plausible.spatial,
                "peak_deformation_fraction": plausible.peak_magnitude,
                "peak_timing_error_frames": plausible.peak_timing_error,
                "envelope_correlation": plausible.envelope_correlation,
                "precontact_deformation_fraction": plausible.precontact_magnitude,
                f"uid_{batch['uid'][0]}_deformation": plausible.envelope,
                **route_metrics,
            }
            if options.causal_directional_mvp:
                metrics.update({
                    "peak_band": plausible.peak_band,
                    "compression_direction": plausible.compression,
                    "restoration_direction": plausible.restoration,
                    "preimpact": plausible.preimpact,
                    "restore_or_terminal": plausible.restore_or_terminal,
                    "strain_cap": plausible.strain_cap,
                })
            if options.causal_directional_mvp_v2:
                metrics.update({
                    "contact_energy_share_shortfall": plausible.contact_energy_share,
                    "contact_energy_fraction": plausible.contact_energy_fraction,
                    "causal_phase_clock_min": memory_event_time.amin(),
                    "causal_phase_clock_max": memory_event_time.amax(),
                })
            if options.causal_directional_mvp_v3:
                metrics.update({
                    "top_lift": plausible.top_lift,
                })
            if (
                options.phase_aligned_gt_scalar_weight > 0
                and options.top_no_down_tolerance is None
            ):
                metrics["top_stability"] = plausible.top_stability
            if options.top_no_down_tolerance is not None:
                metrics["top_no_down"] = plausible.top_no_down
            if options.causal_multi_bounce:
                metrics.update({
                    "causal_bounce_count": plausible.bounce_count,
                    "causal_secondary_bounce_scale": plausible.secondary_bounce_scale,
                })
            total = plausible.total
            if options.phase_aware_gt_guidance_weight > 0:
                guidance = phase_aware_gt_deformation_guidance_loss(
                    predicted, targets.displacement, batch["target_mask"],
                    targets.valid_rotation, stages.labels[:, 1:], targets.radius,
                )
                total = total + options.phase_aware_gt_guidance_weight * guidance.total
                metrics.update({
                    "gt_guidance": guidance.total,
                    "gt_precontact_zero": guidance.precontact_zero,
                    "gt_contact_magnitude": guidance.contact_magnitude,
                    "gt_contact_profile": guidance.contact_profile,
                    "gt_contact_vector": guidance.contact_vector,
                    "gt_recovery_magnitude_velocity": guidance.recovery_magnitude_velocity,
                    "gt_recovery_vector_velocity": guidance.recovery_vector_velocity,
                })
            if options.phase_aligned_gt_scalar_weight > 0:
                scalar_guidance = phase_aligned_gt_scalar_guidance_loss(
                    predicted, targets.displacement, batch["target_mask"],
                    targets.valid_rotation, targets.radius,
                    causal_envelope_value, causal_peak,
                )
                total = total + (
                    options.phase_aligned_gt_scalar_weight * scalar_guidance.total
                )
                metrics.update({
                    "gt_scalar_guidance": scalar_guidance.total,
                    "gt_scalar_contact_magnitude": scalar_guidance.contact_magnitude,
                    "gt_scalar_recovery_magnitude_velocity": (
                        scalar_guidance.recovery_magnitude_velocity
                    ),
                })
            if options.multi_bounce_gt_incremental_weight > 0:
                incremental = multi_bounce_gt_incremental_guidance_loss(
                    predicted, targets.displacement, batch["target_mask"],
                    targets.valid_rotation, targets.radius,
                    causal_envelope_value,
                )
                total = total + (
                    options.multi_bounce_gt_incremental_weight * incremental.total
                )
                metrics.update({
                    "gt_incremental_guidance": incremental.total,
                    "gt_incremental_magnitude": incremental.contact_magnitude,
                    "gt_incremental_recovery_velocity": (
                        incremental.recovery_magnitude_velocity
                    ),
                })
            return total, metrics
        primary = event_stabilized_deformation_mse(
            predicted, targets.displacement, batch["target_mask"],
            targets.valid_rotation, stages.labels[:, 1:], targets.radius,
        )
        shape = deformation_amplitude_direction_loss(
            predicted, targets.displacement, batch["target_mask"],
            targets.valid_rotation, stages.labels[:, 1:], targets.radius,
        )
        metrics = {
            "deformation_unweighted": primary,
            "soft_body_deformation": primary,
            "soft_amplitude_loss": shape.amplitude,
            "soft_direction_loss": shape.direction,
            "soft_amplitude_fraction": shape.amplitude_fraction,
            "soft_direction_cosine": shape.cosine,
            **route_metrics,
            f"uid_{batch['uid'][0]}_deformation": primary,
        }
        total = (
            primary
            + options.soft_amplitude_weight * shape.amplitude
            + options.soft_direction_weight * shape.direction
        )
        if stage.training:
            auxiliary = interaction_auxiliary_loss(
                interaction_output.contact_logits, interaction_output.event_time,
                contact, event_time, batch["input_mask"], event_valid,
            )
            metrics.update({
                "contact_auxiliary": auxiliary.contact,
                "event_time_auxiliary": auxiliary.event_time,
            })
            total = total + 0.01 * auxiliary.contact + 0.05 * auxiliary.event_time
        return total, metrics

    return _fit(
        (
            "material_routed_causal_directional_multibounce_gt_v4"
            if options.multi_bounce_gt_incremental_weight > 0
            else "material_routed_causal_directional_multibounce_v4"
            if options.causal_multi_bounce
            else "material_routed_causal_directional_gt_scalar_top_no_down_v3_2"
            if options.top_no_down_tolerance is not None
            else "material_routed_causal_directional_gt_scalar_v3_1"
            if options.phase_aligned_gt_scalar_weight > 0
            else "material_routed_causal_directional_gt_guided_v3"
            if options.phase_aware_gt_guidance_weight > 0
            else "material_routed_causal_directional_v3" if options.causal_directional_mvp_v3
            else "material_routed_causal_directional_v2" if options.causal_directional_mvp_v2
            else "material_routed_causal_directional" if options.causal_directional_mvp
            else "material_routed_causal_envelope" if causal_envelope
            else "material_routed_memory_first"
        ),
        stage, train_loader, validation_loader,
        device, step, Path(output), seed, config, options,
        (("material_routed_rigid_path", routed_path),),
        {
            "rigid_path_policy": "material_routed_rigid_path_v2",
            "soft_path_policy": "frozen_global_pass_through",
            "confident_rigid_policy": "frozen_v3_linear_bypass_deformation",
            "training_cohort": "pure_soft_only",
            "interaction_initialization": "fresh_random",
            "deformation_initialization": "fresh_random",
            "deformation_loss": (
                "v31_base_multibounce_plus_incremental_gt_top_no_down_v4"
                if options.multi_bounce_gt_incremental_weight > 0
                else "v31_base_multibounce_causal_top_no_down_v4"
                if options.causal_multi_bounce
                else "directional_v2_plus_causal_aligned_gt_scalar_top_no_down_v3_2"
                if options.top_no_down_tolerance is not None
                else "directional_v2_plus_causal_aligned_gt_scalar_top_stability_v3_1"
                if options.phase_aligned_gt_scalar_weight > 0
                else "causal_com_floor_directional_mvp_v3_plus_phase_gt_guidance_v1"
                if options.phase_aware_gt_guidance_weight > 0
                else "causal_com_floor_directional_mvp_v3"
                if options.causal_directional_mvp_v3
                else "causal_com_floor_directional_mvp_v2"
                if options.causal_directional_mvp_v2
                else "causal_com_floor_directional_mvp_v1"
                if options.causal_directional_mvp
                else "causal_com_floor_envelope_mvp_v1" if causal_envelope
                else "ground_truth_vector_amplitude_direction_v1"
            ),
            "causal_envelope_peak_fraction": options.causal_envelope_peak_fraction,
            "causal_envelope_temporal_weight": options.causal_envelope_temporal_weight,
            "causal_envelope_spatial_weight": options.causal_envelope_spatial_weight,
            "causal_directional_mvp": options.causal_directional_mvp,
            "causal_directional_mvp_v2": options.causal_directional_mvp_v2,
            "causal_directional_mvp_v3": options.causal_directional_mvp_v3,
            "phase_aware_gt_guidance_weight": options.phase_aware_gt_guidance_weight,
            "phase_aligned_gt_scalar_weight": options.phase_aligned_gt_scalar_weight,
            "causal_multi_bounce": options.causal_multi_bounce,
            "multi_bounce_gt_incremental_weight": (
                options.multi_bounce_gt_incremental_weight
            ),
            "gt_guidance_policy": (
                "causal_event_aligned_incremental_scalar_v1"
                if options.multi_bounce_gt_incremental_weight > 0
                else "causal_phase_aligned_pose_invariant_scalar_v1"
                if options.phase_aligned_gt_scalar_weight > 0
                else "training_only_phase_descriptors_and_weak_vectors_v1"
                if options.phase_aware_gt_guidance_weight > 0 else None
            ),
            "direction_policy": (
                "floor_facing_inward_compression_outward_restoration_velocity_v1"
                if options.causal_directional_mvp else None
            ),
            "expansion_tolerance": 0.02 if options.causal_directional_mvp else None,
            "memory_phase_policy": (
                "deterministic_amplitude_aware_causal_com_multibounce_envelope_v1"
                if options.causal_multi_bounce
                else "deterministic_causal_com_envelope_v1"
                if options.causal_directional_mvp_v2 else "learned_interaction_event_time"
            ),
            "terminal_policy": (
                "zero_only_after_observed_restoration_v1"
                if options.causal_directional_mvp_v2 else "unconditional_zero"
            ),
            "contact_energy_min_fraction": (
                0.25 if options.phase_aligned_gt_scalar_weight > 0
                else 0.35 if options.causal_directional_mvp_v3
                else 0.25 if options.causal_directional_mvp_v2 else None
            ),
            "top_lift_fraction_of_peak": (
                0.15 if options.causal_directional_mvp_v3 else None
            ),
            "top_stability_margin_of_peak": (
                0.15 if (
                    options.phase_aligned_gt_scalar_weight > 0
                    and options.top_no_down_tolerance is None
                ) else None
            ),
            "top_no_down_tolerance_of_peak": options.top_no_down_tolerance,
            "bounce_amplitude_policy": (
                "apex_to_contact_drop_relative_to_first_v1"
                if options.causal_multi_bounce else None
            ),
            "strain_cap_policy": (
                "five_percent_edge_two_percent_object_extent_v1"
                if (
                    options.causal_directional_mvp_v3
                    or options.phase_aligned_gt_scalar_weight > 0
                )
                else "two_percent_edge_and_point_radial_v1"
                if options.causal_directional_mvp else None
            ),
            "rigid_threshold": float(rigid_threshold),
            "soft_threshold": float(soft_threshold),
            "global_seed": routed_states["global"]["seed"],
            "bank_content_sha256": bank.content_sha256,
            "retrieval_policy": "dino_top3_leave_one_uid_out",
            "test_data_used": False,
        },
    )
