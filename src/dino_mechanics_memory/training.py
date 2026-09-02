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
    causal_com_floor_multibounce_envelope, multi_bounce_envelope_phase_clock,
    causal_visual_deformation_loss,
    deformation_amplitude_direction_loss,
    event_stabilized_deformation_mse,
    interaction_auxiliary_loss,
)
from .memory import V5MemoryBank, V5MemoryFirstModule
from .material_routed_contact import load_final_material_routed_path
from .model import V4InteractionEncoder, V5InteractionEncoder, V5SharedPhysicalModel, centered_reference
from .model import reconstruct_positions
from .rigid_path import SelectedRigidPath, UnifiedSelectedRigidPath
from .floor_boundary_graph import floor_as_boundary
from .soft_contact_corrector import (
    SoftPostDeformationContactCorrector, soft_contact_correction_loss,
)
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


class CausalDirectionalMultiBounceMemoryFirstStageV4(MaterialRoutedSoftMemoryFirstStage):
    """V3.2 plausibility terms driven by a causal per-bounce envelope."""

    contract_version = "v5_material_routed_causal_directional_multibounce_memory_first_v4"

    def load_state_dict(self, state_dict, strict: bool = True):
        """Accept selected V4 checkpoints saved before unused heads were pruned."""
        state_dict = {
            key: value for key, value in state_dict.items()
            if not key.startswith(("interaction.contact_head.", "interaction.time_head."))
        }
        return super().load_state_dict(state_dict, strict=strict)


class SoftPostDeformationContactStageMVP(nn.Module):
    """Frozen selected V4 deformation followed by a trainable support layer."""

    contract_version = "soft_post_deformation_contact_stage_mvp_v1"

    def __init__(self, deformation_stage, corrector):
        super().__init__()
        self.deformation_stage = deformation_stage
        self.corrector = corrector

    def train(self, mode: bool = True):
        super().train(mode)
        self.deformation_stage.eval()
        return self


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


def leave_one_uid_out_selector(bank: V5MemoryBank, config: V5Config):
    """Selected-V4 retrieval: masked DINO nearest neighbours, own UID excluded.

    ``config.memory.top_k`` is the production constant 3 unless an explicitly
    named experimental arm sets ``memory.experimental_variable_top_k``.
    """
    k = int(config.memory.top_k)
    variable = bool(config.memory.experimental_variable_top_k)

    def select(batch) -> list[list[str]]:
        return [bank.retrieve_uids(
            uid, batch["dino"][index],
            batch["dino_valid"][index] & batch["input_mask"][index],
            "train" if uid in bank.permitted_uids else "validation",
            k, experimental_variable_top_k=variable,
        ) for index, uid in enumerate(batch["uid"])]

    return select


def material_routed_deformation_step(
    batch, routed_path, interaction, memory, bank, config, select_sources,
):
    """One selected-V4 causal multi-bounce deformation objective evaluation.

    Training and the fixed-checkpoint retrieval interventions both call this so
    that they score exactly the same objective under the same routed pose and
    deterministic phase clock. ``select_sources`` maps a batch to one list of
    source UIDs per example and is the only retrieval degree of freedom.
    """
    if any(family != "soft_body" for family in batch["family"]):
        raise RuntimeError("material-routed deformation received a non-soft example")
    with torch.no_grad():
        routed = routed_path(**model_inputs(batch))
        if torch.any(routed.route == 0):
            raise RuntimeError(
                "the frozen material gate routed a labelled soft training example "
                "to the rigid expert; refusing to train deformation across that route"
            )
        selected = select_sources(batch)
    interaction_output = interaction(
        routed.reference_shape, routed.position, batch["input_mask"],
        batch["floor_z"], routed.physical_hidden,
        batch.get("boundary_point"), batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    q = (routed.reference_shape / routed.radius[:, None, None])[:, None].expand(
        -1, config.model.frames, -1, -1,
    )
    with torch.no_grad():
        causal_envelope_value, _, _, _ = causal_com_floor_multibounce_envelope(
            routed.com, routed.radius, batch["floor_z"],
        )
        memory_event_time = multi_bounce_envelope_phase_clock(
            causal_envelope_value,
        )
    predicted = memory(
        torch.cat((q, interaction_output), -1),
        memory_event_time, batch["input_mask"], routed.radius,
        bank, selected,
    )
    route_metrics = {
        "soft_route_fraction": (routed.route == 1).float().mean(),
        "uncertain_route_fraction": (routed.route == 2).float().mean(),
    }
    plausible = causal_visual_deformation_loss(
            predicted, routed.com, batch["input_mask"], routed.radius,
            batch["floor_z"], batch["neighbour_indices"],
            batch["neighbour_mask"],
            reference_shape=routed.reference_shape,
            rotation=routed.rotation,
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
            "peak_band": plausible.peak_band,
            "compression_direction": plausible.compression,
            "restoration_direction": plausible.restoration,
            "preimpact": plausible.preimpact,
            "restore_or_terminal": plausible.restore_or_terminal,
            "strain_cap": plausible.strain_cap,
            "contact_energy_share_shortfall": plausible.contact_energy_share,
            "contact_energy_fraction": plausible.contact_energy_fraction,
            "causal_phase_clock_min": memory_event_time.amin(),
            "causal_phase_clock_max": memory_event_time.amax(),
            "top_no_down": plausible.top_no_down,
            "causal_bounce_count": plausible.bounce_count,
            "causal_secondary_bounce_scale": plausible.secondary_bounce_scale,
    }
    return plausible.total, metrics, predicted, routed, selected


def train_material_routed_deformation(
    root, manifest, output, seed, global_checkpoint, rigid_checkpoint,
    gate_checkpoint, rigid_threshold, soft_threshold, bank_path,
    config=V5Config(), options=TrainOptions(), device="cpu",
    on_modules_initialized=None,
):
    """Train fresh interaction/deformation layers on routed soft examples only.

    ``on_modules_initialized`` is an optional observer called once with the
    freshly randomized ``(interaction, memory)`` modules before optimization
    starts. It exists so the retrieval ablation can record that both of its
    arms begin from identical weights; it must not mutate anything.
    """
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
    interaction = V4InteractionEncoder(
        config.model.interaction_dim, config.model.blocks,
        config.model.dropout, physical_dim=config.model.hidden_dim,
    ).to(device)
    interaction_dim = config.model.interaction_dim
    bank = V5MemoryBank.load(bank_path, train_source.uids)
    if bank.variant != "single_0":
        raise ValueError("material-routed deformation requires a pure-soft Single-0 bank")
    if len(bank.permitted_uids) != config.memory.permitted_uids:
        raise ValueError("memory bank UID count does not match config.memory.permitted_uids")
    memory = V5MemoryFirstModule(
        query_dim=interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
    ).to(device)
    stage = CausalDirectionalMultiBounceMemoryFirstStageV4(
        routed_path, interaction, memory,
    ).to(device)
    if on_modules_initialized is not None:
        on_modules_initialized(interaction, memory)

    select_sources = leave_one_uid_out_selector(bank, config)

    def step(batch):
        total, metrics, _, _, _ = material_routed_deformation_step(
            batch, routed_path, interaction, memory, bank, config, select_sources,
        )
        return total, metrics

    return _fit(
        "material_routed_causal_directional_multibounce_v4",
        stage, train_loader, validation_loader,
        device, step, Path(output), seed, config, options,
        (("material_routed_rigid_path", routed_path),),
        {
            "rigid_path_policy": "material_routed_rigid_path_v2",
            "soft_path_policy": "frozen_global_pass_through",
            "confident_rigid_policy": "frozen_v3_linear_bypass_deformation",
            "training_cohort": "pure_soft_only",
            "interaction_initialization": "fresh_random",
            "interaction_policy": "headless_residual_interaction_v4",
            "interaction_output_dim": interaction_dim,
            "deformation_initialization": "fresh_random",
            "deformation_loss": "causal_multibounce_directional_top_no_down_v4",
            "causal_envelope_peak_fraction": 0.05,
            "causal_envelope_temporal_weight": 0.1,
            "causal_envelope_spatial_weight": 0.03,
            "causal_multi_bounce": True,
            "gt_guidance_policy": None,
            "direction_policy": "floor_facing_inward_compression_outward_restoration_velocity_v1",
            "expansion_tolerance": 0.02,
            "memory_phase_policy": "deterministic_amplitude_aware_causal_com_multibounce_envelope_v1",
            "terminal_policy": "zero_only_after_observed_restoration_v1",
            "contact_energy_min_fraction": 0.25,
            "top_no_down_tolerance_of_peak": 0.03,
            "bounce_amplitude_policy": "apex_to_contact_drop_relative_to_first_v1",
            "strain_cap_policy": "two_percent_edge_and_point_radial_v1",
            "rigid_threshold": float(rigid_threshold),
            "soft_threshold": float(soft_threshold),
            "global_seed": routed_states["global"]["seed"],
            "bank_content_sha256": bank.content_sha256,
            "retrieval_policy": (
                f"dino_top{int(config.memory.top_k)}_leave_one_uid_out"
            ),
            "test_data_used": False,
        },
    )


def train_soft_post_deformation_contact_mvp(
    root, manifest, output, seed, global_checkpoint, rigid_checkpoint,
    gate_checkpoint, rigid_threshold, soft_threshold, bank_path,
    deformation_checkpoint, config=V5Config(), options=TrainOptions(),
    device="cpu",
):
    """Freeze selected V4 and train only a post-deformation support corrector."""
    if manifest.get("name") != "dmm_deformation_pure_cohorts_v1_candidate":
        raise ValueError("soft contact MVP requires the pure-cohort manifest")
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
        ), num_workers=0,
    )
    validation_loader = DataLoader(
        validation_source, batch_size=1, shuffle=False, num_workers=0,
    )
    routed_path, _ = load_final_material_routed_path(
        config, global_checkpoint, rigid_checkpoint, gate_checkpoint,
        rigid_threshold, soft_threshold, device,
    )
    interaction = V4InteractionEncoder(
        config.model.interaction_dim, config.model.blocks,
        config.model.dropout, physical_dim=config.model.hidden_dim,
    ).to(device)
    bank = V5MemoryBank.load(bank_path, train_source.uids)
    if bank.variant != "single_0":
        raise ValueError("soft contact MVP requires the pure-soft Single-0 bank")
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
    ).to(device)
    deformation_stage = CausalDirectionalMultiBounceMemoryFirstStageV4(
        routed_path, interaction, memory,
    ).to(device)
    deformation_state = torch.load(
        deformation_checkpoint, map_location=device, weights_only=False,
    )
    if (
        deformation_state.get("stage")
        != "material_routed_causal_directional_multibounce_v4"
        or deformation_state.get("architecture_contract")
        != deformation_stage.contract_version
    ):
        raise ValueError("soft contact MVP requires the selected causal V4 checkpoint")
    if (
        deformation_state.get("protected", {}).get("material_routed_rigid_path")
        != module_sha256(routed_path)
    ):
        raise ValueError("selected V4 checkpoint does not protect this routed path")
    if deformation_state.get("metadata", {}).get("bank_content_sha256") != bank.content_sha256:
        raise ValueError("selected V4 checkpoint does not protect this memory bank")
    deformation_stage.load_state_dict(deformation_state["model"], strict=True)
    freeze(deformation_stage)
    deformation_stage.eval()
    corrector = SoftPostDeformationContactCorrector(
        physical_dim=config.model.hidden_dim,
    ).to(device)
    stage = SoftPostDeformationContactStageMVP(
        deformation_stage, corrector,
    ).to(device)

    def step(batch):
        with torch.no_grad():
            routed = deformation_stage.routed_path(**model_inputs(batch))
            if torch.any(routed.route == 0):
                raise RuntimeError("soft contact MVP received a confident-rigid route")
            selected = [bank.retrieve_uids(
                uid, batch["dino"][index],
                batch["dino_valid"][index] & batch["input_mask"][index],
                "train" if uid in bank.permitted_uids else "validation",
            ) for index, uid in enumerate(batch["uid"])]
            interaction_latent = deformation_stage.interaction(
                routed.reference_shape, routed.position, batch["input_mask"],
                batch["floor_z"], routed.physical_hidden,
                batch.get("boundary_point"), batch.get("boundary_normal"),
                batch.get("boundary_mask"),
            )
            q = (routed.reference_shape / routed.radius[:, None, None])[:, None]
            q = q.expand(-1, config.model.frames, -1, -1)
            envelope, _, _, _ = causal_com_floor_multibounce_envelope(
                routed.com, routed.radius, batch["floor_z"],
            )
            phase = multi_bounce_envelope_phase_clock(envelope)
            deformation = deformation_stage.memory(
                torch.cat((q, interaction_latent), -1), phase,
                batch["input_mask"], routed.radius, bank, selected,
            )
            proposal = reconstruct_positions(
                routed.com, routed.rotation, routed.reference_shape, deformation,
            )
        boundaries = (
            {
                "boundary_point": batch["boundary_point"],
                "boundary_normal": batch["boundary_normal"],
                "boundary_mask": batch["boundary_mask"],
            }
            if all(key in batch for key in (
                "boundary_point", "boundary_normal", "boundary_mask",
            )) else floor_as_boundary(batch["floor_z"])
        )
        corrected = corrector(
            proposal, routed.physical_hidden, batch["input_mask"],
            routed.radius, envelope, **boundaries,
        )
        loss = soft_contact_correction_loss(corrected, envelope, routed.radius)
        metrics = {
            **loss.metrics(),
            "minimum_signed_distance_fraction": corrected.minimum_distance.mean(),
            "contact_activation": corrected.contact_activation.mean(),
            "projection_fraction": (
                torch.linalg.vector_norm(corrected.projection, dim=-1)
                / routed.radius[:, None]
            ).mean(),
            f"uid_{batch['uid'][0]}_deformation": loss.total,
        }
        return loss.total, metrics

    return _fit(
        "soft_post_deformation_contact_mvp_v1", stage,
        train_loader, validation_loader, device, step, Path(output), seed,
        config, options,
        (("selected_v4_deformation", deformation_stage),),
        {
            "proposal_policy": "frozen_selected_v4_deformation",
            "corrector_policy": "causal_gaussian_support_shift_plus_hard_projection_mvp_v1",
            "training_cohort": "pure_soft_only",
            "gt_position_supervision": False,
            "support_deadzone_fraction": 0.005,
            "penetration_policy": "two_pass_multi_plane_projection",
            "bank_content_sha256": bank.content_sha256,
            "deformation_checkpoint_validation": float(deformation_state["validation"]),
            "test_data_used": False,
        },
        include_initial_checkpoint=True,
    )
