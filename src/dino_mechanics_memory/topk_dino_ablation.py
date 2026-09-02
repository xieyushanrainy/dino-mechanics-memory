"""Top-k and DINO retrieval ablation for the selected v4 deformation system.

Two questions, answered by two independent procedures:

A. Does the system benefit from retrieving three sources rather than one?
   Two initialization-matched seed-42 arms are trained from fresh weights with
   every other ingredient held fixed. Only ``config.memory.top_k`` differs.

B. Does DINO nearest-neighbour selection affect the trained model's output?
   The unchanged selected top-3 checkpoint is evaluated under four retrieval
   interventions that always supply three sources and never touch a weight.

Neither procedure loads the sealed test split.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .config import V5Config
from .data import dataset, load_manifest
from .material_routed_contact import load_final_material_routed_path
from .memory import V5MemoryBank, V5MemoryFirstModule
from .model import V4InteractionEncoder
from .provenance import file_sha256
from .staging import module_sha256
from .training import (
    CausalDirectionalMultiBounceMemoryFirstStageV4,
    TrainOptions,
    material_routed_deformation_step,
    train_material_routed_deformation,
)


ABLATION_NAME = "topk_dino_retrieval_ablation_v1"
ARM_STAGE = "topk_dino_retrieval_ablation_v1_arm"
SELECTED_STAGE = "material_routed_causal_directional_multibounce_v4"

# Fixed-checkpoint attribution conditions, in the handover's order.
INTERVENTIONS = (
    "nearest",
    "random",
    "farthest",
    "permuted_query_descriptor",
)

# Training budgets for part A. Both arms always share one budget, so the
# comparison stays matched however far it is trained; the budget only decides
# how far that is. "full" is the selected system's production recipe, about
# four GPU-hours per arm from the selected run's 97 recorded epochs.
#
# "light" is the default and shortens only the epoch cap, keeping draws per
# epoch, learning rate and plateau schedule identical to production so the
# arms follow a genuine prefix of that recipe. Its 12,800 draws per arm land
# where the selected run's validation curve has flattened to within roughly
# 8% of its eventual best; cutting further reaches a regime where that curve
# was still above 25% and non-monotonic, so a top-1/top-3 gap measured there
# would mostly be noise. Holding draws per epoch at 320 is also cheaper per
# unit of optimization than halving them, because the full validation pass
# that drives checkpoint selection runs once per epoch either way.
BUDGETS = {
    "light": TrainOptions(
        epochs=40, draws_per_epoch=320, learning_rate=3e-4, patience=12,
        accumulation=4, lr_plateau_patience=3, lr_plateau_factor=0.5,
        min_learning_rate=1e-6,
    ),
    "full": TrainOptions(
        epochs=120, draws_per_epoch=320, learning_rate=3e-4, patience=20,
        accumulation=4, lr_plateau_patience=3, lr_plateau_factor=0.5,
        min_learning_rate=1e-6,
    ),
}
DEFAULT_BUDGET = "light"


# Metrics reported for every arm and every intervention.
REPORTED_METRICS = (
    "objective",
    "causal_envelope",
    "envelope_correlation",
    "peak_deformation_fraction",
    "peak_timing_error_frames",
    "compression_direction",
    "restoration_direction",
    "contact_energy_share_shortfall",
    "contact_energy_fraction",
    "top_no_down",
    "temporal_smoothness",
    "spatial_smoothness",
    "preimpact",
    "restore_or_terminal",
    "peak_band",
    "strain_cap",
    "precontact_deformation_fraction",
    "soft_route_fraction",
    "uncertain_route_fraction",
    "causal_bounce_count",
)


# --------------------------------------------------------------------------
# Deterministic helpers
# --------------------------------------------------------------------------

def stable_seed(*parts: object) -> int:
    """Process-independent seed from arbitrary parts.

    ``hash()`` on strings is salted per interpreter, so every deterministic
    choice in this experiment derives from SHA-256 instead.
    """
    digest = hashlib.sha256("\x1f".join(str(part) for part in parts).encode())
    return int.from_bytes(digest.digest()[:8], "big")


def deterministic_derangement(items: list[str], seed: int) -> dict[str, str]:
    """A fixed-point-free permutation of ``items``, reproducible from ``seed``."""
    ordered = sorted(items)
    if len(ordered) < 2:
        raise ValueError("a derangement needs at least two query UIDs")
    generator = random.Random(seed)
    for _ in range(64):
        shuffled = ordered[:]
        generator.shuffle(shuffled)
        if all(left != right for left, right in zip(ordered, shuffled)):
            return dict(zip(ordered, shuffled))
    # Deterministic fallback: a single cyclic shift is always fixed-point free.
    return dict(zip(ordered, ordered[1:] + ordered[:1]))


@torch.no_grad()
def uid_query_descriptors(source) -> dict[str, Tensor]:
    """One masked-mean DINO descriptor per UID, fixed across its rollouts.

    The first row of each UID in dataset order defines the descriptor, so every
    rollout of an object receives the same retrieval decision.
    """
    descriptors: dict[str, Tensor] = {}
    for uid in sorted(source.uids):
        row = source[min(source.by_uid[uid])]
        descriptors[uid] = V5MemoryBank.query_descriptor(
            row["dino"], row["dino_valid"] & row["input_mask"],
        )
    return descriptors


def build_source_map(
    bank: V5MemoryBank, descriptors: dict[str, Tensor],
    mode: str, k: int, seed: int,
) -> dict[str, list[str]]:
    """Fixed per-UID source selection for one intervention.

    Every mode excludes the query UID itself and draws only from the permitted
    training bank, so leave-one-UID-out protection survives each intervention.
    """
    if mode not in INTERVENTIONS:
        raise ValueError(f"unknown retrieval intervention: {mode}")
    if k < 1:
        raise ValueError("retrieval k must be positive")
    lookup = dict(descriptors)
    if mode == "permuted_query_descriptor":
        permutation = deterministic_derangement(
            sorted(descriptors), stable_seed(seed, "permuted_query_descriptor"),
        )
        lookup = {uid: descriptors[permutation[uid]] for uid in descriptors}
    selection: dict[str, list[str]] = {}
    for uid in sorted(descriptors):
        if mode == "random":
            candidates = sorted(
                candidate for candidate in bank.permitted_uids if candidate != uid
            )
            if len(candidates) < k:
                raise ValueError("insufficient leave-one-UID-out sources")
            selection[uid] = sorted(random.Random(
                stable_seed(seed, "random", uid),
            ).sample(candidates, k))
            continue
        ranked = bank.rank_candidates(uid, lookup[uid])
        if len(ranked) < k:
            raise ValueError("insufficient leave-one-UID-out sources")
        chosen = ranked[:k] if mode != "farthest" else list(reversed(ranked))[:k]
        selection[uid] = [candidate for _, candidate in chosen]
    return selection


def fixed_map_selector(source_map: dict[str, list[str]]):
    """Selector that gives every rollout of a UID the same sources."""

    def select(batch) -> list[list[str]]:
        return [list(source_map[uid]) for uid in batch["uid"]]

    return select


# --------------------------------------------------------------------------
# Arm configuration and training
# --------------------------------------------------------------------------

def arm_config(config: V5Config, k: int) -> V5Config:
    """Production config at k=3; the named experimental path otherwise."""
    if k == int(config.memory.top_k) and k == 3:
        return config
    return replace(
        config,
        memory=replace(
            config.memory, top_k=int(k), experimental_variable_top_k=True,
        ),
    )


@dataclass(frozen=True)
class SelectedInputs:
    """Upstream artifacts the ablation reads but must never modify."""

    manifest: str = "data/manifests/deformation_pure_cohorts_v1_candidate.json"
    config: str = "config/deformation_stage1_v1.json"
    global_checkpoint: str = (
        "runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
    )
    rigid_checkpoint: str = (
        "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged"
        "/linear/seed42/best.pt"
    )
    gate_checkpoint: str = (
        "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt"
    )
    gate_metrics: str = (
        "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json"
    )
    bank: str = (
        "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt"
    )
    selected_checkpoint: str = (
        "runs/material_routed_deformation_directional_mvp_v4_multibounce"
        "/seed42/best.pt"
    )

    def paths(self) -> dict[str, str]:
        return dict(vars(self))

    def hashes(self) -> dict[str, str]:
        return {
            name: file_sha256(path) for name, path in sorted(self.paths().items())
        }

    def thresholds(self) -> tuple[float, float]:
        routing = json.loads(Path(self.gate_metrics).read_text())["routing"]
        return float(routing["rigid_threshold"]), float(routing["soft_threshold"])


def train_arm(
    root, output: Path, k: int, seed: int, inputs: SelectedInputs,
    options: TrainOptions, device: str = "cpu",
) -> dict:
    """Train one retrieval arm and report its initial-weight fingerprints."""
    manifest = load_manifest(inputs.manifest)
    base = V5Config.from_dict(json.loads(Path(inputs.config).read_text()))
    config = arm_config(base, k)
    rigid_threshold, soft_threshold = inputs.thresholds()
    initial: dict[str, str] = {}

    def record(interaction, memory) -> None:
        initial["interaction"] = module_sha256(interaction)
        initial["memory"] = module_sha256(memory)

    output = Path(output)
    score = train_material_routed_deformation(
        root, manifest, output, seed,
        inputs.global_checkpoint, inputs.rigid_checkpoint,
        inputs.gate_checkpoint, rigid_threshold, soft_threshold, inputs.bank,
        config=config, options=options, device=device,
        on_modules_initialized=record,
    )
    # Confirm the no-warm-start guarantee from the artifact itself, not just
    # from this process: a resumed arm may have been started by an earlier
    # invocation, and only the checkpoint records how that one initialized.
    recorded = torch.load(
        output / "best.pt", map_location="cpu", weights_only=False,
    ).get("metadata", {})
    fresh = {
        key: recorded.get(key) for key in
        ("interaction_initialization", "deformation_initialization")
    }
    if set(fresh.values()) != {"fresh_random"}:
        raise ValueError(f"arm top{k} was not trained from fresh weights: {fresh}")
    return {
        "arm": f"top{k}",
        "retrieval_top_k": int(k),
        "seed": int(seed),
        "output": str(output),
        "best_validation_objective": float(score),
        "initial_parameter_sha256": dict(initial),
        "initialization_policy": fresh,
        "retrieval_policy": recorded.get("retrieval_policy"),
        "bank_content_sha256": recorded.get("bank_content_sha256"),
        "config": config.to_dict(),
        "options": dict(options.__dict__),
        "sealed_test_used": False,
    }


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def build_stage(
    config: V5Config, inputs: SelectedInputs, device: str = "cpu",
) -> tuple:
    """Frozen routed path plus fresh interaction/memory modules to be loaded."""
    device = torch.device(device)
    rigid_threshold, soft_threshold = inputs.thresholds()
    routed_path, routed_states = load_final_material_routed_path(
        config, inputs.global_checkpoint, inputs.rigid_checkpoint,
        inputs.gate_checkpoint, rigid_threshold, soft_threshold, device,
    )
    interaction = V4InteractionEncoder(
        config.model.interaction_dim, config.model.blocks,
        config.model.dropout, physical_dim=config.model.hidden_dim,
    ).to(device)
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim, heads=config.model.heads,
        normalized_bound=1.0,
    ).to(device)
    stage = CausalDirectionalMultiBounceMemoryFirstStageV4(
        routed_path, interaction, memory,
    ).to(device)
    return stage, routed_path, interaction, memory, routed_states


def load_stage_weights(
    stage, checkpoint: str | Path, expected_stages: tuple[str, ...],
    device: str = "cpu",
) -> dict:
    """Load a deformation checkpoint without altering the file on disk."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if state.get("contract") != "v5_random_initialization_stage_v1":
        raise ValueError(f"unsupported deformation checkpoint: {checkpoint}")
    if state.get("stage") not in expected_stages:
        raise ValueError(
            f"checkpoint stage {state.get('stage')!r} is not one of {expected_stages}"
        )
    if state.get("architecture_contract") != stage.contract_version:
        raise ValueError("checkpoint architecture does not match selected v4")
    stage.load_state_dict(state["model"], strict=True)
    stage.eval()
    return state


@torch.no_grad()
def evaluate_condition(
    stage, routed_path, interaction, memory, bank, config, loader, selector,
    device: str = "cpu", baseline_predictions: dict[str, Tensor] | None = None,
    keep_predictions: bool = False, require_fixed_sources: bool = False,
) -> dict:
    """Score one retrieval condition over a loader with frozen weights.

    Returns aggregate metrics, per-UID means, the sources each UID received and,
    when a baseline is supplied, the RMS change in predicted canonical
    deformation relative to that baseline.

    ``require_fixed_sources`` enforces the attribution requirement that every
    rollout of an object receives the same sources. Arm evaluation leaves it
    off, because a trained arm is scored under the same per-rollout
    leave-one-UID-out retrieval it was trained and selected with.
    """
    device = torch.device(device)
    stage.eval()
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    per_uid: dict[str, dict[str, list[float]]] = {}
    retrieved: dict[str, list[str]] = {}
    varying_uids: set[str] = set()
    predictions: dict[str, Tensor] = {}
    change_square_sum = 0.0
    magnitude_square_sum = 0.0
    magnitude_entries = 0
    baseline_square_sum = 0.0
    change_entries = 0
    radius_normalized_change: list[float] = []
    rollouts = 0
    for raw in loader:
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in raw.items()
        }
        total, metrics, predicted, routed, selected = material_routed_deformation_step(
            batch, routed_path, interaction, memory, bank, config, selector,
        )
        uid = batch["uid"][0]
        episode = batch["episode_id"][0]
        retrieved.setdefault(uid, list(selected[0]))
        if retrieved[uid] != list(selected[0]):
            if require_fixed_sources:
                raise RuntimeError(
                    f"retrieval for {uid} is not fixed across its rollouts"
                )
            varying_uids.add(uid)
        values = {"objective": float(total.detach())}
        values.update({
            name: float(value.detach())
            for name, value in metrics.items()
            if not name.startswith("uid_")
        })
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
            per_uid.setdefault(uid, {}).setdefault(name, []).append(value)
        mask = batch["input_mask"][0]
        frames = predicted.shape[1]
        entries = int(mask.sum()) * frames
        magnitude_square_sum += float(predicted[0].square().sum())
        magnitude_entries += entries
        if keep_predictions:
            predictions[episode] = predicted.detach().to("cpu")
        if baseline_predictions is not None:
            base = baseline_predictions[episode].to(predicted)
            delta = predicted - base
            change_square_sum += float(delta.square().sum())
            baseline_square_sum += float(base.square().sum())
            change_entries += entries
            radius = float(routed.radius[0])
            radius_normalized_change.append(
                math.sqrt(float(delta.square().sum()) / max(entries, 1)) / radius
            )
        rollouts += 1
    if not rollouts:
        raise ValueError("evaluation loader produced no rollouts")
    aggregate = {name: totals[name] / counts[name] for name in sorted(totals)}
    missing = [name for name in REPORTED_METRICS if name not in aggregate]
    if missing:
        raise RuntimeError(f"the ablation objective did not report {missing}")
    uid_means = {
        uid: {name: sum(values) / len(values) for name, values in sorted(rows.items())}
        for uid, rows in sorted(per_uid.items())
    }
    # The handover asks for UID-balanced metrics: average per UID first, then
    # across UIDs, so an object with more rollouts does not weigh more. The
    # rollout mean is kept alongside because that is the quantity the training
    # loop records as the validation objective.
    uid_balanced = {
        name: sum(rows[name] for rows in uid_means.values()) / len(uid_means)
        for name in aggregate
    }
    result = {
        "rollouts": rollouts,
        "uids": len(uid_means),
        "rollouts_per_uid": {
            uid: len(rows["objective"]) for uid, rows in sorted(per_uid.items())
        },
        "metrics": uid_balanced,
        "rollout_mean_metrics": aggregate,
        "per_uid_metrics": uid_means,
        "retrieved_uids": {uid: retrieved[uid] for uid in sorted(retrieved)},
        "retrieval_fixed_per_uid": not varying_uids,
        "uids_with_varying_sources": sorted(varying_uids),
        "sources_per_query": sorted({len(value) for value in retrieved.values()}),
        "predicted_deformation_rms_m": math.sqrt(
            magnitude_square_sum / max(magnitude_entries, 1),
        ),
        "sealed_test_used": False,
    }
    if baseline_predictions is not None:
        result["rms_change_vs_baseline_m"] = math.sqrt(
            change_square_sum / max(change_entries, 1),
        )
        result["baseline_rms_m"] = math.sqrt(
            baseline_square_sum / max(change_entries, 1),
        )
        result["relative_rms_change"] = (
            math.sqrt(change_square_sum / max(baseline_square_sum, 1e-30))
        )
        result["mean_rms_change_per_radius"] = (
            sum(radius_normalized_change) / len(radius_normalized_change)
        )
    if keep_predictions:
        result["_predictions"] = predictions
    return result


def paired_uid_comparison(
    left: dict, right: dict, metric: str = "objective",
) -> dict:
    """Per-UID paired differences (left minus right) for one metric."""
    shared = sorted(set(left["per_uid_metrics"]) & set(right["per_uid_metrics"]))
    if not shared:
        raise ValueError("no shared UIDs to compare")
    differences = {
        uid: left["per_uid_metrics"][uid][metric] - right["per_uid_metrics"][uid][metric]
        for uid in shared
    }
    values = sorted(differences.values())
    middle = len(values) // 2
    return {
        "metric": metric,
        "uids": len(shared),
        "per_uid_difference": differences,
        "mean_difference": sum(values) / len(values),
        "median_difference": (
            values[middle] if len(values) % 2
            else 0.5 * (values[middle - 1] + values[middle])
        ),
        "uids_favouring_left": sum(1 for value in values if value < 0),
        "uids_favouring_right": sum(1 for value in values if value > 0),
        "uids_tied": sum(1 for value in values if value == 0),
    }


def validation_loader(root, manifest, seed: int = 42) -> DataLoader:
    """Pure-soft validation rollouts. The sealed test split is never opened."""
    source = dataset(root, manifest, "validation", families=("soft_body",), seed=seed)
    return DataLoader(source, batch_size=1, shuffle=False, num_workers=0)


def load_bank(
    inputs: SelectedInputs, root, manifest, config: V5Config, seed: int = 42,
) -> V5MemoryBank:
    """The frozen Single-0 bank, scoped to the permitted pure-soft train UIDs."""
    train_source = dataset(root, manifest, "train", families=("soft_body",), seed=seed)
    bank = V5MemoryBank.load(inputs.bank, train_source.uids)
    if bank.variant != "single_0":
        raise ValueError("the retrieval ablation requires the Single-0 soft bank")
    if len(bank.permitted_uids) != config.memory.permitted_uids:
        raise ValueError(
            "memory bank UID count does not match config.memory.permitted_uids"
        )
    return bank


@torch.no_grad()
def run_fixed_checkpoint_interventions(
    root, inputs: SelectedInputs, seed: int = 42, device: str = "cpu",
    max_batches: int | None = None,
) -> dict:
    """Part B: four retrieval interventions on the unchanged selected weights."""
    manifest = load_manifest(inputs.manifest)
    config = V5Config.from_dict(json.loads(Path(inputs.config).read_text()))
    k = int(config.memory.top_k)
    if k != 3:
        raise ValueError("the attribution test must retain three sources")
    before = inputs.hashes()
    loader = validation_loader(root, manifest, seed)
    if max_batches is not None:
        loader = _truncated(loader, max_batches)
    bank = load_bank(inputs, root, manifest, config, seed)
    stage, routed_path, interaction, memory, _ = build_stage(config, inputs, device)
    state = load_stage_weights(
        stage, inputs.selected_checkpoint, (SELECTED_STAGE,), device,
    )
    descriptors = uid_query_descriptors(loader.dataset)
    conditions: dict[str, dict] = {}
    baseline_predictions: dict[str, Tensor] | None = None
    for mode in INTERVENTIONS:
        source_map = build_source_map(bank, descriptors, mode, k, seed)
        result = evaluate_condition(
            stage, routed_path, interaction, memory, bank, config, loader,
            fixed_map_selector(source_map), device,
            baseline_predictions=baseline_predictions,
            keep_predictions=(mode == INTERVENTIONS[0]),
            require_fixed_sources=True,
        )
        if mode == INTERVENTIONS[0]:
            baseline_predictions = result.pop("_predictions")
        result["intervention"] = mode
        result["retains_three_sources"] = result["sources_per_query"] == [k]
        conditions[mode] = result
    after = inputs.hashes()
    if before != after:
        raise RuntimeError("a protected upstream artifact changed during evaluation")
    return {
        "procedure": "fixed_checkpoint_dino_attribution",
        "checkpoint": inputs.selected_checkpoint,
        "checkpoint_validation_objective": float(state.get("validation", math.nan)),
        "checkpoint_stage": state.get("stage"),
        "retrieval_top_k": k,
        "model_weights_changed": False,
        "conditions": conditions,
        "protected_input_sha256": after,
        "sealed_test_used": False,
    }


def _truncated(loader: DataLoader, max_batches: int):
    """A short deterministic prefix of a loader, for CPU smoke tests only."""

    class _Prefix:
        def __init__(self, inner, limit):
            self.inner, self.limit = inner, limit
            self.source = inner.dataset
            self.dataset = inner.dataset

        def __iter__(self):
            for index, batch in enumerate(self.inner):
                if index >= self.limit:
                    return
                yield batch

        def __len__(self):
            return min(self.limit, len(self.inner))

    return _Prefix(loader, max_batches)
