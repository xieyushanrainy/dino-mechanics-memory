from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SPLIT_CONTENT_SHA256 = "2f4add1aa6f6f68b965d031cf12bf60f981a10f628a09bdc7f75a574cd42949b"
MANIFEST_FILE_SHA256 = "ae610c7a2f38c8db6fa07fcdf535167eacf2a759767dd63ae893df0d3589214e"
SEEDS = (42, 123, 456)


@dataclass(frozen=True)
class ModelConfig:
    frames: int = 59
    hidden_dim: int = 128
    interaction_dim: int = 128
    blocks: int = 4
    heads: int = 4
    dropout: float = 0.1
    boundary_message_dim: int = 32
    boundary_top_k: int = 2

    def validate(self) -> None:
        if self.frames != 59:
            raise ValueError("V5 is fixed to the 59-frame V4.1 target horizon")
        if min(self.hidden_dim, self.interaction_dim, self.blocks, self.heads) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if self.boundary_message_dim <= 0 or self.boundary_top_k <= 0:
            raise ValueError("boundary dimensions must be positive")


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = False
    top_k: int = 3
    tokens_per_source: int = 32
    phases: tuple[int, ...] = (2, 3, 4)
    permitted_uids: int = 120
    # Named experimental path for the top-k retrieval ablation. Production
    # remains fixed at top-3; only an explicitly experimental arm may set this.
    experimental_variable_top_k: bool = False

    def validate(self) -> None:
        if self.tokens_per_source != 32:
            raise ValueError("V5 memory is fixed to top-3 and 32 tokens/source")
        if self.experimental_variable_top_k:
            if self.top_k < 1:
                raise ValueError("experimental retrieval top_k must be positive")
        elif self.top_k != 3:
            raise ValueError("V5 memory is fixed to top-3 and 32 tokens/source")
        if self.phases != (2, 3, 4):
            raise ValueError("memory may contain only onset/compression/peak phases")
        if self.permitted_uids < 4:
            raise ValueError("memory requires at least four permitted UIDs")


@dataclass(frozen=True)
class TrainingConfig:
    seeds: tuple[int, ...] = SEEDS
    base_qualification: float = 0.91098
    final_target: float = 0.7025
    split_content_sha256: str = "9e07be4ef4b737ef8d718157c72c6bcf44fabca7c31e9483f431f4b3ba4a4b97"
    allow_v4_weights: bool = False

    def validate(self) -> None:
        if self.seeds != SEEDS:
            raise ValueError(f"V5 promotion seeds are fixed to {SEEDS}")
        if self.allow_v4_weights:
            raise ValueError("V5 forbids V4 neural-weight initialization")
        if len(self.split_content_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in self.split_content_sha256
        ):
            raise ValueError("split content hash must be a lowercase SHA-256")
        if not self.final_target < self.base_qualification:
            raise ValueError("final target must be stricter than base qualification")


@dataclass(frozen=True)
class V5Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    schema_version: str = "v5_generic_boundary_kabsch_v1"

    def validate(self) -> None:
        self.model.validate()
        self.memory.validate()
        self.training.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        values = asdict(self)
        # The production serialization predates the experimental retrieval
        # switch. Emit it only when an experimental arm engages it, so selected
        # checkpoints and resume comparisons stay byte-identical.
        if not self.memory.experimental_variable_top_k:
            values["memory"].pop("experimental_variable_top_k")
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "V5Config":
        model = dict(values.get("model", {}))
        # Winning checkpoints predate removal of these architecture switches.
        # Accept only the selected values as inert serialization metadata.
        for retired in ("generic_boundaries", "kabsch_rotation"):
            if retired in model and model.pop(retired) is not True:
                raise ValueError(
                    f"retired {retired} metadata does not describe the selected architecture"
                )
        memory = dict(values.get("memory", {}))
        training = dict(values.get("training", {}))
        # Historical checkpoints serialized fields used only by removed
        # residual-memory variants. Accept, but do not retain or re-emit them.
        memory.pop("residual_bound", None)
        memory.pop("gate_logit", None)
        if "split_sha256" in training:
            training.setdefault("split_content_sha256", training.pop("split_sha256"))
        if "phases" in memory:
            memory["phases"] = tuple(memory["phases"])
        if "seeds" in training:
            training["seeds"] = tuple(training["seeds"])
        config = cls(
            model=ModelConfig(**model),
            memory=MemoryConfig(**memory),
            training=TrainingConfig(**training),
            schema_version=values.get("schema_version", "v5_generic_boundary_kabsch_v1"),
        )
        config.validate()
        return config

    def reject_checkpoint(self, checkpoint: str | Path | None) -> None:
        if checkpoint is not None:
            raise ValueError("V5 components must start from random weights; checkpoint initialization is forbidden")
