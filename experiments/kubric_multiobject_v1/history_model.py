"""The two-pass trunk, widened to accept extra observed frames.

WHY A SUBCLASS RATHER THAN AN EDIT
The shared model is the baseline every earlier result was measured against, and
its 20-feature input contract is what 21 experiments' checkpoints load. This adds
history as extra input channels and changes nothing else, so at
`history_frames=0` it is the original model exactly -- same parameter count, same
features, same numbers.

WHAT IS AND IS NOT VARIED
Only the INPUT gains information. The ballistic COM prior and the rigid rotation
prior are still built from the last two observed frames alone, so the sweep
measures what extra history buys the *network*, not what a better analytic prior
buys. Letting the prior improve too would confound the two.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from dino_mechanics_memory.canonical_geometry import rotation_matrix_to_vector

from experiments.rotation_rigid_prior_twopass_v1.model import (
    RigidPriorTwoPassPhysicalModel, _masked_step_rotation,
)


class HistoryTwoPassModel(RigidPriorTwoPassPhysicalModel):
    """Two-pass trunk conditioned on `history_frames` frames before x0."""

    def __init__(self, *args, history_frames: int = 0,
                 rotation_history: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_frames = int(history_frames)
        self.rotation_history = bool(rotation_history)
        if self.history_frames:
            # Per extra frame: its position relative to x1, and its step to the
            # next frame. Both radius-free here; the trunk normalises downstream.
            extra = 6 * self.history_frames
            if self.rotation_history:
                # Plus the Kabsch rotation increment across each observed step,
                # as an axis-angle vector broadcast to every point. The linear
                # probe was handed exactly this and reached +0.596 where raw
                # frames reached +0.292; the model has the same information in
                # its point positions but may not be extracting it.
                extra += 3 * (self.history_frames + 1)
            first = self.initial_node[0]
            widened = nn.Linear(first.in_features + extra, first.out_features)
            with torch.no_grad():
                widened.weight.zero_()
                widened.weight[:, : first.in_features].copy_(first.weight)
                widened.bias.copy_(first.bias)
            self.initial_node[0] = widened
            self.contract_version += f"_history{self.history_frames}"

    def forward(self, **inputs) -> object:
        history = inputs.pop("history", None)
        if not self.history_frames:
            return super().forward(**inputs)
        if history is None or history.shape[1] != self.history_frames:
            raise ValueError(
                f"history must have {self.history_frames} frames, got "
                f"{None if history is None else history.shape[1]}"
            )
        # Stash the extra channels; `_history_features` is read inside the
        # patched node assembly below.
        x0, x1 = inputs["x0"], inputs["x1"]
        observed = torch.cat((history, x0[:, None], x1[:, None]), 1)  # [B,k+2,N,3]
        relative = history - x1[:, None]                       # [B,k,N,3]
        # Step from each history frame to the next observed frame, so the last
        # history frame steps into x0 rather than skipping it.
        step = (observed[:, 1:] - observed[:, :-1])[:, : history.shape[1]]
        channels = [
            relative.permute(0, 2, 1, 3).reshape(*x1.shape[:2], -1),
            step.permute(0, 2, 1, 3).reshape(*x1.shape[:2], -1),
        ]
        if self.rotation_history:
            mask = inputs["input_mask"]
            increments = []
            for index in range(observed.shape[1] - 1):
                rotation = _masked_step_rotation(
                    observed[:, index], observed[:, index + 1], mask,
                )
                increments.append(rotation_matrix_to_vector(rotation))
            angular = torch.cat(increments, -1)              # [B, 3*(k+1)]
            channels.append(
                angular[:, None].expand(-1, x1.shape[1], -1)
            )
        self._history_features = torch.cat(channels, -1)
        try:
            return super().forward(**inputs)
        finally:
            self._history_features = None


def _patched_initial_node(module: nn.Module):
    """Append history channels to the node features, if any are staged.

    The parent builds its 20-channel node tensor inline in `forward`, so the
    cleanest non-invasive hook is to wrap the first Linear: it is the only
    consumer of those channels.
    """
    original = module.initial_node[0]

    class Widened(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = original

        def forward(self, nodes: Tensor) -> Tensor:
            extra = getattr(module, "_history_features", None)
            if extra is not None:
                nodes = torch.cat((nodes, extra), -1)
            return self.inner(nodes)

    module.initial_node[0] = Widened()


def build_history_model(config, device, history_frames: int = 0,
                        visual_dim: int = 0, frames: int = 16,
                        rotation_history: bool = False):
    values = config.model
    model = HistoryTwoPassModel(
        hidden_dim=values.hidden_dim,
        frames=frames,
        dropout=values.dropout,
        blocks=values.blocks,
        heads=values.heads,
        boundary_message_dim=values.boundary_message_dim,
        boundary_top_k=values.boundary_top_k,
        visual_dim=visual_dim,
        history_frames=history_frames,
        rotation_history=rotation_history,
    )
    if history_frames:
        _patched_initial_node(model)
    return model.to(device)
