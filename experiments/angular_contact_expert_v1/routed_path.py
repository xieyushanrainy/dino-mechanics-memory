"""Router that preserves the rigid expert's rotation (P0.4, lock 2).

`material_routed_contact.FinalMaterialRoutedRigidPath` routes `position` and
`com` per object but returns `rotation=global_output.rotation` unconditionally
(`material_routed_contact.py:116`). Today that is inert, because the selected V3
expert is trained linear-only with `axis_angle` frozen at its zero
initialisation, so `angle_delta == 0` and `R_expert == R_global`.

The moment the angular path is trained, that line stops being inert and becomes
a correctness bug: `_unified_v3_forward` builds `position` from the expert's own
rotation via `_project`, so returning the expert's `position` alongside the
global `rotation` would describe two different poses.

This subclass routes rotation the same way position and com are already routed,
and asserts the three agree. Deployed `src/` is untouched.
"""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from dino_mechanics_memory.material_routed_contact import (
    FinalMaterialRoutedRigidPath,
    RoutedContactOutput,
)


def pose_consistency_error(output: RoutedContactOutput) -> Tensor:
    """max |position - (com + shape @ rotation)|, normalised by radius.

    The invariant that the unrouted rotation silently breaks. Cheap enough to
    assert on every validation batch.
    """
    reconstructed = output.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", output.reference_shape, output.rotation,
    )
    return (
        (output.position - reconstructed).abs().amax()
        / output.radius.amax().clamp_min(1e-8)
    )


class RotationPreservingRoutedPath(FinalMaterialRoutedRigidPath):
    """Routes rotation with position and com instead of hardcoding global."""

    contract_version = "material_routed_rigid_path_angular_v1"

    def __init__(self, *args, assert_consistency: bool = True,
                 consistency_tolerance: float = 1e-3, **kwargs):
        super().__init__(*args, **kwargs)
        self.assert_consistency = bool(assert_consistency)
        self.consistency_tolerance = float(consistency_tolerance)

    def forward(self, **inputs) -> RoutedContactOutput:
        output = super().forward(**inputs)
        rigid_route = (output.route == 0)[:, None, None, None]
        routed = replace(
            output,
            rotation=torch.where(
                rigid_route, output.rigid_output.rotation, output.global_output.rotation,
            ),
        )
        if self.assert_consistency:
            error = float(pose_consistency_error(routed))
            if error > self.consistency_tolerance:
                raise AssertionError(
                    "routed position, com and rotation describe different poses "
                    f"(max normalised error {error:.3e}); the expert's position "
                    "must be reconstructed from the rotation that is returned"
                )
        return routed
