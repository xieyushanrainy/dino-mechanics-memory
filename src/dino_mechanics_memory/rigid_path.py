from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .contact_corrector import (
    AngularContactOutput,
    ContactCorrectionOutput,
    GaussianAngularContactCorrector,
    GaussianContactRigidCorrector,
)
from .floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from .model import centered_reference


@dataclass
class SelectedRigidOutput:
    """Outputs from the frozen global -> linear -> angular rigid path."""

    position: Tensor
    com: Tensor
    rotation: Tensor
    physical_hidden: Tensor
    reference_shape: Tensor
    radius: Tensor
    global_output: object
    linear_output: ContactCorrectionOutput
    angular_output: AngularContactOutput


class SelectedRigidPath(nn.Module):
    """Execute the selected corrected rigid path without target-time inputs.

    All learned inputs are derived from the two observed frames and static
    scene data. The two correctors advance recurrently in prediction order.
    """

    contract_version = "selected_rigid_linear_angular_v1"

    def __init__(
        self,
        physical: nn.Module,
        linear: GaussianContactRigidCorrector,
        angular: GaussianAngularContactCorrector,
    ):
        super().__init__()
        self.physical = physical
        self.linear = linear
        self.angular = angular

    def forward(self, **inputs) -> SelectedRigidOutput:
        global_output = self.physical(**inputs)
        reference_shape, observed_com, radius = centered_reference(
            inputs["x1"], inputs["input_mask"],
        )
        boundaries = (
            {key: inputs[key] for key in BOUNDARY_KEYS}
            if all(key in inputs for key in BOUNDARY_KEYS)
            else floor_as_boundary(inputs["floor_z"])
        )
        linear_output = self.linear(
            global_output.com,
            global_output.rotation,
            reference_shape,
            global_output.physical_hidden,
            inputs["input_mask"],
            radius,
            observed_com,
            **boundaries,
        )
        angular_output = self.angular(
            linear_output.com,
            global_output.rotation,
            reference_shape,
            global_output.physical_hidden,
            inputs["input_mask"],
            radius,
            **boundaries,
        )
        return SelectedRigidOutput(
            position=angular_output.position,
            com=angular_output.com,
            rotation=angular_output.rotation,
            physical_hidden=global_output.physical_hidden,
            reference_shape=reference_shape,
            radius=radius,
            global_output=global_output,
            linear_output=linear_output,
            angular_output=angular_output,
        )
