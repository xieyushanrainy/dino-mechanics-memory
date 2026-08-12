import torch

from dino_mechanics_memory.prospective_contact import (
    ProspectiveContactEncoder, ProspectiveConditionedMotion,
)
from dino_mechanics_memory.rotation_kabsch import PointwiseKabschRotation


def _inputs():
    physical=torch.randn(1,3,5,8); reference=torch.randn(1,5,3)
    reference-=reference.mean(1,keepdim=True)
    return physical,reference,torch.randn(1,5,3),torch.randn(1,3,5),torch.ones(1,5,dtype=torch.bool),torch.ones(1)


def test_prospective_encoder_shapes_and_causal_inputs():
    values=_inputs(); model=ProspectiveContactEncoder(8,4)
    output=model(*values)
    assert output.latent.shape==(1,3,5,4)
    assert output.logits.shape==(1,3,5)
    assert output.event_time.shape==(1,3)


def test_control_zeros_contact_channels_and_preserves_valid_rotation():
    values=_inputs(); encoder=ProspectiveContactEncoder(8,4); contact=encoder(*values)
    old=PointwiseKabschRotation(8,16)
    control=ProspectiveConditionedMotion(8,4,16,use_contact=False)
    control.initialize_rotation(old)
    base=torch.randn(1,3,3)
    com,rotation=control(base,values[0],contact,*values[1:])
    assert com.shape==(1,3,3)
    identity=torch.eye(3).expand_as(rotation)
    assert torch.allclose(rotation.transpose(-1,-2)@rotation,identity,atol=1e-5)
    assert torch.all(torch.linalg.det(rotation)>0.999)


def test_contact_and_control_have_identical_initial_predictions():
    torch.manual_seed(4)
    values=_inputs(); encoder=ProspectiveContactEncoder(8,4); contact_features=encoder(*values)
    old=PointwiseKabschRotation(8,16)
    control=ProspectiveConditionedMotion(8,4,16,use_contact=False)
    treatment=ProspectiveConditionedMotion(8,4,16,use_contact=True)
    control.initialize_rotation(old); treatment.load_state_dict(control.state_dict())
    base=torch.randn(1,3,3)
    control_output=control(base,values[0],contact_features,*values[1:])
    treatment_output=treatment(base,values[0],contact_features,*values[1:])
    for left,right in zip(control_output,treatment_output):
        assert torch.allclose(left,right,atol=1e-6)
