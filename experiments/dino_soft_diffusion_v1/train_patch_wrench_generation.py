#!/usr/bin/env python3
"""E14b: jointly diffuse contact-patch moments and a mechanics-coupled wrench."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .audit_e14_patch_wrench_targets import rotation_vector
from .contact_model import ContactDeformationAutoencoder
from .coupled_generation import decode_contact_state
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .patch_wrench_generation import (
    PATCH_WRENCH_DIM, PatchWrenchDenoiser, PatchWrenchFeedbackDenoiser,
    DynamicPointPressureDecoder, GeometryWrenchFeedback, PointPressureDecoder,
    covariance_to_state, decode_patch_wrench, inverse_3x3, state_to_covariance,
)
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import (
    add_dissipation_targets, decode_deformation, deformation_metrics,
    dissipative_physics_losses, normalize_contact, targets,
)
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


DEG = 180 / math.pi


def angular_change(rotation: torch.Tensor) -> torch.Tensor:
    """World angular-velocity change at centre frames for row-vector rotations."""
    relative = torch.einsum("btij,btkj->btik", rotation[:, 1:], rotation[:, :-1])
    omega = -rotation_vector(relative)
    return omega[:, 1:] - omega[:, :-1]


@torch.no_grad()
def patch_wrench_targets(data, patch_tolerance=.03, contact_tolerance=.05):
    reference = data["point_reference"].float(); radius = data["radius"].float().clamp_min(1e-6)
    local = reference[:, None] + data["deformation"].float()
    world_relative = torch.einsum("btni,btij->btnj", local, data["rotation"].float())
    world = data["com"][:, :, None] + radius[:, None, None, None] * world_relative
    valid_point = data["point_valid"][:, None] & data["target_point_valid"]
    floor = data["physics_boundary_point"][:, 0, 2].float()
    gap = ((world[..., 2] - floor[:, None, None]) / radius[:, None, None]).masked_fill(~valid_point, torch.inf)
    minimum = gap.amin(-1)
    geometric = (minimum <= contact_tolerance) & data["valid"]
    active = data["physics_contact"].bool() & data["valid"].bool() & geometric
    patch = valid_point & (gap <= minimum[..., None] + patch_tolerance) & active[..., None]
    weight = patch.float() / patch.sum(-1).clamp_min(1)[..., None]
    centroid = torch.einsum("btn,btni->bti", weight, local)
    centered = local - centroid[:, :, None]
    covariance = torch.einsum("btn,btni,btnj->btij", weight, centered, centered)
    default_covariance = 1e-3 * torch.eye(3)[None, None]
    covariance = torch.where(active[..., None, None], covariance, default_covariance)

    com_normalized = data["com"].float() / radius[:, None, None]
    acceleration = com_normalized[:, 2:] - 2 * com_normalized[:, 1:-1] + com_normalized[:, :-2]
    centre_active = active[:, 1:-1]
    centre_valid = data["valid"][:, 1:-1]
    gravity = []
    for episode in range(len(active)):
        airborne = (~centre_active[episode]) & centre_valid[episode]
        sample = acceleration[episode, airborne]
        gravity.append(sample.median(0).values if len(sample) else acceleration[episode].median(0).values)
    gravity = torch.stack(gravity)
    impulse_centre = acceleration - gravity[:, None]
    impulse_centre[..., 2].clamp_min_(0)
    impulse_centre *= centre_active[..., None]
    impulse = torch.zeros_like(data["com"]); impulse[:, 1:-1] = impulse_centre

    delta_omega = angular_change(data["rotation"].float())
    r = world_relative[:, 1:-1]
    eye = torch.eye(3)[None, None, None]
    inertia = (
        (r.square().sum(-1)[..., None, None] * eye - r[..., :, None] * r[..., None, :])
        * valid_point[:, 1:-1, :, None, None]
    ).sum(2) / valid_point[:, 1:-1].sum(-1).clamp_min(1)[..., None, None]
    torque = torch.einsum("btij,btj->bti", inertia, delta_omega)
    geometric_world = torch.einsum("bti,btij->btj", centroid[:, 1:-1], data["rotation"][:, 1:-1].float())
    norm2 = impulse_centre.square().sum(-1, keepdim=True)
    pressure_world = (
        torch.linalg.cross(impulse_centre, torque) / norm2.clamp_min(1e-5)
        + impulse_centre * (impulse_centre * geometric_world).sum(-1, keepdim=True) / norm2.clamp_min(1e-5)
    )
    reliable = centre_active & (norm2.squeeze(-1) > 1e-4)
    pressure_world = torch.where(reliable[..., None], pressure_world, geometric_world)
    pressure_local = torch.einsum(
        "bti,btji->btj", pressure_world, data["rotation"][:, 1:-1].float(),
    )
    offset = pressure_local - centroid[:, 1:-1]
    length = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    pressure_local = centroid[:, 1:-1] + offset * (.6 / length.clamp_min(.6))
    pressure = centroid.clone(); pressure[:, 1:-1] = pressure_local

    candidate = valid_point & (gap <= minimum[..., None] + .08) & active[..., None]
    pressure_distance = (reference[:, None] - pressure[:, :, None]).square().sum(-1)
    dynamic_logits = (-pressure_distance / .02).masked_fill(~candidate, -1e4)
    dynamic_weight = torch.softmax(dynamic_logits, -1) * candidate
    dynamic_weight = dynamic_weight / dynamic_weight.sum(-1, keepdim=True).clamp_min(1e-8)
    fitted_centroid = torch.einsum("btn,bni->bti", dynamic_weight, reference)
    fitted_error = torch.linalg.vector_norm(fitted_centroid - pressure, dim=-1)
    impulse_strength = torch.linalg.vector_norm(impulse, dim=-1)
    reliability = (
        active.float() * (candidate.sum(-1) >= 3).float()
        * (impulse_strength / .01).clamp(0, 1) * torch.exp(-fitted_error / .2)
    )
    torque_target = torch.zeros_like(data["com"]); torque_target[:, 1:-1] = torque

    state = torch.cat((covariance_to_state(covariance), pressure, impulse), -1)
    data["gravity_normalized"] = gravity
    data["patch_active"] = active
    data["patch_weight_target"] = weight
    data["dynamic_pressure_target"] = dynamic_weight
    data["pressure_reliability"] = reliability
    data["dynamic_pressure_centroid"] = pressure
    data["target_torque_normalized"] = torque_target
    return state


def normalize_state(train, value=None):
    mean = train.mean((0, 1), keepdim=True)
    scale = train.std((0, 1), keepdim=True).clamp_min(.02)
    return ((value if value is not None else train) - mean) / scale, mean, scale


def mechanics_losses(path, contact_decoded, patch_decoded, batch, state):
    com, rotation = decode_pose(path, batch, state, torch.ones(len(path), device=path.device, dtype=torch.bool))
    radius = batch["radius"][:, None, None].clamp_min(1e-6)
    acceleration = (com[:, 2:] - 2 * com[:, 1:-1] + com[:, :-2]) / radius
    active = batch["patch_active"][:, 1:-1]
    impulse = patch_decoded[3][:, 1:-1]
    linear_target = acceleration - batch["gravity_normalized"][:, None]
    linear = F.smooth_l1_loss(impulse[active], linear_target[active]) if active.any() else impulse.sum() * 0
    airborne = (~active) & batch["valid"][:, 1:-1]
    zero = impulse[airborne].square().mean() if airborne.any() else impulse.sum() * 0

    pressure = patch_decoded[2][:, 1:-1]
    lever = torch.einsum("bti,btij->btj", pressure, rotation[:, 1:-1])
    torque = torch.linalg.cross(lever, impulse)
    reference = batch["point_reference"].float()
    local = reference[:, None].expand(-1, rotation.shape[1] - 2, -1, -1)
    r = torch.einsum("btni,btij->btnj", local, rotation[:, 1:-1])
    valid = batch["point_valid"][:, None, :, None, None]
    eye = torch.eye(3, device=path.device)[None, None, None]
    inertia = ((r.square().sum(-1)[..., None, None] * eye - r[..., :, None] * r[..., None, :]) * valid).sum(2)
    inertia = inertia / batch["point_valid"].sum(-1).clamp_min(1)[:, None, None, None]
    regularized = inertia + 1e-3 * torch.eye(3, device=path.device)
    predicted_change = torch.einsum("btij,btj->bti", inverse_3x3(regularized), torque)
    recorded_change = angular_change(rotation)
    angular = F.smooth_l1_loss(predicted_change[active], recorded_change[active]) if active.any() else torque.sum() * 0
    persistence = recorded_change[airborne].square().mean() if airborne.any() else torque.sum() * 0
    return {"linear": linear, "zero_impulse": zero, "angular": angular, "air_persistence": persistence}


def patch_loss(predicted, target, active):
    covariance_pressure = (predicted[..., :9] - target[..., :9]).square().mean(-1)
    moment = (covariance_pressure * active).sum() / active.sum().clamp_min(1)
    impulse = (predicted[..., 9:] - target[..., 9:]).square().mean()
    return moment, impulse


def covariance_area_proxy(covariance):
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)
    pair_sum = .5 * (trace.square() - (covariance * covariance.transpose(-1, -2)).sum((-1, -2)))
    return torch.sqrt(pair_sum.clamp_min(1e-10))


def patch_area_loss(predicted_covariance, target_state, active):
    target_covariance = state_to_covariance(target_state[..., :6])
    predicted_area = covariance_area_proxy(predicted_covariance)
    target_area = covariance_area_proxy(target_covariance)
    return F.smooth_l1_loss(
        predicted_area[active].log(), target_area[active].clamp_min(1e-5).log(),
    ) if active.any() else predicted_area.sum() * 0


def predicted_point_geometry(path, batch, state):
    com, rotation = decode_pose(
        path, batch, state, torch.ones(len(path), device=path.device, dtype=torch.bool),
    )
    reference = batch["point_reference"].float()
    world_relative = torch.einsum("bni,btij->btnj", reference, rotation)
    world = com[:, :, None] + batch["radius"][:, None, None, None] * world_relative
    floor = batch["physics_boundary_point"][:, 0, 2].float()
    signed_gap = (world[..., 2] - floor[:, None, None]) / batch["radius"][:, None, None].clamp_min(1e-6)
    velocity = torch.zeros_like(world_relative)
    velocity[:, 1:] = world_relative[:, 1:] - world_relative[:, :-1]
    return world_relative, signed_gap, velocity


def decode_generated_patch(patch, contact, patch_mean, patch_scale,
                           contact_mean, contact_scale, batch, pressure_decoder,
                           path=None, trajectory_state=None):
    if pressure_decoder is None:
        return decode_patch_wrench(
            patch, patch_mean, patch_scale, batch["point_reference"], batch["point_valid"],
        )
    patch_state = patch * patch_scale + patch_mean
    contact_state = contact * contact_scale + contact_mean
    if isinstance(pressure_decoder, DynamicPointPressureDecoder):
        world_relative, signed_gap, velocity = predicted_point_geometry(
            path, batch, trajectory_state,
        )
        return pressure_decoder(
            contact_state, patch_state, batch["point_reference"],
            batch["point_dino"], batch["point_valid"], world_relative,
            signed_gap, velocity,
        )
    return pressure_decoder(
        contact_state, patch_state, batch["point_reference"],
        batch["point_dino"], batch["point_valid"],
    )


def pressure_distribution_loss(decoded, batch, dynamic=False):
    active = batch["patch_active"]
    target = torch.nan_to_num(
        batch["dynamic_pressure_target"] if dynamic else batch["patch_weight_target"], nan=0.,
    )
    predicted = torch.nan_to_num(decoded[4], nan=0.).clamp_min(1e-8)
    term = torch.where(target > 0, -target * predicted.log(), torch.zeros_like(target))
    cross_entropy = torch.nan_to_num(term, nan=0., posinf=100., neginf=0.).sum(-1)
    if dynamic:
        reliability = batch["pressure_reliability"]
        return (cross_entropy * reliability).sum() / reliability.sum().clamp_min(1e-6)
    return cross_entropy[active].mean() if active.any() else cross_entropy.sum() * 0


def dynamic_wrench_supervision(decoded, path, batch, state):
    reliability = batch["pressure_reliability"]
    _, rotation = decode_pose(
        path, batch, state, torch.ones(len(path), device=path.device, dtype=torch.bool),
    )
    lever = torch.einsum("bti,btij->btj", decoded[2], rotation)
    torque = torch.linalg.cross(lever, decoded[3])
    torque_error = F.smooth_l1_loss(
        torque, batch["target_torque_normalized"], reduction="none",
    ).mean(-1)
    centroid_error = F.smooth_l1_loss(
        decoded[2], batch["dynamic_pressure_centroid"], reduction="none",
    ).mean(-1)
    denominator = reliability.sum().clamp_min(1e-6)
    return {
        "target_torque": (torque_error * reliability).sum() / denominator,
        "target_centroid": (centroid_error * reliability).sum() / denominator,
    }


def refine_with_dynamic_feedback(predicted, batch, state, patch_mean, patch_scale,
                                 contact_mean, contact_scale, pressure_decoder,
                                 geometry_feedback):
    path, contact, latent, patch = predicted
    decoded = decode_generated_patch(
        patch, contact, patch_mean, patch_scale, contact_mean, contact_scale,
        batch, pressure_decoder, path, state,
    )
    if geometry_feedback is not None:
        path, patch = geometry_feedback(path, contact, patch, decoded)
        decoded = decode_generated_patch(
            patch, contact, patch_mean, patch_scale, contact_mean, contact_scale,
            batch, pressure_decoder, path, state,
        )
    return (path, contact, latent, patch), decoded


def truncated_reverse_prediction(model, clean, start_step, unroll_steps, cond,
                                 batch, state, abar, noise, patch_mean,
                                 patch_scale, contact_mean, contact_scale,
                                 pressure_decoder, geometry_feedback,
                                 rollin_steps=0):
    """Roll into generated states, then differentiate through a short DDIM window."""
    first = torch.full(
        (len(batch["token"]),), start_step, device=clean[0].device, dtype=torch.long,
    )
    a = abar[first][:, None, None]
    current = [
        torch.sqrt(a) * value
        + torch.sqrt(1 - a) * torch.randn(value.shape, device=value.device, generator=noise)
        for value in clean
    ]
    def predict(values, index):
        step = torch.full_like(first, index)
        result = model(
            *values, step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
        )
        return refine_with_dynamic_feedback(
            result, batch, state, patch_mean, patch_scale, contact_mean,
            contact_scale, pressure_decoder, geometry_feedback,
        )

    def advance(values, predicted, index):
        next_index = index - 1
        source_a = abar[index]
        target_a = abar[next_index]
        updated = []
        for value, x0 in zip(values, predicted):
            bounded = x0.clamp(-6, 6)
            epsilon = (value - torch.sqrt(source_a) * bounded) / torch.sqrt(
                1 - source_a,
            ).clamp_min(1e-6)
            updated.append(
                torch.sqrt(target_a) * bounded + torch.sqrt(1 - target_a) * epsilon,
            )
        return updated

    for offset in range(rollin_steps):
        index = start_step - offset
        with torch.no_grad():
            predicted, _ = predict(current, index)
            current = advance(current, predicted, index)
        current = [value.detach() for value in current]

    predicted = None
    decoded = None
    differentiable_start = start_step - rollin_steps
    for offset in range(unroll_steps):
        index = max(differentiable_start - offset, 0)
        predicted, decoded = predict(current, index)
        if offset + 1 == unroll_steps or index == 0:
            break
        current = advance(current, predicted, index)
    return predicted, decoded


def make_model(args, train, state, path_state, latent_dim, device):
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    prior = ProtectedDinoPathDenoiser(
        load_c1(state, condition_dim, frames, device), 6, condition_dim,
        train["dino_global"].shape[-1], frames,
    ).to(device)
    prior.load_state_dict(path_state["model"]); prior.eval()
    model_class = PatchWrenchFeedbackDenoiser if args.feedback_resume else PatchWrenchDenoiser
    model = model_class(
        prior, latent_dim, condition_dim, train["dino_global"].shape[-1], frames,
    ).to(device)
    e13 = torch.load(args.resume, map_location="cpu", weights_only=False)
    model.load_e13(e13["model"])
    if args.feedback_resume:
        e14 = torch.load(args.feedback_resume, map_location="cpu", weights_only=False)
        model.load_state_dict(e14["model"], strict=False)
        if args.feedback_heads_only:
            for parameter in model.parameters(): parameter.requires_grad_(False)
            for module in (
                model.feedback_input, model.feedback_blocks, model.feedback_output,
                model.path_residual, model.contact, model.latent, model.patch_wrench,
            ):
                for parameter in module.parameters(): parameter.requires_grad_(True)
    return model


@torch.no_grad()
def validate(model, graph, pressure_decoder, geometry_feedback, data, clean_latent, clean_contact, clean_patch, state, abar,
             latent_mean, latent_scale, contact_mean, contact_scale, patch_mean, patch_scale,
             deformation_scale, batch_size, device):
    model.eval(); sums = {key: 0. for key in (
        "path_x0", "patch_moment", "impulse", "linear", "angular", "soft_direction",
        "soft_rmse", "rigid_leakage", "support", "relaxation", "area_log", "pressure_ce",
        "target_torque", "target_centroid",
    )}; counts = {"all": 0, "soft": 0, "rigid": 0}
    generator = torch.Generator(device=device).manual_seed(1414)
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"]); step = torch.full((size,), 29, device=device, dtype=torch.long)
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        values = (clean_path, clean_contact[start:start+size].to(device),
                  (clean_latent[start:start+size].to(device)-latent_mean)/latent_scale,
                  clean_patch[start:start+size].to(device))
        a = abar[step][:, None, None]
        noisy = [torch.sqrt(a)*v + torch.sqrt(1-a)*torch.randn(v.shape, device=device, generator=generator) for v in values]
        cond = condition(batch, state, device, null_plan_like(batch["support_condition"]))
        predicted = model(*noisy, step, cond, batch["plane_features"], batch["physics_boundary_mask"], batch["dino_global"])
        predicted, patch_decoded = refine_with_dynamic_feedback(
            predicted, batch, state, patch_mean, patch_scale, contact_mean,
            contact_scale, pressure_decoder, geometry_feedback,
        )
        path, contact, latent, patch = predicted
        contact_decoded = decode_contact_state(contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"])
        contact_decoded = (contact_decoded[0], patch_decoded[4], *contact_decoded[2:])
        deformation = decode_deformation(graph, latent*latent_scale+latent_mean, path, contact_decoded, batch, deformation_scale)
        moment, impulse = patch_loss(patch, values[3], batch["patch_active"].float())
        area_log = patch_area_loss(
            patch_decoded[1], values[3] * patch_scale + patch_mean, batch["patch_active"],
        )
        mechanics = mechanics_losses(path, contact_decoded, patch_decoded, batch, state)
        dynamic = dynamic_wrench_supervision(patch_decoded, path, batch, state)
        physics = dissipative_physics_losses(path, deformation, batch, state)
        rmse, direction, amplitude = deformation_metrics(deformation, batch); soft=batch["is_soft"]; rigid=~soft
        sums["path_x0"] += float((path-clean_path).square().mean((1,2)).sum()); sums["patch_moment"] += float(moment)*size
        sums["impulse"] += float(impulse)*size; sums["linear"] += float(mechanics["linear"])*size; sums["angular"] += float(mechanics["angular"])*size
        sums["area_log"] += float(area_log)*size
        sums["pressure_ce"] += float(pressure_distribution_loss(
            patch_decoded, batch, isinstance(pressure_decoder, DynamicPointPressureDecoder),
        ))*size
        sums["target_torque"] += float(dynamic["target_torque"])*size
        sums["target_centroid"] += float(dynamic["target_centroid"])*size
        sums["support"] += float(physics["support"])*size; sums["relaxation"] += float(physics["relaxation"])*size
        if soft.any(): sums["soft_direction"] += float(direction[soft].sum()); sums["soft_rmse"] += float(rmse[soft].sum())
        if rigid.any(): sums["rigid_leakage"] += float(amplitude[rigid].sum())
        counts["all"] += size; counts["soft"] += int(soft.sum()); counts["rigid"] += int(rigid.sum())
    model.train()
    return {key: value / max(counts["soft"] if key.startswith("soft") else counts["rigid"] if key=="rigid_leakage" else counts["all"], 1) for key,value in sums.items()}


@torch.no_grad()
def full_reverse_audit(model, graph, pressure_decoder, geometry_feedback, data, clean_patch_raw, state, abar, latent_mean, latent_scale,
                       contact_mean, contact_scale, patch_mean, patch_scale, deformation_scale,
                       batch_size, device):
    model.eval(); generator=torch.Generator(device=device).manual_seed(141421)
    aggregate={k:0. for k in ("patch_area_ratio","pressure_error_r","contact_f1","linear","angular","soft_direction","rigid_leakage","com_rmse","rotation_deg")}; n=0; active_n=0; soft_n=0; rigid_n=0
    tp=fp=fn=0.
    for start in range(0,len(data["token"]),batch_size):
        batch={k:v[start:start+batch_size].to(device) for k,v in data.items()}; size=len(batch["token"]); frames=batch["token"].shape[1]
        path=torch.randn(size,frames,6,device=device,generator=generator); contact=torch.randn(size,frames,7,device=device,generator=generator); latent=torch.randn(size,frames,latent_mean.shape[-1],device=device,generator=generator); patch=torch.randn(size,frames,PATCH_WRENCH_DIM,device=device,generator=generator)
        cond=condition(batch,state,device,null_plan_like(batch["support_condition"]))
        for index in range(len(abar)-1,-1,-1):
            step=torch.full((size,),index,device=device,dtype=torch.long)
            clean=model(path,contact,latent,patch,step,cond,batch["plane_features"],batch["physics_boundary_mask"],batch["dino_global"])
            clean,pd=refine_with_dynamic_feedback(
                clean,batch,state,patch_mean,patch_scale,contact_mean,contact_scale,
                pressure_decoder,geometry_feedback,
            ); a=abar[index]
            def update(value,x0):
                eps=(value-torch.sqrt(a)*x0)/torch.sqrt(1-a).clamp_min(1e-6)
                return torch.sqrt(abar[index-1])*x0+torch.sqrt(1-abar[index-1])*eps if index else x0
            path,contact,latent,patch=[update(v,c.clamp(-6,6)) for v,c in zip((path,contact,latent,patch),clean)]
        cd=decode_contact_state(contact,contact_mean,contact_scale,batch["point_reference"],batch["point_valid"]); pd=decode_generated_patch(patch,contact,patch_mean,patch_scale,contact_mean,contact_scale,batch,pressure_decoder,path,state); cd=(cd[0],pd[4],*cd[2:])
        deformation=decode_deformation(graph,latent*latent_scale+latent_mean,path,cd,batch,deformation_scale)
        mechanics=mechanics_losses(path,cd,pd,batch,state); aggregate["linear"]+=float(mechanics["linear"])*size; aggregate["angular"]+=float(mechanics["angular"])*size
        target_state=clean_patch_raw[start:start+size].to(device)
        target_cov=state_to_covariance(target_state[...,:6])
        pred_area=covariance_area_proxy(pd[1]); target_area=covariance_area_proxy(target_cov); active=batch["patch_active"]
        active_count=int(active.sum())
        if active_count:
            aggregate["patch_area_ratio"]+=float((pred_area[active]/target_area[active].clamp_min(1e-4)).clamp_max(10).sum())
            aggregate["pressure_error_r"]+=float(torch.linalg.vector_norm(pd[2][active]-target_state[...,6:9][active],dim=-1).sum())
            active_n+=active_count
        predicted=cd[2]>=.5; target=batch["physics_contact"]&batch["valid"]; tp+=float((predicted&target).sum()); fp+=float((predicted&~target&batch["valid"]).sum()); fn+=float((~predicted&target).sum())
        com,rotation=decode_pose(path,batch,state,torch.ones(size,device=device,dtype=torch.bool)); valid=batch["valid"]
        aggregate["com_rmse"]+=float(torch.sqrt(((((com-batch["com"])/batch["radius"][:,None,None])**2).sum(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)).sum())
        aggregate["rotation_deg"]+=float(((rotation_geodesic(rotation,batch["rotation"])*valid).sum(-1)/valid.sum(-1).clamp_min(1)*DEG).sum())
        rmse,direction,amplitude=deformation_metrics(deformation,batch); soft=batch["is_soft"]; rigid=~soft
        if soft.any(): aggregate["soft_direction"]+=float(direction[soft].sum()); soft_n+=int(soft.sum())
        if rigid.any(): aggregate["rigid_leakage"]+=float(amplitude[rigid].sum()); rigid_n+=int(rigid.sum())
        n+=size
    precision=tp/max(tp+fp,1); recall=tp/max(tp+fn,1)
    result={k:v/max(active_n if k in ("patch_area_ratio","pressure_error_r") else soft_n if k=="soft_direction" else rigid_n if k=="rigid_leakage" else n,1) for k,v in aggregate.items()}
    result.update(contact_precision=precision,contact_recall=recall,contact_f1=2*precision*recall/max(precision+recall,1e-8))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt"); parser.add_argument("--c1",default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt"); parser.add_argument("--path",default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt"); parser.add_argument("--autoencoder",default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt"); parser.add_argument("--graph",default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt"); parser.add_argument("--latent-state",default="runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt"); parser.add_argument("--resume",default="runs/dino_soft_diffusion_v1/E13a_dissipative_generation_best.pt"); parser.add_argument("--output",default="runs/dino_soft_diffusion_v1/E14b_patch_wrench_generation.json")
    parser.add_argument("--device",default="mps"); parser.add_argument("--steps",type=int,default=1250); parser.add_argument("--batch",type=int,default=12); parser.add_argument("--lr",type=float,default=5e-5); parser.add_argument("--check-every",type=int,default=250); parser.add_argument("--minimum-steps",type=int,default=750); parser.add_argument("--patience",type=int,default=3); parser.add_argument("--seed",type=int,default=1414); parser.add_argument("--high-noise-fraction",type=float,default=.6)
    parser.add_argument("--train-limit",type=int,default=0); parser.add_argument("--validation-limit",type=int,default=0)
    parser.add_argument("--skip-full-audit",action="store_true"); parser.add_argument("--eval-only",action="store_true")
    parser.add_argument("--feedback-resume",default=""); parser.add_argument("--feedback-heads-only",action="store_true")
    parser.add_argument("--point-pressure",action="store_true"); parser.add_argument("--point-weight",type=float,default=0.)
    parser.add_argument("--dynamic-pressure",action="store_true"); parser.add_argument("--dynamic-feedback",action="store_true")
    parser.add_argument("--unroll-steps",type=int,default=1)
    parser.add_argument("--rollin-steps",type=int,default=0)
    parser.add_argument("--target-torque-weight",type=float,default=0.); parser.add_argument("--target-centroid-weight",type=float,default=0.)
    parser.add_argument("--moment-weight",type=float,default=.5); parser.add_argument("--impulse-weight",type=float,default=.5); parser.add_argument("--linear-weight",type=float,default=.5); parser.add_argument("--angular-weight",type=float,default=.05); parser.add_argument("--air-weight",type=float,default=.1); parser.add_argument("--area-weight",type=float,default=0.)
    args=parser.parse_args(); seed_all(args.seed); device=torch.device(args.device); payload=torch.load(args.cache,map_location="cpu",weights_only=False)
    train_rows=payload["train"][:args.train_limit or None]; validation_rows=payload["validation"][:args.validation_limit or None]
    train=add_dissipation_targets(prepare_joint(train_rows)); validation=add_dissipation_targets(prepare_joint(validation_rows)); path_state=torch.load(args.path,map_location="cpu",weights_only=False)
    train=normalized_dino(train,path_state["dino_mean"],path_state["dino_scale"]); validation=normalized_dino(validation,path_state["dino_mean"],path_state["dino_scale"])
    for data in (train,validation): data["graph_short"],data["graph_long"]=multiscale_knn(data["point_reference"],data["point_valid"])
    state=torch.load(args.c1,map_location=device,weights_only=False); ae_state=torch.load(args.autoencoder,map_location="cpu",weights_only=False); base=ContactDeformationAutoencoder(ae_state["latent_dim"]); base.load_state_dict(ae_state["model"]); graph=ContactGraphRefiner(base).to(device); graph.load_state_dict(torch.load(args.graph,map_location="cpu",weights_only=False)["model"]); graph.eval()
    for parameter in graph.parameters(): parameter.requires_grad_(False)
    deformation_scale=ae_state["deformation_scale"].to(device); train_latent,train_contact_raw=targets(graph.base,train,deformation_scale,args.batch,device); validation_latent,validation_contact_raw=targets(graph.base,validation,deformation_scale,args.batch,device)
    latent_state=torch.load(args.latent_state,map_location="cpu",weights_only=False); latent_mean,latent_scale=latent_state["latent_mean"].to(device),latent_state["latent_scale"].to(device); train_contact,contact_mean,contact_scale=normalize_contact(train_contact_raw); validation_contact=(validation_contact_raw-contact_mean)/contact_scale
    train_patch_raw=patch_wrench_targets(train); validation_patch_raw=patch_wrench_targets(validation); train_patch,patch_mean,patch_scale=normalize_state(train_patch_raw); validation_patch=(validation_patch_raw-patch_mean)/patch_scale
    contact_mean,contact_scale,patch_mean,patch_scale=[x.to(device) for x in (contact_mean,contact_scale,patch_mean,patch_scale)]
    model=make_model(args,train,state,path_state,ae_state["latent_dim"],device).train()
    pressure_decoder=(DynamicPointPressureDecoder(train["point_dino"].shape[-1]).to(device) if args.dynamic_pressure else PointPressureDecoder(train["point_dino"].shape[-1]).to(device) if args.point_pressure else None)
    geometry_feedback=GeometryWrenchFeedback().to(device) if args.dynamic_feedback else None
    if pressure_decoder is not None and args.feedback_resume:
        source=torch.load(args.feedback_resume,map_location="cpu",weights_only=False)
        if source.get("pressure_decoder") is not None:
            pressure_decoder.load_state_dict(source["pressure_decoder"],strict=False)
        if geometry_feedback is not None and source.get("geometry_feedback") is not None:
            geometry_feedback.load_state_dict(source["geometry_feedback"])
    parameters=[p for p in model.parameters() if p.requires_grad]+([] if pressure_decoder is None else list(pressure_decoder.parameters()))+([] if geometry_feedback is None else list(geometry_feedback.parameters())); optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=1e-4); _,abar=cosine_schedule(30,device); noise=torch.Generator(device=device).manual_seed(args.seed); indices=torch.Generator().manual_seed(args.seed); output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); curve=[]; best=float("inf"); stale=0; started=time.time()
    if args.eval_only:
        audit=full_reverse_audit(model,graph,pressure_decoder,geometry_feedback,validation,validation_patch_raw,state,abar,latent_mean,latent_scale,contact_mean,contact_scale,patch_mean,patch_scale,deformation_scale,args.batch,device)
        report={"experiment":"E15_dynamic_pressure_checkpoint_audit","checkpoint":args.feedback_resume,"audit":audit,"validation_episodes":len(validation_rows),"oracle_inputs_at_inference":False,"posthoc_projection":False,"sealed_test_used":False}; output.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2)); return
    for step_index in range(1,args.steps+1):
        index=torch.randint(len(train["token"]),(args.batch,),generator=indices); batch={k:v[index].to(device) for k,v in train.items()}; clean_path=(batch["token"]-state["token_mean"].to(device))/state["token_scale"].to(device); clean=(clean_path,train_contact[index].to(device),(train_latent[index].to(device)-latent_mean)/latent_scale,train_patch[index].to(device)); cond=condition(batch,state,device,null_plan_like(batch["support_condition"]));
        if args.unroll_steps > 1:
            if args.unroll_steps+args.rollin_steps > 30: raise ValueError("roll-in plus unroll steps must be at most 30")
            if args.rollin_steps:
                start_step=29
            else:
                high=bool(torch.rand((),device=device,generator=noise)<args.high_noise_fraction); low=max(args.unroll_steps-1,20 if high else args.unroll_steps-1); start_step=int(torch.randint(low,30,(),device=device,generator=noise))
            predicted,pd=truncated_reverse_prediction(model,clean,start_step,args.unroll_steps,cond,batch,state,abar,noise,patch_mean,patch_scale,contact_mean,contact_scale,pressure_decoder,geometry_feedback,args.rollin_steps)
        else:
            step=torch.randint(30,(args.batch,),device=device,generator=noise); high=torch.rand(args.batch,device=device,generator=noise)<args.high_noise_fraction; step=torch.where(high,torch.randint(20,30,(args.batch,),device=device,generator=noise),step); a=abar[step][:,None,None]; noisy=[torch.sqrt(a)*v+torch.sqrt(1-a)*torch.randn(v.shape,device=device,generator=noise) for v in clean]; predicted=model(*noisy,step,cond,batch["plane_features"],batch["physics_boundary_mask"],batch["dino_global"]); predicted,pd=refine_with_dynamic_feedback(predicted,batch,state,patch_mean,patch_scale,contact_mean,contact_scale,pressure_decoder,geometry_feedback)
        path,contact,latent,patch=predicted
        base_loss=sum((p-t).square().mean() for p,t in zip(predicted[:3],clean[:3])); moment,impulse=patch_loss(patch,clean[3],batch["patch_active"].float()); cd=decode_contact_state(contact,contact_mean,contact_scale,batch["point_reference"],batch["point_valid"]); area_log=patch_area_loss(pd[1],clean[3]*patch_scale+patch_mean,batch["patch_active"]); pressure_ce=pressure_distribution_loss(pd,batch,args.dynamic_pressure); cd=(cd[0],pd[4],*cd[2:]); mechanics=mechanics_losses(path,cd,pd,batch,state); dynamic=dynamic_wrench_supervision(pd,path,batch,state); deformation=decode_deformation(graph,latent*latent_scale+latent_mean,path,cd,batch,deformation_scale); rmse,direction,amplitude=deformation_metrics(deformation,batch); soft=batch["is_soft"]; rigid=~soft; reconstruction=rmse.square().mean()+.05*(1-direction[soft]).mean()+5*amplitude[rigid].square().mean(); physics=dissipative_physics_losses(path,deformation,batch,state)
        loss=base_loss+.5*reconstruction+args.moment_weight*moment+args.impulse_weight*impulse+args.area_weight*area_log+args.point_weight*pressure_ce+args.target_torque_weight*dynamic["target_torque"]+args.target_centroid_weight*dynamic["target_centroid"]+args.linear_weight*mechanics["linear"]+args.angular_weight*mechanics["angular"]+args.air_weight*(mechanics["zero_impulse"]+mechanics["air_persistence"])+.5*physics["apex"]+.5*physics["relaxation"]+.25*physics["support"]
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(parameters,1.0); optimizer.step()
        if step_index%args.check_every: continue
        metrics=validate(model,graph,pressure_decoder,geometry_feedback,validation,validation_latent,validation_contact,validation_patch,state,abar,latent_mean,latent_scale,contact_mean,contact_scale,patch_mean,patch_scale,deformation_scale,args.batch,device); objective=metrics["soft_rmse"]+.1*(1-metrics["soft_direction"])+2*metrics["rigid_leakage"]+.05*metrics["path_x0"]+.25*metrics["patch_moment"]+.25*metrics["impulse"]+.1*args.area_weight*metrics["area_log"]+.02*args.point_weight*metrics["pressure_ce"]+.05*args.target_torque_weight*metrics["target_torque"]+.05*args.target_centroid_weight*metrics["target_centroid"]+.1*metrics["linear"]+.02*metrics["angular"]+.25*metrics["support"]+.25*metrics["relaxation"]; improved=objective<best-1e-4; stale=0 if improved else stale+1; best=min(best,objective); metrics.update(step=step_index,objective=objective,elapsed_minutes=(time.time()-started)/60); curve.append(metrics); print(json.dumps(metrics),flush=True)
        architecture=("E15_generated_state_rollin_pressure_diffusion" if args.rollin_steps else "E15_truncated_reverse_dynamic_pressure_diffusion" if args.unroll_steps>1 else "E15_dynamic_point_pressure_wrench_feedback_diffusion" if args.dynamic_pressure else "E14_pointwise_pressure_wrench_feedback_diffusion" if args.point_pressure else "E14_patch_wrench_same_step_feedback_diffusion" if args.feedback_resume else "E14_patch_covariance_pressure_centroid_wrench_coupled_diffusion"); checkpoint={"model":model.state_dict(),"pressure_decoder":None if pressure_decoder is None else pressure_decoder.state_dict(),"geometry_feedback":None if geometry_feedback is None else geometry_feedback.state_dict(),"curve":curve,"args":vars(args),"latent_mean":latent_mean.cpu(),"latent_scale":latent_scale.cpu(),"contact_mean":contact_mean.cpu(),"contact_scale":contact_scale.cpu(),"patch_mean":patch_mean.cpu(),"patch_scale":patch_scale.cpu(),"latent_dim":ae_state["latent_dim"],"architecture":architecture,"oracle_inputs_at_inference":False,"posthoc_projection":False,"sealed_test_used":False}; torch.save(checkpoint,output.with_name(f"{output.stem}_step{step_index}.pt"));
        if improved: torch.save(checkpoint,output.with_name(f"{output.stem}_best.pt"))
        if step_index>=args.minimum_steps and stale>=args.patience: break
    checkpoint=torch.load(output.with_name(f"{output.stem}_best.pt"),map_location=device,weights_only=False); model.load_state_dict(checkpoint["model"])
    if pressure_decoder is not None: pressure_decoder.load_state_dict(checkpoint["pressure_decoder"])
    if geometry_feedback is not None: geometry_feedback.load_state_dict(checkpoint["geometry_feedback"])
    if args.skip_full_audit:
        report={"experiment":"E15_dynamic_pressure_training","curve":curve,"best_step":min(curve,key=lambda x:x["objective"])["step"],"full_reverse_audit":"deferred","oracle_inputs_at_inference":False,"posthoc_projection":False,"sealed_test_used":False}; output.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2)); return
    audit=full_reverse_audit(model,graph,pressure_decoder,geometry_feedback,validation,validation_patch_raw,state,abar,latent_mean,latent_scale,contact_mean,contact_scale,patch_mean,patch_scale,deformation_scale,args.batch,device); experiment=("E15_dynamic_point_pressure_wrench_diffusion" if args.dynamic_pressure else "E14e_pointwise_pressure_wrench_diffusion" if args.point_pressure else "E14d_patch_area_feedback_diffusion" if args.area_weight else "E14c_patch_wrench_feedback_diffusion" if args.feedback_resume else "E14b_patch_wrench_coupled_diffusion"); report={"experiment":experiment,"curve":curve,"best_step":min(curve,key=lambda x:x["objective"])["step"],"audit":audit,"oracle_inputs_at_inference":False,"posthoc_projection":False,"sealed_test_used":False}; output.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2))


if __name__=="__main__": main()
