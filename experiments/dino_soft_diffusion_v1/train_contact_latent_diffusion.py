#!/usr/bin/env python3
"""E8c: compact deformation latent diffusion conditioned on predicted contact."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.realistic_box_support_diffusion_v1.core import decode_boundary_chart

from .contact_model import (
    ContactDeformationAutoencoder, ContactLatentDenoiser, ContactPatchPredictor,
    contact_features_from_prediction, oracle_floor_contact_features,
)
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_joint import deformation_metrics, prepare_joint
from .train_path import condition, normalized_dino


@torch.no_grad()
def encode_all(autoencoder, data, scale, batch_size, device):
    result = []
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        feature, _, _, _, _ = oracle_floor_contact_features(batch)
        result.append(autoencoder.encode(
            batch["deformation"] / scale, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature,
        ).cpu())
    return torch.cat(result)


def decode_pose(path_token, batch, state, dropped):
    token = path_token * state["token_scale"].to(path_token.device) + state["token_mean"].to(path_token.device)
    return decode_boundary_chart(
        token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
        batch["physics_reference"], batch["physics_boundary_point"],
        batch["physics_boundary_normal"], batch["physics_boundary_mask"],
        batch["support_condition"][..., :3], batch["physics_rest"] & ~dropped[:, None],
    )[:2]


@torch.no_grad()
def predicted_contact(predictor, path_token, batch, state, dropped):
    com, rotation = decode_pose(path_token, batch, state, dropped)
    weight, active, _, _ = predictor(
        path_token, batch["point_reference"], batch["point_dino"], batch["point_valid"],
        batch["dino_global"], com, rotation, batch["radius"],
        batch["physics_boundary_point"],
        batch["point_valid"][:, None].expand_as(batch["target_point_valid"]),
    )
    anchor = torch.einsum("btn,bni->bti", weight, batch["point_reference"].float())
    world_normal = rotation.new_zeros(*rotation.shape[:2], 3); world_normal[..., 2] = 1
    normal = torch.einsum("bti,btji->btj", world_normal, rotation)
    sequence = torch.cat((active[..., None], anchor, normal), -1)
    return sequence, weight, active, com, rotation


def oracle_contact(batch):
    """Diagnostic-only contact condition from recorded future geometry."""
    _, _, normal, weight, _ = oracle_floor_contact_features(batch)
    active = (batch["physics_contact"] & batch["valid"]).float()
    anchor = torch.einsum("btn,bni->bti", weight, batch["point_reference"].float())
    sequence = torch.cat((active[..., None], anchor, normal[:, :, 0]), -1)
    return sequence, weight, active, batch["com"], batch["rotation"]


@torch.no_grad()
def geometry_contact(path_token, batch, state, dropped,
                     patch_temperature=0.08, activation_temperature=0.02,
                     contact_threshold=0.03):
    """Contact patch implied by the sampled pose; no recorded future is read."""
    com, rotation = decode_pose(path_token, batch, state, dropped)
    reference = batch["point_reference"].float()
    canonical = reference[:, None] * batch["radius"][:, None, None, None]
    rigid = com[:, :, None] + torch.einsum("btni,btij->btnj", canonical, rotation)
    floor = batch["physics_boundary_point"][:, :1, 2].float()
    gap = (rigid[..., 2] - floor[:, None]) / batch["radius"][:, None, None].clamp_min(1e-6)
    mask = batch["point_valid"][:, None].expand_as(gap)
    minimum = gap.masked_fill(~mask, torch.inf).amin(-1, keepdim=True)
    relative = (gap - minimum).clamp_min(0)
    logits = (-relative / patch_temperature).masked_fill(~mask, -1e4)
    weight = torch.softmax(logits, -1)
    active = torch.sigmoid((contact_threshold - minimum.squeeze(-1)) / activation_temperature)
    anchor = torch.einsum("btn,bni->bti", weight, reference)
    world_normal = rotation.new_zeros(*rotation.shape[:2], 3); world_normal[..., 2] = 1
    normal = torch.einsum("bti,btji->btj", world_normal, rotation)
    sequence = torch.cat((active[..., None], anchor, normal), -1)
    return sequence, weight, active, com, rotation


@torch.no_grad()
def validate(denoiser, path, predictor, autoencoder, data, encoded, state, abar,
             latent_mean, latent_scale, scale, batch_size, device,
             use_oracle_contact=False, graph_refiner=None, use_self_contact=False):
    denoiser.eval(); generator = torch.Generator(device=device).manual_seed(271828)
    totals = {}; counts = {"soft": 0, "rigid": 0}; contact_sum = 0.; amplitude_sum = 0.; contact_count = 0
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"]); clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        clean_latent = (encoded[start:start + size].to(device) - latent_mean) / latent_scale
        step = torch.full((size,), len(abar) - 1, device=device, dtype=torch.long); a = abar[step][:, None, None]
        noisy_path = torch.sqrt(a) * clean_path + torch.sqrt(1 - a) * torch.randn(clean_path.shape, device=device, generator=generator)
        noisy_latent = torch.sqrt(a) * clean_latent + torch.sqrt(1 - a) * torch.randn(clean_latent.shape, device=device, generator=generator)
        dropped = torch.ones(size, device=device, dtype=torch.bool); plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        predicted_path = path(noisy_path, step, cond, batch["plane_features"], batch["physics_boundary_mask"], batch["dino_global"]).clamp(-6, 6)
        if use_oracle_contact:
            contact, weight, active, _, rotation = oracle_contact(batch)
        elif use_self_contact:
            contact, weight, active, _, rotation = geometry_contact(
                predicted_path, batch, state, dropped,
            )
        else:
            contact, weight, active, _, rotation = predicted_contact(
                predictor, predicted_path, batch, state, dropped,
            )
        predicted_latent = denoiser(noisy_latent, predicted_path, contact, step, torch.cat((cond, predictor.global_dino(batch["dino_global"])), -1)).clamp(-6, 6)
        feature, profile, normal = contact_features_from_prediction(batch["point_reference"], rotation, weight, active)
        if graph_refiner is None:
            deformation, _ = autoencoder.decode(
                predicted_latent * latent_scale + latent_mean, predicted_path,
                batch["point_reference"], batch["point_dino"], batch["point_valid"],
                feature, profile, normal,
            )
        else:
            deformation = graph_refiner.decode(
                predicted_latent * latent_scale + latent_mean, predicted_path,
                batch["point_reference"], batch["point_dino"], batch["point_valid"],
                feature, profile, normal, batch["graph_short"], batch["graph_long"],
            )
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        metrics = deformation_metrics(deformation * scale, batch["deformation"], mask, batch["is_soft"])
        physical = deformation * scale
        compression = ((physical * normal).sum(-1) * weight).sum(-1)
        frame_amplitude = torch.sqrt(
            (physical.square() * mask[..., None]).sum((2, 3))
            / (mask.sum(2).clamp_min(1) * 3)
        )
        event = batch["is_soft"][:, None] & (active >= 0.5) & batch["valid"]
        if event.any():
            contact_sum += float(compression[event].sum()); amplitude_sum += float(frame_amplitude[event].sum()); contact_count += int(event.sum())
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(batch["is_soft"].sum()) if cohort == "soft" else int((~batch["is_soft"]).sum())
            if number: totals[key] = totals.get(key, 0.) + float(value) * number
        counts["soft"] += int(batch["is_soft"].sum()); counts["rigid"] += int((~batch["is_soft"]).sum())
    result = {key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1) for key, value in totals.items()}
    result["soft_contact_normal_compression"] = contact_sum / max(contact_count, 1)
    result["soft_contact_frame_amplitude"] = amplitude_sum / max(contact_count, 1)
    denoiser.train(); return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--contact", default="runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E8c_contact_latent_diffusion.json")
    parser.add_argument("--device", default="mps"); parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16); parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500); parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=3); parser.add_argument("--high-noise-fraction", type=float, default=0.6)
    parser.add_argument("--oracle-contact", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--contact-compression-weight", type=float, default=0.0)
    parser.add_argument("--contact-amplitude-weight", type=float, default=0.0)
    parser.add_argument("--graph-refiner", default="")
    parser.add_argument("--self-contact", action="store_true")
    args = parser.parse_args(); seed_all(44); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"]); validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    autoencoder = ContactDeformationAutoencoder(ae_state["latent_dim"]).to(device); autoencoder.load_state_dict(ae_state["model"]); autoencoder.eval()
    graph_refiner = None
    if args.graph_refiner:
        graph_refiner = ContactGraphRefiner(autoencoder).to(device)
        graph_refiner.load_state_dict(torch.load(args.graph_refiner, map_location="cpu", weights_only=False)["model"])
        graph_refiner.eval()
        for data in (train, validation):
            short, long = multiscale_knn(data["point_reference"], data["point_valid"])
            data["graph_short"], data["graph_long"] = short.cpu(), long.cpu()
        autoencoder = graph_refiner.base
    predictor = ContactPatchPredictor().to(device); predictor.load_state_dict(torch.load(args.contact, map_location="cpu", weights_only=False)["model"]); predictor.eval()
    for module in tuple(item for item in (autoencoder, predictor, graph_refiner) if item is not None):
        for parameter in module.parameters(): parameter.requires_grad_(False)
    scale = ae_state["deformation_scale"].to(device)
    encoded_train = encode_all(autoencoder, train, scale, args.batch, device); encoded_validation = encode_all(autoencoder, validation, scale, args.batch, device)
    latent_mean = encoded_train.mean((0, 1), keepdim=True).to(device); latent_scale = encoded_train.std((0, 1), keepdim=True).clamp_min(0.05).to(device)
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device); path = ProtectedDinoPathDenoiser(base, 6, condition_dim, train["dino_global"].shape[-1], frames).to(device)
    path.load_state_dict(path_state["model"]); path.eval()
    for parameter in path.parameters(): parameter.requires_grad_(False)
    denoiser = ContactLatentDenoiser(ae_state["latent_dim"], condition_dim + 32, frames).to(device).train()
    if args.resume:
        denoiser.load_state_dict(torch.load(args.resume, map_location=device, weights_only=False)["model"])
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=1e-4)
    _, abar = cosine_schedule(30, device); noise = torch.Generator(device=device).manual_seed(44); indices = torch.Generator().manual_seed(44)
    soft_index = train["is_soft"].nonzero().flatten(); rigid_index = (~train["is_soft"]).nonzero().flatten(); half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); curve, best, stale = [], float("inf"), 0; started = time.time()
    for step_index in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=indices)]; ri = rigid_index[torch.randint(len(rigid_index), (args.batch-half,), generator=indices)]
        index = torch.cat((si,ri))[torch.randperm(args.batch, generator=indices)]; batch = {key:value[index].to(device) for key,value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device); clean_latent = (encoded_train[index].to(device)-latent_mean)/latent_scale
        diffusion_step = torch.randint(30,(args.batch,),device=device,generator=noise); high = torch.rand(args.batch,device=device,generator=noise)<args.high_noise_fraction
        diffusion_step = torch.where(high,torch.randint(20,30,(args.batch,),device=device,generator=noise),diffusion_step); a=abar[diffusion_step][:,None,None]
        noisy_path=torch.sqrt(a)*clean_path+torch.sqrt(1-a)*torch.randn(clean_path.shape,device=device,generator=noise); noisy_latent=torch.sqrt(a)*clean_latent+torch.sqrt(1-a)*torch.randn(clean_latent.shape,device=device,generator=noise)
        dropped=(torch.rand(args.batch,generator=indices)<0.5).to(device); plan=batch["support_condition"].clone(); plan[dropped]=null_plan_like(plan[dropped]); cond=condition(batch,state,device,plan)
        with torch.no_grad():
            predicted_path=path(noisy_path,diffusion_step,cond,batch["plane_features"],batch["physics_boundary_mask"],batch["dino_global"]).clamp(-6,6)
            if args.oracle_contact:
                contact,weight,active,_,rotation=oracle_contact(batch)
            elif args.self_contact:
                contact,weight,active,_,rotation=geometry_contact(predicted_path,batch,state,dropped)
            else:
                contact,weight,active,_,rotation=predicted_contact(predictor,predicted_path,batch,state,dropped)
            global_condition=torch.cat((cond,predictor.global_dino(batch["dino_global"])), -1)
        predicted_latent=denoiser(noisy_latent,predicted_path,contact,diffusion_step,global_condition)
        latent_loss=(predicted_latent-clean_latent).square().mean(); feature,profile,normal=contact_features_from_prediction(batch["point_reference"],rotation,weight,active)
        if graph_refiner is None:
            decoded,_=autoencoder.decode(predicted_latent*latent_scale+latent_mean,predicted_path,batch["point_reference"],batch["point_dino"],batch["point_valid"],feature,profile,normal)
        else:
            decoded=graph_refiner.decode(predicted_latent*latent_scale+latent_mean,predicted_path,batch["point_reference"],batch["point_dino"],batch["point_valid"],feature,profile,normal,batch["graph_short"],batch["graph_long"])
        target=batch["deformation"]/scale; mask=batch["target_point_valid"]&batch["point_valid"][:,None]; w=mask[...,None]
        reconstruction=((decoded-target).square()*w).sum()/(w.sum().clamp_min(1)*3); soft=batch["is_soft"]
        direction=(1-torch.nn.functional.cosine_similarity((decoded[soft]*w[soft]).flatten(1),(target[soft]*w[soft]).flatten(1),dim=-1,eps=1e-4)).mean()
        physical=decoded*scale; compression=((physical*normal).sum(-1)*weight).sum(-1); frame_amplitude=torch.sqrt((physical.square()*w).sum((2,3))/(w.sum(2).squeeze(-1).clamp_min(1)*3)+1e-8)
        event=soft[:,None]&(active>=0.5)&batch["valid"]
        compression_loss=torch.relu(0.025-compression[event]).square().mean() if event.any() else compression.sum()*0
        amplitude_loss=torch.relu(0.015-frame_amplitude[event]).square().mean() if event.any() else frame_amplitude.sum()*0
        loss=latent_loss+0.5*reconstruction+0.05*direction+args.contact_compression_weight*compression_loss+args.contact_amplitude_weight*amplitude_loss; optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(denoiser.parameters(),1.0); optimizer.step()
        if step_index%args.check_every: continue
        metrics=validate(denoiser,path,predictor,autoencoder,validation,encoded_validation,state,abar,latent_mean,latent_scale,scale,args.batch,device,args.oracle_contact,graph_refiner,args.self_contact)
        objective=metrics["soft_deformation_rmse"]+0.1*(1-metrics["soft_direction_cosine"])+2*metrics["rigid_false_deformation"]+0.5*max(0,0.015-metrics["soft_contact_frame_amplitude"])+0.5*max(0,0.025-metrics["soft_contact_normal_compression"])
        improved=objective<best-1e-4
        if improved: best,stale=objective,0
        else: stale+=1
        metrics.update(step=step_index,selection_objective=objective,elapsed_minutes=(time.time()-started)/60); curve.append(metrics); print(json.dumps(metrics),flush=True)
        checkpoint={"model":denoiser.state_dict(),"curve":curve,"args":vars(args),"latent_mean":latent_mean.cpu(),"latent_scale":latent_scale.cpu(),"latent_dim":ae_state["latent_dim"],"architecture":"self_contact_graph_latent_diffusion_v1" if args.self_contact and graph_refiner is not None else "oracle_contact_compact_latent_diffusion_v1" if args.oracle_contact else "predicted_contact_compact_latent_diffusion_v1","oracle_contact":args.oracle_contact,"self_contact":args.self_contact,"graph_refiner":args.graph_refiner or None,"sealed_test_used":False}
        torch.save(checkpoint,output.with_name(f"{output.stem}_step{step_index}.pt"));
        if improved: torch.save(checkpoint,output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({"experiment":"E8c_contact_latent_diffusion","curve":curve,"best_step":min(curve,key=lambda row:row["selection_objective"])["step"],"sealed_test_used":False},indent=2)+"\n")
        if step_index>=args.minimum_steps and stale>=args.patience: break


if __name__ == "__main__": main()
