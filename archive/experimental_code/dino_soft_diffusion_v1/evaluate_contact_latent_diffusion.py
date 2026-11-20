#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Full reverse-sampling audit for E8c predicted-contact latent diffusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import (
    ContactDeformationAutoencoder, ContactLatentDenoiser, ContactPatchPredictor,
    contact_features_from_prediction, oracle_floor_contact_features,
)
from .evaluate_joint import point_amplitude, repeat
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_contact_latent_diffusion import decode_pose, geometry_contact, oracle_contact, predicted_contact
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino, rebound


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--contact", default="runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt")
    parser.add_argument("--checkpoint", default="runs/dino_soft_diffusion_v1/E8c_contact_latent_diffusion_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E8c_contact_latent_sample_audit.json")
    parser.add_argument("--device", default="mps"); parser.add_argument("--samples", type=int, default=4); parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--oracle-contact", action="store_true")
    parser.add_argument("--graph-refiner", default="")
    parser.add_argument("--self-contact", action="store_true")
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False); validation = prepare_joint(payload["validation"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False); path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"]); state = torch.load(args.c1, map_location=device, weights_only=False)
    frames = validation["token"].shape[1]; condition_dim = validation["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device); path = ProtectedDinoPathDenoiser(base,6,condition_dim,validation["dino_global"].shape[-1],frames).to(device)
    path.load_state_dict(path_state["model"]); path.eval()
    ae_state=torch.load(args.autoencoder,map_location="cpu",weights_only=False); autoencoder=ContactDeformationAutoencoder(ae_state["latent_dim"]); autoencoder.load_state_dict(ae_state["model"])
    graph_refiner = None
    if args.graph_refiner:
        graph_refiner = ContactGraphRefiner(autoencoder).to(device)
        graph_refiner.load_state_dict(torch.load(args.graph_refiner,map_location="cpu",weights_only=False)["model"])
        graph_refiner.eval()
        short,long=multiscale_knn(validation["point_reference"],validation["point_valid"])
        validation["graph_short"],validation["graph_long"]=short.cpu(),long.cpu()
        autoencoder=graph_refiner.base
    else:
        autoencoder=autoencoder.to(device)
    autoencoder.eval()
    predictor=ContactPatchPredictor().to(device); predictor.load_state_dict(torch.load(args.contact,map_location="cpu",weights_only=False)["model"]); predictor.eval()
    denoiser=ContactLatentDenoiser(checkpoint["latent_dim"],condition_dim+32,frames).to(device); denoiser.load_state_dict(checkpoint["model"]); denoiser.eval()
    latent_mean=checkpoint["latent_mean"].to(device); latent_scale=checkpoint["latent_scale"].to(device); scale=ae_state["deformation_scale"].to(device)
    _,abar=cosine_schedule(30,device); generator=torch.Generator(device=device).manual_seed(161803)
    sums={key:0. for key in ("soft_first_deformation_rmse","soft_best_deformation_rmse","soft_first_direction_cosine","soft_best_direction_cosine","soft_first_amplitude","soft_target_amplitude","rigid_false_deformation","soft_first_rebound","soft_target_rebound","rigid_first_rebound","rigid_target_rebound","penetration_fraction")}; counts={"soft":0,"rigid":0,"all":0}
    contact_totals={"tp":0.,"fp":0.,"fn":0.,"anchor_error":0.,"events":0.}
    physical_totals={"compression":0.,"amplitude":0.,"events":0.}
    for start in range(0,len(validation["token"]),args.batch):
        source={key:value[start:start+args.batch].to(device) for key,value in validation.items()}; size=len(source["token"]); samples=args.samples; batch={key:repeat(value,samples) for key,value in source.items()}
        plan=null_plan_like(batch["support_condition"]); cond=condition(batch,state,device,plan); dropped=torch.ones(size*samples,device=device,dtype=torch.bool)
        path_token=torch.randn((size*samples,frames,6),device=device,generator=generator)
        for index in range(len(abar)-1,-1,-1):
            step=torch.full((size*samples,),index,device=device,dtype=torch.long)
            clean_path=path(path_token,step,cond,batch["plane_features"],batch["physics_boundary_mask"],batch["dino_global"]).clamp(-6,6); a=abar[index]
            epsilon=(path_token-torch.sqrt(a)*clean_path)/torch.sqrt(1-a).clamp_min(1e-6)
            path_token=torch.sqrt(abar[index-1])*clean_path+torch.sqrt(1-abar[index-1])*epsilon if index else clean_path
        generated_com,generated_rotation=decode_pose(path_token,batch,state,dropped)
        if args.oracle_contact:
            contact,weight,active,_,contact_rotation=oracle_contact(batch)
        elif args.self_contact:
            contact,weight,active,_,contact_rotation=geometry_contact(path_token,batch,state,dropped)
        else:
            contact,weight,active,_,contact_rotation=predicted_contact(predictor,path_token,batch,state,dropped)
        _,_,_,target_weight,_=oracle_floor_contact_features(batch)
        target_active=batch["physics_contact"]&batch["valid"]; predicted_active=active>=0.5
        contact_totals["tp"]+=float((predicted_active&target_active).sum()); contact_totals["fp"]+=float((predicted_active&~target_active&batch["valid"]).sum()); contact_totals["fn"]+=float((~predicted_active&target_active).sum())
        event=target_active
        if event.any():
            predicted_anchor=torch.einsum("btn,bni->bti",weight,batch["point_reference"].float()); target_anchor=torch.einsum("btn,bni->bti",target_weight,batch["point_reference"].float())
            contact_totals["anchor_error"]+=float(torch.linalg.vector_norm(predicted_anchor-target_anchor,dim=-1)[event].sum()); contact_totals["events"]+=int(event.sum())
        global_condition=torch.cat((cond,predictor.global_dino(batch["dino_global"])), -1); latent=torch.randn((size*samples,frames,checkpoint["latent_dim"]),device=device,generator=generator)
        for index in range(len(abar)-1,-1,-1):
            step=torch.full((size*samples,),index,device=device,dtype=torch.long); clean=denoiser(latent,path_token,contact,step,global_condition).clamp(-6,6); a=abar[index]
            epsilon=(latent-torch.sqrt(a)*clean)/torch.sqrt(1-a).clamp_min(1e-6)
            latent=torch.sqrt(abar[index-1])*clean+torch.sqrt(1-abar[index-1])*epsilon if index else clean
        feature,profile,normal=contact_features_from_prediction(batch["point_reference"],contact_rotation,weight,active)
        if graph_refiner is None:
            deformation,_=autoencoder.decode(latent*latent_scale+latent_mean,path_token,batch["point_reference"],batch["point_dino"],batch["point_valid"],feature,profile,normal)
        else:
            deformation=graph_refiner.decode(latent*latent_scale+latent_mean,path_token,batch["point_reference"],batch["point_dino"],batch["point_valid"],feature,profile,normal,batch["graph_short"],batch["graph_long"])
        deformation=deformation*scale
        generated_mask=batch["target_point_valid"]&batch["point_valid"][:,None]
        normal_compression=((deformation*normal).sum(-1)*weight).sum(-1)
        event_amplitude=torch.sqrt((deformation.square()*generated_mask[...,None]).sum((2,3))/(generated_mask.sum(2).clamp_min(1)*3))
        first_event=(active.reshape(size,samples,frames)[:,0]>=0.5)&source["is_soft"][:,None]&source["valid"]
        first_compression=normal_compression.reshape(size,samples,frames)[:,0]; first_amplitude=event_amplitude.reshape(size,samples,frames)[:,0]
        if first_event.any():
            physical_totals["compression"]+=float(first_compression[first_event].sum()); physical_totals["amplitude"]+=float(first_amplitude[first_event].sum()); physical_totals["events"]+=int(first_event.sum())
        canonical=batch["point_reference"][:,None]*batch["radius"][:,None,None,None]; position=generated_com[:,:,None]+torch.einsum("btni,btij->btnj",canonical+deformation*batch["radius"][:,None,None,None],generated_rotation)
        floor=batch["physics_boundary_point"][:,:1,2]; gap=(position[...,2]-floor[:,None])/batch["radius"][:,None,None]; point_mask=batch["target_point_valid"]&batch["point_valid"][:,None]
        generated_contact=(gap.masked_fill(~point_mask,torch.inf).amin(-1)<=0.02)&batch["valid"]; generated_rebound=rebound(generated_com,generated_contact,batch["valid"],batch["radius"]).reshape(size,samples); target_rebound=rebound(source["com"],source["physics_contact"],source["valid"],source["radius"])
        deformation=deformation.reshape(size,samples,*deformation.shape[1:]); target=source["deformation"][:,None]; mask=(source["target_point_valid"]&source["point_valid"][:,None])[:,None]; w=mask[...,None]
        error=torch.sqrt(((deformation-target).square()*w).sum((2,3,4))/(w.sum((2,3,4)).clamp_min(1)*3)); dot=(deformation*target*w).sum((2,3,4)); norm=torch.sqrt((deformation.square()*w).sum((2,3,4))*(target.square()*w).sum((2,3,4))).clamp_min(1e-8); cosine=dot/norm
        amplitude=point_amplitude(deformation.reshape(size*samples,*deformation.shape[2:]),mask.expand(-1,samples,-1,-1).reshape(size*samples,*mask.shape[2:])).reshape(size,samples); target_amplitude=point_amplitude(source["deformation"],source["target_point_valid"]&source["point_valid"][:,None])
        first_gap=gap.reshape(size,samples,*gap.shape[1:])[:,0]; first_mask=point_mask.reshape(size,samples,*point_mask.shape[1:])[:,0]; penetration=((first_gap<-.01)&first_mask).sum((1,2))/first_mask.sum((1,2)).clamp_min(1)
        for name,selector in (("soft",source["is_soft"]),("rigid",~source["is_soft"])):
            number=int(selector.sum()); counts[name]+=number
            if number: sums[f"{name}_first_rebound"]+=float(generated_rebound[selector,0].sum()); sums[f"{name}_target_rebound"]+=float(target_rebound[selector].sum())
        soft=source["is_soft"]
        if soft.any():
            sums["soft_first_deformation_rmse"]+=float(error[soft,0].sum()); sums["soft_best_deformation_rmse"]+=float(error[soft].amin(-1).sum()); sums["soft_first_direction_cosine"]+=float(cosine[soft,0].sum()); sums["soft_best_direction_cosine"]+=float(cosine[soft].amax(-1).sum()); sums["soft_first_amplitude"]+=float(amplitude[soft,0].sum()); sums["soft_target_amplitude"]+=float(target_amplitude[soft].sum())
        rigid=~source["is_soft"]
        if rigid.any(): sums["rigid_false_deformation"]+=float(amplitude[rigid,0].sum())
        sums["penetration_fraction"]+=float(penetration.sum()); counts["all"]+=size; print(f"  {min(start+size,len(validation['token']))}/{len(validation['token'])}",flush=True)
    graph_experiment = (
        "E10b_oracle_contact_graph_decode_audit" if args.oracle_contact else
        "E10e_self_contact_graph_diffusion_audit" if checkpoint.get("self_contact", False) else
        "E10d_self_contact_graph_decode_audit" if args.self_contact else
        "E10c_predicted_contact_graph_decode_audit"
    )
    result={key:value/max(counts["soft"] if key.startswith("soft") else counts["rigid"] if key.startswith("rigid") else counts["all"],1) for key,value in sums.items()}; precision=contact_totals["tp"]/max(contact_totals["tp"]+contact_totals["fp"],1); recall=contact_totals["tp"]/max(contact_totals["tp"]+contact_totals["fn"],1); result.update({"soft_contact_normal_compression":physical_totals["compression"]/max(physical_totals["events"],1),"soft_contact_frame_amplitude":physical_totals["amplitude"]/max(physical_totals["events"],1),"contact_precision":precision,"contact_recall":recall,"contact_f1":2*precision*recall/max(precision+recall,1e-8),"contact_anchor_error_radius":contact_totals["anchor_error"]/max(contact_totals["events"],1),"experiment":graph_experiment if args.graph_refiner else "E8d_oracle_contact_latent_full_reverse_audit" if args.oracle_contact else "E8c_contact_latent_full_reverse_audit","checkpoint":args.checkpoint,"graph_refiner":args.graph_refiner or None,"samples":args.samples,"validation_episodes":len(validation["token"]),"inference":"diagnostic oracle contact identity/timing/normal" if args.oracle_contact else "path-first unguided null-plan reverse diffusion with sampled-pose geometric contact; no oracle material/contact/target validity" if args.self_contact else "path-first unguided null-plan reverse diffusion with predicted contact; no oracle material/contact/target validity","sealed_test_used":False}); Path(args.output).write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))


if __name__ == "__main__": main()
