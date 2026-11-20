#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E9b: jointly diffuse explicit contact coefficients and residual latent."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import torch
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from .contact_model import ContactPatchPredictor
from .explicit_contact_model import ExplicitContactAutoencoder,ExplicitStateDenoiser,decode_contact_coefficients,factor_contact_deformation
from .model import ProtectedDinoPathDenoiser,load_c1
from .train_contact_latent_diffusion import oracle_contact
from .train_explicit_contact_autoencoder import contact_data
from .train_joint import deformation_metrics,prepare_joint
from .train_path import condition,normalized_dino

@torch.no_grad()
def encode_all(ae,data,scale,batch_size,device):
    states=[]
    for start in range(0,len(data['token']),batch_size):
        b={k:v[start:start+batch_size].to(device) for k,v in data.items()}; weight,active,normal=contact_data(b); coefficient,residual,_=factor_contact_deformation(b['deformation'].float(),b['point_reference'],weight,active,normal,b['point_valid']); latent=ae.encode(residual/scale,b['point_reference'],b['point_dino'],b['point_valid']); states.append(torch.cat((coefficient,latent),-1).cpu())
    return torch.cat(states)

def decode_state(ae,state_raw,path,b,weight,active,rotation,scale):
    coefficient,latent=state_raw[...,:4],state_raw[...,4:]; normal=torch.zeros_like(rotation[...,0]); normal[...,2]=1; normal=torch.einsum('bti,btji->btj',normal,rotation)
    explicit=decode_contact_coefficients(coefficient,b['point_reference'],weight,active,normal,b['point_valid']); residual=ae.decode_residual(latent,coefficient,path,b['point_reference'],b['point_dino'],b['point_valid'])*scale
    return explicit+residual

@torch.no_grad()
def validate(model,path,predictor,ae,data,encoded,state,abar,state_mean,state_scale,deformation_scale,batch_size,device):
    model.eval(); g=torch.Generator(device=device).manual_seed(271828); totals={}; counts={'soft':0,'rigid':0}; coefficient_error=0.; latent_error=0.; number=0
    for start in range(0,len(data['token']),batch_size):
        b={k:v[start:start+batch_size].to(device) for k,v in data.items()}; size=len(b['token']); target=(encoded[start:start+size].to(device)-state_mean)/state_scale; clean_path=(b['token']-state['token_mean'].to(device))/state['token_scale'].to(device); step=torch.full((size,),len(abar)-1,device=device,dtype=torch.long); a=abar[step][:,None,None]; noisy_path=torch.sqrt(a)*clean_path+torch.sqrt(1-a)*torch.randn(clean_path.shape,device=device,generator=g); noisy_state=torch.sqrt(a)*target+torch.sqrt(1-a)*torch.randn(target.shape,device=device,generator=g); plan=null_plan_like(b['support_condition']); cond=condition(b,state,device,plan); predicted_path=path(noisy_path,step,cond,b['plane_features'],b['physics_boundary_mask'],b['dino_global']).clamp(-6,6); contact,weight,active,_,rotation=oracle_contact(b); global_condition=torch.cat((cond,predictor.global_dino(b['dino_global'])),-1); prediction=model(noisy_state,predicted_path,contact,step,global_condition).clamp(-6,6); raw=prediction*state_scale+state_mean; deformation=decode_state(ae,raw,predicted_path,b,weight,active,rotation,deformation_scale); mask=b['target_point_valid']&b['point_valid'][:,None]; metrics=deformation_metrics(deformation,b['deformation'],mask,b['is_soft'])
        for key,value in metrics.items():
            cohort='soft' if key.startswith('soft') else 'rigid'; count=int(b['is_soft'].sum()) if cohort=='soft' else int((~b['is_soft']).sum());
            if count: totals[key]=totals.get(key,0.)+float(value)*count
        error=(prediction-target).square().mean((0,1)); coefficient_error+=float(error[:4].mean())*size; latent_error+=float(error[4:].mean())*size; number+=size; counts['soft']+=int(b['is_soft'].sum()); counts['rigid']+=int((~b['is_soft']).sum())
    result={k:v/max(counts['soft' if k.startswith('soft') else 'rigid'],1) for k,v in totals.items()}; result['coefficient_x0_mse']=coefficient_error/max(number,1); result['residual_latent_x0_mse']=latent_error/max(number,1); model.train(); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',default='runs/dino_soft_diffusion_v1/mixed_floor_cache.pt'); p.add_argument('--c1',default='runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt'); p.add_argument('--path',default='runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt'); p.add_argument('--autoencoder',default='runs/dino_soft_diffusion_v1/E9a3_strong_rigid_autoencoder_best.pt'); p.add_argument('--contact',default='runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt'); p.add_argument('--output',default='runs/dino_soft_diffusion_v1/E9b_oracle_explicit_state_diffusion.json'); p.add_argument('--device',default='mps'); p.add_argument('--steps',type=int,default=2500); p.add_argument('--batch',type=int,default=16); p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--check-every',type=int,default=500); args=p.parse_args(); seed_all(46); device=torch.device(args.device)
    payload=torch.load(args.cache,map_location='cpu',weights_only=False); train,validation=prepare_joint(payload['train']),prepare_joint(payload['validation']); path_state=torch.load(args.path,map_location='cpu',weights_only=False); train=normalized_dino(train,path_state['dino_mean'],path_state['dino_scale']); validation=normalized_dino(validation,path_state['dino_mean'],path_state['dino_scale']); state=torch.load(args.c1,map_location=device,weights_only=False); ae_state=torch.load(args.autoencoder,map_location='cpu',weights_only=False); ae=ExplicitContactAutoencoder(ae_state['latent_dim']).to(device); ae.load_state_dict(ae_state['model']); ae.eval(); predictor=ContactPatchPredictor().to(device); predictor.load_state_dict(torch.load(args.contact,map_location='cpu',weights_only=False)['model']); predictor.eval()
    for module in (ae,predictor):
        for parameter in module.parameters(): parameter.requires_grad_(False)
    scale=ae_state['deformation_scale'].to(device); encoded_train=encode_all(ae,train,scale,args.batch,device); encoded_validation=encode_all(ae,validation,scale,args.batch,device); state_mean=encoded_train.mean((0,1),keepdim=True).to(device); state_scale=encoded_train.std((0,1),keepdim=True).clamp_min(.02).to(device); frames=train['token'].shape[1]; condition_dim=train['condition'].shape[-1]+5; base=load_c1(state,condition_dim,frames,device); path=ProtectedDinoPathDenoiser(base,6,condition_dim,train['dino_global'].shape[-1],frames).to(device); path.load_state_dict(path_state['model']); path.eval()
    for parameter in path.parameters(): parameter.requires_grad_(False)
    model=ExplicitStateDenoiser(4+ae_state['latent_dim'],condition_dim+32,frames).to(device).train(); optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); _,abar=cosine_schedule(30,device); ng=torch.Generator(device=device).manual_seed(46); ig=torch.Generator().manual_seed(46); soft=train['is_soft'].nonzero().flatten(); rigid=(~train['is_soft']).nonzero().flatten(); half=args.batch//2; output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); curve=[]; best=float('inf'); started=time.time()
    for step_index in range(1,args.steps+1):
        index=torch.cat((soft[torch.randint(len(soft),(half,),generator=ig)],rigid[torch.randint(len(rigid),(args.batch-half,),generator=ig)]))[torch.randperm(args.batch,generator=ig)]; b={k:v[index].to(device) for k,v in train.items()}; target=(encoded_train[index].to(device)-state_mean)/state_scale; clean_path=(b['token']-state['token_mean'].to(device))/state['token_scale'].to(device); step=torch.randint(30,(args.batch,),device=device,generator=ng); high=torch.rand(args.batch,device=device,generator=ng)<.6; step=torch.where(high,torch.randint(20,30,(args.batch,),device=device,generator=ng),step); a=abar[step][:,None,None]; noisy_path=torch.sqrt(a)*clean_path+torch.sqrt(1-a)*torch.randn(clean_path.shape,device=device,generator=ng); noisy_state=torch.sqrt(a)*target+torch.sqrt(1-a)*torch.randn(target.shape,device=device,generator=ng); plan=null_plan_like(b['support_condition']); cond=condition(b,state,device,plan)
        with torch.no_grad(): predicted_path=path(noisy_path,step,cond,b['plane_features'],b['physics_boundary_mask'],b['dino_global']).clamp(-6,6); contact,weight,active,_,rotation=oracle_contact(b); global_condition=torch.cat((cond,predictor.global_dino(b['dino_global'])),-1)
        prediction=model(noisy_state,predicted_path,contact,step,global_condition); state_loss=(prediction-target).square().mean(); raw=prediction*state_scale+state_mean; deformation=decode_state(ae,raw,predicted_path,b,weight,active,rotation,scale); mask=b['target_point_valid']&b['point_valid'][:,None]; w=mask[...,None]; reconstruction=((deformation-b['deformation']).square()*w).sum()/(w.sum().clamp_min(1)*3); s=b['is_soft']; direction=(1-torch.nn.functional.cosine_similarity((deformation[s]*w[s]).flatten(1),(b['deformation'][s]*w[s]).flatten(1),dim=-1,eps=1e-4)).mean(); rigid_loss=(deformation[~s].square()*w[~s]).sum()/(w[~s].sum().clamp_min(1)*3); loss=state_loss+.5*reconstruction+.05*direction+2*rigid_loss; optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if step_index%args.check_every: continue
        metrics=validate(model,path,predictor,ae,validation,encoded_validation,state,abar,state_mean,state_scale,scale,args.batch,device); objective=metrics['soft_deformation_rmse']+.1*(1-metrics['soft_direction_cosine'])+2*metrics['rigid_false_deformation']+.02*metrics['coefficient_x0_mse']; metrics.update(step=step_index,selection_objective=objective,elapsed_minutes=(time.time()-started)/60); curve.append(metrics); print(json.dumps(metrics),flush=True); checkpoint={'model':model.state_dict(),'curve':curve,'args':vars(args),'state_mean':state_mean.cpu(),'state_scale':state_scale.cpu(),'latent_dim':ae_state['latent_dim'],'architecture':'oracle_contact_explicit_coefficient_residual_diffusion_v1','oracle_contact':True,'sealed_test_used':False}; torch.save(checkpoint,output.with_name(f'{output.stem}_step{step_index}.pt'))
        if objective<best: best=objective; torch.save(checkpoint,output.with_name(f'{output.stem}_best.pt'))
        output.write_text(json.dumps({'experiment':'E9b_oracle_explicit_state_diffusion','curve':curve,'best_step':min(curve,key=lambda r:r['selection_objective'])['step'],'sealed_test_used':False},indent=2)+'\n')

if __name__=='__main__': main()
