#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E9a: test explicit contact coefficients plus a compact residual latent."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import torch
from dino_mechanics_memory.training import seed_all
from .contact_model import oracle_floor_contact_features
from .explicit_contact_model import ExplicitContactAutoencoder,decode_contact_coefficients,factor_contact_deformation
from .train_joint import deformation_metrics,prepare_joint
from .train_path import normalized_dino

def contact_data(batch):
    _,_,normal,weight,_=oracle_floor_contact_features(batch); active=(batch['physics_contact']&batch['valid']).float(); return weight,active,normal[:,:,0]

@torch.no_grad()
def validate(model,data,state,scale,batch_size,device):
    model.eval(); totals={}; counts={'soft':0,'rigid':0}; explained=0.; number=0
    for start in range(0,len(data['token']),batch_size):
        b={k:v[start:start+batch_size].to(device) for k,v in data.items()}; path=(b['token']-state['token_mean'].to(device))/state['token_scale'].to(device); weight,active,normal=contact_data(b); mask=b['target_point_valid']&b['point_valid'][:,None]
        coefficient,residual,explicit=factor_contact_deformation(b['deformation'].float(),b['point_reference'],weight,active,normal,b['point_valid']); latent=model.encode(residual/scale,b['point_reference'],b['point_dino'],b['point_valid']); predicted_residual=model.decode_residual(latent,coefficient,path,b['point_reference'],b['point_dino'],b['point_valid'])*scale
        prediction=decode_contact_coefficients(coefficient,b['point_reference'],weight,active,normal,b['point_valid'])+predicted_residual; metrics=deformation_metrics(prediction,b['deformation'],mask,b['is_soft'])
        for key,value in metrics.items():
            cohort='soft' if key.startswith('soft') else 'rigid'; count=int(b['is_soft'].sum()) if cohort=='soft' else int((~b['is_soft']).sum())
            if count: totals[key]=totals.get(key,0.)+float(value)*count
        target_energy=(b['deformation'].float().square()*mask[...,None]).sum(); explained+=float((explicit.square()*mask[...,None]).sum()/target_energy.clamp_min(1e-8))*len(b['token']); number+=len(b['token']); counts['soft']+=int(b['is_soft'].sum()); counts['rigid']+=int((~b['is_soft']).sum())
    result={k:v/max(counts['soft' if k.startswith('soft') else 'rigid'],1) for k,v in totals.items()}; result['explicit_energy_fraction']=explained/max(number,1); model.train(); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',default='runs/dino_soft_diffusion_v1/mixed_floor_cache.pt'); p.add_argument('--c1',default='runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt'); p.add_argument('--path',default='runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt'); p.add_argument('--output',default='runs/dino_soft_diffusion_v1/E9a_explicit_contact_autoencoder.json'); p.add_argument('--device',default='mps'); p.add_argument('--steps',type=int,default=3000); p.add_argument('--batch',type=int,default=12); p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--check-every',type=int,default=500); p.add_argument('--resume',default=''); p.add_argument('--rigid-weight',type=float,default=0.0); args=p.parse_args(); seed_all(45); device=torch.device(args.device)
    payload=torch.load(args.cache,map_location='cpu',weights_only=False); train,validation=prepare_joint(payload['train']),prepare_joint(payload['validation']); path_state=torch.load(args.path,map_location='cpu',weights_only=False); train=normalized_dino(train,path_state['dino_mean'],path_state['dino_scale']); validation=normalized_dino(validation,path_state['dino_mean'],path_state['dino_scale']); state=torch.load(args.c1,map_location='cpu',weights_only=False)
    soft_mask=train['is_soft'][:,None,None]&train['target_point_valid']; scale=torch.sqrt((train['deformation'].square()*soft_mask[...,None]).sum()/(soft_mask.sum().clamp_min(1)*3)).clamp_min(.005).reshape(1,1,1,1).to(device)
    model=ExplicitContactAutoencoder().to(device).train()
    if args.resume: model.load_state_dict(torch.load(args.resume,map_location=device,weights_only=False)['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); generator=torch.Generator().manual_seed(45); soft=train['is_soft'].nonzero().flatten(); rigid=(~train['is_soft']).nonzero().flatten(); half=args.batch//2; output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); curve=[]; best=float('inf'); started=time.time()
    for step in range(1,args.steps+1):
        index=torch.cat((soft[torch.randint(len(soft),(half,),generator=generator)],rigid[torch.randint(len(rigid),(args.batch-half,),generator=generator)]))[torch.randperm(args.batch,generator=generator)]; b={k:v[index].to(device) for k,v in train.items()}; path=(b['token']-state['token_mean'].to(device))/state['token_scale'].to(device); weight,active,normal=contact_data(b); coefficient,residual,explicit=factor_contact_deformation(b['deformation'].float(),b['point_reference'],weight,active,normal,b['point_valid']); latent=model.encode(residual/scale,b['point_reference'],b['point_dino'],b['point_valid']); predicted=model.decode_residual(latent,coefficient,path,b['point_reference'],b['point_dino'],b['point_valid'])*scale+explicit; mask=b['target_point_valid']&b['point_valid'][:,None]; w=mask[...,None]; reconstruction=((predicted-b['deformation']).square()*w).sum()/(w.sum().clamp_min(1)*3); s=b['is_soft']; direction=(1-torch.nn.functional.cosine_similarity((predicted[s]*w[s]).flatten(1),(b['deformation'][s]*w[s]).flatten(1),dim=-1,eps=1e-4)).mean(); rigid_mask=w[~s]; rigid_loss=(predicted[~s].square()*rigid_mask).sum()/(rigid_mask.sum().clamp_min(1)*3); loss=reconstruction+0.1*direction+args.rigid_weight*rigid_loss+1e-4*latent.square().mean(); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if step%args.check_every: continue
        metrics=validate(model,validation,state,scale,args.batch,device); objective=metrics['soft_deformation_rmse']+.1*(1-metrics['soft_direction_cosine'])+2*metrics['rigid_false_deformation']; metrics.update(step=step,selection_objective=objective,elapsed_minutes=(time.time()-started)/60); curve.append(metrics); print(json.dumps(metrics),flush=True); checkpoint={'model':model.state_dict(),'curve':curve,'args':vars(args),'deformation_scale':scale.cpu(),'latent_dim':model.latent_dim,'architecture':'explicit_contact_coefficients_residual_autoencoder_v1','coefficient_order':['normal','tangent_1','tangent_2','spread'],'oracle_contact':True,'sealed_test_used':False}; torch.save(checkpoint,output.with_name(f'{output.stem}_step{step}.pt'))
        if objective<best: best=objective; torch.save(checkpoint,output.with_name(f'{output.stem}_best.pt'))
        output.write_text(json.dumps({'experiment':'E9a_explicit_contact_autoencoder','curve':curve,'best_step':min(curve,key=lambda r:r['selection_objective'])['step'],'sealed_test_used':False},indent=2)+'\n')

if __name__=='__main__': main()
