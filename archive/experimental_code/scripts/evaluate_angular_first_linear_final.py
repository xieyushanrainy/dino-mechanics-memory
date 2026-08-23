#!/usr/bin/env python3
"""Evaluate global -> angular-first -> final-linear validation behavior."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import torch
from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import GaussianAngularContactCorrector,GaussianContactRigidCorrector,point_plane_distance
from dino_mechanics_memory.data import dataset,load_manifest,model_inputs,targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import build_shared_modules,load_v5_stage
from dino_mechanics_memory.validation_panels import classify_boundary_panel

def main():
    p=argparse.ArgumentParser();
    for name in ('dataset','manifest','config','global-checkpoint','angular-checkpoint','linear-checkpoint','output'): p.add_argument(f'--{name}',required=True)
    p.add_argument('--device',default='cuda'); a=p.parse_args(); device=torch.device(a.device)
    manifest=load_manifest(a.manifest); config=V5Config.from_dict(json.loads(Path(a.config).read_text()))
    physical,_=build_shared_modules(config,device); load_v5_stage(physical,a.global_checkpoint,'shared_global',device); physical.eval()
    angular=GaussianAngularContactCorrector(config.model.hidden_dim).to(device); angular_state=load_v5_stage(angular,a.angular_checkpoint,'angular_first_contact_corrector',device); angular.eval()
    linear=GaussianContactRigidCorrector(config.model.hidden_dim).to(device); load_v5_stage(linear,a.linear_checkpoint,'final_linear_rest_corrector',device); linear.eval()
    validation=dataset(a.dataset,manifest,'validation',families=('rigid','soft_body'),seed=angular_state['seed'])
    groups=defaultdict(lambda:defaultdict(list)); panels=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with torch.inference_mode():
      for sample in validation:
        b={k:(v[None].to(device) if torch.is_tensor(v) else [v]) for k,v in sample.items()}; bounds={k:b[k] for k in ('boundary_point','boundary_normal','boundary_velocity','boundary_mask')}
        base=physical(**model_inputs(b)); shape,observed,radius=centered_reference(b['x1'],b['input_mask']); ang=angular(base.com,base.rotation,shape,base.physical_hidden,b['input_mask'],radius,**bounds); final=linear(base.com,ang.rotation,shape,base.physical_hidden,b['input_mask'],radius,observed,**bounds); targets,_=targets_and_stages(b)
        target_distance=point_plane_distance(b['target'],bounds['boundary_point'],bounds['boundary_normal']); valid=b['target_mask'][...,None]&bounds['boundary_mask'][:,None,None]; target_min=target_distance.masked_fill(~valid,torch.inf).amin((2,3))/radius[:,None]; contact=target_min<=0.02
        target_com=(b['target']*b['target_mask'][...,None]).sum(2)/b['target_mask'].sum(2,keepdim=True).clamp_min(1); target_speed=torch.linalg.vector_norm(target_com[:,1:]-target_com[:,:-1],dim=-1)/radius[:,None]; rest=contact[:,1:]&(target_speed<=0.01)
        cohort='rigid_only' if sample['family']=='rigid' else 'soft_inclusive'; panel=classify_boundary_panel(sample.get('environment','floor'),b['target'],b['target_mask'],radius,bounds['boundary_point'],bounds['boundary_normal'],bounds['boundary_mask'])
        for name,rotation,position,com in (('baseline',base.rotation,base.position,base.com),('angular_first',ang.rotation,ang.position,ang.com),('final_linear',ang.rotation,final.position,final.com)):
          point=torch.linalg.vector_norm(position-b['target'],dim=-1)/radius[:,None,None]; point=float((point*b['target_mask']).sum()/b['target_mask'].sum().clamp_min(1)); rot=float((rotation_geodesic(rotation,targets.rotation)*180/torch.pi*targets.valid_rotation).sum()/targets.valid_rotation.sum().clamp_min(1)); pred=point_plane_distance(position,bounds['boundary_point'],bounds['boundary_normal']).masked_fill(~valid,torch.inf).amin((2,3))/radius[:,None]; floating=float(((pred>0.05)&contact).sum()/contact.sum().clamp_min(1)); speed=torch.linalg.vector_norm(com[:,1:]-com[:,:-1],dim=-1)/radius[:,None]; rest_speed=float((speed*rest).sum()/rest.sum().clamp_min(1)); moving=float(((speed>0.01)&rest).sum()/rest.sum().clamp_min(1))
          values={'point_error':point,'rotation_degrees':rot,'false_floating_rate':floating,'rest_mean_com_speed':rest_speed,'rest_moving_frame_rate':moving}
          for metric,value in values.items(): groups[cohort][f'{name}_{metric}'].append(value); panels[panel][cohort][f'{name}_{metric}'].append(value)
    mean=lambda d:{k:sum(v)/len(v) for k,v in d.items()}; report={'seed':angular_state['seed'],'split':'validation','test_data_used':False,'cohorts':{c:mean(m) for c,m in groups.items()},'panels':{p:{c:mean(m) for c,m in cs.items()} for p,cs in panels.items()}}
    Path(a.output).write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
