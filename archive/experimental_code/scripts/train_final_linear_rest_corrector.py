#!/usr/bin/env python3
"""Train final COM/support correction conditioned on frozen angular-first rotation."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import GaussianAngularContactCorrector, GaussianContactRigidCorrector, contact_corrector_loss
from dino_mechanics_memory.data import load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True); parser.add_argument('--manifest',required=True); parser.add_argument('--config',required=True)
    parser.add_argument('--global-checkpoint',required=True); parser.add_argument('--angular-checkpoint',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--seed',type=int,required=True,choices=(42,123,456)); parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int,default=150); parser.add_argument('--draws',type=int,default=120); parser.add_argument('--lr',type=float,default=3e-4); parser.add_argument('--patience',type=int,default=20)
    args=parser.parse_args(); seed_all(args.seed); device=torch.device(args.device)
    manifest=load_manifest(args.manifest); config=V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options=TrainOptions(epochs=args.epochs,draws_per_epoch=args.draws,learning_rate=args.lr,patience=args.patience,accumulation=4,lr_plateau_patience=3,lr_plateau_factor=0.5)
    train_loader,validation_loader=loaders(args.dataset,manifest,args.seed,('rigid',),options)
    physical,_=build_shared_modules(config,device); load_v5_stage(physical,args.global_checkpoint,'shared_global',device); freeze(physical)
    angular=GaussianAngularContactCorrector(config.model.hidden_dim).to(device); load_v5_stage(angular,args.angular_checkpoint,'angular_first_contact_corrector',device); freeze(angular)
    linear=GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    def step(batch):
        boundaries={key:batch[key] for key in BOUNDARY_KEYS} if all(key in batch for key in BOUNDARY_KEYS) else floor_as_boundary(batch['floor_z'])
        with torch.no_grad():
            baseline=physical(**model_inputs(batch)); shape,observed_com,radius=centered_reference(batch['x1'],batch['input_mask'])
            angular_output=angular(baseline.com,baseline.rotation,shape,baseline.physical_hidden,batch['input_mask'],radius,**boundaries)
        output=linear(baseline.com,angular_output.rotation,shape,baseline.physical_hidden,batch['input_mask'],radius,observed_com,**boundaries)
        return contact_corrector_loss(output,batch['target'],batch['target_mask'],baseline.com,radius,boundaries['boundary_point'],boundaries['boundary_normal'],boundaries['boundary_mask'],observed_com=observed_com,velocity_match_weight=1.0,rest_velocity_weight=5.0,tangential_rest_weight=5.0,terminal_drift_weight=2.0,robust_persistent_rest=True).total
    best=_fit('final_linear_rest_corrector',linear,train_loader,validation_loader,device,step,Path(args.output),args.seed,config,options,protected=(('shared_physical',physical),('angular_first_corrector',angular)),metadata={'order':'frozen_global_then_frozen_angular_then_final_linear','rest_policy':'robust_persistent_full_and_tangential_velocity_plus_terminal_drift_v1','selection_population':'rigid_only','test_data_used':False})
    print(f'best_validation={best:.8f}')
if __name__=='__main__': main()
