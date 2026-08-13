#!/usr/bin/env python3
"""Train one shared Gaussian linear-angular contact-state corrector."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import JointGaussianContactStateCorrector, joint_contact_loss
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all

def main():
    p=argparse.ArgumentParser()
    for name in ("dataset","manifest","config","global-checkpoint","output"): p.add_argument(f"--{name}",required=True)
    p.add_argument("--seed",type=int,required=True,choices=(42,123,456));p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=40);p.add_argument("--draws",type=int,default=120);p.add_argument("--lr",type=float,default=3e-4);p.add_argument("--patience",type=int,default=10)
    a=p.parse_args();seed_all(a.seed);device=torch.device(a.device);manifest=load_manifest(a.manifest)
    config=V5Config.from_dict(json.loads(Path(a.config).read_text()));options=TrainOptions(epochs=a.epochs,draws_per_epoch=a.draws,learning_rate=a.lr,patience=a.patience,accumulation=4,lr_plateau_patience=4,lr_plateau_factor=.5)
    train,validation=loaders(a.dataset,manifest,a.seed,("rigid",),options)
    physical,_=build_shared_modules(config,device);load_v5_stage(physical,a.global_checkpoint,"shared_global",device);freeze(physical)
    corrector=JointGaussianContactStateCorrector(config.model.hidden_dim).to(device)
    def step(batch):
        targets,_=targets_and_stages(batch);bounds={key:batch[key] for key in BOUNDARY_KEYS} if all(key in batch for key in BOUNDARY_KEYS) else floor_as_boundary(batch["floor_z"])
        with torch.no_grad():
            base=physical(**model_inputs(batch));shape,observed,radius=centered_reference(batch["x1"],batch["input_mask"])
        out=corrector(base.com,base.rotation,shape,base.physical_hidden,batch["input_mask"],radius,observed,**bounds)
        return joint_contact_loss(out,targets.com,targets.rotation,batch["target"],batch["target_mask"],targets.valid_rotation,base.com,base.rotation,radius,bounds["boundary_point"],bounds["boundary_normal"],bounds["boundary_mask"]).total
    best=_fit("joint_contact_corrector",corrector,train,validation,device,step,Path(a.output),a.seed,config,options,protected=(("shared_physical",physical),),metadata={"contact_policy":"single_shared_gaussian_recurrent_linear_angular_state","global_policy":"frozen_generic_boundary_kabsch","selection_population":"rigid_only","test_data_used":False})
    print(f"best_validation={best:.8f}")
if __name__=="__main__":main()
