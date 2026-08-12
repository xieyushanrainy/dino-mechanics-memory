#!/usr/bin/env python3
from __future__ import annotations

import argparse, json
from pathlib import Path
import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest,model_inputs,targets_and_stages
from dino_mechanics_memory.floor_losses import floor_consistency_loss
from dino_mechanics_memory.losses import com_trajectory_loss
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.prospective_contact import ProspectiveContactEncoder,ProspectiveConditionedMotion
from dino_mechanics_memory.rotation_kabsch import PointwiseKabschRotation,kabsch_rotation_loss
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import TrainOptions,_fit,build_shared_modules,load_v5_stage,loaders,seed_all

def load_contact(module,path,seed,device):
    s=torch.load(path,map_location=device,weights_only=False)
    if s.get("stage")!="prospective_contact" or s.get("architecture_contract")!=module.contract_version or s.get("seed")!=seed:
        raise ValueError("incompatible prospective-contact checkpoint")
    module.load_state_dict(s["model"],strict=True)

def main():
    p=argparse.ArgumentParser()
    for name in ("dataset","manifest","config","global-checkpoint","kabsch-checkpoint","contact-checkpoint","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--condition",required=True,choices=("contact","control")); p.add_argument("--seed",type=int,required=True,choices=(42,123))
    p.add_argument("--device",default="cuda"); p.add_argument("--epochs",type=int,default=20); p.add_argument("--draws",type=int,default=120)
    p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--patience",type=int,default=6)
    a=p.parse_args(); seed_all(a.seed); device=torch.device(a.device)
    manifest=load_manifest(a.manifest); config=V5Config.from_dict(json.loads(Path(a.config).read_text()))
    options=TrainOptions(epochs=a.epochs,draws_per_epoch=a.draws,learning_rate=a.lr,patience=a.patience,accumulation=4,lr_plateau_patience=2)
    train,val=loaders(a.dataset,manifest,a.seed,("rigid","soft_body"),options)
    physical,_=build_shared_modules(config,device); state=load_v5_stage(physical,a.global_checkpoint,"shared_global",device)
    if state["seed"]!=a.seed: raise ValueError("global checkpoint seed mismatch")
    freeze(physical)
    contact=ProspectiveContactEncoder(config.model.hidden_dim,32).to(device); load_contact(contact,a.contact_checkpoint,a.seed,device); freeze(contact)
    old=PointwiseKabschRotation(config.model.hidden_dim,config.model.hidden_dim).to(device); load_kabsch_any(old,a.kabsch_checkpoint,a.seed,device)
    motion=ProspectiveConditionedMotion(config.model.hidden_dim,32,config.model.hidden_dim,a.condition=="contact").to(device); motion.initialize_rotation(old)
    def step(batch):
        targets,_=targets_and_stages(batch)
        with torch.no_grad():
            base=physical(**model_inputs(batch)); ref,_,radius=centered_reference(batch["x1"],batch["input_mask"])
            gap=base.ballistic_com[:,:,None,2]+ref[:,None,:,2]-batch["floor_z"][:,None,None]
            prospective=contact(base.physical_hidden,ref,batch["x1"]-batch["x0"],gap,batch["input_mask"],radius)
        com,rotation=motion(base.com,base.physical_hidden,prospective,ref,batch["x1"]-batch["x0"],gap,batch["input_mask"],radius)
        valid=batch["target_mask"].any(2); rotvalid=targets.valid_rotation&valid
        comloss=com_trajectory_loss(com,targets.com,radius,valid).total
        rotloss=kabsch_rotation_loss(rotation,targets.rotation,rotvalid).total
        floor=floor_consistency_loss(com,rotation,targets,batch["target_mask"],batch["floor_z"],gap_weight=2.,penetration_weight=.5,contact_velocity_weight=.5).total
        return comloss+2*rotloss+floor
    best=_fit("prospective_motion_"+a.condition,motion,train,val,device,step,Path(a.output),a.seed,config,options,
              protected=(("global",physical),("prospective_contact",contact)),metadata={"condition":a.condition,"matched_ablation":True,"test_data_used":False})
    print(f"best_validation={best:.8f}")

def load_kabsch_any(module,path,seed,device):
    s=torch.load(path,map_location=device,weights_only=False)
    if s.get("stage")!="rotation_kabsch" or s.get("architecture_contract")!=module.contract_version or s.get("seed")!=seed:
        raise ValueError("incompatible matching-seed Kabsch checkpoint")
    module.load_state_dict(s["model"],strict=True)

if __name__=="__main__": main()
