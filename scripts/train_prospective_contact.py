#!/usr/bin/env python3
from __future__ import annotations

import argparse, json
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    interaction_labels, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.prospective_contact import ProspectiveContactEncoder
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)


def main():
    p=argparse.ArgumentParser()
    for name in ("dataset","manifest","config","global-checkpoint","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--seed",type=int,required=True,choices=(42,123))
    p.add_argument("--device",default="cuda"); p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--draws",type=int,default=120); p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--patience",type=int,default=5)
    a=p.parse_args(); seed_all(a.seed); device=torch.device(a.device)
    manifest=load_manifest(a.manifest); config=V5Config.from_dict(json.loads(Path(a.config).read_text()))
    options=TrainOptions(epochs=a.epochs,draws_per_epoch=a.draws,learning_rate=a.lr,
                         patience=a.patience,accumulation=4,lr_plateau_patience=2)
    train,val=loaders(a.dataset,manifest,a.seed,("rigid","soft_body"),options)
    physical,_=build_shared_modules(config,device); state=load_v5_stage(physical,a.global_checkpoint,"shared_global",device)
    if state["seed"]!=a.seed: raise ValueError("global checkpoint seed mismatch")
    freeze(physical); encoder=ProspectiveContactEncoder(config.model.hidden_dim,32).to(device)
    def step(batch):
        targets,stages=targets_and_stages(batch)
        with torch.no_grad():
            out=physical(**model_inputs(batch)); ref,_,radius=centered_reference(batch["x1"],batch["input_mask"])
            gap=out.ballistic_com[:,:,None,2]+ref[:,None,:,2]-batch["floor_z"][:,None,None]
            target,time,time_valid=interaction_labels(batch,targets,stages)
        pred=encoder(out.physical_hidden,ref,batch["x1"]-batch["x0"],gap,batch["input_mask"],radius)
        valid=batch["target_mask"]
        positives=(target&valid).sum(); negatives=((~target)&valid).sum()
        pos_weight=(negatives/positives.clamp_min(1)).clamp(1,20).detach()
        raw=F.binary_cross_entropy_with_logits(pred.logits,target.float(),reduction="none",pos_weight=pos_weight)
        contact=(raw*valid).sum()/valid.sum().clamp_min(1)
        event_raw=F.smooth_l1_loss(pred.event_time,time,reduction="none")
        event=(event_raw*time_valid).sum()/time_valid.sum().clamp_min(1)
        return contact+0.1*event
    best=_fit("prospective_contact",encoder,train,val,device,step,Path(a.output),a.seed,config,options,
              protected=(("global",physical),),metadata={"inputs":"observations_geometry_ballistic_floor_only","test_data_used":False})
    print(f"best_validation={best:.8f}")
if __name__=="__main__": main()
