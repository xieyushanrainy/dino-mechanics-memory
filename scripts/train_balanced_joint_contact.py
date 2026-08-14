#!/usr/bin/env python3
"""MVP A+B: diagnose gradients and alternate linear/angular contact updates."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    JointGaussianContactStateCorrector, balanced_contact_losses,
    task_gradient_diagnostics,
)
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import assert_unchanged, freeze, snapshot
from dino_mechanics_memory.training import (
    TrainOptions, atomic_save, build_shared_modules, load_v5_stage,
    loaders, move, seed_all,
)

def main():
    p=argparse.ArgumentParser()
    for name in ("dataset","manifest","config","global-checkpoint","output"):p.add_argument(f"--{name}",required=True)
    p.add_argument("--initial-checkpoint")
    p.add_argument("--seed",type=int,required=True,choices=(42,123,456));p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=35);p.add_argument("--draws",type=int,default=120)
    p.add_argument("--linear-lr",type=float,default=1e-4);p.add_argument("--angular-lr",type=float,default=5e-4)
    p.add_argument("--angular-steps",type=int,default=2);p.add_argument("--patience",type=int,default=10)
    a=p.parse_args();seed_all(a.seed);device=torch.device(a.device);manifest=load_manifest(a.manifest)
    config=V5Config.from_dict(json.loads(Path(a.config).read_text()));options=TrainOptions(epochs=a.epochs,draws_per_epoch=a.draws,learning_rate=a.linear_lr,patience=a.patience,accumulation=1)
    train,validation=loaders(a.dataset,manifest,a.seed,("rigid",),options)
    physical,_=build_shared_modules(config,device);load_v5_stage(physical,a.global_checkpoint,"shared_global",device);freeze(physical)
    model=JointGaussianContactStateCorrector(config.model.hidden_dim).to(device)
    if a.initial_checkpoint:
        load_v5_stage(model,a.initial_checkpoint,"joint_contact_corrector",device)
    shared=list(model.input.parameters())+list(model.recurrent.parameters())
    linear_parameters=shared+list(model.linear_delta.parameters())+list(model.activation.parameters())
    angular_parameters=shared+list(model.angular_delta.parameters())+list(model.activation.parameters())
    linear_optimizer=torch.optim.AdamW(linear_parameters,lr=a.linear_lr,weight_decay=1e-4)
    angular_optimizer=torch.optim.AdamW(angular_parameters,lr=a.angular_lr,weight_decay=1e-4)
    protected=(("shared_physical",physical),);protected_hash=snapshot(protected)

    def prepare(raw):
        batch=move(raw,device);targets,_=targets_and_stages(batch)
        bounds={key:batch[key] for key in BOUNDARY_KEYS} if all(key in batch for key in BOUNDARY_KEYS) else floor_as_boundary(batch["floor_z"])
        with torch.no_grad():
            base=physical(**model_inputs(batch));shape,observed,radius=centered_reference(batch["x1"],batch["input_mask"])
        return batch,targets,bounds,base,shape,observed,radius

    def forward_loss(values):
        batch,targets,bounds,base,shape,observed,radius=values
        output=model(base.com,base.rotation,shape,base.physical_hidden,batch["input_mask"],radius,observed,**bounds)
        return balanced_contact_losses(output,targets.com,targets.rotation,batch["target"],batch["target_mask"],targets.valid_rotation,base.com,base.rotation,radius,bounds["boundary_point"],bounds["boundary_normal"],bounds["boundary_mask"])

    output=Path(a.output);output.mkdir(parents=True,exist_ok=True);history=[];best=float("inf");bad=0;started=time.monotonic()
    for epoch in range(1,a.epochs+1):
        epoch_started=time.monotonic();model.train();linear_total=angular_total=0.;count=0;diagnostic_rows=[]
        for raw in train:
            values=prepare(raw)
            losses=forward_loss(values)
            if count<4:diagnostic_rows.append(task_gradient_diagnostics(losses.linear,losses.angular,shared))
            linear_optimizer.zero_grad(set_to_none=True);losses.linear.backward();torch.nn.utils.clip_grad_norm_(linear_parameters,1.0);linear_optimizer.step();linear_total+=float(losses.linear.detach())
            angular_value=0.
            for _ in range(a.angular_steps):
                losses=forward_loss(values);angular_optimizer.zero_grad(set_to_none=True);losses.angular.backward();torch.nn.utils.clip_grad_norm_(angular_parameters,1.0);angular_optimizer.step();angular_value+=float(losses.angular.detach())
            angular_total+=angular_value/a.angular_steps;count+=1
        model.eval();validation_total=0.;validation_count=0
        with torch.no_grad():
            for raw in validation:
                validation_total+=float(forward_loss(prepare(raw)).selection);validation_count+=1
        score=validation_total/max(validation_count,1);assert_unchanged(protected,protected_hash)
        diagnostics={key:sum(row[key] for row in diagnostic_rows)/max(len(diagnostic_rows),1) for key in diagnostic_rows[0]}
        row={"epoch":epoch,"linear_train":linear_total/max(count,1),"angular_train":angular_total/max(count,1),"validation":score,**diagnostics,"epoch_seconds":time.monotonic()-epoch_started,"elapsed_seconds":time.monotonic()-started}
        history.append(row);print(f"[balanced_joint_contact seed={a.seed}] epoch={epoch}/{a.epochs} linear={row['linear_train']:.6f} angular={row['angular_train']:.6f} validation={score:.6f} ratio={row['linear_to_angular_ratio']:.2f} cosine={row['gradient_cosine']:.3f} conflict={row['gradient_conflict']:.2f}",flush=True)
        if score<best:
            best=score;bad=0;atomic_save({"contract":"v5_random_initialization_stage_v1","architecture_contract":model.contract_version,"stage":"balanced_joint_contact_corrector","seed":a.seed,"model":model.state_dict(),"validation":score,"config":config.to_dict(),"options":vars(a),"protected":protected_hash,"metadata":{"optimization":"one_linear_then_two_angular_updates","diagnostics":"shared_gradient_norm_ratio_cosine_conflict","angular_supervision":"absolute_relative_rest_support","global_policy":"frozen","test_data_used":False}},output/"best.pt")
        else:bad+=1
        (output/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        if bad>=a.patience:break
    print(f"best_validation={best:.8f}")
if __name__=="__main__":main()
