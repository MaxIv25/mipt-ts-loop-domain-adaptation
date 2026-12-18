"""Train small residual linear answer-logit heads on dev: teacher KL or gold CE."""
import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from component_rank_swap import read_h
from component_readout import (METHODS, SEEDS, VARIANTS, evaluate_state,
                               full_items, read, save_scope_metrics)
from geometry_capture import sha256
from run_mask_study import load_config, model_from
from train_lora import write_json

LETTERS="ABCDE"
MAPS=("teacher_kl_hidden","teacher_kl_logits","supervised_target_dev")
PENALTIES=(.01,.1,1.0)
STEPS=120


def correction(x,w,b):
    value=x@w+b[:,None,:]
    return value-value.mean(dim=-1,keepdim=True)


def loss_by_loop(source,shift,target,mask):
    logp=F.log_softmax((source+shift).masked_fill(~mask[None],-1e9),dim=-1)
    return -(target*logp).sum(-1).mean(-1)


def fit(source,target_prob,mask,features,test_features,groups):
    train=[];val=[]
    for group in groups:
        val.extend(group[::5])
        train.extend(i for j,i in enumerate(group) if j%5!=0)
    train=torch.tensor(train,device=features.device)
    val=torch.tensor(val,device=features.device)
    # [4, observations, features], normalizing each exit only on fit dev.
    features=features.transpose(0,1).contiguous()
    test_features=test_features.transpose(0,1).contiguous()
    source=source.transpose(0,1).contiguous()
    target_prob=target_prob.transpose(0,1).contiguous()
    mu=features[:,train].mean(1,keepdim=True)
    scale=(features[:,train]-mu).square().sum(-1).mean(1).sqrt().clamp_min(1e-6)[:,None,None]
    x=(features-mu)/scale;test_x=(test_features-mu)/scale
    best=torch.full((4,),float("inf"),device=x.device)
    best_w=torch.zeros((4,x.shape[-1],5),device=x.device)
    best_b=torch.zeros((4,5),device=x.device)
    selected_penalty=torch.zeros(4,device=x.device);selected_step=torch.zeros(4,device=x.device)
    for penalty in PENALTIES:
        w=torch.nn.Parameter(torch.zeros_like(best_w))
        b=torch.nn.Parameter(torch.zeros_like(best_b))
        opt=torch.optim.Adam((w,b),lr=.03)
        for step in range(STEPS+1):
            if step%20==0 or step==STEPS:
                with torch.no_grad():
                    shifts=correction(x[:,val],w,b)
                    v=loss_by_loop(source[:,val],shifts,target_prob[:,val],mask[val])
                    improved=v<best
                    best=torch.minimum(best,v)
                    best_w[improved]=w.detach()[improved]
                    best_b[improved]=b.detach()[improved]
                    selected_penalty[improved]=penalty;selected_step[improved]=step
            if step==STEPS:break
            shift=correction(x[:,train],w,b)
            loss=loss_by_loop(source[:,train],shift,target_prob[:,train],mask[train]).mean()+penalty*shift.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        predicted=correction(test_x,best_w,best_b).transpose(0,1).contiguous()
    return predicted,list(zip(selected_penalty.tolist(),selected_step.tolist(),best.tolist()))


def run(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.65)
    args.root.mkdir(parents=True,exist_ok=True)
    previous=read(args.previous/"full-manifest.json")
    source_manifest=args.source/"manifest.json";manifest=read(source_manifest)
    _,base,model_dir,encode=load_config(args.snapshot)
    probes,_,fingerprint=full_items(base,encode)
    if fingerprint!=previous["probe_fingerprint"] or str(model_dir.resolve())!=str(Path(previous["base_snapshot"]).resolve()):
        raise ValueError("Full test or base changed")
    catalog={(m["method"],m["seed"],m["variant"]):m for m in manifest["models"]}
    idx=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev"]
    dev_probes=[manifest["probes"][i] for i in idx]
    groups={d:[i for i,p in enumerate(dev_probes) if p["dataset"]==d] for d in VARIANTS[:3]}
    gold=torch.tensor([LETTERS.index(p["gold"]) for p in dev_probes],device="cuda")
    mask=torch.arange(5,device="cuda")[None]<torch.tensor([p["choices"] for p in dev_probes],device="cuda")[:,None]
    one_hot=F.one_hot(gold,5).float()[:,None,:].expand(-1,4,-1)
    meta=dict(source_manifest_sha256=sha256(source_manifest),readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              code_sha256=sha256(Path(__file__)),fingerprint=fingerprint,probe_count=len(probes),
              maps=list(MAPS),penalties=list(PENALTIES),candidate_steps=STEPS,
              note="Train additive linear shift on 5 logits with masked teacher-distribution CE (equivalent to teacher KL) or supervised gold CE, selecting penalty and step on dev validation. Residual shift centered over five letters, mapped into frozen head row space; no full test labels used.")
    path=args.root/"manifest.json"
    if path.exists() and read(path)!=meta:raise ValueError("Choice map protocol changed")
    write_json(path,meta)
    with torch.no_grad():
        model=model_from(model_dir);head=model.lm_head
        model.requires_grad_(False)
        weights=head.weight[base["letter_ids"]].float()
        decoder=torch.linalg.solve(weights@weights.T,weights)
        cache=args.previous/"full_hidden"
        dev_base=torch.load(args.source/"base_hidden.pt",map_location="cpu",weights_only=True)["h"][idx].to("cuda")
    choices=[]
    for method in METHODS:
        for seed in SEEDS:
            entries=[catalog[method,seed,v] for v in VARIANTS]
            with torch.no_grad():
                dev={m["variant"]:dev_base+torch.load(args.source/"hidden"/f"{m['id']}.pt",map_location="cpu",weights_only=True)["delta"][idx].to("cuda") for m in entries}
                test={m["variant"]:read_h(cache/f"{m['id']}.pt",len(probes)) for m in entries}
            for source in VARIANTS:
                with torch.no_grad():
                    source_logits=dev[source]@weights.T
                    test_logits=test[source]@weights.T
                for target in VARIANTS:
                    if source==target:continue
                    pair=f"{method}-{seed}-{source}-to-{target}"
                    with torch.no_grad():
                        teacher=F.softmax((dev[target]@weights.T).masked_fill(~mask[:,None,:],-1e9),dim=-1)
                    for name in MAPS:
                        # Gold CE for a mixed target uses all three dev groups.
                        chosen_groups=([groups[target]] if name=="supervised_target_dev" and target!="mixed" else list(groups.values()))
                        train_target=one_hot if name=="supervised_target_dev" else teacher
                        feats=source_logits if name=="teacher_kl_logits" else dev[source]
                        test_feats=test_logits if name=="teacher_kl_logits" else test[source]
                        shift,selection=fit(source_logits,train_target,mask,feats,test_feats,chosen_groups)
                        with torch.no_grad():
                            h=test[source]+shift@decoder
                            labels=dict(scope="full",model=pair,method=method,seed=seed,variant=target,
                                        source_variant=source,target_variant=target,decomposition=name,part="mapped",
                                        source_model=catalog[method,seed,source]["id"],target_model=catalog[method,seed,target]["id"])
                            evaluate_state(args.root,labels,head,h,probes,base["letter_ids"],
                                           keep_items=name=="teacher_kl_hidden" and source!="mixed" and target!="mixed")
                        for t,(p,step,val) in enumerate(selection):
                            choices.append(dict(method=method,seed=seed,source=source,target=target,mapping=name,
                                                exit=t+1,penalty=p,steps=step,val_loss=val))
                    print("CHOICE TRANSFER",pair,"complete",flush=True)
            save_scope_metrics(args.root,"full")
    with (args.root/"selected-fit.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(choices[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(choices)
    write_json(args.root/"complete.json",dict(status="complete",n=len(probes)))
    print("CHOICE TRANSFER COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--root",type=Path,default=Path("runs/component-choice-transfer"))
    run(p.parse_args())
