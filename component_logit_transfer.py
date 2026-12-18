"""Readout-aware low-rank affine transfer fitted to target teacher letter logits."""
import argparse
import csv
import os
from pathlib import Path

import torch

from component_rank_swap import read_h
from component_readout import (METHODS, SEEDS, VARIANTS, evaluate_state,
                               full_items, read, save_scope_metrics)
from geometry_capture import sha256
from run_mask_study import load_config, model_from
from train_lora import write_json

PENALTIES=(.001,.01,.1,1.0)
MAPS=("logits_affine","hidden_to_logits","hidden_to_logits_target_dev")


def fit_ridge(x,y,fraction):
    mx,my=x.mean(0),y.mean(0)
    x,y=x-mx,y-my
    if x.shape[1]<=x.shape[0]:
        gram=x.T@x
        ridge=(fraction*gram.diag().mean()).clamp_min(1e-8)
        w=torch.linalg.solve(gram+ridge*torch.eye(gram.shape[0],device=x.device),x.T@y)
    else:
        gram=x@x.T
        ridge=(fraction*gram.diag().mean()).clamp_min(1e-8)
        weight=torch.linalg.solve(gram+ridge*torch.eye(gram.shape[0],device=x.device),y)
        w=x.T@weight
    return w,mx,my


def apply_ridge(x,fit):
    w,mx,my=fit
    return (x-mx)@w+my


def fit_select(x,y,groups):
    """Dev-only regularization selection by heldout centered letter-logit error."""
    train=[];validation=[]
    for indices in groups:
        validation.extend(indices[::5])
        train.extend(i for j,i in enumerate(indices) if j%5!=0)
    train=torch.tensor(train,device=x.device);validation=torch.tensor(validation,device=x.device)
    scores=[]
    for penalty in PENALTIES:
        fit=fit_ridge(x[train],y[train],penalty)
        error=apply_ridge(x[validation],fit)-y[validation]
        relative_error=error-error.mean(-1,keepdim=True)
        scores.append(float(relative_error.square().mean()))
    best=min(range(len(scores)),key=scores.__getitem__)
    all_idx=torch.cat((train,validation))
    return fit_ridge(x[all_idx],y[all_idx],PENALTIES[best]),PENALTIES[best],scores[best]


def predict(mapping,dev_source,dev_target,source,weights,decoder,groups,target):
    out=[];choices=[]
    group_list=list(groups.values()) if mapping!="hidden_to_logits_target_dev" else [groups[target]]
    for t in range(4):
        ds,dt,ts=dev_source[:,t],dev_target[:,t],source[:,t]
        src_logits=ds@weights.T
        teacher_shift=(dt-ds)@weights.T
        x=src_logits if mapping=="logits_affine" else ds
        test_x=ts@weights.T if mapping=="logits_affine" else ts
        fit,penalty,val_error=fit_select(x,teacher_shift,group_list)
        shift=apply_ridge(test_x,fit)
        correction=shift@decoder
        out.append(ts+correction)
        choices.append((penalty,val_error))
    return torch.stack(out,dim=1),choices


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.65)
    args.root.mkdir(parents=True,exist_ok=True)
    previous=read(args.previous/"full-manifest.json")
    source_manifest=args.source/"manifest.json"
    manifest=read(source_manifest)
    _,base,model_dir,encode=load_config(args.snapshot)
    probes,_,fingerprint=full_items(base,encode)
    if fingerprint!=previous["probe_fingerprint"] or str(model_dir.resolve())!=str(Path(previous["base_snapshot"]).resolve()):
        raise ValueError("Full test or snapshot changed")
    catalog={(m["method"],m["seed"],m["variant"]):m for m in manifest["models"]}
    indices=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev"]
    groups={d:[j for j,i in enumerate(indices) if manifest["probes"][i]["dataset"]==d] for d in VARIANTS[:3]}
    meta=dict(source_manifest_sha256=sha256(source_manifest),readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              code_sha256=sha256(Path(__file__)),fingerprint=fingerprint,probe_count=len(probes),maps=list(MAPS),
              penalties=list(PENALTIES),note="Match target teacher letter-logit shifts via affine regression, with dev-only penalty selection. Apply rank-at-most-five minimum-norm hidden correction before frozen head, no answer labels.")
    path=args.root/"manifest.json"
    if path.exists() and read(path)!=meta:
        raise ValueError("Logit transfer manifest changed")
    write_json(path,meta)
    model=model_from(model_dir);head=model.lm_head
    weights=head.weight[base["letter_ids"]].float()
    decoder=torch.linalg.solve(weights@weights.T,weights)
    assert torch.allclose(decoder@weights.T,torch.eye(len(weights),device=weights.device),atol=1e-4)
    cache=args.previous/"full_hidden"
    dev_base=torch.load(args.source/"base_hidden.pt",map_location="cpu",weights_only=True)["h"][indices].to("cuda")
    chosen=[]
    for method in METHODS:
        for seed in SEEDS:
            entries=[catalog[method,seed,v] for v in VARIANTS]
            dev={m["variant"]:dev_base+torch.load(args.source/"hidden"/f"{m['id']}.pt",map_location="cpu",weights_only=True)["delta"][indices].to("cuda") for m in entries}
            test={m["variant"]:read_h(cache/f"{m['id']}.pt",len(probes)) for m in entries}
            for source in VARIANTS:
                for target in VARIANTS:
                    if source==target:continue
                    pair=f"{method}-{seed}-{source}-to-{target}"
                    for name in MAPS:
                        if name=="hidden_to_logits_target_dev" and target=="mixed":continue
                        h,choices=predict(name,dev[source],dev[target],test[source],weights,decoder,groups,target)
                        labels=dict(scope="full",model=pair,method=method,seed=seed,variant=target,
                                    source_variant=source,target_variant=target,decomposition=name,part="mapped",
                                    source_model=catalog[method,seed,source]["id"],target_model=catalog[method,seed,target]["id"])
                        evaluate_state(args.root,labels,head,h,probes,base["letter_ids"],
                                       keep_items=name=="hidden_to_logits" and source!="mixed" and target!="mixed")
                        for t,(pen,val) in enumerate(choices):
                            chosen.append(dict(method=method,seed=seed,source=source,target=target,
                                               mapping=name,exit=t+1,penalty=pen,validation_relative_mse=val))
                    print("LOGIT TRANSFER",pair,"complete",flush=True)
            save_scope_metrics(args.root,"full")
    with (args.root/"selected-penalties.csv").open("w",newline="") as dst:
        writer=csv.DictWriter(dst,fieldnames=list(chosen[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(chosen)
    write_json(args.root/"complete.json",dict(status="complete",n=len(probes)))
    print("LOGIT TRANSFER COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--root",type=Path,default=Path("runs/component-logit-transfer"))
    run(p.parse_args())
