"""Fit linear maps between specialist exit states and measure full-test readouts."""
import argparse
import csv
import json
import os
from pathlib import Path

import torch

from component_rank_swap import read_h
from component_readout import (ENTRIES, METHODS, SEEDS, VARIANTS, evaluate_state,
                               full_items, read, save_scope_metrics)
from geometry_capture import sha256
from run_mask_study import load_config, model_from
from train_lora import write_json

PENALTY = .01
MAPS = ("scalar_delta","pca32_delta","affine_delta","affine_hidden",
        "affine_hidden_target_dev","affine_hidden_shuffle")


def affine_residual(dev_x, dev_y, test_x, shuffled=False):
    """Fit an affine correction to identity by regularized dual least squares."""
    mean_x=dev_x.mean(0)
    x=dev_x-mean_x
    residual=dev_y-dev_x
    mean_residual=residual.mean(0)
    residual=residual-mean_residual
    if shuffled:
        rng=torch.Generator(device=x.device).manual_seed(2026)
        residual=residual[torch.randperm(len(residual),device=x.device,generator=rng)]
    gram=x@x.T
    penalty=(PENALTY*gram.diag().mean()).clamp_min(1e-6)
    system=(gram+gram.T)/2+penalty*torch.eye(len(x),device=x.device,dtype=x.dtype)
    alpha=torch.linalg.solve(system,residual)
    return test_x+mean_residual+((test_x-mean_x)@x.T)@alpha


def pca_delta(dev_x,dev_y,test_x,basis):
    x,y=dev_x@basis, dev_y@basis
    gram=x.T@x
    penalty=(PENALTY*gram.diag().mean()).clamp_min(1e-6)
    weights=torch.linalg.solve(gram+penalty*torch.eye(gram.shape[0],device=x.device),x.T@y)
    return ((test_x@basis)@weights)@basis.T


def predict(name,dev_source,dev_target,source,dev_base,base,basis,subset):
    parts=[]
    for t in range(4):
        dx,dy,tx=dev_source[:,t],dev_target[:,t],source[:,t]
        db,tb=dev_base[:,t],base[:,t]
        if name=="scalar_delta":
            scale=(dx*dy).sum()/dx.square().sum().clamp_min(1e-9)
            result=tb+scale*tx
        elif name=="pca32_delta":
            result=tb+pca_delta(dx,dy,tx,basis)
        elif name=="affine_delta":
            result=tb+affine_residual(dx,dy,tx)
        elif name=="affine_hidden_target_dev":
            result=affine_residual((db+dx)[subset],(db+dy)[subset],tb+tx)
        else:
            result=affine_residual(db+dx,db+dy,tb+tx,shuffled=name=="affine_hidden_shuffle")
        parts.append(result)
    return torch.stack(parts,dim=1)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.7)
    args.root.mkdir(parents=True,exist_ok=True)
    original=read(args.previous/"full-manifest.json")
    manifest_path=args.source/"manifest.json"
    manifest=read(manifest_path)
    cfg,base,model_dir,encode=load_config(args.snapshot)
    probes,_,fingerprint=full_items(base,encode)
    if fingerprint!=original["probe_fingerprint"] or str(model_dir.resolve())!=str(Path(original["base_snapshot"]).resolve()):
        raise ValueError("Test fingerprint or snapshot changed")
    catalog={(m["method"],m["seed"],m["variant"]):m for m in manifest["models"]}
    dev_idx=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev"]
    dev_groups={d:torch.tensor([j for j,i in enumerate(dev_idx) if manifest["probes"][i]["dataset"]==d],
                               device="cuda") for d in VARIANTS[:3]}
    pca_path=args.source/"hidden-pca-basis.pt"
    basis=torch.load(pca_path,map_location="cpu",weights_only=True)["components"].to("cuda")
    if basis.shape!=(2048,32) or len(dev_idx)!=576:
        raise ValueError("Unexpected PCA basis or dev set")
    meta=dict(source_manifest_sha256=sha256(manifest_path),readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              pca_basis_sha256=sha256(pca_path),code_sha256=sha256(Path(__file__)),
              fingerprint=fingerprint,probe_count=len(probes),n_dev=len(dev_idx),maps=list(MAPS),penalty=PENALTY,
              note="Fit matching source to target hidden state or delta using paired dev states, no gold labels. Pooled balanced dev for all except target-dev affine hidden. All maps are independently fitted for each loop; no propagation.")
    path=args.root/"manifest.json"
    if path.exists() and read(path)!=meta:
        raise ValueError("Transfer protocol changed")
    write_json(path,meta)
    model=model_from(model_dir);head=model.lm_head
    cache=args.previous/"full_hidden"
    hbase=read_h(cache/"base.pt",len(probes))
    dev_base=torch.load(args.source/"base_hidden.pt",map_location="cpu",weights_only=True)["h"][dev_idx].to("cuda")
    test_groups={d:torch.tensor([i for i,p in enumerate(probes) if p["dataset"]==d],device="cuda")
                 for d in dict.fromkeys(p["dataset"] for p in probes)}
    geometry=[]
    for method in METHODS:
        for seed in SEEDS:
            entries=[catalog[method,seed,v] for v in VARIANTS]
            dev={m["variant"]:torch.load(args.source/"hidden"/f"{m['id']}.pt",map_location="cpu",weights_only=True)["delta"][dev_idx].to("cuda") for m in entries}
            test={m["variant"]:read_h(cache/f"{m['id']}.pt",len(probes))-hbase for m in entries}
            for source in VARIANTS:
                for target in VARIANTS:
                    if source==target:
                        continue
                    pair=f"{method}-{seed}-{source}-to-{target}"
                    for name in MAPS:
                        if name=="affine_hidden_target_dev" and target=="mixed":
                            continue
                        h=predict(name,dev[source],dev[target],test[source],dev_base,hbase,basis,dev_groups.get(target))
                        labels=dict(scope="full",model=pair,method=method,seed=seed,variant=target,
                                    source_variant=source,target_variant=target,decomposition=name,part="mapped",
                                    source_model=catalog[method,seed,source]["id"],target_model=catalog[method,seed,target]["id"])
                        evaluate_state(args.root,labels,head,h,probes,base["letter_ids"],
                                       keep_items=name=="affine_hidden" and source!="mixed" and target!="mixed")
                        target_delta=test[target]
                        error=(h-hbase-target_delta).square().sum(-1)
                        total=target_delta.square().sum(-1)
                        for dataset,idx in test_groups.items():
                            values=(1-error[idx].sum(0)/total[idx].sum(0).clamp_min(1e-12)).tolist()
                            geometry.extend(dict(method=method,seed=seed,source=source,target=target,
                                                 mapping=name,dataset=dataset,exit=t+1,energy_r2=value)
                                            for t,value in enumerate(values))
                    print("TRANSFER",pair,"complete",flush=True)
            del dev,test
            save_scope_metrics(args.root,"full")
            with (args.root/"transfer-energy.csv").open("w",newline="") as dst:
                writer=csv.DictWriter(dst,fieldnames=list(geometry[0]),lineterminator="\n")
                writer.writeheader();writer.writerows(geometry)
    write_json(args.root/"complete.json",dict(status="complete",n=len(probes)))
    print("LINEAR TRANSFER COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--root",type=Path,default=Path("runs/component-linear-transfer"))
    run(p.parse_args())
