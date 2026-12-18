"""Readout of each adapter's own corpus-mean perturbation and its residual."""
import argparse
import csv
import os
from pathlib import Path

import torch

from component_rank_swap import read_h
from component_readout import (DOMAIN_OF, evaluate_state, full_items, read,
                               save_scope_metrics)
from geometry_capture import sha256
from run_mask_study import load_config, model_from
from train_lora import write_json


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.6)
    args.root.mkdir(parents=True,exist_ok=True)
    original=read(args.previous/"full-manifest.json")
    source_manifest=args.source/"manifest.json"
    manifest=read(source_manifest)
    cfg,base,model_dir,encode=load_config(args.snapshot)
    probes,_,fingerprint=full_items(base,encode)
    if fingerprint!=original["probe_fingerprint"] or str(model_dir.resolve())!=str(Path(original["base_snapshot"]).resolve()):
        raise ValueError("Full test or base snapshot changed")
    meta=dict(source_manifest_sha256=sha256(source_manifest),
              readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              code_sha256=sha256(Path(__file__)),fingerprint=fingerprint,probe_count=len(probes),
              note="Each adapter's own mean delta per corpus and loop; test mean descriptive (includes current input), leave-one-out excludes current input, dev mean uses matching dev domain (MedQA/AQuA for external MMLU). No backbone propagation.")
    path=args.root/"manifest.json"
    if path.exists() and read(path)!=meta:
        raise ValueError("Mean protocol changed")
    write_json(path,meta)
    groups={name:torch.tensor([i for i,p in enumerate(probes) if p["dataset"]==name],device="cuda")
            for name in dict.fromkeys(p["dataset"] for p in probes)}
    dev_groups={d:[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev" and p["dataset"]==d]
                for d in ("medqa","aqua","arc")}
    model=model_from(model_dir)
    head=model.lm_head
    cache=args.previous/"full_hidden"
    hbase=read_h(cache/"base.pt",len(probes))
    labels=dict(scope="full",model="base",method="none",seed=0,variant="base",
                decomposition="none",part="base")
    evaluate_state(args.root,labels,head,hbase,probes,base["letter_ids"])
    energy=[]
    for entry in manifest["models"]:
        delta=read_h(cache/f"{entry['id']}.pt",len(probes))-hbase
        dev_delta=torch.load(args.source/"hidden"/f"{entry['id']}.pt",map_location="cpu",weights_only=True)["delta"]
        for decomposition in ("test_own_mean","loo_own_mean","dev_own_mean"):
            common=torch.empty_like(delta)
            for dataset,idx in groups.items():
                x=delta[idx]
                if decomposition=="test_own_mean":
                    common[idx]=x.mean(0)
                elif decomposition=="loo_own_mean":
                    common[idx]=(x.sum(0,keepdim=True)-x)/(len(idx)-1)
                else:
                    common[idx]=dev_delta[dev_groups[DOMAIN_OF[dataset]]].mean(0).to("cuda")
                residue=x-common[idx]
                relative=residue.square().sum((0,2))/x.square().sum((0,2)).clamp_min(1e-12)
                energy.extend(dict(model=entry["id"],seed=entry["seed"],variant=entry["variant"],
                                   method=entry["method"],dataset=dataset,exit=t+1,
                                   decomposition=decomposition,retained_energy=v)
                              for t,v in enumerate(relative.tolist()))
            for part,change in (("mean",common),("residual",delta-common)):
                labels=dict(scope="full",model=entry["id"],method=entry["method"],
                            seed=entry["seed"],variant=entry["variant"],decomposition=decomposition,part=part)
                evaluate_state(args.root,labels,head,hbase+change,probes,base["letter_ids"],
                               keep_items=decomposition=="test_own_mean")
            del common
        print("OWN MEAN",entry["id"],"complete",flush=True)
    save_scope_metrics(args.root,"full")
    with (args.root/"energy.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(energy[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(energy)
    write_json(args.root/"complete.json",dict(status="complete",n=len(probes)))
    print("OWN MEAN COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--root",type=Path,default=Path("runs/component-own-mean"))
    run(p.parse_args())
