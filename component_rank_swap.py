"""Rank sweep and cross-seed domain-residual swaps at frozen Ouro exits."""
import argparse
import csv
import json
import os
from pathlib import Path

import torch

from component_readout import (ENTRIES, METHODS, SEEDS, VARIANTS, evaluate_state,
                               full_items, read, save_scope_metrics)
from geometry_capture import sha256
from residual_geometry import top_subspace
from run_mask_study import load_config, model_from
from train_lora import write_json

RANKS = (1, 2, 4, 8, 16, 32, 64)


def read_h(path, n):
    h=torch.load(path,map_location="cpu",weights_only=True)["h"]
    if h.shape!=(n,4,2048):
        raise ValueError(f"Unexpected capture shape: {path}")
    return h.to("cuda",dtype=torch.float32)


def fit_shared(source, manifest, selected):
    dev_idx=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev"]
    parts=[]
    for entry in selected:
        if entry["variant"]=="mixed":
            continue
        raw=torch.load(source/"hidden"/f"{entry['id']}.pt",map_location="cpu",weights_only=True)["delta"]
        parts.append(raw[dev_idx].to("cuda"))
    mean=torch.stack(parts).mean(0)
    return torch.stack([top_subspace(mean[:,loop],max(RANKS)) for loop in range(4)])


def project(delta, basis):
    return torch.einsum("ntk,tdk->ntd",torch.einsum("ntd,tdk->ntk",delta,basis),basis)


def summarize_check(root, previous):
    """Rank-32 should reproduce prior PCA32 component readout up to numerical PCA error."""
    with (previous/"full-metrics.csv").open() as f:
        old={(r["model"],r["dataset"],r["exit"],r["part"]):r for r in csv.DictReader(f)
             if r["decomposition"]=="pca32"}
    checks=[]
    with (root/"full-metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if r["decomposition"]!="rank32":
                continue
            key=r["model"],r["dataset"],r["exit"],r["part"]
            other=old[key]
            checks.append(dict(model=key[0],dataset=key[1],exit=int(key[2]),part=key[3],
                               accuracy=float(r["accuracy"])-float(other["accuracy"]),
                               mean_full_probability=float(r["mean_full_probability"])-float(other["mean_full_probability"])))
    write_json(root/"rank32-verification.json",checks)
    print("RANK32 CHECK",len(checks),
          {k:max(abs(x[k]) for x in checks) for k in ("accuracy","mean_full_probability")},flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.65)
    args.root.mkdir(parents=True,exist_ok=True)
    source_manifest=args.source/"manifest.json"
    manifest=read(source_manifest)
    captured=read(args.previous/"full-manifest.json")
    cfg,base,model_dir,encode=load_config(args.snapshot)
    probes,_,fingerprint=full_items(base,encode)
    if captured["probe_fingerprint"]!=fingerprint or captured["probe_count"]!=len(probes):
        raise ValueError("Full test order changed")
    if model_dir.resolve() != Path(captured["base_snapshot"]).resolve():
        raise ValueError("Base snapshot changed")
    models={(m["method"],m["seed"],m["variant"]):m for m in manifest["models"]}
    if len(models)!=24:
        raise ValueError("Expected 24 adapters")
    meta=dict(source_manifest_sha256=sha256(source_manifest),
              readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              code_sha256=sha256(Path(__file__)),ranks=list(RANKS),
              fingerprint=fingerprint,probe_count=len(probes),training_seeds=list(SEEDS),
              note="Rank sweep on dev-fitted shared mean directions; seed-specific query mean over three specialists, residual swapped onto opposite seed common; readout only.")
    path=args.root/"manifest.json"
    if path.exists() and read(path)!=meta:
        raise ValueError("Rank/swap configuration changed")
    write_json(path,meta)
    model=model_from(model_dir);head=model.lm_head
    cache=args.previous/"full_hidden";hbase=read_h(cache/"base.pt",len(probes))
    labels=dict(scope="full",model="base",method="none",seed=0,variant="base",
                decomposition="none",part="base")
    evaluate_state(args.root,labels,head,hbase,probes,base["letter_ids"])
    groups={name:torch.tensor([i for i,p in enumerate(probes) if p["dataset"]==name],device="cuda")
            for name in dict.fromkeys(p["dataset"] for p in probes)}
    energy_rows=[]
    for method in METHODS:
        selected=[models[method,s,v] for s,v in ENTRIES]
        basis=fit_shared(args.source,manifest,selected)
        delta=torch.stack([read_h(cache/f"{m['id']}.pt",len(probes))-hbase for m in selected])
        common={s:delta[(0 if s==2026 else 4):(3 if s==2026 else 7)].mean(0) for s in SEEDS}
        for s, c in common.items():
            labels=dict(scope="full",model=f"common-{method}-{s}",method=method,
                        seed=s,variant="common",decomposition="seed_mean",part="common")
            evaluate_state(args.root,labels,head,hbase+c,probes,base["letter_ids"],keep_items=True)
        for i,entry in enumerate(selected):
            d=delta[i];seed=entry["seed"];variant=entry["variant"]
            base_labels=dict(scope="full",model=entry["id"],method=method,seed=seed,variant=variant)
            coords=torch.einsum("ntd,tdk->ntk",d,basis)
            original_energy=d.square().sum(-1)
            for rank in RANKS:
                c=torch.einsum("ntk,tdk->ntd",coords[:,:,:rank],basis[:,:,:rank])
                for dataset,idx in groups.items():
                    projected=(c[idx].square().sum((0,2))/original_energy[idx].sum(0).clamp_min(1e-12)).tolist()
                    energy_rows.extend(dict(method=method,seed=seed,variant=variant,rank=rank,
                                            dataset=dataset,exit=t+1,common_energy=val)
                                       for t,val in enumerate(projected))
                for part,state in (("common",hbase+c),("residual",hbase+d-c)):
                    labels=dict(**base_labels,decomposition=f"rank{rank:02d}",part=part)
                    evaluate_state(args.root,labels,head,state,probes,base["letter_ids"])
            own_residual=d-common[seed]
            opposite=SEEDS[1] if seed==SEEDS[0] else SEEDS[0]
            in_space=project(own_residual,basis[:,:,:32])
            if not torch.allclose(in_space+(own_residual-in_space),own_residual,atol=5e-5,rtol=1e-5):
                raise ValueError("Domain residual reconstruction failed")
            for part,state in [
                ("residual-alone",hbase+own_residual),
                ("within-half",hbase+common[seed]+0.5*own_residual),
                ("cross-all",hbase+common[opposite]+own_residual),
                ("cross-half",hbase+common[opposite]+0.5*own_residual),
                ("cross-inside32",hbase+common[opposite]+in_space),
                ("cross-outside32",hbase+common[opposite]+own_residual-in_space),
            ]:
                labels=dict(**base_labels,decomposition="seed_mean",part=part)
                evaluate_state(args.root,labels,head,state,probes,base["letter_ids"],
                               keep_items=part in ("cross-all","cross-inside32","cross-outside32"))
            print("RANK SWAP",entry["id"],"complete",flush=True)
        save_scope_metrics(args.root,"full")
        with (args.root/"rank-energy.csv").open("w",newline="") as dst:
            writer=csv.DictWriter(dst,fieldnames=list(energy_rows[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(energy_rows)
        del delta
    summarize_check(args.root,args.previous)
    write_json(args.root/"complete.json",dict(status="complete",n=len(probes)))
    print("RANK SWAP COMPLETE",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--root",type=Path,default=Path("runs/component-rank-swap"))
    run(p.parse_args())


if __name__=="__main__":
    main()
