"""Standard-adapter linear transfer trained on 6,144 balanced training prompts."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from component_readout import (SEEDS, VARIANTS, evaluate_state, full_items,
                               load_capture, read, save_scope_metrics)
from component_rank_swap import read_h
from geometry_capture import load_weights, sha256
from run_mask_study import load_adapter, load_config, model_from, read_pool
from train_lora import attach, write_json

LETTERS="ABCDE"
PENALTIES=(.001,.01,.1,1.0)
MAPS=("scalar_large","affine_hidden_large","letter_ridge_large",
      "teacher_kl_large","supervised_ce_large")


def train_items(study, count):
    pool=read_pool(study,"expanded")
    items=[];meta=[]
    digest=hashlib.sha256()
    for i,domain in enumerate(VARIANTS[:3]):
        candidates=pool[domain]
        selected=random.Random(2028+i).sample(candidates,count)
        for index,q,tokens in selected:
            digest.update(json.dumps([domain,index,q.gold,len(q.options),tokens],separators=(",",":")).encode())
            meta.append(dict(dataset=domain,item=index,gold=q.gold,choices=len(q.options),tokens=len(tokens)))
            items.append((len(items),q,tokens))
    return meta,items,digest.hexdigest()


def affine_fit(train_x,train_y,dev_x,dev_y,test_x,relative=False):
    """Select regularization by independent dev MSE, fit on all train rows."""
    mx,my=train_x.mean(0),train_y.mean(0)
    x,y=train_x-mx,train_y-my
    gram=x.T@x;cross=x.T@y
    scale=gram.diag().mean().clamp_min(1e-6)
    eye=torch.eye(gram.shape[0],device=x.device)
    best=None
    for fraction in PENALTIES:
        system=(gram+gram.T)/2+fraction*scale*eye
        w=torch.linalg.solve(system,cross)
        error=(dev_x-mx)@w+my-dev_y
        if relative:error=error-error.mean(-1,keepdim=True)
        loss=float(error.square().mean())
        if best is None or loss<best[0]:
            best=(loss,fraction,w)
    return (test_x-mx)@best[2]+my,best[1],best[0]


@torch.inference_mode()
def linear_predict(name,train_source,train_target,dev_source,dev_target,test_source,train_base,dev_base,test_base,weights,decoder):
    parts=[];choices=[]
    for t in range(4):
        a,b=train_source[:,t],train_target[:,t]
        d,e=dev_source[:,t],dev_target[:,t]
        x=test_source[:,t]
        if name=="scalar_large":
            sx=a-train_base[:,t];sy=b-train_base[:,t]
            alpha=(sx*sy).sum()/sx.square().sum().clamp_min(1e-9)
            p=test_base[:,t]+alpha*(x-test_base[:,t]);choices.append((float(alpha),0.0))
        elif name=="affine_hidden_large":
            correction,penalty,loss=affine_fit(a,b-a,d,e-d,x)
            p=x+correction;choices.append((penalty,loss))
        else:
            correction,penalty,loss=affine_fit(a,(b-a)@weights.T,d,(e-d)@weights.T,x,relative=True)
            p=x+correction@decoder;choices.append((penalty,loss))
        parts.append(p)
    return torch.stack(parts,dim=1),choices


def run(args):
    from component_large_choice_fit import fit_large_choice

    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count()!=1 or not os.environ.get("GPU_POOL_JOB_ID"):
        raise ValueError("Use existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.75)
    args.root.mkdir(parents=True,exist_ok=True)
    cache=args.root/"train_hidden";cache.mkdir(exist_ok=True)
    manifest_path=args.source/"manifest.json"
    manifest=read(manifest_path);previous=read(args.previous/"full-manifest.json")
    cfg,base,model_dir,encode=load_config(args.snapshot)
    probes,_,test_hash=full_items(base,encode)
    if test_hash!=previous["probe_fingerprint"] or str(model_dir.resolve())!=str(Path(previous["base_snapshot"]).resolve()):
        raise ValueError("Full test or snapshot changed")
    train_probes,items,train_hash=train_items(args.study,args.per_domain)
    n=len(items)
    entries=[m for m in manifest["models"] if m["method"]=="all"]
    if len(entries)!=8:
        raise ValueError("Expected Standard adapters for both seeds")
    dev_idx=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="dev"]
    dev_probes=[manifest["probes"][i] for i in dev_idx]
    meta=dict(source_manifest_sha256=sha256(manifest_path),readout_manifest_sha256=sha256(args.previous/"full-manifest.json"),
              pool_sha256=sha256(args.study/"expanded-pool.jsonl"),train_fingerprint=train_hash,
              train_count=n,train_per_domain=args.per_domain,train_items=train_probes,
              test_fingerprint=test_hash,probe_count=len(probes),dev_count=len(dev_idx),
              code_sha256={name:sha256(Path(name)) for name in ("component_large_transfer.py","component_large_choice_fit.py")},
              maps=list(MAPS),penalties=list(PENALTIES),
              note="Standard LoRA only, both seeds; balanced random train pool sample; model-state or teacher-letter regression and KL on train, gold CE on target train; independent existing balanced dev used only for regularization and step selection.")
    mp=args.root/"manifest.json"
    if mp.exists() and read(mp)!=meta:
        raise ValueError("Large transfer manifest changed")
    write_json(mp,meta)
    with torch.no_grad():
        model=model_from(model_dir);head=model.lm_head
        train_base=load_capture(cache/"base.pt",model,items)
        params=attach(model,cfg);model.eval()
        for entry in entries:
            path=cache/f"{entry['id']}.pt"
            if not path.exists():
                load_adapter(params,load_weights(entry))
                state=load_capture(path,model,items)
                del state
            print("TRAIN CAPTURE",entry["id"],flush=True)
        model.requires_grad_(False)
        weights=head.weight[base["letter_ids"]].float()
        decoder=torch.linalg.solve(weights@weights.T,weights)
        test_cache=args.previous/"full_hidden"
        test_base=read_h(test_cache/"base.pt",len(probes))
        dev_base=torch.load(args.source/"base_hidden.pt",map_location="cpu",weights_only=True)["h"][dev_idx].to("cuda")
    domain_train={d:torch.tensor([i for i,p in enumerate(train_probes) if p["dataset"]==d],device="cuda") for d in VARIANTS[:3]}
    domain_dev={d:torch.tensor([i for i,p in enumerate(dev_probes) if p["dataset"]==d],device="cuda") for d in VARIANTS[:3]}
    train_gold=torch.tensor([LETTERS.index(p["gold"]) for p in train_probes],device="cuda")
    dev_gold=torch.tensor([LETTERS.index(p["gold"]) for p in dev_probes],device="cuda")
    train_mask=torch.arange(5,device="cuda")[None]<torch.tensor([p["choices"] for p in train_probes],device="cuda")[:,None]
    dev_mask=torch.arange(5,device="cuda")[None]<torch.tensor([p["choices"] for p in dev_probes],device="cuda")[:,None]
    train_one_hot=F.one_hot(train_gold,5).float()[:,None,:].expand(-1,4,-1)
    dev_one_hot=F.one_hot(dev_gold,5).float()[:,None,:].expand(-1,4,-1)
    selected_fits=[]
    for seed in SEEDS:
        catalog={m["variant"]:m for m in entries if m["seed"]==seed}
        with torch.no_grad():
            train={v:read_h(cache/f"{m['id']}.pt",n) for v,m in catalog.items()}
            dev={v:dev_base+torch.load(args.source/"hidden"/f"{m['id']}.pt",map_location="cpu",weights_only=True)["delta"][dev_idx].to("cuda") for v,m in catalog.items()}
            test={v:read_h(test_cache/f"{m['id']}.pt",len(probes)) for v,m in catalog.items()}
        for source in VARIANTS:
            with torch.no_grad():
                train_src_logits=train[source]@weights.T
                dev_src_logits=dev[source]@weights.T
            for target in VARIANTS:
                if source==target:continue
                pair=f"all-{seed}-{source}-to-{target}"
                with torch.no_grad():
                    train_teacher=F.softmax((train[target]@weights.T).masked_fill(~train_mask[:,None,:],-1e9),dim=-1)
                    dev_teacher=F.softmax((dev[target]@weights.T).masked_fill(~dev_mask[:,None,:],-1e9),dim=-1)
                for name in MAPS:
                    if name in ("scalar_large","affine_hidden_large","letter_ridge_large"):
                        h,choices=linear_predict(name,train[source],train[target],dev[source],dev[target],
                                                 test[source],train_base,dev_base,test_base,weights,decoder)
                        choices=[(p,0,l) for p,l in choices]
                    else:
                        ti=domain_train[target] if name=="supervised_ce_large" and target!="mixed" else slice(None)
                        di=domain_dev[target] if name=="supervised_ce_large" and target!="mixed" else slice(None)
                        train_target=train_one_hot if name=="supervised_ce_large" else train_teacher
                        dev_target=dev_one_hot if name=="supervised_ce_large" else dev_teacher
                        shift,choices=fit_large_choice(train[source][ti],dev[source][di],test[source],
                            train_src_logits[ti],dev_src_logits[di],train_target[ti],dev_target[di],
                            train_mask[ti],dev_mask[di])
                        with torch.no_grad():
                            h=test[source]+shift@decoder
                    labels=dict(scope="full",model=pair,method="all",seed=seed,variant=target,
                                source_variant=source,target_variant=target,decomposition=name,part="mapped",
                                source_model=catalog[source]["id"],target_model=catalog[target]["id"])
                    evaluate_state(args.root,labels,head,h,probes,base["letter_ids"],
                                   keep_items=name in ("teacher_kl_large","supervised_ce_large") and source!="mixed" and target!="mixed")
                    for t,(penalty,step,loss) in enumerate(choices):
                        selected_fits.append(dict(seed=seed,source=source,target=target,mapping=name,
                                                  exit=t+1,penalty=penalty,steps=step,val_loss=loss))
                print("LARGE TRANSFER",pair,"complete",flush=True)
        save_scope_metrics(args.root,"full")
        del train,dev,test
    with (args.root/"selected-fit.csv").open("w",newline="") as dst:
        writer=csv.DictWriter(dst,fieldnames=list(selected_fits[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(selected_fits)
    write_json(args.root/"complete.json",dict(status="complete",train_count=n,test_count=len(probes)))
    print("LARGE TRANSFER COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--study",type=Path,default=Path("runs/mask-study"))
    p.add_argument("--root",type=Path,default=Path("runs/component-large-transfer"))
    p.add_argument("--per-domain",type=int,default=2048)
    run(p.parse_args())
