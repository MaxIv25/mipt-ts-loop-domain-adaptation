"""Train per-question LoRA routing on fixed pilot/expanded data exposures."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from evaluate import batches
from expanded_data import load_mmlu
from loop_masks import example_gates
from masked_eval import evaluate_masks,mask_specs
from mcq import LETTERS
from router_modules import RoutedOuro
from run_mask_study import (DOMAINS, atomic_save, domain_of, load_config, model_from,
                            read_pool, training_groups)
from train_data import prepare_training
from train_lora import write_json

SCALE_BUDGET={"pilot":746604,"expanded":720000}
MASK_IDS={"0000","1111","1100","0011"}
ROUTER_LR=3e-4
DOMAIN_AUX=0.2
TEMPERATURE=0.5


def tensor_batch(batch,letter_ids):
    lengths=torch.tensor([len(x[2]) for x in batch],device="cuda")
    width=max(len(x[2]) for x in batch)
    ids=torch.tensor([x[2]+[0]*(width-len(x[2])) for x in batch],device="cuda")
    mask=(torch.arange(width,device="cuda")[None,:]<lengths[:,None]).long()
    gold=letter_ids[torch.tensor([LETTERS.index(x[1].gold) for x in batch],device="cuda")]
    domain=torch.tensor([DOMAINS.index(domain_of(x)) for x in batch],device="cuda")
    return ids,mask,lengths,gold,domain


def answer_loss(model,ids,mask,lengths,gold):
    _,states,_=model.model(input_ids=ids,attention_mask=mask,use_cache=False)
    if len(states)!=4:
        raise ValueError("Ouro must execute all four loops")
    logits=model.lm_head(states[-1][torch.arange(len(ids),device="cuda"),lengths-1])
    return F.cross_entropy(logits.float(),gold,reduction="none")


def schedule(study,kind,cfg):
    pools=read_pool(study,kind)
    budget=json.loads((study/"selection.json").read_text())["expanded_budget"]
    if kind=="pilot":
        examples=[x for d in DOMAINS for x in pools[d]]
        groups=[]
        for epoch in range(1,cfg["epochs"]+1):
            stream=examples.copy()
            random.Random(cfg["seed"]+epoch).shuffle(stream)
            groups.extend(stream[i:i+cfg["batch_size"]] for i in range(0,len(stream),cfg["batch_size"]))
    else:
        # Use exactly the selected exposures of the independently trained specialists.
        by_domain={d:[x for group in training_groups(pools,kind,d,cfg,budget) for x in group] for d in DOMAINS}
        stream=[by_domain[d][i] for i in range(max(map(len,by_domain.values())))
                for d in DOMAINS if i<len(by_domain[d])]
        groups=[stream[i:i+cfg["batch_size"]] for i in range(0,len(stream),cfg["batch_size"])]
    targets={}
    tokens=labels=0
    thresholds=[SCALE_BUDGET[kind]]
    if kind=="expanded":
        thresholds.append(2*SCALE_BUDGET[kind])
    for step,g in enumerate(groups,1):
        prev=tokens
        tokens+=sum(len(i[2]) for i in g)
        labels+=len(g)
        markers=[f"t{x}" for x in thresholds if prev<x<=tokens]
        if step==len(groups):
            markers.append("final")
        if markers:
            targets[step]=dict(step=step,tokens=tokens,labels=labels,markers=markers)
    return groups,targets


def state_dict_trainable(model):
    return {name:p.detach().cpu().contiguous() for name,p in model.named_parameters() if p.requires_grad}


def restore_parameters(model,state):
    params={name:p for name,p in model.named_parameters() if p.requires_grad}
    if set(params)!=set(state):
        raise ValueError("Trainable state differs")
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(state[name])


def save_checkpoint(model,optimizer,root,step,stats,rng=None):
    payload=dict(parameters=state_dict_trainable(model),optimizer=optimizer.state_dict(),
                 step=step,stats=stats)
    if rng is not None:
        payload["rng"]=rng.getstate()
    atomic_save(payload,root/"latest.pt")
    path=root/f"step-{step:04d}.safetensors"
    tmp=path.with_suffix(".tmp")
    save_file(payload["parameters"],str(tmp))
    tmp.replace(path)


def domain_experts(controller,study,kind):
    paths={}
    for i,d in enumerate(DOMAINS):
        root=study/"training"/f"{kind}-{d}-dropout"
        done=json.loads((root/"complete.json").read_text())
        path=root/done["final"]
        controller.load_expert(i,load_file(str(path),device="cpu"))
        paths[d]={"path":str(path.relative_to(study)),
                  "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                  "tokens":done["stats"]["tokens"],"labels":done["stats"]["labels"]}
    for p in controller.expert_parameters():
        p.requires_grad_(False)
    return paths


@torch.inference_mode()
def teacher_cache(model,controller,groups,letters,out,experts):
    path=out/"teacher.pt"
    unique={}
    for group in groups:
        for item in group:
            unique.setdefault(item[0],item)
    ids_list=list(unique)
    signature=hashlib.sha256(json.dumps([[i,unique[i][1].gold,unique[i][2]] for i in ids_list],
                                        separators=(",",":")).encode()).hexdigest()
    if path.exists():
        cache=torch.load(path,map_location="cpu",weights_only=True)
        if cache["signature"]!=signature or cache["experts"]!=experts:
            raise ValueError("Teacher inputs/experts changed")
        return cache
    model.eval()
    controller.set_mask("1111","1"*24)
    features=[]
    losses=[]
    order=[]
    items=list(unique.values())
    start=time.monotonic()
    for idx,b in enumerate(batches(items,12,3072)):
        tokens,mask,lengths,gold,domains=tensor_batch(b,letters)
        features.append(controller.features(tokens,mask).float().cpu())
        batch_losses=[]
        for expert in range(3):
            controller.force_expert(expert)
            batch_losses.append(answer_loss(model,tokens,mask,lengths,gold).cpu())
        losses.append(torch.stack(batch_losses,dim=1))
        order.extend(x[0] for x in b)
        if idx%20==0:
            print("TEACHER",len(order),"/",len(items),"elapsed",round(time.monotonic()-start,1),flush=True)
    controller.force_expert(None)
    cache=dict(features=torch.cat(features),losses=torch.cat(losses),order=order,
               signature=signature,experts=experts)
    if not torch.isfinite(cache["losses"]).all() or len(order)!=len(items):
        raise ValueError("Invalid teacher cache")
    atomic_save(cache,path)
    print("TEACHER COMPLETE",len(order),flush=True)
    return cache


@torch.inference_mode()
def routing_report(controller,data,out):
    """Route frequencies are independent of the fixed loop mask."""
    controller.router.eval()
    rows=[]
    counts={}
    for name,items in data.items():
        tally=[0,0,0]
        for batch in batches(items,64,8192):
            width=max(len(i[2]) for i in batch)
            lengths=torch.tensor([len(i[2]) for i in batch],device="cuda")
            ids=torch.tensor([i[2]+[0]*(width-len(i[2])) for i in batch],device="cuda")
            mask=(torch.arange(width,device="cuda")[None,:]<lengths[:,None]).long()
            prob=controller.router(controller.features(ids,mask)).softmax(dim=1)
            for item,values in zip(batch,prob.tolist(),strict=True):
                expert=max(range(3),key=values.__getitem__)
                tally[expert]+=1
                rows.append(dict(dataset=name,item=item[0],selected=DOMAINS[expert],
                                 **{d:values[j] for j,d in enumerate(DOMAINS)}))
        counts[name]=dict(zip(DOMAINS,tally,strict=True))
    out.mkdir(parents=True,exist_ok=True)
    tmp=out/"routes.csv.tmp"
    with tmp.open("w",newline="") as dst:
        writer=csv.DictWriter(dst,["dataset","item","selected",*DOMAINS],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/"routes.csv")
    write_json(out/"routing.json",counts)


def evaluate_checkpoint(model,controller,dev,tests,base,out,step):
    controller.force_expert(None)
    masks=[m for m in mask_specs("core") if m["id"] in MASK_IDS]
    normal=[m for m in masks if m["id"]=="1111"]
    evaluate_masks(model,controller,dev,base,out/f"dev-{step:04d}",normal)
    expected={"0000":{k:v["correct"] for k,v in json.loads(Path("results/ouro-1.4b-zero-shot/metrics.json").read_text())["datasets"].items()}}
    evaluate_masks(model,controller,tests,base,out/f"test-{step:04d}",masks,expected=expected)
    routing_report(controller,tests,out/f"test-{step:04d}")


def run(args):
    cfg,base,model_dir,encode=load_config(args.snapshot)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    if torch.cuda.device_count()!=1:
        raise ValueError("Use the existing single GPU allocation")
    # Bound the additional concurrent process's allocator. Main study uses this same H200.
    torch.cuda.set_per_process_memory_fraction(0.28,0)
    groups,targets=schedule(args.study,args.kind,cfg)
    output=args.output/f"{args.kind}-{args.mode}"
    output.mkdir(parents=True,exist_ok=True)
    if (output/"complete.json").exists():
        print("ALREADY COMPLETE",output,flush=True)
        return
    model=model_from(model_dir)
    controller=RoutedOuro(model,cfg,DOMAINS)
    expert_meta=domain_experts(controller,args.study,args.kind) if args.mode=="frozen" else {}
    _,dev,tests,_=prepare_training(cfg,base,encode)
    tests.update(load_mmlu(encode))
    config=dict(kind=args.kind,mode=args.mode,seed=cfg["seed"],revision=args.revision,
                experts=expert_meta,rank=cfg["rank"],targets=list(targets.values()),
                total_steps=len(groups),domain_aux=DOMAIN_AUX if args.mode=="joint" else None,
                teacher_temperature=TEMPERATURE if args.mode=="frozen" else None,
                pool_sha256=hashlib.sha256((args.study/f"{args.kind}-pool.jsonl").read_bytes()).hexdigest(),
                router_lr=ROUTER_LR,expert_lr=cfg["learning_rate"] if args.mode=="joint" else None,
                dropout=0.5 if args.mode=="joint" else None)
    manifest=output/"config.json"
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError("Router study configuration differs")
    write_json(manifest,config)
    letters=torch.tensor(base["letter_ids"],device="cuda")
    if args.mode=="frozen":
        cache=teacher_cache(model,controller,groups,letters,output,expert_meta)
        lookup={i:j for j,i in enumerate(cache["order"])}
        # All expert parameters must remain frozen throughout router optimization.
        if any(p.requires_grad for p in controller.expert_parameters()):
            raise ValueError("Frozen expert unexpectedly trainable")
        optimizer=torch.optim.AdamW(controller.router.parameters(),lr=ROUTER_LR)
    else:
        optimizer=torch.optim.AdamW([
            dict(params=list(controller.expert_parameters()),lr=cfg["learning_rate"]),
            dict(params=list(controller.router.parameters()),lr=ROUTER_LR),
        ],weight_decay=cfg["weight_decay"])
    trainable=[p for p in model.parameters() if p.requires_grad]
    print("TRAINABLE",sum(p.numel() for p in trainable),"steps",len(groups),"targets",list(targets.values()),flush=True)
    rng=random.Random(cfg["seed"]+710)
    stats=dict(tokens=0,labels=0,sum_loss=0.0,sum_aux=0.0,route_correct=0,
               domain_labels={d:0 for d in DOMAINS},routes={str(i):0 for i in range(3)})
    begin=0
    latest=output/"latest.pt"
    if latest.exists():
        ckpt=torch.load(latest,map_location="cpu",weights_only=True)
        restore_parameters(model,ckpt["parameters"])
        optimizer.load_state_dict(ckpt["optimizer"])
        stats=ckpt["stats"]
        begin=ckpt["step"]
        if "rng" in ckpt:
            rng.setstate(ckpt["rng"])
        del ckpt
        print("RESUME",begin,flush=True)
        if begin in targets:
            path=output/f"step-{begin:04d}.safetensors"
            if not path.exists():
                tmp=path.with_suffix(".tmp")
                save_file(state_dict_trainable(model),str(tmp))
                tmp.replace(path)
            evaluate_checkpoint(model,controller,dev,tests,base,output,begin)
    start=time.monotonic()
    for step,group in enumerate(groups,1):
        if step<=begin:continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses=aux_total=0.0
        route_correct=0
        routes=[0,0,0]
        if args.mode=="frozen":
            indices=[lookup[i[0]] for i in group]
            x=cache["features"][indices].to("cuda")
            expert_losses=cache["losses"][indices].to("cuda")
            teacher=F.softmax(-expert_losses/TEMPERATURE,dim=1)
            logits=controller.router(x)
            loss=-(teacher*F.log_softmax(logits,dim=1)).sum()
            (loss/len(group)).backward()
            losses=loss.detach().item()
            chosen=logits.argmax(dim=1)
            route_correct=int((chosen==expert_losses.argmin(dim=1)).sum().item())
            routes=torch.bincount(chosen,minlength=3).tolist()
        else:
            controller.set_mask("1111","1"*24)
            gates=example_gates("dropout",[domain_of(i) for i in group],rng,{})
            by_id={item[0]:gate for item,gate in zip(group,gates,strict=True)}
            for batch in batches(group,8,2048):
                tokens,mask,lengths,gold,domain=tensor_batch(batch,letters)
                controller.set_batch_gates(torch.tensor([by_id[i[0]] for i in batch],device="cuda"))
                nll=answer_loss(model,tokens,mask,lengths,gold).sum()
                logits=controller.last_logits
                aux=F.cross_entropy(logits,domain,reduction="sum")
                ((nll+DOMAIN_AUX*aux)/len(group)).backward()
                losses+=nll.detach().item()
                aux_total+=aux.detach().item()
                chosen=logits.detach().argmax(dim=1)
                route_correct+=int((chosen==domain).sum().item())
                routes=[a+b for a,b in zip(routes,torch.bincount(chosen,minlength=3).tolist())]
        grad=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        optimizer.step()
        stats["tokens"]+=sum(len(i[2]) for i in group)
        stats["labels"]+=len(group)
        stats["sum_loss"]+=losses
        stats["sum_aux"]+=aux_total
        stats["route_correct"]+=route_correct
        for i,n in enumerate(routes):
            stats["routes"][str(i)]+=n
        for item in group:
            stats["domain_labels"][domain_of(item)]+=1
        if step%10==0 or step==1 or step==len(groups):
            event=dict(step=step,total_steps=len(groups),tokens=stats["tokens"],labels=stats["labels"],
                       loss=losses/len(group),mean_loss=stats["sum_loss"]/stats["labels"],
                       aux=aux_total/len(group),route_accuracy=route_correct/len(group),routes=routes,
                       grad_norm=grad.item(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                       seconds=round(time.monotonic()-start,1))
            print("ROUTER TRAIN",args.kind,args.mode,json.dumps(event),flush=True)
            with (output/"train.jsonl").open("a") as log:
                log.write(json.dumps(event)+"\n")
        if step%50==0 or step in targets:
            save_checkpoint(model,optimizer,output,step,stats,rng if args.mode=="joint" else None)
        if step in targets:
            evaluate_checkpoint(model,controller,dev,tests,base,output,step)
    write_json(output/"complete.json",dict(**config,stats=stats,peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
    print("ROUTER COMPLETE",args.kind,args.mode,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--kind",choices=["pilot","expanded"],required=True)
    p.add_argument("--mode",choices=["frozen","joint"],required=True)
    p.add_argument("--revision",required=True)
    run(p.parse_args())
