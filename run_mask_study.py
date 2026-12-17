"""Bounded training and mask evaluation in the existing Ouro GPU allocation."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from evaluate import batches, snapshot
from loop_masks import GateController, example_gates
from mcq import Question, label_ids
from train_data import prepare_training
from train_lora import attach, batch_loss, write_json

DOMAINS = ("medqa","aqua","arc")
VARIANTS = (*DOMAINS,"mixed")
PILOT_BUDGETS = (72490,98126,217470,248868,294378,419484,746604)
LABEL_TARGETS = (1111,3333)
EXT_BUDGET = 720_000


def load_config(path):
    cfg=json.loads(Path("lora.json").read_text())
    base=json.loads(Path("baseline.json").read_text())
    model_dir=snapshot(base,path)
    tok=Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    if label_ids(encode)!=base["letter_ids"]:
        raise ValueError("Unexpected answer tokenization")
    return cfg,base,model_dir,encode


def model_from(model_dir):
    model=AutoModelForCausalLM.from_pretrained(
        str(model_dir),local_files_only=True,trust_remote_code=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",use_safetensors=True,
    ).to("cuda").eval()
    return model


def prepare_study(args,cfg,base,encode):
    from expanded_data import load_mmlu,prepare_extended
    args.study.mkdir(parents=True,exist_ok=True)
    pools, dev, tests, counts=prepare_training(cfg,base,encode)
    previous=json.loads((args.pilot/"selection.json").read_text())
    if counts!=previous:
        raise ValueError("Original pilot sample changed")
    mmlu=load_mmlu(encode)
    selection={"pilot":counts,"mmlu":{name:len(x) for name,x in mmlu.items()}}
    for kind, data in [("pilot",pools)]:
        save_pool(args.study,kind,data)
    if args.action=="prepare-expanded":
        expanded,meta=prepare_extended(cfg,base,encode,{**tests,**dev,**mmlu})
        budget=min(EXT_BUDGET,min(sum(len(item[2]) for item in p) for p in expanded.values()))
        if budget<500_000:
            raise ValueError(f"Expanded pool has insufficient unique tokens: {budget}")
        selection["expanded"]=meta
        selection["expanded_budget"]=budget
        save_pool(args.study,"expanded",expanded)
    elif (args.study/"selection.json").exists():
        previous=json.loads((args.study/"selection.json").read_text())
        for key in ("expanded","expanded_budget"):
            if key in previous:
                selection[key]=previous[key]
    write_json(args.study/"selection.json",selection)
    print("PREPARED",args.action,selection["mmlu"],selection.get("expanded_budget"),flush=True)


def save_pool(study,kind,pools):
    file=study/f"{kind}-pool.jsonl"
    tmp=file.with_suffix(".tmp")
    with tmp.open("w") as dst:
        for domain,items in pools.items():
            for index,q,ids in items:
                dst.write(json.dumps([domain,f"{domain}:{index}",q.gold,len(q.options),ids],separators=(",",":"))+"\n")
    tmp.replace(file)


def read_pool(study,kind):
    pools={d:[] for d in DOMAINS}
    with (study/f"{kind}-pool.jsonl").open() as source:
        for line in source:
            domain,index,gold,k,ids=json.loads(line)
            pools[domain].append((index,Question("",tuple(str(x) for x in range(k)),gold),ids))
    return pools


def domain_of(item):
    return item[0].split(":",1)[0]


def training_groups(pools,kind,variant,cfg,budget):
    groups=[]
    domains=DOMAINS if variant=="mixed" else (variant,)
    if kind=="pilot":
        examples=[item for d in domains for item in pools[d]]
        maximum=746604 if variant=="mixed" else sum(len(x[2]) for x in examples)*cfg["epochs"]
        total=0
        for epoch in range(1,cfg["epochs"]+1):
            shuffled=examples.copy()
            random.Random(cfg["seed"]+epoch).shuffle(shuffled)
            for offset in range(0,len(shuffled),cfg["batch_size"]):
                group=shuffled[offset:offset+cfg["batch_size"]]
                groups.append(group)
                total+=sum(len(i[2]) for i in group)
                if total>=maximum:
                    return groups
        return groups
    # Expanded: each domain pool already has a deterministic source-balanced order.
    # Interleave domains by answer count for the mixed run.
    positions={d:0 for d in domains}
    stream=[]
    tokens=0
    while tokens<budget:
        progressed=False
        for d in domains:
            if positions[d]>=len(pools[d]):
                continue
            item=pools[d][positions[d]]
            positions[d]+=1
            stream.append(item)
            tokens+=len(item[2])
            progressed=True
            if tokens>=budget:
                break
        if not progressed:
            raise ValueError("Expanded pool exhausted before budget")
    return [stream[i:i+cfg["batch_size"]] for i in range(0,len(stream),cfg["batch_size"])]


def checkpoints(groups,kind,variant,pools):
    if kind=="pilot" and variant=="mixed":
        token_thresholds=PILOT_BUDGETS
        label_thresholds=LABEL_TARGETS
    elif kind=="pilot":
        epoch_tokens=sum(len(i[2]) for i in pools[variant])
        token_thresholds=tuple(epoch_tokens*i for i in (1,2,3))
        label_thresholds=()
    else:
        total=sum(len(item[2]) for g in groups for item in g)
        token_thresholds=tuple(x for x in (250000,500000,750000) if x<total)
        label_thresholds=()
    result={}
    tokens=labels=0
    for step,group in enumerate(groups,1):
        prev_tokens,prev_labels=tokens,labels
        tokens+=sum(len(i[2]) for i in group)
        labels+=len(group)
        markers=[f"t{t}" for t in token_thresholds if prev_tokens<t<=tokens]
        markers.extend(f"n{n}" for n in label_thresholds if prev_labels<n<=labels)
        if step==len(groups):
            markers.append("final")
        if markers:
            result[step]=dict(step=step,input_tokens=tokens,labels=labels,markers=markers)
    return result


def load_adapter(params, tensors):
    if set(params)!=set(tensors):
        raise ValueError("Adapter tensor names differ")
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(tensors[name])


def checkpoint_state(params,optimizer,step,rng,pair_counts,stats):
    return dict(adapter={name:p.detach().cpu().contiguous() for name,p in params.items()},
                optimizer=optimizer.state_dict(),step=step,rng=rng.getstate(),
                pair_counts=pair_counts,stats=stats)


def atomic_save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def train(args,cfg,base,model_dir,encode):
    from masked_eval import evaluate_masks,mask_specs
    pools=read_pool(args.study,args.kind)
    budget=json.loads((args.study/"selection.json").read_text()).get("expanded_budget",EXT_BUDGET)
    groups=training_groups(pools,args.kind,args.variant,cfg,budget)
    targets=checkpoints(groups,args.kind,args.variant,pools)
    out=args.study/"training"/f"{args.kind}-{args.variant}-{args.mode}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        print("ALREADY COMPLETE",out,flush=True)
        return
    domains=DOMAINS if args.variant=="mixed" else (args.variant,)
    _,dev,_,_=prepare_training(cfg,base,encode)
    torch.manual_seed(cfg["seed"])
    model=model_from(model_dir)
    params=attach(model,cfg)
    controller=GateController(model)
    optimizer=torch.optim.AdamW(params.values(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    letters=torch.tensor(base["letter_ids"],device="cuda")
    rng=random.Random(cfg["seed"]+710)
    pair_counts={}
    stats={"tokens":0,"labels":0,"padded_tokens":0,"loss_sum":0.0,
           "domain_tokens":{d:0 for d in DOMAINS},"domain_labels":{d:0 for d in DOMAINS}}
    counters={"checkpoint_targets":list(targets.values()),"steps":len(groups),
              "variant":args.variant,"kind":args.kind,"mode":args.mode,
              "seed":cfg["seed"],"revision":args.revision,"rank":cfg["rank"],
              "cfg_sha256":hashlib.sha256(Path("lora.json").read_bytes()).hexdigest(),
              "pool_sha256":hashlib.sha256((args.study/f"{args.kind}-pool.jsonl").read_bytes()).hexdigest()}
    manifest=out/"plan.json"
    if manifest.exists() and json.loads(manifest.read_text())!=counters:
        raise ValueError("Run configuration changed")
    write_json(manifest,counters)
    start_step=0
    latest=out/"latest.pt"
    if latest.exists():
        ckpt=torch.load(latest,map_location="cpu",weights_only=True)
        load_adapter(params,ckpt["adapter"])
        optimizer.load_state_dict(ckpt["optimizer"])
        rng.setstate(ckpt["rng"])
        pair_counts=ckpt["pair_counts"]
        stats=ckpt["stats"]
        start_step=ckpt["step"]
        del ckpt
        print("RESUME",out,start_step,flush=True)
    normal=[m for m in mask_specs("baseline") if m["id"]=="1111"]
    if len(normal)!=1:
        raise ValueError("Missing full mask")
    if args.mode=="pair":
        normal.extend(m for m in mask_specs("core") if m["id"] in {"1100","0011"})
    def evaluate_checkpoint(step):
        evaluate_masks(model,controller,{d:dev[d] for d in domains},base,out/f"dev-{step:04d}",normal)
    # If interrupted after writing a checkpoint, complete the validation before continuing.
    if start_step in targets:
        p=out/f"step-{start_step:04d}.safetensors"
        if not p.exists():
            tmp=p.with_suffix(".tmp")
            save_file({n:v.detach().cpu().contiguous() for n,v in params.items()},str(tmp))
            tmp.replace(p)
        evaluate_checkpoint(start_step)
    torch.cuda.reset_peak_memory_stats()
    clock=time.monotonic()
    for step,group in enumerate(groups,1):
        if step<=start_step:
            continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        gates=example_gates(args.mode,[domain_of(i) for i in group],rng,pair_counts)
        by_id={item[0]:gate for item,gate in zip(group,gates,strict=True)}
        if len(by_id)!=len(group):
            raise ValueError("Duplicate sample ID within optimizer step")
        running_loss=0.0
        for batch in batches(group,cfg["microbatch"],cfg["max_padded_tokens"]):
            controller.set_batch(torch.tensor([by_id[i[0]] for i in batch],device="cuda"))
            loss=batch_loss(model,batch,letters)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SFT loss")
            (loss/len(group)).backward()
            running_loss+=loss.detach().item()
            stats["padded_tokens"]+=max(len(i[2]) for i in batch)*len(batch)
        grad=torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True)
        optimizer.step()
        for item in group:
            d=domain_of(item)
            stats["domain_tokens"][d]+=len(item[2])
            stats["domain_labels"][d]+=1
        stats["tokens"]+=sum(len(i[2]) for i in group)
        stats["labels"]+=len(group)
        stats["loss_sum"]+=running_loss
        if step==1 or step%10==0 or step==len(groups):
            record=dict(step=step,total_steps=len(groups),tokens=stats["tokens"],labels=stats["labels"],
                        loss=running_loss/len(group),mean_loss=stats["loss_sum"]/stats["labels"],
                        grad_norm=grad.item(),seconds=round(time.monotonic()-clock,2),
                        peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            print("TRAIN",out.name,json.dumps(record),flush=True)
            with (out/"train.jsonl").open("a") as dst:
                dst.write(json.dumps(record)+"\n")
        if step%50==0 or step in targets:
            atomic_save(checkpoint_state(params,optimizer,step,rng,pair_counts,stats),latest)
        if step in targets:
            path=out/f"step-{step:04d}.safetensors"
            tmp=path.with_suffix(".tmp")
            save_file({n:v.detach().cpu().contiguous() for n,v in params.items()},str(tmp))
            tmp.replace(path)
            evaluate_checkpoint(step)
    final=out/f"step-{len(groups):04d}.safetensors"
    if not final.exists():
        raise ValueError("Missing final checkpoint")
    write_json(out/"complete.json",dict(**counters,stats=stats,final=str(final.name),
               peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
    print("TRAIN COMPLETE",out.name,flush=True)


def evaluate(args,cfg,base,model_dir,encode):
    from masked_eval import evaluate_masks,mask_specs
    from expanded_data import load_mmlu
    _,dev,tests,_=prepare_training(cfg,base,encode)
    tests.update(load_mmlu(encode))
    torch.manual_seed(cfg["seed"])
    model=model_from(model_dir)
    params=attach(model,cfg)
    controller=GateController(model)
    baseline_results=json.loads(Path("results/ouro-1.4b-zero-shot/metrics.json").read_text())
    expected={"0000":{d:v["correct"] for d,v in baseline_results["datasets"].items()}}
    scope_path=args.study/"evaluation-scope.json"
    policy=json.loads(scope_path.read_text()) if scope_path.exists() else {"scope":"full"}
    if policy["scope"] not in ("full","loops","four"):
        raise ValueError("Unexpected evaluation scope")
    loop_only=policy["scope"] in ("loops","four")
    four_only=policy["scope"]=="four"
    full=mask_specs("core" if loop_only else "full",dropout=args.mode=="dropout" and not four_only)
    core_ids={"1111","0000","1100","0011"}
    if four_only:
        full=[spec for spec in full if spec["id"] in core_ids]
    if not loop_only:
        core_ids.update(("layers_1_8","layers_17_24"))
    if args.mode=="dropout" and not four_only:
        core_ids.update(("1100_x2","0011_x2"))
    evaluation_provenance=dict(evaluation_scope=policy,
              evaluation_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print("EVAL_SCOPE",policy["scope"],"FULL_MASKS",len(full),"QUICK_MASKS",len(core_ids),flush=True)
    if args.kind=="old":
        path=args.pilot/args.variant/f"epoch-{args.epoch}.pt"
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        load_adapter(params,ckpt["adapter"])
        del ckpt
        if args.epoch==3:
            old=json.loads((args.pilot/args.variant/"metrics.json").read_text())
            expected["1111"]={d:v["correct"] for d,v in old["datasets"].items()}
        output=args.study/"evaluations"/f"old-{args.variant}-e{args.epoch}"
        masks=full if args.eval_part!="quick" else [m for m in full if m["id"] in core_ids]
        evaluate_masks(model,controller,tests,base,output,masks,expected=expected)
        write_json(output/("quick_complete.json" if args.eval_part=="quick" else "complete.json"),dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   revision=args.revision,mode="all",variant=args.variant,epoch=args.epoch,**evaluation_provenance))
        return
    from safetensors.torch import load_file
    root=args.study/"training"/f"{args.kind}-{args.variant}-{args.mode}"
    plan=json.loads((root/"complete.json").read_text())
    for ckpt in reversed(plan["checkpoint_targets"]):
        step=ckpt["step"]
        final="final" in ckpt["markers"]
        if args.eval_part in ("quick","final") and not final:
            continue
        if args.eval_part=="intermediate" and final:
            continue
        masks=full if final and args.eval_part!="quick" else [m for m in full if m["id"] in core_ids]
        path=root/f"step-{step:04d}.safetensors"
        load_adapter(params,load_file(str(path),device="cpu"))
        output=args.study/"evaluations"/root.name/f"step-{step:04d}"
        evaluate_masks(model,controller,tests,base,output,masks,expected=expected)
        write_json(output/("quick_complete.json" if args.eval_part=="quick" else "complete.json"),
                   dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   revision=args.revision,mode=args.mode,variant=args.variant,checkpoint=ckpt,**evaluation_provenance))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","prepare-expanded","train","evaluate"])
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--pilot",type=Path,default=Path("runs/lora-pilot"))
    parser.add_argument("--kind",choices=["pilot","expanded","old"],default="pilot")
    parser.add_argument("--variant",choices=VARIANTS,default="mixed")
    parser.add_argument("--mode",choices=["all","dropout","pair"],default="all")
    parser.add_argument("--epoch",type=int,default=1)
    parser.add_argument("--eval-part",choices=["all","quick","final","intermediate"],default="all")
    parser.add_argument("--revision",required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    cfg,base,path,encode=load_config(args.snapshot)
    if args.action.startswith("prepare"):
        prepare_study(args,cfg,base,encode)
    elif torch.cuda.device_count()!=1:
        raise ValueError("Explicitly allocate one H200 GPU")
    elif args.action=="train":
        train(args,cfg,base,path,encode)
    else:
        evaluate(args,cfg,base,path,encode)


if __name__=="__main__":
    main()
