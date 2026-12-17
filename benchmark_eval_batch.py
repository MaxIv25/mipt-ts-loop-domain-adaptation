"""Compare larger evaluation batches with the recorded four-exit predictions."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from evaluate import batches
from expanded_data import load_mmlu
from loop_masks import GateController
from masked_eval import _score_batch
from mcq import EXITS
from run_mask_study import load_config,load_adapter,model_from
from train_data import prepare_training
from train_lora import attach,write_json


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--pilot",type=Path,default=Path("runs/lora-pilot"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1:
        raise ValueError("Use the existing single GPU allocation")
    torch.cuda.set_per_process_memory_fraction(.20,0)
    cfg,base,path,encode=load_config(args.snapshot)
    _,_,data,_=prepare_training(cfg,base,encode)
    data.update(load_mmlu(encode))
    torch.manual_seed(cfg["seed"])
    model=model_from(path)
    model.eval()
    params=attach(model,cfg)
    ckpt=torch.load(args.pilot/"mixed"/"epoch-2.pt",map_location="cpu",weights_only=True)
    load_adapter(params,ckpt["adapter"])
    del ckpt
    controller=GateController(model)
    letters=torch.tensor(base["letter_ids"],device="cuda")
    old_root=args.study/"evaluations"/"old-mixed-e2"
    refs={}
    for mask in ("0000","1111"):
        with (old_root/mask/"predictions.csv").open() as f:
            refs[mask]={(r["dataset"],int(r["item"])):r for r in csv.DictReader(f)}
    records=[]
    def score(mask,batch_size,budget):
        controller.set_mask(mask,"1"*24)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.monotonic()
        n=changed=0
        max_batch=max_tokens=0
        per_exit=[0]*4
        correct_delta={k:[0]*4 for k in data}
        by_loss=[0.0]*4
        max_nll=0.0
        with torch.inference_mode():
            for name,items in data.items():
                for batch in batches(items,batch_size,budget):
                    max_batch=max(max_batch,len(batch))
                    max_tokens=max(max_tokens,len(batch)*max(len(x[2]) for x in batch))
                    result=_score_batch(model,batch,letters,check=False)
                    for row in result:
                        ref=refs[mask][(name,row["item"])]
                        n+=1
                        flipped=False
                        for j,e in enumerate(EXITS):
                            if row[e]!=ref[e]:
                                per_exit[j]+=1
                                flipped=True
                            correct_delta[name][j]+=int(row[e]==row["gold"])-int(ref[e]==ref["gold"])
                            diff=abs(float(row[f"{e}_full_nll"])-float(ref[f"{e}_full_nll"]))
                            by_loss[j]+=diff
                            max_nll=max(max_nll,diff)
                        changed+=int(flipped)
        torch.cuda.synchronize()
        record=dict(mask=mask,batch_size=batch_size,budget=budget,n=n,changed_examples=changed,
                    changed_exits=per_exit,correct_delta=correct_delta,max_batch=max_batch,
                    max_padded_tokens=max_tokens,mean_absolute_nll_diff=[v/n for v in by_loss],
                    max_nll_diff=max_nll,seconds=round(time.monotonic()-start,2),
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
        records.append(record)
        write_json(args.out,{"records":records})
        print(json.dumps(record),flush=True)
    for batch,budget in [(24,6144),(1024,65536),(1024,131072)]:
        try:
            score("1111",batch,budget)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("OOM",batch,budget,flush=True)
            break
    candidates=[r for r in records if r["mask"]=="1111" and r["batch_size"]>24]
    for candidate in sorted(candidates,key=lambda r:r["seconds"]):
        try:
            score("0000",candidate["batch_size"],candidate["budget"])
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("OOM baseline",candidate["budget"],flush=True)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    run()
