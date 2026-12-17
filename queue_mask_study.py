"""Persistent sequential task queue inside the existing gpu-run allocation."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train_lora import write_json

DOMAINS=("medqa","aqua","arc")
VARIANTS=(*DOMAINS,"mixed")


def task_list():
    tasks=[]
    def add(key,action,kind,variant,mode="all",epoch=1,part="all",depends=None):
        tasks.append(dict(id=key,action=action,kind=kind,variant=variant,mode=mode,
                          epoch=epoch,part=part,depends=depends))
    # Quick comparisons of existing checkpoints first.
    for variant in ("mixed",*DOMAINS):
        epoch=2 if variant=="mixed" else 1
        add(f"old-{variant}-e{epoch}-quick","evaluate","old",variant,epoch=epoch,part="quick")
    training=[]
    for kind in ("pilot","expanded"):
        for mode in ("all","dropout","pair"):
            for variant in VARIANTS:
                if kind=="pilot" and mode=="all" and variant!="mixed":
                    continue  # ordinary specialists already exist
                key=f"{kind}-{variant}-{mode}"
                add(key+"-train","train",kind,variant,mode)
                training.append((key,kind,variant,mode))
                add(key+"-quick","evaluate",kind,variant,mode,part="quick",depends=key+"-train")
    # Complete all mask families on the original best-dev and fixed epoch-3 adapters.
    for variant in ("mixed",*DOMAINS):
        for epoch in (2 if variant=="mixed" else 1,3):
            add(f"old-{variant}-e{epoch}-full","evaluate","old",variant,epoch=epoch,part="final")
    for key,kind,variant,mode in training:
        add(key+"-full","evaluate",kind,variant,mode,part="final",depends=key+"-train")
    for key,kind,variant,mode in training:
        add(key+"-budget","evaluate",kind,variant,mode,part="intermediate",depends=key+"-train")
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--deadline",required=True)
    p.add_argument("--print-plan",action="store_true")
    args=p.parse_args()
    tasks=task_list()
    if args.print_plan:
        print(json.dumps(tasks,indent=2))
        return
    if not os.environ.get("GPU_POOL_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use the existing gpu-run session")
    deadline=dt.datetime.fromisoformat(args.deadline).timestamp()
    args.study.mkdir(parents=True,exist_ok=True)
    logs=args.study/"queue-logs"
    logs.mkdir(exist_ok=True)
    manifest=args.study/"queue.json"
    desired=dict(revision=args.revision,deadline=args.deadline,tasks=tasks)
    if manifest.exists() and json.loads(manifest.read_text())!=desired:
        raise ValueError("Queue plan changed")
    write_json(manifest,desired)
    statefile=args.study/"queue-state.json"
    state=json.loads(statefile.read_text()) if statefile.exists() else {
        "status":"starting","tasks":{},"job":os.environ["GPU_POOL_JOB_ID"],
        "revision":args.revision,"total":len(tasks),"started":time.time(),
    }
    if state["job"]!=os.environ["GPU_POOL_JOB_ID"]:
        raise ValueError("GPU pool job differs")
    def publish(status,current=None):
        state.update(status=status,current=current,updated=time.time())
        write_json(statefile,state)
        print("QUEUE",status,current,flush=True)
    consecutive_failures=0
    for task in tasks:
        key=task["id"]
        if state["tasks"].get(key,{}).get("status")=="done":
            continue
        if task["depends"] and state["tasks"].get(task["depends"],{}).get("status")!="done":
            state["tasks"][key]={"status":"skipped","reason":"training failed"}
            publish("running",key)
            continue
        if time.time()>=deadline-60:
            publish("deadline",key)
            return
        cmd=[sys.executable,"-u","run_mask_study.py",task["action"],
             "--snapshot",str(args.snapshot),"--study",str(args.study),"--revision",args.revision,
             "--kind",task["kind"],"--variant",task["variant"],"--mode",task["mode"],
             "--epoch",str(task["epoch"]),"--eval-part",task["part"]]
        state["tasks"][key]={"status":"running","started":time.time(),"argv":cmd}
        publish("running",key)
        begin=time.monotonic()
        with (logs/f"{key}.log").open("a") as log:
            log.write("START "+dt.datetime.now(dt.timezone.utc).isoformat()+"\n")
            log.flush()
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
        status="done" if result.returncode==0 else "failed"
        state["tasks"][key].update(status=status,exit=result.returncode,elapsed=round(time.monotonic()-begin,2))
        publish("running",key)
        if result.returncode==0:
            consecutive_failures=0
        else:
            consecutive_failures+=1
            print("FAILED",key,result.returncode,flush=True)
            if consecutive_failures>=2 or result.returncode<0:
                publish("attention",key)
                return
    failures=[k for k,v in state["tasks"].items() if v["status"]!="done"]
    publish("complete_with_failures" if failures else "complete")


if __name__=="__main__":
    main()
