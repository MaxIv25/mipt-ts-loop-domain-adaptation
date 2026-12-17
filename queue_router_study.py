"""One additional bounded worker inside this user's existing GPU allocation."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TASKS=[("pilot","frozen"),("pilot","joint"),("expanded","joint"),("expanded","frozen")]


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--deadline",required=True)
    args=p.parse_args()
    if not os.environ.get("GPU_POOL_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Launch inside existing gpu-run session")
    end=dt.datetime.fromisoformat(args.deadline).timestamp()
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/"queue-state.json"
    state=json.loads(path.read_text()) if path.exists() else dict(
        tasks={},revision=args.revision,planned=[f"{a}-{b}" for a,b in TASKS],
        started=time.time(),gpu_job=os.environ["GPU_POOL_JOB_ID"])
    if state["revision"]!=args.revision:
        raise ValueError("Router queue revision changed")
    def update(status,key):
        state.update(status=status,current=key,updated=time.time())
        write(path,state)
        print("ROUTER QUEUE",status,key,flush=True)
    for kind,mode in TASKS:
        key=f"{kind}-{mode}"
        if state["tasks"].get(key,{}).get("status")=="done":
            continue
        while True:
            if time.time()>=end-180:
                update("deadline",key)
                return
            if mode=="frozen":
                ready=all((args.study/"training"/f"{kind}-{d}-dropout"/"complete.json").exists() for d in ("medqa","aqua","arc"))
                if not ready:
                    update("waiting_for_experts",key)
                    time.sleep(30)
                    continue
            # gpu-run limits the whole session; leave at least 50 GiB for this worker.
            result=subprocess.run(["nvidia-smi","-i","1","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                  text=True,capture_output=True,timeout=10)
            if result.returncode or int(result.stdout.strip())<50*1024:
                update("waiting_for_memory",key)
                time.sleep(30)
                continue
            break
        argv=[sys.executable,"-u","router_study.py","--snapshot",str(args.snapshot),
              "--study",str(args.study),"--output",str(args.output),"--revision",args.revision,
              "--kind",kind,"--mode",mode]
        state["tasks"][key]=dict(status="running",started=time.time(),argv=argv)
        update("running",key)
        begin=time.monotonic()
        with (args.output/f"{key}.log").open("a") as log:
            log.write("START "+dt.datetime.now(dt.timezone.utc).isoformat()+"\n")
            log.flush()
            result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
        state["tasks"][key].update(status="done" if result.returncode==0 else "failed",
                                   exit=result.returncode,elapsed=round(time.monotonic()-begin,2))
        if result.returncode:
            update("attention",key)
            return
        update("running",key)
    update("complete",None)


if __name__=="__main__":
    main()
