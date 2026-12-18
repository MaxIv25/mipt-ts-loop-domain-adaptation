"""Paired heldout analysis of domain residual swaps, conditioned on fixed runs."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

OWN={"medqa":"medqa","aqua":"aqua","arc":"arc","mmlu_med":"medqa","mmlu_math":"aqua"}
METHODS=("all","dropout","pair")
SEEDS=(2026,2027)
DOMAINS=("medqa","aqua","arc")
PARTS=("cross-all","cross-inside32","cross-outside32")


def load(path, counts):
    data={d:np.full((n,4,2),np.nan) for d,n in counts.items()}
    with gzip.open(path,"rt",newline="") as source:
        for row in csv.DictReader(source):
            v=data[row["dataset"]][int(row["item"]),int(row["exit"])-1]
            if np.isfinite(v).any():
                raise ValueError(f"Duplicate row: {path}")
            v[:]=[int(row["correct"]),np.exp(-float(row["full_nll"]))]
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError(f"Incomplete readouts: {path}")
    return data


def run(root, previous, reps):
    counts=json.loads((previous/"full-manifest.json").read_text())["dataset_counts"]
    folders=root/"readouts"/"full"
    out={d:np.zeros((counts[d],3,2,4,2)) for d in counts}
    for mode in METHODS:
        for seed in SEEDS:
            opposite=2027 if seed==2026 else 2026
            anchor=load(folders/f"common-{mode}-{opposite}"/"seed_mean-common-items.csv.gz",counts)
            for donor in DOMAINS:
                name=f"expanded-{donor}-{mode}"+("-seed2027" if seed==2027 else "")
                for i,part in enumerate(PARTS):
                    values=load(folders/name/f"seed_mean-{part}-items.csv.gz",counts)
                    for d in counts:
                        if OWN[d]==donor:
                            out[d][:,i,0]+=(values[d]-anchor[d])/6
                            out[d][:,i,1]+=values[d]/6
                        else:
                            out[d][:,i,1]-=values[d]/12
    rng=np.random.default_rng(2026)
    points={};boots={}
    for d,arr in out.items():
        points[d]=arr.mean(0)
        boots[d]=np.concatenate([arr[rng.integers(0,len(arr),size=(min(128,reps-start),len(arr)))].mean(1)
                                for start in range(0,reps,128)])
    points["macro"]=np.mean(list(points.values()),0)
    boots["macro"]=np.mean(list(boots.values()),0)
    result=[]
    for d,arr in points.items():
        intervals=np.quantile(boots[d],[.025,.975],axis=0)
        for i,part in enumerate(PARTS):
            for j,contrast in enumerate(("own-minus-common","own-minus-wrong")):
                for t in range(4):
                    for k,metric in enumerate(("accuracy","mean_full_probability")):
                        result.append(dict(dataset=d,part=part,contrast=contrast,exit=t+1,metric=metric,
                            estimate=float(arr[i,j,t,k]),ci_low=float(intervals[0,i,j,t,k]),
                            ci_high=float(intervals[1,i,j,t,k])))
        difference=arr[1,1]-arr[2,1]
        diff_ci=np.quantile(boots[d][:,1,1]-boots[d][:,2,1],[.025,.975],axis=0)
        for t in range(4):
            for k,metric in enumerate(("accuracy","mean_full_probability")):
                result.append(dict(dataset=d,part="inside-minus-outside",contrast="own-minus-wrong",
                    exit=t+1,metric=metric,estimate=float(difference[t,k]),
                    ci_low=float(diff_ci[0,t,k]),ci_high=float(diff_ci[1,t,k])))
    (root/"bootstrap-swap.json").write_text(json.dumps(dict(
        reps=reps,seed=2026,note="Fixed two seeds and three recipes; resample paired questions within each dataset; unadjusted percentile intervals.",results=result),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/component-rank-swap"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--reps",type=int,default=4000)
    args=p.parse_args()
    run(args.root,args.previous,args.reps)
