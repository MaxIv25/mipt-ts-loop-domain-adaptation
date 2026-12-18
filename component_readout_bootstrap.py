"""Paired question bootstrap for common/residual exit readouts, fixed two seeds."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

DOMAINS = {"medqa":"medqa","aqua":"aqua","arc":"arc","mmlu_med":"medqa","mmlu_math":"aqua"}
METRICS = ("accuracy","mean_full_probability")
CONTRASTS = ("full_minus_base","common_minus_base","residual_minus_base","common_minus_full")


def load(path, dataset, count):
    values = np.full((count,4,2), np.nan)
    with gzip.open(path,"rt",newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"]==dataset:
                index, t = int(r["item"]),int(r["exit"])-1
                if np.isfinite(values[index,t]).any():
                    raise ValueError(f"Repeated question: {path}")
                values[index,t] = [int(r["correct"]), np.exp(-float(r["full_nll"]))]
    if not np.isfinite(values).all():
        raise ValueError(f"Incomplete rows: {path}/{dataset}")
    return values


def bootstrap(root, reps):
    manifest=json.loads((root/"full-manifest.json").read_text())
    folder=root/"readouts"/"full"
    random=np.random.default_rng(2026)
    point, distribution={},{}
    for dataset,variant in DOMAINS.items():
        count=manifest["dataset_counts"][dataset]
        base=load(folder/"base"/"none-base-items.csv.gz",dataset,count)
        accum={name:np.zeros_like(base) for name in ("full","common","residual")}
        for method in ("all","dropout","pair"):
            for seed in (2026,2027):
                name=f"expanded-{variant}-{method}"+("-seed2027" if seed==2027 else "")
                for key,tag in (("full","none-full"),("common","pca32-common"),("residual","pca32-residual")):
                    accum[key]+=load(folder/name/(tag+"-items.csv.gz"),dataset,count)/6
        values=np.stack((accum["full"]-base,accum["common"]-base,
                         accum["residual"]-base,accum["common"]-accum["full"]),axis=1)
        point[dataset]=values.mean(axis=0)
        distribution[dataset]=np.concatenate([
            values[random.integers(0,count,size=(min(128,reps-start),count))].mean(axis=1)
            for start in range(0,reps,128)])
    point["macro"]=np.mean(list(point.values()),axis=0)
    distribution["macro"]=np.mean(list(distribution.values()),axis=0)
    out=[]
    for dataset, p in point.items():
        ci=np.quantile(distribution[dataset],[.025,.975],axis=0)
        for j,contrast in enumerate(CONTRASTS):
            for t in range(4):
                for k,metric in enumerate(METRICS):
                    out.append(dict(dataset=dataset,contrast=contrast,exit=t+1,metric=metric,
                                    estimate=float(p[j,t,k]),ci_low=float(ci[0,j,t,k]),
                                    ci_high=float(ci[1,j,t,k])))
    (root/"bootstrap-own-domain.json").write_text(json.dumps(dict(
        seed=2026,reps=reps,models_per_dataset=6,
        note="Fixed two training seeds and three recipes; paired questions resampled within each test dataset; macro equal corpus weights; exploratory unadjusted 95% percentile intervals.",
        results=out),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/component-readout"))
    parser.add_argument("--reps",type=int,default=4000)
    args=parser.parse_args()
    bootstrap(args.root,args.reps)
