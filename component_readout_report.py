"""Compact tables and figures for additive component readout experiments."""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAINS = {"medqa":"medqa", "aqua":"aqua", "arc":"arc",
           "mmlu_med":"medqa","mmlu_math":"aqua"}
TITLES = {"medqa":"MedQA","aqua":"AQuA","arc":"ARC",
          "mmlu_med":"MMLU Med","mmlu_math":"MMLU Math"}
COMPONENTS = [
    ("none","base","Base"),
    ("none","full","Full LoRA"),
    ("pca32","common","Shared PCA-32"),
    ("pca32","residual","Orthogonal residual"),
    ("dev_mean","common","Dev mean"),
    ("dev_mean","residual","Mean-centered delta"),
    ("query_mean","common","Opposite-seed expert mean"),
    ("query_mean","residual","Query-mean residual"),
    ("query_direction","common","Query projection"),
    ("query_direction","residual","Query-orthogonal residual"),
    ("pca32_norm","common","PCA-32 norm-matched"),
    ("pca32_norm","residual","Residual norm-matched"),
]
METRICS = ("accuracy","mean_full_probability","mean_choice_probability","full_nll","choice_nll")


def summarize(root, scope):
    with (root/f"{scope}-metrics.csv").open() as source:
        rows=list(csv.DictReader(source))
    aggregates=[]
    for dataset,variant in DOMAINS.items():
        for t in range(1,5):
            for decomposition,part,title in COMPONENTS:
                for group in ("own","mixed","all"):
                    selected=[r for r in rows if r["dataset"]==dataset and int(r["exit"])==t
                              and (r["decomposition"],r["part"])==(decomposition,part)
                              and (part=="base" or group=="all" or r["variant"]==("mixed" if group=="mixed" else variant))]
                    expected=1 if part=="base" else (24 if group=="all" else 6)
                    if len(selected)!=expected:
                        raise ValueError(f"Incomplete {scope}/{dataset}/{t}/{group}/{title}: {len(selected)}")
                    row=dict(dataset=dataset,exit=t,group=group,decomposition=decomposition,part=part,
                             label=title,models=len(selected),n=int(selected[0]["n"]))
                    row.update({key:statistics.mean(float(r[key]) for r in selected) for key in METRICS})
                    aggregates.append(row)
    with (root/f"{scope}-summary.csv").open("w",newline="") as dest:
        writer=csv.DictWriter(dest,fieldnames=list(aggregates[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(aggregates)
    index={(r["dataset"],r["exit"],r["group"],r["decomposition"],r["part"]):r for r in aggregates}
    lines=[f"# {scope}: component readout", "", "Среднее по имеющимся seed и трём recipes (own specialist), accuracy / full P(correct), %.", ""]
    for dataset in DOMAINS:
        lines.extend([f"## {TITLES[dataset]}","","| Component | L1 | L2 | L3 | L4 |","|---|---:|---:|---:|---:|"])
        for decomposition,part,title in COMPONENTS:
            cells=[]
            for exit_ in range(1,5):
                row=index[dataset,exit_,"own",decomposition,part]
                cells.append(f'{row["accuracy"]*100:.2f} / {row["mean_full_probability"]*100:.2f}')
            lines.append("| "+title+" | "+" | ".join(cells)+" |")
        lines.append("")
    (root/f"{scope}-tables.md").write_text("\n".join(lines))
    fig,axes=plt.subplots(2,5,figsize=(15,6),sharex=True,layout="constrained")
    colors=("#777777","#202020","#0072B2","#D55E00")
    for j,dataset in enumerate(DOMAINS):
        for i,(key,ylabel) in enumerate((("accuracy","Accuracy, %"),("mean_full_probability","Full P(correct), %"))):
            ax=axes[i,j]
            for (decomposition,part,title),color in zip(COMPONENTS[:4],colors):
                ys=[100*index[dataset,t,"own",decomposition,part][key] for t in range(1,5)]
                ax.plot(range(1,5),ys,marker="o",linewidth=1.8,color=color,label=title,markersize=4)
            ax.grid(alpha=.2)
            ax.set_xticks([1,2,3,4])
            if i==0: ax.set_title(TITLES[dataset])
            if j==0: ax.set_ylabel(ylabel)
            if i==1: ax.set_xlabel("Loop")
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle(f"Frozen exit readout · own-domain specialists · {scope} test")
    fig.savefig(root/f"{scope}-component-readout.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--scope",choices=("probe","full"),required=True)
    args=p.parse_args()
    summarize(args.root,args.scope)


if __name__=="__main__":
    main()
