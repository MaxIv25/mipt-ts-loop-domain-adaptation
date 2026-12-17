"""Plot the logged training intervals and the re-evaluated validation checkpoints."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

COLORS = {"medqa": "#167C80", "aqua": "#B85D16", "arc": "#4F65B4", "mixed": "#7950A2"}
NAMES = {"medqa": "MedQA", "aqua": "AQuA-RAT", "arc": "ARC-Challenge", "mixed": "Mixed"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A6B0BF",
        "axes.labelcolor": "#24364B",
        "text.color": "#162538",
        "xtick.color": "#526276",
        "ytick.color": "#526276",
        "grid.color": "#DCE3EA",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def train_plot(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharey=True)
    for ax, variant in zip(axes.flat, NAMES):
        path = root/variant
        logs = [json.loads(line) for line in (path/"train.jsonl").read_text().splitlines()]
        history = json.loads((path/"history.json").read_text())
        grouped = defaultdict(list)
        for entry in logs:
            grouped[entry["epoch"]].append(entry)
        offset = 0
        color = COLORS[variant]
        for epoch in history:
            entries = grouped[epoch["epoch"]]
            prev_count, prev_total, prev_step = 0, 0.0, 0
            x, y = [], []
            for entry in entries:
                count, total = entry["examples"], entry["loss"]*entry["examples"]
                if count <= prev_count or entry["step"] <= prev_step:
                    raise ValueError("Nonmonotonic training log")
                x.append(offset + (entry["step"]+prev_step)/2)
                y.append((total-prev_total)/(count-prev_count))
                prev_count, prev_total, prev_step = count, total, entry["step"]
            if abs(entries[-1]["loss"]-epoch["loss"]) > 1e-10:
                raise ValueError("Epoch loss mismatch")
            ax.plot(x,y,marker="o",markersize=3.0,color=color,alpha=.65,linewidth=1.35)
            limit = offset+entries[-1]["steps"]
            ax.hlines(epoch["loss"],offset,limit,color=color,linewidth=2.7,
                      label="Среднее за эпоху" if epoch["epoch"]==1 else None)
            ax.text((offset+limit)/2,2.31,str(epoch["epoch"]),ha="center",color="#667789",fontsize=9)
            if epoch["epoch"]<len(history):
                ax.axvline(limit,color="#CBD5E1",linewidth=.8,linestyle="--")
            offset=limit
        ax.set_title(NAMES[variant],loc="left",fontweight="bold",color=color)
        ax.set_ylim(0,2.44)
        ax.set_xlim(0,offset)
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.grid(axis="y")
        ax.set_xlabel("Шаг оптимизатора")
    axes[0,0].set_ylabel("Train cross-entropy")
    axes[1,0].set_ylabel("Train cross-entropy")
    fig.suptitle("Ouro-1.4B: сходимость LoRA на train",fontsize=17,fontweight="bold",x=.06,ha="left")
    fig.text(.06,.915,"Точки — средний loss на интервалах логирования, толстые линии — среднее за эпоху.",fontsize=10,color="#526276")
    fig.subplots_adjust(left=.09,right=.98,bottom=.09,top=.84,hspace=.43,wspace=.20)
    save(fig,out/"train_convergence")


def dev_plot(metrics,out):
    fig, axes = plt.subplots(2,3,figsize=(12.4,6.4),sharex=True)
    for col,domain in enumerate(("medqa","aqua","arc")):
        base = metrics["base"][domain]
        for method,label,color in [(domain,"Специалист",COLORS[domain]),("mixed","Mixed",COLORS["mixed"])]:
            epochs = metrics["variants"][method]
            y = [base]+[e["dev"][domain] for e in epochs]
            for row,key in enumerate(("loss","accuracy")):
                ax = axes[row,col]
                ax.plot(range(len(y)),[v[key] for v in y],color=color,marker="o",
                        markerfacecolor="white",markeredgewidth=1.7,linewidth=2.2,
                        linestyle="-" if method==domain else "--",label=label)
        axes[0,col].set_title(f"{NAMES[domain]}  ·  n={base['n']}",loc="left",fontweight="bold")
        for row in (0,1):
            ax=axes[row,col]
            ax.grid(axis="y")
            ax.set_xticks([0,1,2,3],["Base","1","2","3"])
            ax.set_xlim(-.12,3.13)
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axes[1,col].set_xlabel("Эпоха")
        axes[1,col].yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        max_loss = max(max(line.get_ydata()) for line in axes[0,col].lines)
        axes[0,col].set_ylim(0, max_loss*1.10)
        axes[1,col].margins(y=.12)
        axes[0,col].legend(loc="best",fontsize=9,frameon=False)
    axes[0,0].set_ylabel("Dev cross-entropy")
    axes[1,0].set_ylabel("Dev accuracy")
    fig.suptitle("Ouro-1.4B: качество на validation",fontsize=17,fontweight="bold",x=.055,ha="left")
    fig.text(.055,.918,"Base — исходная модель. Loss по полному словарю, accuracy по допустимым буквам. Шкалы Y независимы.",fontsize=10,color="#526276")
    fig.subplots_adjust(left=.085,right=.98,bottom=.10,top=.84,wspace=.32,hspace=.29)
    save(fig,out/"validation_convergence")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    style()
    out=args.root/"figures"
    out.mkdir(exist_ok=True)
    train_plot(args.root,out)
    file=args.root/"convergence.json"
    if file.exists():
        dev_plot(json.loads(file.read_text()),out)


if __name__=="__main__":
    main()
