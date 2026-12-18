"""Presentation figures from the archived Ouro CSV summaries."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "results" / "ouro-replication"
BG, TEXT, MUTE, GRID = "#FBF8F1", "#3A2330", "#776A70", "#DDD4D0"
BERRY, BLUE, OCHRE, RUST, APRICOT, FROSTED = "#8D4865", "#007CA8", "#A66A22", "#9D433A", "#F7C57C", "#9EE1FC"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT, "axes.titlecolor": BERRY, "text.color": TEXT,
    "xtick.color": MUTE, "ytick.color": MUTE, "grid.color": GRID,
    "legend.facecolor": BG, "legend.edgecolor": BG, "legend.labelcolor": TEXT,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlepad": 10,
})
DSETS = ["medqa", "aqua", "arc", "mmlu_med", "mmlu_math"]
NAMES = ["MedQA", "AQuA", "ARC", "MMLU Med", "MMLU Math"]
OWN = dict(zip(DSETS, ["medqa", "aqua", "arc", "medqa", "aqua"]))
LOOPS = np.arange(1, 5)


def data(path):
    return pd.read_csv(DATA / path)


def figure(width=10.0, height=3.9, **kw):
    return plt.subplots(figsize=(width, height), layout="constrained", **kw)


def finish(fig, name):
    fig.savefig(HERE / f"{name}.pdf", facecolor=BG, bbox_inches="tight", pad_inches=.08)
    if name in {"geometry", "rank-swap"}:
        fig.savefig(HERE / f"{name}.png", dpi=150, facecolor=BG, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def axis(ax, ylabel=None, loop=True):
    if ylabel:
        ax.set_ylabel(ylabel)
    if loop:
        ax.set_xticks(LOOPS)
        ax.set_xlabel("Проход")
    ax.grid(axis="y", alpha=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def line(ax, vals, name, color, **kw):
    ax.plot(LOOPS, vals, label=name, color=color, lw=2.2, marker="o", ms=4.8, **kw)


def mask():
    rows = data("early-minus-late.csv")
    rows = rows[(rows.variant == "mixed") & (rows.exit == 4)]
    fig, axes = figure(height=3.65, ncols=2)
    methods = ["all", "dropout", "pair"]
    labels = ["Standard", "Dropout", "Fixed Pair"]
    colors = [BERRY, BLUE, OCHRE]
    fills = [BERRY, FROSTED, APRICOT]
    for ax, metric, title in zip(axes, ["accuracy", "mean_full_probability"],
                                 ["Accuracy", "Full P(correct)"]):
        for i, (method, label, color, fill) in enumerate(zip(methods, labels, colors, fills)):
            a = rows[(rows.method == method) & (rows.metric == metric)].set_index("benchmark").loc[DSETS]
            x = np.arange(5) + (i-1)*.24
            ax.bar(x, a.seed_mean*100, width=.18, label=label, color=fill, edgecolor=color, linewidth=.8, alpha=.90, zorder=2)
            ax.scatter(x-.036, a.seed2026*100, color=color, edgecolors=BG, linewidth=.5, marker="o", s=19, zorder=3)
            ax.scatter(x+.036, a.seed2027*100, color=color, edgecolors=BG, linewidth=.5, marker="^", s=22, zorder=3)
        ax.axhline(0, color=MUTE, lw=.9)
        ax.set_xticks(range(5), ["MedQA", "AQuA", "ARC", "MMLU\nMed", "MMLU\nMath"])
        ax.set(title=title, ylabel="1100 − 0011, п.п.")
        axis(ax, loop=False)
    axes[0].legend(loc="upper left", fontsize=9, ncol=1, frameon=False)
    seed_handles=[Line2D([],[],color=TEXT,marker=m,ls="",label=str(s),ms=5) for s,m in [(2026,"o"),(2027,"^")]]
    axes[1].legend(handles=seed_handles,loc="upper left",fontsize=9,frameon=False,ncol=2)
    finish(fig, "mask")


def geometry():
    models = pd.DataFrame(json.load(open(DATA / "geometry/manifest.json"))["models"]).set_index("id")
    def agg(path, left, right, metric):
        r = data(path)
        r = r[r.split == "test"].copy()
        for k, col in [("a",left),("b",right)]:
            for field in ["seed","variant","method"]:
                r[k+"_"+field] = r[col].map(models[field])
        r = r[(r.a_seed != r.b_seed) & (r.a_method == r.b_method)
              & (r.a_variant != "mixed") & (r.b_variant != "mixed")]
        r["same"] = r.a_variant == r.b_variant
        return r.groupby(["same","loop"])[metric].mean()
    h=agg("geometry/hidden-similarity.csv", "model_first", "model_second", "delta_cosine")
    f=agg("geometry/functional-summary.csv", "model_a", "model_b", "mean_example_cosine")
    fig, axes = figure(height=3.55, ncols=2, sharey=True)
    for ax, values, title in zip(axes, [h,f], ["Накопленный сдвиг  δh", "Локальный вклад  ΔW x"]):
        for same, label, color in [(True,"Один домен, разные seed",BERRY),(False,"Разные домены, разные seed",BLUE)]:
            line(ax, values.loc[same].loc[LOOPS],label,color)
        ax.set_title(title)
        ax.set_ylim(0,1.03)
        axis(ax,"Cosine similarity" if ax is axes[0] else None)
    axes[0].legend(loc="lower right",frameon=False,fontsize=9)
    finish(fig,"geometry")


def readout():
    r=data("component-readout/full-summary.csv")
    r=r[r.group == "own"]
    b=r[(r.decomposition=="none") & (r.part=="base")].groupby("exit")[["accuracy","mean_full_probability"]].mean()
    fig,axes=figure(height=3.55,ncols=2)
    variants=[("none","full","Full LoRA",TEXT),("pca32","common","Общая PCA-32",BERRY),("pca32","residual","Остаток",OCHRE)]
    for ax,k,title in zip(axes,["accuracy","mean_full_probability"],["Accuracy","Full P(correct)"]):
        for dec,p,label,color in variants:
            y=r[(r.decomposition==dec)&(r.part==p)].groupby("exit")[k].mean()
            line(ax,100*(y-b[k]),label,color)
        ax.axhline(0,color=MUTE,lw=.9)
        ax.set_title(title);axis(ax,"Прирост к Base, п.п.")
    axes[0].legend(frameon=False,fontsize=10)
    finish(fig,"readout")


def own_mean():
    r=data("component-own-mean/full-metrics.csv")
    r=r[r.variant==r.dataset.map(OWN)]
    prior=data("component-readout/full-summary.csv")
    prior=prior[prior.group=="own"]
    b=prior[(prior.decomposition=="none")&(prior.part=="base")].groupby("exit").accuracy.mean()
    full=prior[(prior.decomposition=="none")&(prior.part=="full")].groupby("exit").accuracy.mean()
    mean=r[(r.decomposition=="test_own_mean")&(r.part=="mean")].groupby("exit").accuracy.mean()
    resid=r[(r.decomposition=="test_own_mean")&(r.part=="residual")].groupby("exit").accuracy.mean()
    valid=pd.DataFrame(json.load(open(DATA/"component-own-mean/mean-corpus-analysis.json"))["valid_letter_probability"])
    fig,axes=figure(height=3.65,ncols=2)
    axes[0].set_title("Accuracy")
    axes[1].set_title("P(любая допустимая буква)")
    for label,color,y,part in [("Full LoRA",TEXT,full,"full"),("Свой средний сдвиг",BLUE,mean,"mean"),("Остаток",BERRY,resid,"residual")]:
        line(axes[0],(y-b)*100,label,color)
        value=np.mean(np.stack(valid[valid.part==part].valid_letter_probability),axis=0)
        line(axes[1],value*100,label,color)
    line(axes[1],np.mean(np.stack(valid[valid.part=="base"].valid_letter_probability),axis=0)*100,"Base",MUTE,ls="--")
    axes[0].axhline(0,color=MUTE,lw=.9)
    axes[1].set_ylim(0,105)
    axis(axes[0],"Прирост к Base, п.п.")
    axis(axes[1],"Вероятность, %")
    axes[0].legend(frameon=False,fontsize=9)
    finish(fig,"own-mean")


def rank_swap():
    r=data("component-rank-swap/full-metrics.csv")
    en=data("component-rank-swap/rank-energy.csv")
    b=r[r.part=="base"].groupby("exit").accuracy.mean()
    full=data("component-readout/full-summary.csv")
    full=full[(full.group=="own")&(full.part=="full")].groupby("exit").accuracy.mean()
    r4=r[(r.exit==4)&(r.variant==r.dataset.map(OWN))]
    ranks=np.array([1,2,4,8,16,32,64])
    fig,axes=figure(height=3.6,ncols=2)
    for part,label,color in [("common","Общая часть",BERRY),("residual","Остаток",OCHRE)]:
        ys=[100*(r4[(r4.decomposition==f"rank{k:02d}")&(r4.part==part)].accuracy.mean()-b[4]) for k in ranks]
        axes[0].plot(ranks,ys,label=label,color=color,lw=2.2,marker="o",ms=5)
    axes[0].axhline(100*(full[4]-b[4]),color=MUTE,ls="--",label="Full LoRA")
    axes[0].axhline(0,color=GRID,lw=.8)
    axes[0].set(xscale="log",xticks=ranks,xticklabels=ranks,xlabel="Ранг общего подпространства",title="Изменение accuracy (L4)")
    axis(axes[0],"Прирост к Base, п.п.",loop=False)
    axes[0].legend(frameon=False,fontsize=9)
    def effect(part,t):
        a=r[(r.decomposition=="seed_mean")&(r.part==part)&(r.exit==t)&(r.variant.isin(OWN.values()))].copy()
        own=a.variant==a.dataset.map(OWN)
        # Equal benchmark weighting (each has an equal number of source/target seeds and recipes).
        a1=a[own].groupby("dataset").accuracy.mean().mean()
        a2=a[~own].groupby("dataset").accuracy.mean().mean()
        return (a1-a2)*100
    for part,label,color in [("cross-all","Весь остаток",TEXT),("cross-inside32","Внутри PCA-32",BERRY),("cross-outside32","Вне PCA-32",OCHRE)]:
        line(axes[1],[effect(part,t) for t in LOOPS],label,color)
    axes[1].set_title("Перенос остатка между seed")
    axes[1].axhline(0,color=MUTE,lw=.9)
    axis(axes[1],"Свой − чужой остаток, п.п.")
    axes[1].legend(frameon=False,fontsize=9)
    finish(fig,"rank-swap")


def transfer():
    r=data("component-large-transfer/target-summary.csv")
    r=r[(r.source!="mixed")&(r.target!="mixed")]
    reference=r[r.mapping=="scalar_large"].groupby("exit").mean(numeric_only=True)
    fig, axes=figure(height=3.6,ncols=2)
    for part,label,color in [("base","Base",MUTE),("source","Исходный",TEXT),("target","Целевой",BERRY)]:
        line(axes[0],100*reference[part+"_accuracy"],label,color,ls="--")
    maps=[("scalar_large","Скаляр",BLUE),("affine_hidden_large","Hidden MSE",RUST),
          ("teacher_kl_large","Teacher KL",BERRY),("supervised_ce_large","Supervised CE",OCHRE)]
    for m,label,color in maps:
        z=r[r.mapping==m].groupby("exit").mean(numeric_only=True)
        line(axes[0],100*z.mapped_accuracy,label,color,ls=":" if m=="teacher_kl_large" else "-")
    axis(axes[0],"Accuracy, %")
    axes[0].set_title("Качество на целевых доменах")
    axes[0].legend(fontsize=8.4,frameon=False,ncol=2,loc="lower right")
    x=r[r.exit==4].groupby("mapping").mean(numeric_only=True)
    bars=[]
    for m,label,color in maps:
        val=100*(x.loc[m,"mapped_accuracy"]-x.loc[m,"source_accuracy"])
        bars.append((label,val,color))
    axes[1].barh(np.arange(len(bars)),[y for _,y,_ in bars],color=[c for _,_,c in bars],height=.54)
    axes[1].set_yticks(range(len(bars)),[n for n,_,_ in bars])
    axes[1].axvline(0,color=MUTE,lw=.8)
    gap=100*(reference.loc[4,"target_accuracy"]-reference.loc[4,"source_accuracy"])
    axes[1].axvline(gap,color=BERRY,ls="--",lw=1.6,label=f"Целевой: +{gap:.2f} п.п.")
    for i,(label,v,color) in enumerate(bars):
        axes[1].text(v+(.07 if v>=0 else -.07),i,f"{v:+.2f}",va="center",ha="left" if v>=0 else "right",fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set(xlim=(-1.7,1.9),xlabel="Изменение к исходному, п.п.",title="Восстановление качества (L4)")
    axes[1].grid(axis="x",alpha=.5)
    axes[1].legend(loc="lower right",fontsize=9,frameon=False)
    finish(fig,"transfer")


def clouds():
    r=pd.read_csv(HERE / "cloud-points.csv")
    fig, axes=plt.subplots(figsize=(8.6,5.1),nrows=2,ncols=2)
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.93, hspace=.42, wspace=.23)
    colors=dict(zip(["medqa","aqua","arc","mixed"],[BERRY,OCHRE,BLUE,MUTE]))
    for i,dec in enumerate(["raw","common_pca32"]):
        for j,t in enumerate([1,4]):
            ax=axes[i,j]
            z=r[(r.decomposition==dec)&(r.loop==t)]
            for name,color in colors.items():
                for seed,marker in [(2026,"o"),(2027,"^")]:
                    s=z[(z.variant==name)&(z.seed==seed)]
                    ax.scatter(s.pc1,s.pc2,s=8,marker=marker,color=color,alpha=.30,lw=0)
                    ax.scatter(s.pc1.mean(),s.pc2.mean(),s=65,marker=marker,color=color,lw=.7,edgecolors=BG)
            ax.set_title(f"{'Raw' if i==0 else 'PCA-32 удалена'} · L{t}",fontsize=11.5,pad=5)
            ax.grid(alpha=.4);ax.set_axisbelow(True)
            ax.set(xlabel="PC1",ylabel="PC2")
            ax.tick_params(labelsize=8)
    handles=[Line2D([],[],color=c,marker="o",ls="",label=l) for c,l in zip(colors.values(),["Med","Math","Science","Mixed"])]
    handles.extend([Line2D([],[],color=TEXT,marker=m,ls="",label=str(s)) for s,m in [(2026,"o"),(2027,"^")]])
    fig.legend(handles=handles,loc="lower center",ncol=6,frameon=False,fontsize=9,bbox_to_anchor=(.5,.045))
    fig.text(.5,.012,"Независимые PCA-базисы по лупам и удалениям, fit только на dev",ha="center",color=MUTE,fontsize=8.5)
    finish(fig,"clouds")


if __name__=="__main__":
    for make in (mask,geometry,readout,own_mean,rank_swap,transfer,clouds):
        make()
        print(f"wrote {make.__name__}",flush=True)
