"""Make compact geometry figures from the completed study tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ("medqa", "aqua", "arc")
LABELS = {"medqa": "Medicine", "aqua": "Math", "arc": "Science",
          "mixed": "Mixed", "mmlu_med": "MMLU Med", "mmlu_math": "MMLU Math"}
COLORS = {"medqa": "#0072B2", "aqua": "#D55E00", "arc": "#009E73", "mixed": "#666666"}


def read_rows(root, file):
    with (root / file).open() as handle:
        return list(csv.DictReader(handle))


def heatmap(ax, matrix, names, title, limits=(-1, 1)):
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=limits[0], vmax=limits[1])
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title(title)
    for i, j in np.ndindex(matrix.shape):
        if np.isfinite(matrix[i, j]):
            color = "white" if abs(matrix[i, j]) > 0.8 else "#242424"
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color=color, fontsize=9)
    return image


def matrix(rows, models, left, right, metric):
    values = np.full((len(models), len(models)), np.nan)
    index = {name: i for i, name in enumerate(models)}
    for row in rows:
        if row[left] in index and row[right] in index:
            i, j = index[row[left]], index[row[right]]
            values[i, j] = float(row[metric])
            values[j, i] = values[i, j]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study"))
    root = parser.parse_args().root
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 140, "savefig.dpi": 180})
    trajectories = read_rows(root, "hidden-pca-trajectories.csv")
    weights = read_rows(root, "weights-summary.csv")
    hidden = read_rows(root, "hidden-similarity.csv")
    functional = read_rows(root, "functional-summary.csv")
    linear = read_rows(root, "hidden-linear-transfer.csv")
    all_ids = {row["model"] for row in trajectories}
    out = root / "figures"
    out.mkdir(exist_ok=True)

    for method in ("all", "dropout", "pair"):
        models = [f"expanded-{d}-{method}" for d in (*DOMAINS, "mixed")]
        if not set(models).issubset(all_ids):
            continue
        names = [LABELS[d] for d in (*DOMAINS, "mixed")]
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), layout="constrained")
        for ax, projection in zip(axes[0, :2], ("q_proj", "v_proj")):
            data = [row for row in weights if row["projection"] == projection]
            image = heatmap(ax, matrix(data, models, "model_a", "model_b", "weight_cosine"),
                            names, f"ΔW cosine · {projection}")
        axes[0, 2].axis("off")
        fig.colorbar(image, ax=axes[0, :2], shrink=.7, label="Cosine")
        for ax, dataset in zip(axes[1], DOMAINS):
            data = [row for row in hidden if row["dataset"] == dataset and row["split"] == "test"
                    and row["loop"] == "4"]
            image = heatmap(ax, matrix(data, models, "model_first", "model_second",
                                       "delta_frobenius_cosine"),
                            names, f"δh₄ cosine · {LABELS[dataset]}")
        fig.colorbar(image, ax=axes[1], shrink=.7, label="Cosine")
        fig.suptitle(f"Expanded training · {method}")
        fig.savefig(out / f"expanded-{method}-similarity.png", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True, layout="constrained")
        for ax, dataset in zip(axes, DOMAINS):
            for domain, model in zip((*DOMAINS, "mixed"), models):
                rows = sorted((r for r in trajectories if r["model"] == model and r["dataset"] == dataset
                               and r["split"] == "test"), key=lambda r: int(r["loop"]))
                x = [float(row["pc1_mean"]) for row in rows]
                y = [float(row["pc2_mean"]) for row in rows]
                ax.plot(x, y, "o-", color=COLORS[domain], label=LABELS[domain], markersize=4)
                for row, px, py in zip(rows, x, y):
                    ax.annotate(row["loop"], (px, py), xytext=(3, 5), textcoords="offset points",
                                color=COLORS[domain], fontsize=8)
            ax.set(title=LABELS[dataset], xlabel="PC1")
            ax.grid(alpha=.15)
        axes[0].set_ylabel("PC2")
        axes[-1].legend(frameon=False, fontsize=9)
        fig.suptitle(f"Mean held-out δh trajectories · expanded {method}")
        fig.savefig(out / f"expanded-{method}-pca.png", bbox_inches="tight")
        plt.close(fig)

    models = [f"expanded-{domain}-all" for domain in DOMAINS]
    if set(models).issubset(all_ids):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
        pairs = [(0, 1), (0, 2), (1, 2)]
        for ax, dataset in zip(axes, DOMAINS):
            for (i, j), color in zip(pairs, ("#0072B2", "#D55E00", "#009E73")):
                rows = [r for r in functional if r["dataset"] == dataset and
                        {r["model_a"], r["model_b"]} == {models[i], models[j]}]
                for projection, style in (("q_proj", "-"), ("v_proj", "--")):
                    selected = sorted((r for r in rows if r["projection"] == projection),
                                      key=lambda r: int(r["loop"]))
                    ax.plot([int(r["loop"]) for r in selected],
                            [float(r["frobenius_cosine"]) for r in selected], style,
                            marker="o", markersize=3, color=color,
                            label=f"{LABELS[DOMAINS[i]]} / {LABELS[DOMAINS[j]]} · {projection[:1]}")
            ax.set(title=LABELS[dataset], xlabel="Loop", xticks=[1, 2, 3, 4])
            ax.grid(alpha=.15)
        axes[0].set_ylabel("Mean layer cosine of ΔW x")
        axes[-1].legend(frameon=False, fontsize=7)
        fig.suptitle("Functional similarity on frozen inputs · expanded specialists")
        fig.savefig(out / "expanded-all-functional.png", bbox_inches="tight")
        plt.close(fig)

    if set(models).issubset(all_ids):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
        names = [LABELS[domain] for domain in DOMAINS]
        for ax, dataset in zip(axes, DOMAINS):
            data = [r for r in linear if r["train_dataset"] == dataset and r["test_dataset"] == dataset
                    and r["loop"] == "4"]
            values = {(r["source_model"], r["target_model"]): float(r["scalar_r2_energy_full"])
                      for r in data}
            arr = np.array([[values.get((a, b), np.nan) for b in models] for a in models])
            image = heatmap(ax, arr, names, LABELS[dataset], limits=(-1, 1))
            ax.set_xlabel("Target adapter")
        axes[0].set_ylabel("Source adapter")
        fig.colorbar(image, ax=axes, shrink=.7, label="Held-out explained energy")
        fig.suptitle("Scalar transfer · expanded specialists · loop 4")
        fig.savefig(out / "expanded-all-scalar-transfer.png", bbox_inches="tight")
        plt.close(fig)
    print("Geometry plots:", len(list(out.glob("*.png"))), flush=True)


if __name__ == "__main__":
    main()
