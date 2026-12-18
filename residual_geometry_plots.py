"""Plot held-out residual hidden-state geometry from the study's CSV tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


METHODS = ("all", "dropout", "pair")
METHOD_LABELS = {"all": "Standard", "dropout": "Loop Dropout", "pair": "Fixed Pair"}
DOMAINS = ("medqa", "aqua", "arc")
VARIANTS = (*DOMAINS, "mixed")
DOMAIN_LABELS = {"medqa": "MedQA", "aqua": "AQuA / math", "arc": "ARC / science", "mixed": "Mixed"}
COLORS = {"medqa": "#0072B2", "aqua": "#D55E00", "arc": "#009E73", "mixed": "#666666"}
MARKERS = {"2026": "o", "2027": "^"}
CLOUD_DECOMPOSITIONS = ("raw", "pooled_center", "own_center", "query_subtract", "query_project", "common_pca32")
DECOMPOSITIONS = (*CLOUD_DECOMPOSITIONS, "random32")
DECOMP_LABELS = {
    "raw": "Raw",
    "pooled_center": "Shared mean removed",
    "own_center": "Own mean removed",
    "query_subtract": "Shared query vector removed",
    "query_project": "Shared query direction removed",
    "common_pca32": "Shared PCA-32 removed",
    "random32": "Random rank-32 removed",
}
DECOMP_COLORS = {
    "raw": "#222222",
    "pooled_center": "#0072B2",
    "own_center": "#CC79A7",
    "query_subtract": "#D55E00",
    "query_project": "#009E73",
    "common_pca32": "#E69F00",
    "random32": "#999999",
}
LOOPS = (1, 2, 3, 4)
PAIR_GROUPS = (
    ("different_domain", "Different domain, same seed"),
    ("same_domain", "Same domain, different seed"),
)
PointKey = tuple[str, str, str, int, str, str]


def read_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open(newline="") as source:
        yield from csv.DictReader(source)


def read_points(path: Path) -> dict[PointKey, list[tuple[float, float]]]:
    points: dict[PointKey, list[tuple[float, float]]] = defaultdict(list)
    for row in read_rows(path):
        if row["split"] != "test" or row["dataset"] not in DOMAINS:
            continue
        key = (
            row["method"], row["decomposition"], row["dataset"],
            int(row["loop"]), row["variant"], str(row["seed"]),
        )
        points[key].append((float(row["pc1"]), float(row["pc2"])))
    return points


def plot_clouds(
    points: dict[PointKey, list[tuple[float, float]]], method: str,
    decomposition: str, out: Path,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.2), sharex="col", sharey="col")
    for row_idx, dataset in enumerate(DOMAINS):
        for col_idx, loop in enumerate(LOOPS):
            ax = axes[row_idx, col_idx]
            for variant in VARIANTS:
                for seed, marker in MARKERS.items():
                    key = (method, decomposition, dataset, loop, variant, seed)
                    values = points.get(key)
                    if not values:
                        continue
                    xy = np.asarray(values, dtype=float)
                    ax.scatter(
                        xy[:, 0], xy[:, 1], c=COLORS[variant], marker=marker,
                        s=8, alpha=0.22, edgecolors="none", rasterized=True,
                    )
                    center = xy.mean(axis=0)
                    ax.scatter(
                        center[0], center[1], c=COLORS[variant], marker=marker,
                        s=45, edgecolors="white", linewidths=0.8, zorder=3,
                    )
            ax.axhline(0, linewidth=0.45, color="#AAAAAA", zorder=0)
            ax.axvline(0, linewidth=0.45, color="#AAAAAA", zorder=0)
            ax.grid(alpha=0.12, linewidth=0.5)
            if row_idx == 0:
                ax.set_title(f"Loop {loop}")
            if col_idx == 0:
                ax.set_ylabel(f"{DOMAIN_LABELS[dataset]} input\nPC2")
            if row_idx == len(DOMAINS) - 1:
                ax.set_xlabel("PC1")
    domain_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[v],
               markeredgecolor=COLORS[v], markersize=6, label=DOMAIN_LABELS[v])
        for v in VARIANTS
    ]
    seed_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="#555555",
               markeredgecolor="#555555", markersize=6, label=f"Seed {seed}")
        for seed, marker in MARKERS.items()
    ]
    fig.legend(
        handles=domain_handles + seed_handles, loc="lower center", ncols=6,
        frameon=False, bbox_to_anchor=(0.5, 0.035), fontsize=10,
    )
    fig.suptitle(f"{METHOD_LABELS[method]} · {DECOMP_LABELS[decomposition]}", fontsize=15)
    fig.text(
        0.5, 0.925, "Held-out prompts · large markers are centroids · "
        "each loop has its own dev-fitted PCA basis",
        ha="center", fontsize=10, color="#555555",
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.115, top=0.885, wspace=0.18, hspace=0.20)
    fig.savefig(out / f"clouds-{method}-{decomposition}.png", dpi=145)
    plt.close(fig)


def pair_summaries(
    rows: Iterable[dict[str, str]],
) -> dict[tuple[str, str, str, int, str], float]:
    grouped: dict[tuple[str, str, str, int, str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("split", "test") != "test":
            continue
        left, right = row["variant_a"], row["variant_b"]
        left_seed, right_seed = row["seed_a"], row["seed_b"]
        if left not in DOMAINS or right not in DOMAINS:
            continue
        if left != right and left_seed == right_seed:
            group = "different_domain"
        elif left == right and left_seed != right_seed:
            group = "same_domain"
        else:
            continue
        for metric in ("cosine", "cka"):
            key = row["method"], row["decomposition"], group, int(row["loop"]), metric, row["dataset"]
            value = float(row[metric])
            if np.isfinite(value):
                grouped[key].append(value)

    across_datasets: dict[tuple[str, str, str, int, str], list[float]] = defaultdict(list)
    for key, values in grouped.items():
        across_datasets[key[:-1]].append(mean(values))
    return {key: mean(values) for key, values in across_datasets.items()}


def plot_pair_summaries(
    values: dict[tuple[str, str, str, int, str], float], metric: str, out: Path,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.5), sharex=True, sharey=True)
    for i, method in enumerate(METHODS):
        for j, (group, group_label) in enumerate(PAIR_GROUPS):
            ax = axes[i, j]
            for decomposition in DECOMPOSITIONS:
                y = [values.get((method, decomposition, group, loop, metric), np.nan) for loop in LOOPS]
                ax.plot(
                    LOOPS, y, color=DECOMP_COLORS[decomposition], marker="o",
                    markersize=3.5, linewidth=1.6, label=DECOMP_LABELS[decomposition],
                    linestyle="--" if group == "same_domain" and decomposition.startswith("query_") else "-",
                )
            if i == 0:
                ax.set_title(group_label)
            if j == 0:
                ax.set_ylabel(f"{METHOD_LABELS[method]}\n{metric.upper() if metric == 'cka' else 'Cosine'}")
            if i == len(METHODS) - 1:
                ax.set_xlabel("Loop")
            ax.grid(alpha=0.17)
            ax.set_xticks(LOOPS)
            if metric == "cosine":
                ax.axhline(0, linewidth=0.6, color="#888888")
                ax.set_ylim(-1.03, 1.03)
            else:
                ax.set_ylim(-0.03, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=3, fontsize=9,
        frameon=False, bbox_to_anchor=(0.5, 0.055),
    )
    fig.suptitle(f"Residual geometry across loops · {metric.upper() if metric == 'cka' else 'cosine similarity'}", fontsize=15)
    fig.text(
        0.5, 0.027, "Dashed query-reference curves compare opposite seeds that serve as each other's reference.",
        ha="center", fontsize=9, color="#555555",
    )
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.18, top=0.90, wspace=0.13, hspace=0.22)
    fig.savefig(out / f"residual-pair-{metric}.png", dpi=155)
    plt.close(fig)


def plot_energy(rows: Iterable[dict[str, str]], out: Path) -> None:
    by_dataset: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("split", "test") != "test" or row["variant"] not in DOMAINS:
            continue
        key = row["method"], row["decomposition"], int(row["loop"]), row["dataset"]
        value = float(row["retained_energy"])
        if np.isfinite(value):
            by_dataset[key].append(value)
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for key, values in by_dataset.items():
        grouped[key[:-1]].append(mean(values))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharex=True, sharey=True)
    for method, ax in zip(METHODS, axes):
        for decomposition in DECOMPOSITIONS:
            y = [
                100 * mean(grouped[method, decomposition, loop])
                if grouped.get((method, decomposition, loop)) else np.nan
                for loop in LOOPS
            ]
            ax.plot(
                LOOPS, y, marker="o", markersize=3.5,
                color=DECOMP_COLORS[decomposition], label=DECOMP_LABELS[decomposition],
                linewidth=1.6,
            )
        ax.set_title(METHOD_LABELS[method])
        ax.set_xticks(LOOPS)
        ax.set_xlabel("Loop")
        ax.grid(alpha=0.17)
    axes[0].set_ylabel("Retained squared energy (%)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, loc="lower center",
        ncols=3, fontsize=9, bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle("Energy left after removing shared components", fontsize=14)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.80, wspace=0.15)
    fig.savefig(out / "residual-retained-energy.png", dpi=155)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/residual-geometry"))
    root = parser.parse_args().root
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    points = read_points(root / "pca-points.csv")
    if not points:
        raise ValueError("No held-out points from the primary test datasets in pca-points.csv")
    for method in METHODS:
        for decomposition in CLOUD_DECOMPOSITIONS:
            if any(key[:2] == (method, decomposition) for key in points):
                plot_clouds(points, method, decomposition, out)
    similarities = pair_summaries(read_rows(root / "pair-metrics.csv"))
    if not similarities:
        raise ValueError("No matching specialist comparison in pair-metrics.csv")
    plot_pair_summaries(similarities, "cosine", out)
    plot_pair_summaries(similarities, "cka", out)
    plot_energy(read_rows(root / "energy.csv"), out)
    print(f"Residual geometry plots written to {out}", flush=True)


if __name__ == "__main__":
    main()
