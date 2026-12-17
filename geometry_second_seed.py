"""Capture seed 2027's expanded adapters against the aligned seed 2026 probes.

Only the newly trained adapters need an additional forward pass. All frozen
inputs, base states and seed 2026 captures are reused via symlinks. The
combined manifest is consumed by geometry_weights.py and geometry_hidden.py.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import torch

from geometry_capture import capture, load_weights, read_json, save_tensor, select_probes, sha256
from run_mask_study import DOMAINS, load_adapter, load_config, model_from
from train_lora import attach, write_json

SEEDS = (2026, 2027)
VARIANTS = (*DOMAINS, "mixed")
METHODS = ("all", "dropout", "pair")


def model_pairs(study, original_manifest):
    """Verify same training corpus, budgets and settings for each seed pair."""
    originals = {model["id"]: model for model in original_manifest["models"]}
    entries = []
    for variant in VARIANTS:
        for method in METHODS:
            name = f"expanded-{variant}-{method}"
            first_model = originals[name]
            first_path = Path(first_model["checkpoint"])
            first = read_json(first_path.parent / "complete.json")
            second_root = study / "training" / name
            second = read_json(second_root / "complete.json")
            second_path = second_root / second["final"]
            if (first["seed"], second["seed"]) != SEEDS:
                raise ValueError(f"Unexpected training seeds for {name}")
            for field in ("kind", "variant", "mode", "rank", "cfg_sha256",
                          "pool_sha256", "checkpoint_targets", "steps"):
                if first[field] != second[field]:
                    raise ValueError(f"Training configuration mismatch for {name}: {field}")
            for field in ("tokens", "labels", "domain_tokens", "domain_labels"):
                if first["stats"][field] != second["stats"][field]:
                    raise ValueError(f"Training exposure mismatch for {name}: {field}")
            if sha256(first_path) != first_model["sha256"]:
                raise ValueError(f"Original checkpoint changed: {name}")
            entries.extend([
                dict(first_model, seed=SEEDS[0]),
                dict(id=f"{name}-seed2027", family="lora",
                     checkpoint=str(second_path.resolve(strict=True)), kind="expanded-seed2027",
                     method=method, variant=variant, expert_index=None, seed=SEEDS[1],
                     sha256=sha256(second_path), training_revision=second["revision"],
                     input_tokens=second["stats"]["tokens"], labels=second["stats"]["labels"],
                     pool_sha256=second["pool_sha256"]),
            ])
    return entries


def link_file(target, source):
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Expected a file: {source}")
    if target.is_symlink():
        if target.resolve(strict=True) != source:
            raise ValueError(f"Unexpected link target: {target}")
    elif target.exists():
        raise ValueError(f"Refusing to replace existing file: {target}")
    else:
        target.symlink_to(source)


def prepare_manifest(args):
    original = read_json(args.original / "manifest.json")
    if original["seed"] != SEEDS[0]:
        raise ValueError("Expected original probe seed 2026")
    original_state = read_json(args.original / "queue-state.json")
    if (original_state["status"] not in {"complete", "complete_with_failures", "attention", "deadline"}
            or original_state["stages"].get("capture", {}).get("status") != "done"):
        raise ValueError("Original geometry capture is not complete or its queue is still active")
    cfg, base, model_dir, encode = load_config(args.snapshot)
    if cfg["seed"] != SEEDS[0]:
        raise ValueError("Use original seed for selecting the identical probes")
    if Path(original["base_snapshot"]).resolve() != model_dir.resolve():
        raise ValueError("Base model snapshot changed")
    for name, key in (("lora.json", "config_sha256"), ("expanded_data.json", "expanded_data_sha256"),
                      ("baseline.json", "baseline_sha256")):
        if sha256(Path(name)) != original[key]:
            raise ValueError(f"Original probe configuration changed: {name}")
    counts = Counter((p["dataset"], p["split"]) for p in original["probes"])
    if len(set(counts.values())) != 1:
        raise ValueError("Expected balanced original probes")
    probes, items = select_probes(cfg, base, encode, next(iter(counts.values())))
    if probes != original["probes"]:
        raise ValueError("Probe rows differ from original geometry study")
    models = model_pairs(args.study, original)
    for entry in models:
        if entry["seed"] == SEEDS[0] and not (args.original / "hidden" / f"{entry['id']}.pt").is_file():
            raise ValueError(f"Missing original state capture: {entry['id']}")

    manifest = {key: original[key] for key in (
        "probes", "rank", "scale", "base_snapshot", "batch_size", "token_budget",
        "baseline_sha256", "expanded_data_sha256", "config_sha256")}
    manifest.update(models=models, missing=[], seed=SEEDS[0], training_seeds=list(SEEDS),
                    revision=args.revision, original_revision=original["revision"],
                    original_manifest=str((args.original / "manifest.json").resolve()),
                    original_manifest_sha256=sha256(args.original / "manifest.json"),
                    probe_token_ids_sha256=hashlib.sha256(json.dumps(
                        [item[2] for item in items], separators=(",", ":")).encode()).hexdigest(),
                    base_artifacts={name: str((args.original / name).resolve(strict=True))
                                    for name in ("base_hidden.pt", "base_inputs.pt")},
                    code_sha256={name: sha256(Path(name)) for name in (
                        "geometry_second_seed.py", "geometry_capture.py", "geometry_weights.py",
                        "geometry_hidden.py")}, torch=torch.__version__, gpu=torch.cuda.get_device_name())
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "hidden").mkdir(exist_ok=True)
    manifest_path = args.root / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Combined geometry manifest changed; use a distinct output directory")
    for name in manifest["base_artifacts"]:
        link_file(args.root / name, args.original / name)
    for entry in models:
        if entry["seed"] == SEEDS[0]:
            name = f"{entry['id']}.pt"
            link_file(args.root / "hidden" / name, args.original / "hidden" / name)
    write_json(manifest_path, manifest)
    return manifest, items, cfg, model_dir


def capture_second_seed(args):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Use exactly one allocated GPU")
    torch.cuda.set_per_process_memory_fraction(0.50)
    manifest, items, cfg, model_dir = prepare_manifest(args)
    print(f"CAPTURE {len(items)} probes, {len(manifest['models'])} paired adapters", flush=True)
    base_h = torch.load(args.root / "base_hidden.pt", weights_only=True, map_location="cpu")["h"]
    model = model_from(model_dir)
    params = attach(model, cfg)
    model.eval()
    if base_h.shape != (len(items), 4, model.config.hidden_size):
        raise ValueError("Unexpected original base state shape")
    if not torch.isfinite(base_h).all():
        raise ValueError("Non-finite original states")
    for entry in manifest["models"]:
        if entry["seed"] != SEEDS[1]:
            continue
        output = args.root / "hidden" / f"{entry['id']}.pt"
        if output.exists():
            if output.is_symlink():
                raise ValueError(f"Unexpected link instead of new capture: {output}")
            delta = torch.load(output, weights_only=True, map_location="cpu")["delta"]
            if delta.shape != base_h.shape or not torch.isfinite(delta).all():
                raise ValueError(f"Invalid existing state capture: {entry['id']}")
            continue
        load_adapter(params, load_weights(entry))
        h, _ = capture(model, items, manifest["batch_size"], manifest["token_budget"])
        delta = h - base_h
        if not bool(delta.abs().max() > 0):
            raise ValueError(f"No adapter effect: {entry['id']}")
        save_tensor(output, {"delta": delta})
        print("CAPTURED", entry["id"], flush=True)
    print("CAPTURE COMPLETE", flush=True)


def summarize(root):
    """Export corresponding adapters' similarities and common PCA trajectories."""
    manifest = read_json(root / "manifest.json")
    models = {entry["id"]: entry for entry in manifest["models"]}
    tables = {
        "weights-summary.csv": ("model_a", "model_b"),
        "functional-summary.csv": ("model_a", "model_b"),
        "hidden-similarity.csv": ("model_first", "model_second"),
        "hidden-linear-transfer.csv": ("source_model", "target_model"),
    }
    for table, (left, right) in tables.items():
        with (root / table).open() as src, (root / f"cross-seed-{table}").open("w", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=["variant", "method", "seed_first", "seed_second", *reader.fieldnames])
            writer.writeheader()
            matched = 0
            for row in reader:
                a, b = models[row[left]], models[row[right]]
                if a["seed"] == b["seed"] or (a["variant"], a["method"]) != (b["variant"], b["method"]):
                    continue
                writer.writerow(dict(variant=a["variant"], method=a["method"],
                                     seed_first=a["seed"], seed_second=b["seed"], **row))
                matched += 1
            if not matched:
                raise ValueError(f"No matching cross-seed pairs in {table}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (root / "hidden-pca-trajectories.csv").open() as src:
        trajectories = list(csv.DictReader(src))
    labels = {"medqa": "Medicine", "aqua": "Math", "arc": "Science", "mixed": "Mixed",
              "mmlu_med": "MMLU Med", "mmlu_math": "MMLU Math"}
    colors = {"medqa": "#0072B2", "aqua": "#D55E00", "arc": "#009E73", "mixed": "#666666"}
    out = root / "figures"
    out.mkdir(exist_ok=True)
    for method in METHODS:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained")
        for ax, dataset in zip(axes, DOMAINS):
            for entry in models.values():
                if entry["method"] != method:
                    continue
                variant, seed = entry["variant"], entry["seed"]
                points = sorted((row for row in trajectories if row["model"] == entry["id"]
                                 and row["dataset"] == dataset and row["split"] == "test"),
                                key=lambda row: int(row["loop"]))
                if len(points) != 4:
                    raise ValueError(f"Expected four PCA exits for {entry['id']}")
                ax.plot([float(p["pc1_mean"]) for p in points], [float(p["pc2_mean"]) for p in points],
                        marker="o", markersize=3, color=colors[variant],
                        linestyle="-" if seed == SEEDS[0] else "--", label=f"{labels[variant]} · {seed}")
            ax.set(title=labels[dataset], xlabel="PC1")
            ax.grid(alpha=.15)
        axes[0].set_ylabel("PC2")
        axes[-1].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Shared dev PCA · held-out mean trajectories · {method}")
        fig.savefig(out / f"two-seeds-{method}-pca.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    with (root / "cross-seed-hidden-similarity.csv").open() as src:
        similarities = [r for r in csv.DictReader(src) if r["split"] == "test" and int(r["seed_first"]) == SEEDS[0]]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    for i, dataset in enumerate(DOMAINS):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            for variant in VARIANTS:
                rows = sorted((r for r in similarities if r["dataset"] == dataset and r["method"] == method
                               and r["variant"] == variant), key=lambda r: int(r["loop"]))
                ax.plot([int(r["loop"]) for r in rows], [float(r["delta_frobenius_cosine"]) for r in rows],
                        marker="o", markersize=3, label=labels[variant], color=colors[variant])
            if i == 0:
                ax.set_title(method)
            if j == 0:
                ax.set_ylabel(labels[dataset])
            if i == len(DOMAINS)-1:
                ax.set_xlabel("Loop")
            ax.set_xticks([1, 2, 3, 4])
            ax.set_ylim(-1, 1)
            ax.grid(alpha=.15)
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.suptitle("Same configuration across training seeds · held-out perturbation cosine")
    fig.savefig(out / "two-seeds-hidden-cosine.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Two-seed geometry summaries complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study-two-seeds"))
    parser.add_argument("--study", type=Path, default=Path("runs/mask-study-seed2027"))
    parser.add_argument("--original", type=Path, default=Path("runs/geometry-study"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.root)
    else:
        if not args.snapshot or not args.revision:
            parser.error("Capture requires --snapshot and --revision")
        capture_second_seed(args)


if __name__ == "__main__":
    main()
