"""Separate common and residual LoRA state perturbations on aligned probes."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from geometry_hidden import cka, row_cosine

METHODS = ("all", "dropout", "pair")
VARIANTS = ("medqa", "aqua", "arc", "mixed")
SEEDS = (2026, 2027)
DECOMPOSITIONS = ("raw", "pooled_center", "own_center", "query_subtract",
                  "query_project", "common_pca32", "random32")


def csv_writer(path, fields):
    handle = path.open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    return handle, writer


def top_subspace(rows, rank, centered=False):
    """Leading right singular vectors via exact small Gram eigendecomposition."""
    if centered:
        rows = rows - rows.mean(0, keepdim=True)
    gram = rows @ rows.T
    eigenvalues, left = torch.linalg.eigh((gram + gram.T) / 2)
    eigenvalues = eigenvalues[-rank:].flip(0).clamp_min(1e-12)
    left = left[:, -rank:].flip(1)
    basis = rows.T @ (left / eigenvalues.sqrt()[None, :])
    return torch.linalg.qr(basis, mode="reduced").Q


def remove_subspace(x, basis):
    return x - (x @ basis) @ basis.T


def decompose(x, groups, specialists, seed_indices, dev_idx, method_index, loop):
    """x is [8 models, questions, hidden]; order is seed-major, then variant."""
    yield "raw", x
    pooled = torch.empty_like(x)
    own = torch.empty_like(x)
    for idx in groups.values():
        values = x[:, idx]
        common = values[specialists].mean(dim=(0, 1))
        pooled[:, idx] = values - common
        own[:, idx] = values - values.mean(dim=1, keepdim=True)
    yield "pooled_center", pooled
    yield "own_center", own
    del pooled, own

    # Each target seed is compared against a common per-question vector from
    # the opposite seed's three specialist models. Mixed is an independent probe.
    common = torch.empty_like(x)
    for seed in SEEDS:
        target = seed_indices[seed]
        opposite = seed_indices[SEEDS[1] if seed == SEEDS[0] else SEEDS[0]]
        reference = x[opposite[:3]].mean(dim=0)
        common[target] = reference
    yield "query_subtract", x - common
    coefficient = (x * common).sum(-1, keepdim=True) / common.square().sum(-1, keepdim=True).clamp_min(1e-12)
    yield "query_project", x - coefficient * common
    del common

    # Fit one uncentered shared subspace only on dev question means; use the
    # same projection on both seeds and every test corpus.
    reference_dev = x[specialists][:, dev_idx].mean(0)
    basis = top_subspace(reference_dev, 32)
    yield "common_pca32", remove_subspace(x, basis)
    generator = torch.Generator(device=x.device).manual_seed(2026 + 10 * method_index + loop)
    random_basis = torch.linalg.qr(torch.randn(x.shape[-1], 32, device=x.device,
                                               generator=generator), mode="reduced").Q
    yield "random32", remove_subspace(x, random_basis)


def pca_coordinates(x, dev_idx):
    """A shared 2D basis fit to all dev clouds, before projecting test rows."""
    rows = x[:, dev_idx].reshape(-1, x.shape[-1])
    mean = rows.mean(0)
    rows = rows - mean
    # Small oversampled randomized PCA is sufficient for plotting. The common
    # component itself above uses an exact eigendecomposition.
    _, singular, vectors = torch.pca_lowrank(rows, q=12, center=False, niter=5)
    coords = (x - mean) @ vectors[:, :2]
    ratio = singular[:2].square().sum() / rows.square().sum().clamp_min(1e-12)
    return coords.cpu(), float(ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/geometry-study-two-seeds"))
    parser.add_argument("--root", type=Path, default=Path("runs/residual-geometry"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Use the existing one-GPU allocation")
    torch.cuda.set_per_process_memory_fraction(0.4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2026)
    device = torch.device("cuda")
    manifest_path = args.source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    models = {(m["method"], m["seed"], m["variant"]): m for m in manifest["models"]}
    if len(models) != 24 or manifest["training_seeds"] != list(SEEDS):
        raise ValueError("Expected both seeds and all 24 expanded adapters")
    probes = manifest["probes"]
    physical_groups = defaultdict(list)
    for i, p in enumerate(probes):
        physical_groups[p["dataset"], p["split"]].append(i)
    groups = {key: torch.tensor(indices, device=device) for key, indices in physical_groups.items()}
    dev_idx = torch.tensor([i for i, p in enumerate(probes) if p["split"] == "dev"], device=device)
    if len(probes) != 1536 or len(dev_idx) != 576:
        raise ValueError("Unexpected probe split")
    args.root.mkdir(parents=True, exist_ok=True)
    fields = {
        "pair-metrics": ["method", "decomposition", "dataset", "loop", "seed_a", "variant_a",
                         "seed_b", "variant_b", "cosine", "cka", "mean_squared_distance"],
        "energy": ["method", "decomposition", "dataset", "loop", "seed", "variant",
                   "retained_energy", "mean_norm"],
        "pca-points": ["method", "decomposition", "model", "seed", "variant", "dataset",
                       "split", "item", "loop", "pc1", "pc2"],
        "pca-variance": ["method", "decomposition", "loop", "dev_explained_variance_2d"],
        "centroid-separation": ["method", "decomposition", "dataset", "loop", "seed",
                                "between_scatter", "within_scatter", "between_fraction"],
    }
    out = {key: csv_writer(args.root / (key + ".csv"), columns) for key, columns in fields.items()}
    writers = {key: writer for key, (_, writer) in out.items()}
    entries = [(seed, variant) for seed in SEEDS for variant in VARIANTS]
    specialists = torch.tensor([i for i, (_, v) in enumerate(entries) if v != "mixed"], device=device)
    seed_indices = {s: torch.tensor([i for i, (seed, _) in enumerate(entries) if seed == s],
                                    device=device) for s in SEEDS}
    try:
        for method_index, method in enumerate(METHODS):
            selected = [models[method, seed, variant] for seed, variant in entries]
            parts = []
            for model in selected:
                path = args.source / "hidden" / f"{model['id']}.pt"
                delta = torch.load(path, map_location="cpu", weights_only=True)["delta"]
                if delta.shape != (len(probes), 4, 2048) or not torch.isfinite(delta).all():
                    raise ValueError(f"Invalid delta: {path}")
                parts.append(delta.to(device, dtype=torch.float32))
            states = torch.stack(parts)
            del parts
            for loop in range(4):
                x = states[:, :, loop].contiguous()
                for name, z in decompose(x, groups, specialists, seed_indices, dev_idx, method_index, loop):
                    if not torch.isfinite(z).all():
                        raise ValueError(f"Invalid decomposition {method}/{loop}/{name}")
                    for (dataset, split), idx in groups.items():
                        if split != "test":
                            continue
                        values, original = z[:, idx], x[:, idx]
                        norms = values.norm(dim=-1)
                        energy = values.square().sum((1, 2)) / original.square().sum((1, 2)).clamp_min(1e-12)
                        cosine = row_cosine(values).cpu()
                        kernel = cka(values).cpu()
                        gram = values.flatten(1) @ values.flatten(1).T
                        distance = (gram.diag()[:, None] + gram.diag()[None, :] - 2 * gram).clamp_min(0) / len(idx)
                        distance = distance.cpu()
                        for i, (seed, variant) in enumerate(entries):
                            writers["energy"].writerow(dict(method=method, decomposition=name, dataset=dataset,
                                loop=loop+1, seed=seed, variant=variant, retained_energy=float(energy[i]),
                                mean_norm=float(norms[i].mean())))
                            for j, (other_seed, other_variant) in enumerate(entries):
                                writers["pair-metrics"].writerow(dict(method=method, decomposition=name,
                                    dataset=dataset, loop=loop+1, seed_a=seed, variant_a=variant,
                                    seed_b=other_seed, variant_b=other_variant, cosine=float(cosine[i,j]),
                                    cka=float(kernel[i,j]), mean_squared_distance=float(distance[i,j])))
                        for seed in SEEDS:
                            v = values[seed_indices[seed][:3]]
                            centers = v.mean(1, keepdim=True)
                            between = (centers-centers.mean(0, keepdim=True)).square().sum(-1).mean()
                            within = (v-centers).square().sum(-1).mean()
                            writers["centroid-separation"].writerow(dict(method=method,decomposition=name,
                                dataset=dataset,loop=loop+1,seed=seed,between_scatter=float(between),
                                within_scatter=float(within),between_fraction=float(between/(between+within).clamp_min(1e-12))))
                    if name != "random32":
                        coords, ratio = pca_coordinates(z, dev_idx)
                        writers["pca-variance"].writerow(dict(method=method, decomposition=name, loop=loop+1,
                                                              dev_explained_variance_2d=ratio))
                        points = coords.tolist()
                        for i, (seed, variant) in enumerate(entries):
                            writers["pca-points"].writerows(dict(method=method, decomposition=name,
                                model=selected[i]["id"], seed=seed, variant=variant, dataset=p["dataset"],
                                split=p["split"], item=p["item"], loop=loop+1, pc1=points[i][j][0],
                                pc2=points[i][j][1]) for j,p in enumerate(probes))
                print("RESIDUAL",method,loop+1,"complete",flush=True)
            del states
    finally:
        for handle, _ in out.values():
            handle.close()
    meta = dict(source_manifest=str(manifest_path.resolve()),
                source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                training_seeds=list(SEEDS), probe_counts={f"{k}/{s}":len(v) for (k,s),v in groups.items()},
                decompositions=list(DECOMPOSITIONS),
                note="pooled_center and own_center use split-specific corpus means descriptively; query_* uses independently trained opposite-seed expert mean at the same question; common_pca32 fits uncentered specialist mean on dev only; all cloud PCA axes fit on transformed dev per method, loop and decomposition; random32 is a rank-matched null",
                energy="sum squared residual / sum squared raw delta; pair cosine and CKA on aligned questions")
    (args.root/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("RESIDUAL GEOMETRY COMPLETE",flush=True)


if __name__ == "__main__":
    main()
