"""Compare cumulative LoRA perturbations at each Ouro recurrent exit.

The common PCA, scalar and ridge maps, and domain subspaces are fitted using
only dev questions. All pairwise heldout comparisons use aligned questions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

import torch


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def divide(numerator, denominator):
    return torch.where(denominator > 0, numerator / denominator, torch.nan)


def load_states(root, manifest, device):
    base = torch.load(root / "base_hidden.pt", map_location="cpu", weights_only=True)["h"]
    if base.ndim != 3 or base.shape[0] != len(manifest["probes"]):
        raise ValueError(f"Unexpected base state shape {list(base.shape)}")
    if not torch.isfinite(base).all():
        raise ValueError("Nonfinite base states")
    models = [model for model in manifest["models"] if (root / "hidden" / f"{model['id']}.pt").is_file()]
    if not models:
        raise ValueError("No captured LoRA perturbations")
    if len({model['id'] for model in models}) != len(models):
        raise ValueError("Duplicate model ids")
    delta = torch.empty((len(models), *base.shape), dtype=torch.float32, device=device)
    for i, model in enumerate(models):
        path = root / "hidden" / f"{model['id']}.pt"
        part = torch.load(path, map_location="cpu", weights_only=True)["delta"]
        if part.shape != base.shape or not torch.isfinite(part).all():
            raise ValueError(f"Invalid delta at {path}: {list(part.shape)}")
        delta[i].copy_(part)
    return [model["id"] for model in models], base.to(device=device, dtype=torch.float32), delta


def probe_groups(probes, device):
    groups = {}
    identities = set()
    for i, probe in enumerate(probes):
        key = (probe["dataset"], probe["split"])
        identity = (*key, probe["item"])
        if identity in identities:
            raise ValueError(f"Duplicate probe {identity}")
        identities.add(identity)
        groups.setdefault(key, []).append(i)
    return {key: torch.tensor(rows, device=device) for key, rows in groups.items()}


def fit_common_pca(delta, groups, dim):
    """Equal weights for every (model, dev dataset, loop) group."""
    train_sets = [indices for (_, split), indices in groups.items() if split == "dev"]
    if not train_sets:
        raise ValueError("No dev data for PCA")
    n_models, _, _, width = delta.shape
    mean = delta.new_zeros(width)
    covariance = delta.new_zeros(width, width)
    for values in delta:
        for idx in train_sets:
            rows = values.index_select(0, idx).reshape(-1, width)
            mean += rows.mean(0)
    mean /= n_models * len(train_sets)
    for values in delta:
        for idx in train_sets:
            rows = values.index_select(0, idx).reshape(-1, width) - mean
            covariance.addmm_(rows.T, rows, beta=1, alpha=1 / len(rows))
    covariance /= n_models * len(train_sets)
    eigenvalues, eigenvectors = torch.linalg.eigh((covariance + covariance.T) / 2)
    eigenvalues = eigenvalues.flip(0).clamp_min(0)
    components = eigenvectors.flip(1)[:, :dim].contiguous()
    ratio = divide(eigenvalues[:dim], eigenvalues.sum())
    return mean, components, eigenvalues[:dim], ratio


def pca_tables(root, ids, probes, groups, delta, mean, components, eigenvalues, ratio):
    """Per-question PC1/PC2 and aggregate recurrent trajectories."""
    write_csv(root / "hidden-pca-spectrum.csv", [
        {"component": i + 1, "eigenvalue": value, "explained_variance_ratio": frac}
        for i, (value, frac) in enumerate(zip(eigenvalues.tolist(), ratio.tolist()))
    ])
    centered = (delta @ components[:, :2]) - (mean @ components[:, :2])
    norms = delta.norm(dim=-1)
    coordinates = centered.cpu().tolist()
    norms_cpu = norms.cpu().tolist()
    path = root / "hidden-pca-probes.csv"
    columns = ["model", "dataset", "split", "item", "domain", "loop", "pc1", "pc2", "delta_norm"]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, model in enumerate(ids):
            for q, probe in enumerate(probes):
                for t, (pc1, pc2) in enumerate(coordinates[i][q]):
                    writer.writerow([model, probe['dataset'], probe['split'], probe['item'], probe['domain'],
                                     t+1, pc1, pc2, norms_cpu[i][q][t]])
    rows = []
    for (dataset, split), idx in groups.items():
        subset = centered.index_select(1, idx)
        avg, std = subset.mean(1).cpu().tolist(), subset.std(1, unbiased=False).cpu().tolist()
        avg_norm = norms.index_select(1, idx).mean(1).cpu().tolist()
        for i, model in enumerate(ids):
            for t in range(delta.shape[2]):
                rows.append({"model": model, "dataset": dataset, "split": split, "loop": t+1, "n": len(idx),
                             "pc1_mean": avg[i][t][0], "pc2_mean": avg[i][t][1],
                             "pc1_std": std[i][t][0], "pc2_std": std[i][t][1], "delta_norm_mean": avg_norm[i][t]})
    write_csv(root / "hidden-pca-trajectories.csv", rows)


def flat_gram(x):
    flat = x.reshape(len(x), -1)
    return flat @ flat.T


def row_cosine(x):
    norm = x.norm(dim=-1, keepdim=True)
    unit = x / norm.clamp_min(1e-20)
    valid = norm.squeeze(-1).gt(0).float()
    return divide(flat_gram(unit), valid @ valid.T)


def cka(x):
    centered = x - x.mean(dim=1, keepdim=True)
    gram = torch.bmm(centered, centered.transpose(1, 2))
    cross = flat_gram(gram)
    norms = cross.diag().clamp_min(0).sqrt()
    return divide(cross, norms[:, None] * norms[None, :])


def similarity_table(root, ids, groups, base, delta):
    rows = []
    for (dataset, split), idx in groups.items():
        for t in range(delta.shape[2]):
            perturbations = delta[:, :, t].index_select(1, idx)
            raw = perturbations + base[:, t].index_select(0, idx)[None]
            gram = flat_gram(perturbations)
            rms = gram.diag().clamp_min(0).sqrt()
            stats = {
                "delta_cosine": row_cosine(perturbations),
                "delta_frobenius_cosine": divide(gram, rms[:, None] * rms[None, :]),
                "delta_rms_ratio_second_to_first": divide(rms[None, :], rms[:, None]),
                "delta_cka": cka(perturbations), "hidden_cka": cka(raw),
                "hidden_cosine": row_cosine(raw),
            }
            stats = {name: array.cpu().tolist() for name, array in stats.items()}
            for i, first in enumerate(ids):
                for j, second in enumerate(ids):
                    rows.append({"model_first": first, "model_second": second, "dataset": dataset, "split": split,
                                 "loop": t+1, "n": len(idx), **{name: matrix[i][j] for name, matrix in stats.items()}})
    write_csv(root / "hidden-similarity.csv", rows)


def cross_moment(x, y):
    """X_i^T Y_j for every ordered pair of models i,j."""
    return torch.einsum("ink,jnl->ijkl", x, y)


def fit_ridge(x, y, penalty):
    covariance = torch.bmm(x.transpose(1, 2), x)
    k = covariance.shape[-1]
    regularizer = (penalty * covariance.diagonal(dim1=-1, dim2=-2).mean(-1)).clamp_min(1e-12)
    system = covariance + regularizer[:, None, None] * torch.eye(k, dtype=x.dtype, device=x.device)
    return torch.linalg.solve(system[:, None], cross_moment(x, y))


def ridge_error(w, covariance, cross, target_energy):
    predicted_energy = ((covariance[:, None] @ w) * w).sum((-2, -1))
    matched_energy = (w * cross).sum((-2, -1))
    return (predicted_energy - 2 * matched_energy + target_energy[None, :]).clamp_min(0)


def scalar_error(a, cross, energy):
    return (a.square() * energy[:, None] - 2 * a * cross + energy[None, :]).clamp_min(0)


def linear_table(root, ids, groups, delta, components, penalty, seed):
    """Fit through-origin maps and evaluate their relative squared prediction error.

    The 32-dimensional ridge maps operate on *uncentered* component scores to
    preserve the physically meaningful zero perturbation. R^2 energy is
    relative to predicting zero, and full-space scores also count all energy
    outside the retained PCA subspace as prediction error.
    """
    rows = []
    devices = delta.device
    for t in range(delta.shape[2]):
        values = delta[:, :, t]
        scores = values @ components
        # Cache sufficient statistics for heldout datasets, not predictions.
        test_stats = {}
        for (dataset, split), idx in groups.items():
            if split != "test":
                continue
            test = values.index_select(1, idx)
            z = scores.index_select(1, idx)
            gram = flat_gram(test)
            test_stats[dataset] = (len(idx), test.sum(1), gram, torch.bmm(z.transpose(1, 2), z),
                                   cross_moment(z, z), z.square().sum((-2, -1)))
        for (train_set, split), train_idx in groups.items():
            if split != "dev":
                continue
            train = values.index_select(1, train_idx)
            z = scores.index_select(1, train_idx)
            train_gram = flat_gram(train)
            scalar = divide(train_gram, train_gram.diag()[:, None])
            ridge = fit_ridge(z, z, penalty)
            generator = torch.Generator(device=devices).manual_seed(seed)
            permutation = torch.randperm(len(train_idx), generator=generator, device=devices)
            null = fit_ridge(z, z[:, permutation], penalty)
            target_mean = train.mean(1)
            mean_energy = target_mean.square().sum(-1)
            for test_set, (n, test_sum, gram, covariance, cross, projected_energy) in test_stats.items():
                full_energy = gram.diag()
                outside = (full_energy - projected_energy).clamp_min(0)
                error = ridge_error(ridge, covariance, cross, projected_energy)
                null_error = ridge_error(null, covariance, cross, projected_energy)
                mean_error = (full_energy - 2 * (target_mean * test_sum).sum(-1) + n * mean_energy).clamp_min(0)
                stats = {
                    "scalar_coefficient": scalar,
                    "scalar_r2_energy_full": 1 - divide(scalar_error(scalar, gram, full_energy), full_energy[None]),
                    "ridge_r2_energy_pca": 1 - divide(error, projected_energy[None]),
                    "ridge_r2_energy_full": 1 - divide(error + outside[None], full_energy[None]),
                    "shuffled_ridge_r2_energy_pca": 1 - divide(null_error, projected_energy[None]),
                    "shuffled_ridge_r2_energy_full": 1 - divide(null_error + outside[None], full_energy[None]),
                    "target_projected_energy_fraction": divide(projected_energy, full_energy)[None].expand(len(ids), -1),
                    "target_mean_baseline_r2_energy_full": (1 - divide(mean_error, full_energy))[None].expand(len(ids), -1),
                }
                stats = {name: array.cpu().tolist() for name, array in stats.items()}
                for i, first in enumerate(ids):
                    for j, second in enumerate(ids):
                        rows.append({"source_model": first, "target_model": second, "train_dataset": train_set,
                                     "test_dataset": test_set, "loop": t+1, "n_dev": len(train_idx), "n_test": n,
                                     **{name: matrix[i][j] for name, matrix in stats.items()}})
    write_csv(root / "hidden-linear-transfer.csv", rows)


def triplet_table(root, models, ids, groups, delta):
    """Can a specialist's full-space delta be predicted from the other two?"""
    families = {}
    for model in models:
        if model['id'] not in ids or model['family'] not in {"lora", "router-expert"}:
            continue
        if model['variant'] in {"medqa", "aqua", "arc"}:
            key = (model['kind'], model['family'], model['method'])
            families.setdefault(key, {})[model['variant']] = model['id']
    rows = []
    for (kind, family, method), experts in families.items():
        if len(experts) != 3:
            continue
        names = list(experts.values())
        states = delta[[ids.index(name) for name in names]]
        for t in range(delta.shape[2]):
            grams = {key: flat_gram(states[:, :, t].index_select(1, idx).double()) for key, idx in groups.items()}
            for target in range(3):
                sources = [i for i in range(3) if i != target]
                for (train_set, split), gram in grams.items():
                    if split != "dev":
                        continue
                    cov = gram[sources][:, sources]
                    cross = gram[sources, target]
                    coeff = torch.linalg.pinv(cov, hermitian=True, rtol=1e-8) @ cross
                    eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
                    rank = int((eigenvalues > eigenvalues.max() * 1e-8).sum())
                    for (test_set, split), test_gram in grams.items():
                        if split != "test":
                            continue
                        energy = test_gram[target, target]
                        error = (energy - 2 * coeff @ test_gram[sources, target]
                                 + coeff @ test_gram[sources][:, sources] @ coeff).clamp_min(0)
                        rows.append({"kind": kind, "family": family, "method": method, "loop": t+1,
                                     "source_model_a": names[sources[0]], "source_model_b": names[sources[1]],
                                     "target_model": names[target], "train_dataset": train_set,
                                     "test_dataset": test_set, "n_dev": len(groups[train_set, "dev"]),
                                     "n_test": len(groups[test_set, "test"]), "coefficient_a": float(coeff[0]),
                                     "coefficient_b": float(coeff[1]), "source_gram_rank": rank,
                                     "r2_energy_full": float(1 - divide(error, energy))})
    if rows:
        write_csv(root / "hidden-triplet-transfer.csv", rows)


def fit_subspace(dev, rank):
    mean = dev.mean(1)
    centered = dev - mean[:, None]
    gram = torch.bmm(centered, centered.transpose(1, 2))
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues[:, -rank:].flip(-1).clamp_min(0)
    eigenvectors = eigenvectors[:, :, -rank:].flip(-1)
    valid = eigenvalues > (eigenvalues[:, :1] * 1e-6).clamp_min(1e-20)
    basis = (centered.transpose(1, 2) @ eigenvectors) / eigenvalues.sqrt().clamp_min(1e-10)[:, None]
    basis = basis * valid[:, None]
    return mean, basis, valid.sum(-1)


def subspace_table(root, ids, groups, probes, delta, rank):
    rows = []
    dataset_domains = {}
    for probe in probes:
        dataset_domains.setdefault(probe["dataset"], probe["domain"])
    for t in range(delta.shape[2]):
        states = delta[:, :, t]
        fitted = {
            dataset: fit_subspace(states.index_select(1, idx), min(rank, len(idx)-1, states.shape[-1]))
            for (dataset, split), idx in groups.items() if split == "dev" and len(idx) >= 2
        }
        for source, (source_mean, source_basis, source_rank) in fitted.items():
            for (target, split), target_idx in groups.items():
                if split != "test":
                    continue
                target_reference = target if target in fitted else next(
                    (name for name in fitted if dataset_domains[name] == dataset_domains[target]), None
                )
                if target_reference is None:
                    continue
                target_mean, target_basis, target_rank = fitted[target_reference]
                # Fit centers on dev even for out-of-domain probes.
                target_states = states.index_select(1, target_idx) - target_mean[:, None]
                energy = target_states.square().sum((-2, -1))
                source_projection = (target_states @ source_basis).square().sum((-2, -1))
                target_projection = (target_states @ target_basis).square().sum((-2, -1))
                sv = torch.linalg.svdvals(source_basis.transpose(1, 2) @ target_basis).clamp(0, 1)
                mean_cosine = divide((source_mean * target_mean).sum(-1), source_mean.norm(dim=-1) * target_mean.norm(dim=-1))
                scores = {
                    "source_rank": source_rank, "target_reference_rank": target_rank,
                    "reference_max_principal_cosine": sv[:, 0],
                    "reference_mean_squared_principal_cosine": divide(sv.square().sum(-1), torch.minimum(source_rank, target_rank)),
                    "reference_mean_direction_cosine": mean_cosine,
                    "source_projection_energy_fraction": divide(source_projection, energy),
                    "own_projection_energy_fraction": divide(target_projection, energy),
                }
                scores = {name: values.cpu().tolist() for name, values in scores.items()}
                for i, model in enumerate(ids):
                    rows.append({"model": model, "source_dev_dataset": source, "target_test_dataset": target,
                                 "target_dev_reference": target_reference, "loop": t+1, "n_test": len(target_idx),
                                 **{name: values[i] for name, values in scores.items()}})
    write_csv(root / "hidden-domain-subspaces.csv", rows)


def run(root, device, dim, rank, penalty, seed):
    manifest = json.loads((root / "manifest.json").read_text())
    probes = manifest["probes"]
    ids, base, delta = load_states(root, manifest, device)
    groups = probe_groups(probes, device)
    dim = min(dim, delta.shape[-1])
    if dim < 2:
        raise ValueError("PCA requires at least two components")
    mean, components, eigenvalues, ratio = fit_common_pca(delta, groups, dim)
    torch.save({"mean": mean.cpu(), "components": components.cpu()}, root / "hidden-pca-basis.pt")
    pca_tables(root, ids, probes, groups, delta, mean, components, eigenvalues, ratio)
    similarity_table(root, ids, groups, base, delta)
    linear_table(root, ids, groups, delta, components, penalty, seed)
    triplet_table(root, manifest["models"], ids, groups, delta)
    subspace_table(root, ids, groups, probes, delta, rank)
    meta = {"model_ids": ids, "missing_model_ids": [m['id'] for m in manifest['models'] if m['id'] not in ids],
            "pca_fit": "equal weight per model, dev dataset, and loop; centered covariance",
            "linear_scores": "1 - SSE / target perturbation energy on heldout pairs; no intercept",
            "linear_ridge_penalty_scale": penalty, "linear_shuffled_seed": seed,
            "pca_dim": dim, "subspace_rank": rank, "device": str(device),
            "probe_counts": {f"{dataset}/{split}": len(idx) for (dataset, split), idx in groups.items()}}
    (root / "hidden-analysis.json").write_text(json.dumps(meta, indent=2) + "\n")


def self_test():
    """Tiny CPU fixture with known scalar and triplet relations."""
    generator = torch.Generator().manual_seed(2026)
    probes = [{"dataset": dataset, "domain": dataset, "split": split, "item": i}
              for dataset in ("medqa", "aqua", "arc") for split in ("dev", "test") for i in range(10)]
    models = [{"id": name, "family": "lora", "kind": "pilot", "method": "all", "variant": name}
              for name in ("medqa", "aqua", "arc")]
    models.append({"id": "scaled", "family": "router", "kind": "pilot", "method": "joint", "variant": "mixed"})
    shape = (len(probes), 2, 6)
    a, b = [torch.randn(shape, generator=generator) for _ in range(2)]
    delta = torch.stack([a, b, 2 * a - .5 * b, 2 * a])
    groups = probe_groups(probes, torch.device("cpu"))
    original = fit_common_pca(delta, groups, 3)
    altered = delta.clone()
    for (_, split), idx in groups.items():
        if split == "test":
            altered[:, idx] += 100
    for first, second in zip(original, fit_common_pca(altered, groups, 3)):
        torch.testing.assert_close(first, second)
    with tempfile.TemporaryDirectory(prefix="ouro-hidden-test-") as temp:
        root = Path(temp)
        (root / "hidden").mkdir()
        (root / "manifest.json").write_text(json.dumps({"models": models, "probes": probes}))
        torch.save({"h": torch.randn(shape, generator=generator)}, root / "base_hidden.pt")
        for model, states in zip(models, delta):
            torch.save({"delta": states}, root / "hidden" / f"{model['id']}.pt")
        run(root, torch.device("cpu"), 3, 2, .01, 2026)
        with (root / "hidden-linear-transfer.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        scalar = [r for r in rows if r["source_model"] == "medqa" and r["target_model"] == "scaled"]
        assert scalar and all(abs(float(r["scalar_coefficient"]) - 2) < 1e-5 for r in scalar)
        assert all(float(r["scalar_r2_energy_full"]) > .99999 for r in scalar)
        for row in rows:
            expected = float(row["ridge_r2_energy_pca"]) * float(row["target_projected_energy_fraction"])
            assert abs(float(row["ridge_r2_energy_full"]) - expected) < 1e-4
        with (root / "hidden-triplet-transfer.csv").open() as handle:
            triples = [r for r in csv.DictReader(handle) if r["target_model"] == "arc"]
        assert triples and all(float(r["r2_energy_full"]) > .99999 for r in triples)
        assert all(abs(float(r["coefficient_a"]) - 2) < 1e-5 for r in triples)
        assert all(abs(float(r["coefficient_b"]) + .5) < 1e-5 for r in triples)
    print("hidden-state geometry self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study"))
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--subspace-rank", type=int, default=8)
    parser.add_argument("--ridge-penalty", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.pca_dim < 2 or args.subspace_rank < 1 or args.ridge_penalty <= 0:
        parser.error("Use pca-dim >= 2, subspace-rank >= 1 and ridge-penalty > 0")
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for hidden-state geometry")
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run(args.root, torch.device("cuda"), args.pca_dim, args.subspace_rank, args.ridge_penalty, args.seed)


if __name__ == "__main__":
    main()
