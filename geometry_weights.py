"""Compare learned LoRA matrices and their actions on frozen Ouro inputs.

All matrix products and decompositions use FP32. For W = scale * B A, the
Frobenius products and leading subspaces can be recovered from the factors
without materializing the full projection matrices. Functional similarity
uses the same base-model input x for every adapter and the last prompt token.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import torch


WEIGHT_FIELDS = [
    "norm_a", "norm_b", "weight_cosine", "input_subspace_overlap",
    "output_subspace_overlap", "input_mean_angle_deg", "output_mean_angle_deg",
]
FUNCTIONAL_FIELDS = ["mean_norm_a", "mean_norm_b", "mean_example_cosine",
                     "frobenius_cosine", "linear_cka"]
SPECTRUM_FIELDS = ["frobenius_norm", "effective_rank", "stable_rank",
                   "leading_8_energy"]


def pair_cross(factors: torch.Tensor) -> torch.Tensor:
    """Return [adapter_i, adapter_j, rank_i, rank_j] products F_i^T F_j."""
    count, width, rank = factors.shape
    columns = factors.permute(1, 0, 2).reshape(width, count * rank)
    return (columns.T @ columns).reshape(count, rank, count, rank).permute(0, 2, 1, 3)


def divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Cosines of zero vectors and zero-variance CKA are undefined."""
    return torch.where(denominator > 0, numerator / denominator, float("nan"))


def weight_geometry(down: torch.Tensor, up: torch.Tensor, scale: float,
                    pairs: tuple[torch.Tensor, torch.Tensor]) -> tuple:
    cross_up = pair_cross(up)
    cross_down = pair_cross(down.transpose(1, 2))
    dots = (cross_up * cross_down).sum(dim=(-1, -2))
    norms = dots.diagonal().clamp_min(0).sqrt()
    cosine = divide(dots, norms[:, None] * norms[None, :]).clamp(-1, 1)

    # QR on the tall factors leaves only a rank-by-rank matrix to decompose.
    q_up, r_up = torch.linalg.qr(up, mode="reduced")
    q_down, r_down = torch.linalg.qr(down.transpose(1, 2), mode="reduced")
    left, sigma, right_t = torch.linalg.svd(r_up @ r_down.transpose(1, 2),
                                            full_matrices=False)
    sigma = sigma * scale
    k = min(8, sigma.shape[1])
    tolerance = sigma[:, 0] * max(up.shape[1], down.shape[2]) * torch.finfo(sigma.dtype).eps
    valid_subspace = sigma[:, k - 1] > tolerance
    valid_pair = valid_subspace[pairs[0]] & valid_subspace[pairs[1]]

    # Singular values of U_i^T U_j are cosines of the principal angles.
    # Below numerical rank k the chosen null-space directions are arbitrary.
    subspaces = (q_down @ right_t.transpose(1, 2)[..., :k],
                 q_up @ left[..., :k])
    overlaps = []
    angles = []
    for basis in subspaces:
        principal_cosines = torch.linalg.svdvals(pair_cross(basis)[pairs]).clamp(0, 1)
        overlaps.append(principal_cosines.square().mean(dim=-1).masked_fill(~valid_pair, float("nan")))
        angles.append(principal_cosines.acos().rad2deg().mean(dim=-1).masked_fill(~valid_pair, float("nan")))

    energy = sigma.square()
    weights = divide(sigma, sigma.sum(dim=-1, keepdim=True))
    entropy = -(weights * weights.clamp_min(1e-30).log()).sum(dim=-1)
    spectra = torch.stack((
        norms * scale, entropy.exp(), divide(energy.sum(dim=-1), energy[:, 0]),
        divide(energy[:, :k].sum(dim=-1), energy.sum(dim=-1)),
    ), dim=1)
    a, b = pairs
    metrics = torch.stack((norms[a] * scale, norms[b] * scale, cosine[pairs],
                           *overlaps, *angles), dim=1)
    return metrics, spectra, sigma, cross_up


def functional_geometry(inputs: torch.Tensor, down: torch.Tensor,
                        cross_up: torch.Tensor, scale: float,
                        pairs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Pairwise similarities of outputs y_i = scale * B_i A_i x.

    Use latent activations z_i = A_i x. Dot(y_i, y_j) can be computed from
    z_i, z_j and B_i^T B_j. CKA uses centered example-space Gram matrices.
    """
    latent = torch.einsum("nd,mrd->mnr", inputs, down)
    pair_products = torch.einsum("inr,ijrs->ijns", latent, cross_up)
    dots = (pair_products * latent[None, ...]).sum(dim=-1)
    squared_norms = dots.diagonal(dim1=0, dim2=1).T.clamp_min(0)
    norms = squared_norms.sqrt()
    a, b = pairs
    per_example = divide(dots[pairs], norms[a] * norms[b]).clamp(-1, 1)
    frobenius_cosine = divide(dots[pairs].sum(dim=-1),
                               (squared_norms[a].sum(dim=-1) *
                                squared_norms[b].sum(dim=-1)).sqrt()).clamp(-1, 1)

    centered = latent - latent.mean(dim=1, keepdim=True)
    index = torch.arange(len(latent), device=latent.device)
    grams = centered @ cross_up[index, index] @ centered.transpose(1, 2)
    flat = grams.flatten(1)
    gram_norms = torch.linalg.vector_norm(flat, dim=1)
    gram_products = flat @ flat.T
    cka = divide(gram_products[pairs], gram_norms[a] * gram_norms[b]).clamp(0, 1)

    mean_norm = norms.mean(dim=-1) * scale
    return torch.stack((mean_norm[a], mean_norm[b], per_example.nanmean(dim=-1),
                        frobenius_cosine, cka), dim=1)


def open_csv(path: Path, fields: list[str]):
    handle = (gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=1)
              if path.name.endswith(".gz.tmp") else path.open("w", newline=""))
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(fields)
    return handle, writer


def run(root: Path, device: str = "cuda") -> None:
    from geometry_capture import load_weights

    manifest = json.loads((root / "manifest.json").read_text())
    models = [entry for entry in manifest["models"] if entry["family"] in {"lora", "router-expert"}]
    ids = [entry["id"] for entry in models]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Expected unique standalone adapters and/or router experts")
    scale = float(manifest["scale"])
    if scale <= 0:
        raise ValueError("Expected a positive LoRA scale")
    weights = [load_weights(entry) for entry in models]
    probes = manifest["probes"]
    base_inputs = torch.load(root / "base_inputs.pt", map_location="cpu", weights_only=True)["x"]
    if base_inputs.shape[:3] != (len(probes), 4, 24):
        raise ValueError(f"Unexpected frozen input shape {base_inputs.shape}")
    test_datasets = sorted({p["dataset"] for p in probes if p["split"] == "test"})
    groups = {dataset: torch.tensor([i for i, p in enumerate(probes)
                                    if p["split"] == "test" and p["dataset"] == dataset])
              for dataset in test_datasets}
    if not groups or min(map(len, groups.values())) < 2:
        raise ValueError("Expected held-out probe groups with at least two questions")

    pair_indices = torch.triu_indices(len(ids), len(ids), device=device)
    pairs = tuple(pair_indices.unbind())
    pair_names = [(ids[a], ids[b]) for a, b in pair_indices.T.cpu().tolist()]
    weight_keys = ["layer", "projection", "model_a", "model_b"]
    functional_keys = ["dataset", "split", "n", "loop", "layer", "projection", "model_a", "model_b"]
    spectra_keys = ["layer", "projection", "model"]
    files = {
        "weights.csv.gz": weight_keys + WEIGHT_FIELDS,
        "weights-summary.csv": weight_keys[1:] + WEIGHT_FIELDS,
        "spectra.csv": spectra_keys + SPECTRUM_FIELDS + ["singular_values"],
        "spectra-summary.csv": spectra_keys[1:] + SPECTRUM_FIELDS,
        "functional.csv.gz": functional_keys + FUNCTIONAL_FIELDS,
        "functional-summary.csv": [key for key in functional_keys if key != "layer"] + FUNCTIONAL_FIELDS,
    }
    streams = {name: open_csv(root / (name + ".tmp"), fields) for name, fields in files.items()}
    writer = {name: stream[1] for name, stream in streams.items()}
    try:
        for projection in ("q_proj", "v_proj"):
            layer_weights, layer_spectra = [], []
            functional = {(dataset, loop): [] for dataset in groups for loop in range(4)}
            for layer in range(24):
                prefix = f"model.layers.{layer}.self_attn.{projection}"
                down = torch.stack([w[prefix + ".down"] for w in weights]).to(device, torch.float32)
                up = torch.stack([w[prefix + ".up"] for w in weights]).to(device, torch.float32)
                metrics, spectra, sigma, cross_up = weight_geometry(down, up, scale, pairs)
                metrics, spectra, sigma = (value.cpu() for value in (metrics, spectra, sigma))
                layer_weights.append(metrics)
                layer_spectra.append(spectra)
                writer["weights.csv.gz"].writerows(
                    (layer + 1, projection, *names, *values)
                    for names, values in zip(pair_names, metrics.tolist()))
                writer["spectra.csv"].writerows(
                    (layer + 1, projection, model, *values, json.dumps(singular_values))
                    for model, values, singular_values in zip(ids, spectra.tolist(), sigma.tolist()))

                for (dataset, loop), measurements in functional.items():
                    x = base_inputs[groups[dataset], loop, layer].to(device, torch.float32)
                    metrics = functional_geometry(x, down, cross_up, scale, pairs).cpu()
                    measurements.append(metrics)
                    writer["functional.csv.gz"].writerows(
                        (dataset, "test", len(groups[dataset]), loop + 1, layer + 1,
                         projection, *names, *values)
                        for names, values in zip(pair_names, metrics.tolist()))
                print(f"geometry {projection} layer {layer + 1}/24", flush=True)

            for name, labels, measurements in (
                ("weights-summary.csv", pair_names, layer_weights),
                ("spectra-summary.csv", [(model,) for model in ids], layer_spectra),
            ):
                means = torch.stack(measurements).nanmean(dim=0).tolist()
                writer[name].writerows((projection, *label, *values)
                                       for label, values in zip(labels, means))
            for (dataset, loop), measurements in functional.items():
                means = torch.stack(measurements).nanmean(dim=0).tolist()
                writer["functional-summary.csv"].writerows(
                    (dataset, "test", len(groups[dataset]), loop + 1, projection, *names, *values)
                    for names, values in zip(pair_names, means))
    finally:
        for handle, _ in streams.values():
            handle.close()
    for name in files:
        (root / (name + ".tmp")).replace(root / name)
    info = {
        "models": ids, "scale": scale, "test_counts": {k: len(v) for k, v in groups.items()},
        "principal_subspace_rank": min(8, down.shape[1]),
        "principal_subspace_undefined": "NaN if numerical rank is below the requested rank",
        "layer_and_loop_indices": "1-based; same learned weights across the four loops",
        "summaries": "unweighted means over 24 layers separately for q_proj and v_proj",
        "mean_example_cosine": "averaged over probes with nonzero updates",
        "functional_inputs": "aligned last-valid-token states of the frozen base model",
        "linear_cka": "Frobenius cosine of centered probe Gram matrices",
        "dtype": "float32, TF32 disabled",
        "artifacts": list(files),
    }
    info_path = root / "weights-complete.json"
    temporary = info_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(info, indent=2) + "\n")
    temporary.replace(info_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the geometry study")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        run(args.root)


if __name__ == "__main__":
    main()
