"""Ouro direct-letter evaluation. All paths are relative to the repo root."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from mcq import EXITS, LETTERS, label_ids, normalize, prompt, select, summarize


def check_file(path, expected):
    # The shared HF cache uses the LFS SHA-256 as the weight blob's name.
    if path.is_symlink() and path.resolve(strict=True).name == expected:
        return
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def prepare(name, spec, encode):
    ext = "jsonl" if name == "aqua" else "parquet"
    path = Path("data", f"{name}.{ext}")
    if not path.exists():
        import requests
        res = requests.get(spec["url"], timeout=60)
        res.raise_for_status()
        if hashlib.sha256(res.content).hexdigest() != spec["sha256"]:
            raise ValueError(f"Bad download for {name}")
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(res.content)
    check_file(path, spec["sha256"])
    if ext == "jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(path, use_threads=False).to_pylist()
    if len(rows) != spec["test_size"]:
        raise ValueError(f"Wrong size: {name}")
    items = []
    for i, row in enumerate(rows):
        q = normalize(name, row)
        items.append((i, q, encode(prompt(q))))
    return items


def batches(items, max_size, budget):
    batch = []
    for item in sorted(items, key=lambda x: len(x[2])):
        length = len(item[2])
        if length > budget:
            raise ValueError(f"Item {item[0]} exceeds token budget, no truncation")
        if batch and (len(batch) >= max_size or length * (len(batch) + 1) > budget):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def verify_rows(rows, n):
    if sorted(int(r["item"]) for r in rows) != list(range(n)):
        raise ValueError("Missing, extra or repeated item")
    for r in rows:
        k = int(r["choices"])
        if not 3 <= k <= 5 or any(len(r[c]) != 1 or r[c] not in LETTERS[:k]
                                  for c in ("gold", *EXITS)):
            raise ValueError("Invalid choice")


def snapshot(cfg, path):
    if path is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(cfg["model"], revision=cfg["revision"],
                                      allow_patterns=list(cfg["sha256"]), max_workers=1))
    for file, digest in cfg["sha256"].items():
        check_file(path / file, digest)
    return path


def score_batch(model, batch, letter_tokens, check):
    import torch
    width = max(len(ids) for _, _, ids in batch)
    ids = torch.tensor([t + [0] * (width - len(t)) for _, _, t in batch], device="cuda")
    lengths = torch.tensor([len(t) for _, _, t in batch], device="cuda")
    mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
    args = dict(input_ids=ids, attention_mask=mask, use_cache=False)
    _, states, _ = model.model(**args)
    if len(states) != 4:
        raise RuntimeError("Expected four post-norm states")
    indexes = torch.arange(len(batch), device="cuda")
    scores = torch.stack([model.lm_head(h[indexes, lengths - 1])[:, letter_tokens]
                          for h in states], dim=1).float()
    if check:
        # Same batch, same token position, official top-level readout. This
        # includes right-padded examples without projecting the entire prompt.
        positions = (lengths - 1).unique(sorted=True)
        reference = model(**args, labels=None, exit_at_step=3,
                          logits_to_keep=positions).logits
        each = torch.searchsorted(positions, lengths - 1)
        expected = reference[indexes, each][:, letter_tokens].float()
        torch.testing.assert_close(scores[:, 3], expected, atol=0.125, rtol=0)
        if any(select(a, len(q.options)) != select(b, len(q.options))
               for a, b, (_, q, _) in zip(scores[:, 3].tolist(), expected.tolist(), batch)):
            raise RuntimeError("Official fourth-exit prediction disagrees")
    for (i, q, ids), exits in zip(batch, scores.tolist()):
        k = len(q.options)
        yield dict(item=i, choices=k, tokens=len(ids), gold=q.gold,
                   **{e: select(s, k) for e, s in zip(EXITS, exits, strict=True)})


def run(cfg, model_dir, data, out, revision):
    import torch
    from transformers import AutoModelForCausalLM
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("Explicitly allocate exactly one GPU")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()
    if model.config.total_ut_steps != 4 or model.config.num_hidden_layers != 24:
        raise ValueError("Unexpected Ouro configuration")
    meta = dict(code_revision=revision, seed=cfg["seed"], gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, python=platform.python_version(),
                versions={p: version(p) for p in ("torch", "transformers", "tokenizers",
                           "pyarrow", "huggingface-hub", "safetensors", "requests")},
                dtype=str(model.dtype), attention=model.config._attn_implementation,
                config_sha256=hashlib.sha256(Path("baseline.json").read_bytes()).hexdigest())
    metrics = {}
    tokens = torch.tensor(cfg["letter_ids"], device="cuda")
    with torch.inference_mode(), (out / "predictions.csv").open("x", newline="") as dst:
        writer = csv.DictWriter(dst, ["dataset", "item", "choices", "tokens", "gold", *EXITS],
                                lineterminator="\n")
        writer.writeheader()
        for name, items in data.items():
            rows = []
            for i, batch in enumerate(batches(items, cfg["max_batch_size"], cfg["max_padded_tokens"])):
                rows.extend(score_batch(model, batch, tokens, check=i == 0))
                if i % 10 == 0:
                    print(name, len(rows), "/", len(items), flush=True)
            verify_rows(rows, cfg["datasets"][name]["test_size"])
            writer.writerows(dict(dataset=name, **r) for r in sorted(rows, key=lambda r: r["item"]))
            dst.flush()
            metrics[name] = summarize(rows)
            metrics[name]["prompt_tokens"] = sum(r["tokens"] for r in rows)
            print(name, metrics[name]["correct"], flush=True)
    meta.update(elapsed_seconds=round(time.monotonic() - start, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                official_exit4_check="first batch of each dataset passed")
    (out / "metrics.json").write_text(json.dumps(dict(run=meta, datasets=metrics), indent=2) + "\n")
    print("Complete", meta, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, help="existing local HF snapshot directory")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/base"))
    p.add_argument("--revision", help="source commit for an exported git archive")
    args = p.parse_args()
    cfg = json.loads(Path("baseline.json").read_text())
    model_dir = snapshot(cfg, args.snapshot)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if label_ids(encode) != cfg["letter_ids"]:
        raise ValueError("Unexpected token IDs for answer letters")
    data = {}
    for name, spec in cfg["datasets"].items():
        items = prepare(name, spec, encode)
        print(name, len(items), "max length", max(len(x[2]) for x in items), flush=True)
        data[name] = items
    if not args.prepare_only:
        rev = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        run(cfg, model_dir, data, args.out, rev)


if __name__ == "__main__":
    main()
