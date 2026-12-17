"""Measure held-out answer-token loss for the saved LoRA epochs."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from evaluate import batches, snapshot
from mcq import LETTERS, label_ids, normalize, prompt
from train_data import rows
from train_lora import attach, write_json


@torch.inference_mode()
def evaluate_dev(model, items, baseline):
    letter_ids = torch.tensor(baseline["letter_ids"], device="cuda")
    total_loss, correct = 0.0, 0
    for batch in batches(items, baseline["max_batch_size"], baseline["max_padded_tokens"]):
        width = max(len(ids) for _, _, ids in batch)
        tokens = torch.tensor([t + [0] * (width-len(t)) for _, _, t in batch], device="cuda")
        lengths = torch.tensor([len(t) for _, _, t in batch], device="cuda")
        mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
        _, states, _ = model.model(input_ids=tokens, attention_mask=mask, use_cache=False)
        if len(states) != 4:
            raise ValueError("Expected four shared-weight passes")
        logits = model.lm_head(states[-1][torch.arange(len(batch), device="cuda"), lengths-1]).float()
        gold = torch.tensor([LETTERS.index(q.gold) for _, q, _ in batch], device="cuda")
        total_loss += F.cross_entropy(logits, letter_ids[gold], reduction="sum").item()
        candidates = logits[:, letter_ids]
        k = torch.tensor([len(q.options) for _, q, _ in batch], device="cuda")
        candidates = candidates.masked_fill(torch.arange(5, device="cuda")[None, :] >= k[:, None], -torch.inf)
        correct += (candidates.argmax(dim=1) == gold).sum().item()
    return dict(n=len(items), correct=correct, accuracy=correct/len(items), loss=total_loss/len(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("Allocate exactly one GPU")
    torch.set_num_threads(1)
    cfg = json.loads(Path("lora.json").read_text())
    base = json.loads(Path("baseline.json").read_text())
    model_dir = snapshot(base, args.snapshot)
    tokenizer = Tokenizer.from_file(str(model_dir/"tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if label_ids(encode) != base["letter_ids"]:
        raise ValueError("Unexpected label token IDs")
    dev = {}
    for domain in cfg["domains"]:
        recs = rows(domain, "validation", cfg["data"][domain]["validation"], base["datasets"][domain])
        dev[domain] = [(i,q,encode(prompt(q))) for i,r in enumerate(recs) for q in [normalize(domain,r)]]
    torch.manual_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()
    start = time.monotonic()
    result = {
        "protocol": "Full-vocabulary cross-entropy of the one gold answer token at exit 4. "
                    "Accuracy restricted to valid answer tokens. Fixed validation sets.",
        "training_revision": json.loads((args.study/"mixed"/"metrics.json").read_text())["code_revision"],
        "evaluation_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(Path("lora.json").read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(Path("baseline.json").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "base": {},
        "variants": {},
    }
    for domain, items in dev.items():
        result["base"][domain] = evaluate_dev(model, items, base)
        print("base", domain, result["base"][domain], flush=True)
    params = attach(model, cfg)
    model.eval()
    for variant in cfg["variants"]:
        domains = cfg["domains"] if variant == "mixed" else [variant]
        history = json.loads((args.study/variant/"history.json").read_text())
        result["variants"][variant] = []
        for epoch in range(1, cfg["epochs"]+1):
            path = args.study/variant/f"epoch-{epoch}.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if ckpt["epoch"] != epoch or set(ckpt["adapter"]) != set(params):
                raise ValueError(f"Checkpoint mismatch: {path}")
            with torch.no_grad():
                for name, param in params.items():
                    param.copy_(ckpt["adapter"][name])
            del ckpt
            metrics = {}
            for domain in domains:
                metrics[domain] = evaluate_dev(model, dev[domain], base)
                expected = history[epoch-1]["dev"][domain]["correct"][-1]
                if metrics[domain]["correct"] != expected:
                    raise ValueError(f"Validation accuracy mismatch: {variant} {epoch} {domain}")
                print(variant, epoch, domain, metrics[domain], flush=True)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            result["variants"][variant].append(dict(epoch=epoch, checkpoint_sha256=digest, dev=metrics))
            write_json(args.out, result)
    result["elapsed_seconds"] = round(time.monotonic()-start,2)
    write_json(args.out, result)
    print("COMPLETE", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
