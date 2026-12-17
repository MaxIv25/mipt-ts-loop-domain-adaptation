"""Train answer-token LoRA on four fixed Ouro passes, then score every exit."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from evaluate import batches, score_batch, snapshot, verify_rows
from mcq import EXITS, LETTERS, label_ids, summarize
from train_data import prepare_training


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.gate = 1.0
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        if isinstance(self.gate, (float, int)) and self.gate == 0:
            return base
        update = F.linear(F.linear(self.dropout(x), self.down.to(x.dtype)), self.up.to(x.dtype))
        gate = self.gate.to(x.dtype) if isinstance(self.gate, torch.Tensor) else self.gate
        return base + self.scale * update * gate


def attach(model, cfg):
    model.requires_grad_(False)
    for layer in model.model.layers:
        for target in cfg["targets"]:
            attention = layer.self_attn
            setattr(attention, target, LoRALinear(getattr(attention, target),
                                                cfg["rank"], cfg["alpha"], cfg["dropout"]))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(params) != 24 * len(cfg["targets"]) * 2:
        raise ValueError(f"Unexpected adapter tensors: {len(params)}")
    return params


def batch_loss(model, batch, letters):
    width = max(len(ids) for _, _, ids in batch)
    ids = torch.tensor([t + [0] * (width-len(t)) for _, _, t in batch], device="cuda")
    lengths = torch.tensor([len(t) for _, _, t in batch], device="cuda")
    mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
    _, states, _ = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
    if len(states) != 4:
        raise ValueError("Expected four loops")
    final = model.lm_head(states[-1][torch.arange(len(batch), device="cuda"), lengths-1])
    gold = letters[torch.tensor([LETTERS.index(q.gold) for _, q, _ in batch], device="cuda")]
    return F.cross_entropy(final.float(), gold, reduction="sum")


def score(model, data, base, output):
    model.eval()
    metrics = {}
    with torch.inference_mode(), output.open("x", newline="") as dst:
        writer = csv.DictWriter(dst, ["dataset", "item", "choices", "tokens", "gold", *EXITS],
                                lineterminator="\n")
        writer.writeheader()
        for domain, items in data.items():
            rows = []
            for i, batch in enumerate(batches(items, base["max_batch_size"], base["max_padded_tokens"])):
                rows.extend(score_batch(model, batch, torch.tensor(base["letter_ids"], device="cuda"), check=i == 0))
            verify_rows(rows, len(items))
            writer.writerows(dict(dataset=domain, **r) for r in sorted(rows, key=lambda r: r["item"]))
            metrics[domain] = summarize(rows)
            print("eval", domain, metrics[domain]["correct"], flush=True)
    return metrics


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_variant(args, cfg, base, model_dir, pools, dev, tests, study):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(cfg["seed"])
    output = study / args.variant
    output.mkdir(exist_ok=args.resume)
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()
    if model.config.total_ut_steps != 4 or model.config.num_hidden_layers != 24:
        raise ValueError("Unexpected Ouro configuration")
    domains = cfg["domains"] if args.variant == "mixed" else [args.variant]
    examples = [item for name in domains for item in pools[name]]
    letters = torch.tensor(base["letter_ids"], device="cuda")
    # A zero-initialized adapter must reproduce the base model's logits exactly.
    probe = [examples[0]]
    with torch.no_grad():
        before = batch_loss(model, probe, letters)
    params = attach(model, cfg)
    with torch.no_grad():
        after = batch_loss(model, probe, letters)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    print("trainable", sum(p.numel() for p in params.values()), "examples", len(examples), flush=True)
    optimizer = torch.optim.AdamW(params.values(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    first_epoch = 1
    history = []
    if args.resume:
        checkpoints = sorted(output.glob("epoch-*.pt"))
        if checkpoints:
            ckpt = torch.load(checkpoints[-1], map_location="cuda", weights_only=True)
            with torch.no_grad():
                for name, param in params.items():
                    param.copy_(ckpt["adapter"][name])
            optimizer.load_state_dict(ckpt["optimizer"])
            first_epoch = ckpt["epoch"] + 1
            history = ckpt["history"]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first_epoch, cfg["epochs"]+1):
        model.train()
        shuffled = examples.copy()
        random.Random(cfg["seed"]+epoch).shuffle(shuffled)
        loss_sum = 0.0
        seen = 0
        epoch_start = time.monotonic()
        total_steps = math.ceil(len(shuffled)/cfg["batch_size"])
        for step, offset in enumerate(range(0,len(shuffled),cfg["batch_size"]),1):
            group = shuffled[offset:offset+cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for batch in batches(group, cfg["microbatch"], cfg["max_padded_tokens"]):
                loss = batch_loss(model, batch, letters)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                (loss / len(group)).backward()
                group_loss += loss.detach().item()
            grad = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            if epoch == first_epoch and step == 1 and not args.resume and grad.item() == 0:
                raise ValueError("Zero adapter gradient")
            optimizer.step()
            loss_sum += group_loss
            seen += len(group)
            if step == 1 or step % 10 == 0 or step == total_steps:
                info = dict(epoch=epoch, step=step, steps=total_steps, examples=seen,
                            loss=loss_sum/seen, grad_norm=grad.item(),
                            seconds=round(time.monotonic()-epoch_start,2),
                            peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
                print(json.dumps(info), flush=True)
                with (output/"train.jsonl").open("a") as ledger:
                    ledger.write(json.dumps(info)+"\n")
        # Save every completed epoch including optimizer to support resumption.
        dev_result = score(model, {d:dev[d] for d in domains},base,output/f"dev-{epoch}.csv")
        history.append(dict(epoch=epoch, loss=loss_sum/seen, dev=dev_result))
        adapter = {name: p.detach().cpu().contiguous() for name,p in params.items()}
        ckpt_path = output/f"epoch-{epoch}.pt"
        ckpt_tmp = ckpt_path.with_suffix(".tmp")
        torch.save(dict(epoch=epoch,adapter=adapter,optimizer=optimizer.state_dict(),history=history),ckpt_tmp)
        ckpt_tmp.replace(ckpt_path)
        write_json(output/"history.json",history)
    save_file({name:p.detach().cpu().contiguous() for name,p in params.items()},
              str(output/"adapter.safetensors"))
    # Reload serialized weights before final evaluation.
    loaded = load_file(str(output/"adapter.safetensors"), device="cuda")
    with torch.no_grad():
        for name,param in params.items():
            if not torch.equal(loaded[name],param):
                raise ValueError("Serialized adapter differs")
    result = score(model, tests,base,output/"test.csv")
    write_json(output/"metrics.json",dict(variant=args.variant,domains=domains,train_examples=len(examples),
              epochs=cfg["epochs"],trainable_params=sum(p.numel() for p in params.values()),
              seeds=[cfg["seed"]],code_revision=args.revision,
              config_sha256=hashlib.sha256(Path("lora.json").read_bytes()).hexdigest(),
              baseline_sha256=hashlib.sha256(Path("baseline.json").read_bytes()).hexdigest(),
              environment=dict(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                               python=platform.python_version(),torch=torch.__version__,
                               transformers=version("transformers"),tokenizers=version("tokenizers")),
              peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
              elapsed_seconds=round(time.monotonic()-start,2),datasets=result))
    print("COMPLETE",args.variant,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--variant", choices=["medqa","aqua","arc","mixed"], required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path("lora.json").read_text())
    base = json.loads(Path("baseline.json").read_text())
    model_dir = snapshot(base,args.snapshot)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    if label_ids(encode) != base["letter_ids"]:
        raise ValueError("Unexpected letter tokens")
    torch.set_num_threads(1)
    pools,dev,tests,counts = prepare_training(cfg,base,encode)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/"selection.json"
    if manifest.exists() and json.loads(manifest.read_text()) != counts:
        raise ValueError("Training selection changed")
    write_json(manifest,counts)
    print("Selection", {k:{f:v for f,v in s.items() if f!="indices"} for k,s in counts.items()},flush=True)
    if not args.prepare_only:
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count()!=1:
            raise ValueError("Allocate exactly one GPU")
        run_variant(args,cfg,base,model_dir,pools,dev,tests,args.out)


if __name__ == "__main__":
    main()
