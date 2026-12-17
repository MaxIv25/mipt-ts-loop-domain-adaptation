"""Capture aligned answer-position states and base inputs for adapter geometry."""
import argparse
import gc
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from evaluate import batches
from expanded_data import load_mmlu
from router_modules import RoutedOuro
from router_study import domain_experts, restore_parameters
from run_mask_study import DOMAINS, load_adapter, load_config, model_from
from train_data import prepare_training, question_key
from train_lora import attach, write_json

FACTOR = re.compile(r"model\.layers\.\d+\.self_attn\.(q_proj|v_proj)\.(down|up)$")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def catalog(pilot, study, routers):
    entries = []
    missing = []

    def add(id_, family, path, kind, method, variant, expert_index=None, **extra):
        if not path.is_file():
            missing.append(id_)
            return
        entries.append(dict(id=id_, family=family, checkpoint=str(path.resolve()),
                            kind=kind, method=method, variant=variant,
                            expert_index=expert_index, sha256=sha256(path), **extra))

    for domain in (*DOMAINS, "mixed"):
        id_ = f"pilot-{domain}-original" if domain == "mixed" else f"pilot-{domain}-all"
        add(id_, "lora", pilot / domain / "epoch-3.pt", "pilot", "all", domain)
    for kind in ("pilot", "expanded"):
        for variant in (*DOMAINS, "mixed"):
            for mode in ("all", "dropout", "pair"):
                if kind == "pilot" and variant in DOMAINS and mode == "all":
                    continue
                id_ = f"{kind}-{variant}-{mode}"
                root = study / "training" / id_
                done_file = root / "complete.json"
                if not done_file.exists():
                    missing.append(id_)
                    continue
                done = read_json(done_file)
                add(id_, "lora", root / done["final"], kind, mode, variant,
                    input_tokens=done["stats"]["tokens"], labels=done["stats"]["labels"],
                    training_revision=done["revision"])
        for mode in ("frozen", "joint"):
            id_ = f"{kind}-{mode}"
            root = routers / id_
            if not (root / "complete.json").is_file():
                missing.append(id_)
                continue
            config = read_json(root / "config.json")
            target = config["targets"][-1]
            checkpoint = root / f"step-{target['step']:04d}.safetensors"
            add(id_, "router", checkpoint, kind, mode, "mixed",
                input_tokens=target["tokens"], labels=target["labels"],
                training_revision=config["revision"], experts=config["experts"])
            if mode == "joint":
                for index, domain in enumerate(DOMAINS):
                    add(f"{id_}-{domain}", "router-expert", checkpoint, kind, mode,
                        domain, expert_index=index, input_tokens=target["tokens"],
                        labels=target["labels"], training_revision=config["revision"])
    return entries, missing


def load_weights(entry):
    """Return the individual expert's q/v LoRA factors in attach() order."""
    path = Path(entry["checkpoint"])
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=True)["adapter"]
    else:
        state = load_file(str(path), device="cpu")
    factors = {name: value for name, value in state.items() if FACTOR.fullmatch(name)}
    index = entry.get("expert_index")
    if index is not None:
        factors = {name: value[index].contiguous() for name, value in factors.items()}
    if len(factors) != 96 or any(value.ndim != 2 for value in factors.values()):
        raise ValueError(f"Unexpected individual expert factors: {entry['id']}")
    return factors


def select_probes(cfg, base, encode, count):
    _, dev, tests, _ = prepare_training(cfg, base, encode)
    mmlu = load_mmlu(encode)
    probes = []
    items = []
    seen = set()
    sources = [("dev", dev), ("test", tests), ("test", mmlu)]
    for split, datasets in sources:
        for dataset, rows in datasets.items():
            domain = {"mmlu_med": "medqa", "mmlu_math": "aqua"}.get(dataset, dataset)
            rows = list(rows)
            random.Random(cfg["seed"] + len(probes)).shuffle(rows)
            selected = 0
            for index, question, tokens in rows:
                key = question_key(question)
                if key in seen or len(tokens) > cfg["max_train_tokens"]:
                    continue
                seen.add(key)
                probes.append(dict(dataset=dataset, domain=domain, split=split,
                                   item=index, tokens=len(tokens), choices=len(question.options),
                                   gold=question.gold))
                items.append((len(items), question, tokens))
                selected += 1
                if selected == count:
                    break
            if selected != count:
                raise ValueError(f"Not enough unique probes: {dataset}/{split}")
    return probes, items


def save_tensor(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def capture(model, items, batch_size, token_budget, base_inputs=None, controller=None):
    width = model.config.hidden_size
    states = torch.empty((len(items), 4, width), dtype=torch.float32)
    routes = torch.empty(len(items), dtype=torch.int64) if controller else None
    handles = []
    current = {}
    calls = set()

    def hook(layer):
        def record(module, args, kwargs):
            loop = kwargs["current_ut"]
            point = (loop, layer)
            if point in calls:
                raise ValueError("Duplicate attention hook")
            calls.add(point)
            source = kwargs["hidden_states"]
            current["inputs"][:, loop, layer] = source[current["row"], current["last"]]
        return record

    if base_inputs is not None:
        for layer, module in enumerate(model.model.layers):
            handles.append(module.self_attn.register_forward_pre_hook(hook(layer), with_kwargs=True))
    try:
        for batch in batches(items, batch_size, token_budget):
            rows = torch.tensor([item[0] for item in batch])
            lengths = torch.tensor([len(item[2]) for item in batch], device="cuda")
            size = max(len(item[2]) for item in batch)
            ids = torch.tensor([item[2] + [0] * (size-len(item[2])) for item in batch], device="cuda")
            row = torch.arange(len(batch), device="cuda")
            last = lengths - 1
            mask = (torch.arange(size, device="cuda")[None, :] < lengths[:, None]).long()
            if base_inputs is not None:
                calls.clear()
                current.update(row=row, last=last, inputs=torch.empty(
                    (len(batch), 4, 24, width), device="cuda", dtype=torch.bfloat16))
            _, hidden, _ = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            if len(hidden) != 4:
                raise ValueError("Expected exactly four recurrent states")
            output = torch.stack([h[row, last] for h in hidden], dim=1).float().cpu()
            if not torch.isfinite(output).all():
                raise ValueError("Non-finite captured states")
            states[rows] = output
            if base_inputs is not None:
                if len(calls) != 96:
                    raise ValueError(f"Expected 96 attention calls, observed {len(calls)}")
                base_inputs[rows] = current.pop("inputs").cpu()
            if controller:
                routes[rows] = controller.last_selected.cpu()
    finally:
        for handle in handles:
            handle.remove()
    return states, routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study"))
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--pilot", type=Path, default=Path("runs/lora-pilot"))
    parser.add_argument("--study", type=Path, default=Path("runs/mask-study"))
    parser.add_argument("--routers", type=Path, default=Path("runs/router-study"))
    parser.add_argument("--probes", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--token-budget", type=int, default=8192)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.50)
    cfg, base, model_dir, encode = load_config(args.snapshot)
    entries, missing = catalog(args.pilot, args.study, args.routers)
    probes, items = select_probes(cfg, base, encode, args.probes)
    if not entries:
        raise ValueError("No completed model checkpoints")
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "hidden").mkdir(exist_ok=True)
    manifest = dict(models=entries, missing=missing, probes=probes, seed=cfg["seed"],
                    rank=cfg["rank"], scale=cfg["alpha"]/cfg["rank"], base_snapshot=str(model_dir),
                    revision=args.revision,
                    code_sha256={name: sha256(Path(name)) for name in ("geometry_capture.py", "geometry_weights.py", "geometry_hidden.py", "geometry_plots.py", "queue_geometry_study.py")},
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    batch_size=args.batch_size, token_budget=args.token_budget,
                    baseline_sha256=sha256(Path("baseline.json")), expanded_data_sha256=sha256(Path("expanded_data.json")),
                    config_sha256=sha256(Path("lora.json")))
    manifest_path = args.root / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Study manifest changed; use a distinct output directory")
    write_json(manifest_path, manifest)
    print(f"CAPTURE probes={len(probes)} models={len(entries)} missing={missing}", flush=True)
    model = model_from(model_dir)
    if (args.root/"base_hidden.pt").exists() and (args.root/"base_inputs.pt").exists():
        base_h = torch.load(args.root/"base_hidden.pt", weights_only=True)["h"]
    else:
        base_x = torch.empty((len(items), 4, 24, model.config.hidden_size), dtype=torch.bfloat16)
        base_h, _ = capture(model, items, args.batch_size, args.token_budget, base_inputs=base_x)
        save_tensor(args.root/"base_inputs.pt", {"x": base_x})
        save_tensor(args.root/"base_hidden.pt", {"h": base_h})
        del base_x
        print("BASE COMPLETE", flush=True)
    params = attach(model, cfg)
    model.eval()
    for entry in entries:
        output = args.root / "hidden" / f"{entry['id']}.pt"
        if entry["family"] == "router" or output.exists():
            continue
        load_adapter(params, load_weights(entry))
        h, _ = capture(model, items, args.batch_size, args.token_budget)
        delta = h - base_h
        if not bool(delta.abs().max() > 0):
            raise ValueError(f"No adapter effect: {entry['id']}")
        save_tensor(output, {"delta": delta})
        print("CAPTURED", entry["id"], flush=True)
    del params, model
    gc.collect()
    torch.cuda.empty_cache()
    for entry in entries:
        output = args.root / "hidden" / f"{entry['id']}.pt"
        if entry["family"] != "router" or output.exists():
            continue
        model = model_from(model_dir)
        controller = RoutedOuro(model, cfg, DOMAINS)
        if entry["method"] == "frozen":
            experts = domain_experts(controller, args.study, entry["kind"])
            if experts != entry["experts"]:
                raise ValueError("Frozen expert checkpoint changed")
        restore_parameters(model, load_file(entry["checkpoint"], device="cpu"))
        controller.set_mask("1111", "1"*24)
        model.eval()
        h, routes = capture(model, items, args.batch_size, args.token_budget, controller=controller)
        save_tensor(output, {"delta": h-base_h, "routes": routes})
        print("CAPTURED", entry["id"], flush=True)
        del controller, model
        gc.collect()
        torch.cuda.empty_cache()
    print("CAPTURE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
