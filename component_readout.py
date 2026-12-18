"""Evaluate additive common/residual components at each frozen Ouro exit."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import torch

from component_readout_score import score_states
from evaluate import prepare
from expanded_data import load_mmlu
from geometry_capture import capture, load_weights, save_tensor, select_probes, sha256
from residual_geometry import top_subspace
from run_mask_study import load_adapter, load_config, model_from
from train_lora import attach, write_json

METHODS = ("all", "dropout", "pair")
VARIANTS = ("medqa", "aqua", "arc", "mixed")
SEEDS = (2026, 2027)
ENTRIES = [(s, v) for s in SEEDS for v in VARIANTS]
DOMAIN_OF = {"mmlu_med": "medqa", "mmlu_math": "aqua", **{x:x for x in VARIANTS[:3]}}
SPECS = (("pca32", "common"), ("pca32", "residual"),
         ("dev_mean", "common"), ("dev_mean", "residual"),
         ("query_mean", "common"), ("query_mean", "residual"),
         ("query_direction", "common"), ("query_direction", "residual"),
         ("pca32_norm", "common"), ("pca32_norm", "residual"),
         ("none", "full"))


def read(path):
    return json.loads(path.read_text())


def full_items(base, encode):
    datasets = {name: prepare(name, spec, encode) for name, spec in base["datasets"].items()}
    datasets.update(load_mmlu(encode))
    probes, items = [], []
    fingerprint = hashlib.sha256()
    for dataset, rows in datasets.items():
        for item, q, tokens in rows:
            probes.append(dict(dataset=dataset, domain=DOMAIN_OF[dataset], split="test",
                               item=item, choices=len(q.options), gold=q.gold, tokens=len(tokens)))
            fingerprint.update(json.dumps([dataset,item,q.gold,len(q.options),tokens],
                                          separators=(",", ":")).encode())
            items.append((len(items), q, tokens))
    return probes, items, fingerprint.hexdigest()


def compact_states(h):
    bf16 = h.to(torch.bfloat16)
    return bf16 if torch.equal(h, bf16.float()) else h


def load_capture(path, model, items):
    """Cache exact last-token post-norm hidden states on the compute host."""
    if not path.exists():
        h, _ = capture(model, items, 1024, 65536)
        save_tensor(path, {"h": compact_states(h)})
    h = torch.load(path, map_location="cpu", weights_only=True)["h"]
    if h.shape != (len(items), 4, model.config.hidden_size):
        raise ValueError(f"Unexpected capture shape: {path}")
    return h.to("cuda", dtype=torch.float32)


def fit_components(source, manifest, selected):
    """Same 32D shared basis as residual_geometry, fitted on balanced dev."""
    indices = [i for i,p in enumerate(manifest["probes"]) if p["split"] == "dev"]
    dev = [manifest["probes"][i] for i in indices]
    reference = []
    for item in selected:
        if item["variant"] == "mixed":
            continue
        raw = torch.load(source/"hidden"/f"{item['id']}.pt", map_location="cpu", weights_only=True)["delta"]
        reference.append(raw[indices].to("cuda"))
    common_dev = torch.stack(reference).mean(0)
    basis = torch.stack([top_subspace(common_dev[:, t], 32) for t in range(4)])
    means = {}
    for domain in VARIANTS[:3]:
        positions = [i for i,p in enumerate(dev) if p["dataset"] == domain]
        means[domain] = common_dev[positions].mean(0)
    return basis, means


def score_write(root, labels, rows, raw_rows):
    folder = root / "readouts" / labels["scope"] / labels["model"]
    folder.mkdir(parents=True, exist_ok=True)
    tag = labels["decomposition"]+"-"+labels["part"]
    output = folder/(tag+".json")
    if raw_rows:
        raw_path = folder/(tag+"-items.csv.gz")
        tmp = raw_path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", newline="", compresslevel=1) as dst:
            writer = csv.DictWriter(dst, fieldnames=list(raw_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(raw_rows)
        tmp.replace(raw_path)
    write_json(output, [dict(**labels, **r) for r in rows])


def evaluate_state(root, labels, head, state, probes, letter_ids, keep_items=False):
    folder = root/"readouts"/labels["scope"]/labels["model"]
    tag = labels["decomposition"]+"-"+labels["part"]
    path = folder/(tag+".json")
    if path.exists():
        if not keep_items or (folder/(tag+"-items.csv.gz")).exists():
            return
    rows, items = score_states(head, state, probes, letter_ids, return_items=keep_items)
    score_write(root, labels, rows, items)


def split_components(delta, basis, corpus_mean, query_reference):
    # basis is [4,D,32], delta is [N,4,D].
    projected = torch.einsum("ntd,tdk->ntk", delta,basis)
    pca_common = torch.einsum("ntk,tdk->ntd", projected,basis)
    coefficient = (delta*query_reference).sum(-1,keepdim=True) / query_reference.square().sum(-1,keepdim=True).clamp_min(1e-12)
    return {"pca32":pca_common,"dev_mean":corpus_mean,
            "query_mean":query_reference,"query_direction":coefficient*query_reference}


def save_scope_metrics(root, scope):
    paths = sorted((root/"readouts"/scope).glob("*/*.json"))
    rows = [r for path in paths for r in read(path)]
    if not rows:
        raise ValueError("Empty readouts")
    output = root/f"{scope}-metrics.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    temporary.replace(output)
    print("METRICS",scope,len(rows),flush=True)


def check_full(root):
    """Compare the reconstructed full and base readouts to the prior 1111/0000."""
    prior = root.parent/"replication-summary"/"replicated-metrics.csv"
    if not prior.exists():
        return
    with prior.open() as f:
        old = {(int(r["seed"]),r["variant"],r["method"],r["benchmark"],int(r["exit"]),r["mask"]):r
               for r in csv.DictReader(f)}
    checks=[]
    with (root/"full-metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if r["part"] == "base":
                o = old[2026,"mixed","all",r["dataset"],int(r["exit"]),"0000"]
            elif r["part"] == "full":
                o = old[int(r["seed"]),r["variant"],r["method"],r["dataset"],int(r["exit"]),"1111"]
            else:
                continue
            comparisons = {key:float(r[key])-float(o[key])
                           for key in ("accuracy","mean_full_probability","choice_nll","full_nll")}
            checks.append(dict(model=r["model"],dataset=r["dataset"],exit=int(r["exit"]),n=int(r["n"]),**comparisons))
    write_json(root/"full-readout-verification.json", checks)
    print("FULL CHECK",len(checks),
          {f"max_abs_{key}":max(abs(r[key]) for r in checks)
           for key in ("accuracy","mean_full_probability","choice_nll","full_nll")},flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1:
        raise ValueError("Use one explicit GPU allocation")
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.set_float32_matmul_precision("highest")
    args.root.mkdir(parents=True,exist_ok=True)
    source_manifest = args.source/"manifest.json"
    manifest = read(source_manifest)
    catalog = {(m["method"],m["seed"],m["variant"]):m for m in manifest["models"]}
    if len(catalog)!=24:
        raise ValueError("Expected 24 expanded adapters")
    cfg,base,model_dir,encode = load_config(args.snapshot)
    if str(model_dir.resolve())!=str(Path(manifest["base_snapshot"]).resolve()):
        raise ValueError("Base snapshot differs from capture")
    letter_ids=base["letter_ids"]
    model=model_from(model_dir)
    head=model.lm_head
    if args.scope == "probe":
        rows=[i for i,p in enumerate(manifest["probes"]) if p["split"]=="test"]
        probes=[manifest["probes"][i] for i in rows]
        hbase=torch.load(args.source/"base_hidden.pt",map_location="cpu",weights_only=True)["h"][rows].to("cuda")
        items=None
        fingerprint=hashlib.sha256(json.dumps(probes,sort_keys=True).encode()).hexdigest()
        params=None
    else:
        probes,items,fingerprint=full_items(base,encode)
        cache=args.root/"full_hidden"
        cache.mkdir(exist_ok=True)
        hbase=load_capture(cache/"base.pt",model,items)
        params=attach(model,cfg)
        model.eval()
    provenance=dict(scope=args.scope,source_manifest_sha256=sha256(source_manifest),
                    code_sha256={name:sha256(Path(name)) for name in ("component_readout.py","component_readout_score.py","residual_geometry.py")},
                    probe_fingerprint=fingerprint,probe_count=len(probes),dataset_counts={d:sum(p["dataset"]==d for p in probes)
                        for d in {p["dataset"] for p in probes}},base_snapshot=str(model_dir),
                    model_ids=[m["id"] for m in manifest["models"]],torch=torch.__version__,
                    parts=[list(spec) for spec in SPECS],gpu=torch.cuda.get_device_name(),
                    note="Readout-only post-norm state additions, no propagation across loops; pca32/dev_mean learned on dev, query_mean/direction opposite seed references; pca32_norm rescales to norm of full state")
    mp=args.root/f"{args.scope}-manifest.json"
    if mp.exists() and read(mp)!=provenance:
        raise ValueError("Readout manifest changed, use a distinct root")
    write_json(mp,provenance)
    labels=dict(scope=args.scope,model="base",method="none",seed=0,variant="base",
                decomposition="none",part="base")
    evaluate_state(args.root,labels,head,hbase,probes,letter_ids,keep_items=True)
    for method in METHODS:
        selected=[catalog[method,s,v] for s,v in ENTRIES]
        basis,means=fit_components(args.source,manifest,selected)
        corpus_mean=torch.stack([means[p["domain"]] for p in probes])
        deltas=[]
        for entry in selected:
            if args.scope=="probe":
                raw=torch.load(args.source/"hidden"/f"{entry['id']}.pt",map_location="cpu",weights_only=True)["delta"]
                delta=raw[rows].to("cuda")
            else:
                path=cache/f"{entry['id']}.pt"
                if not path.exists():
                    load_adapter(params,load_weights(entry))
                delta=load_capture(path,model,items)-hbase
            deltas.append(delta)
            print("CAPTURE",args.scope,entry["id"],flush=True)
        states=torch.stack(deltas)
        del deltas
        references={s:states[(4 if s==2026 else 0):(7 if s==2026 else 3)].mean(0) for s in SEEDS}
        for i,entry in enumerate(selected):
            delta=states[i]; full=hbase+delta
            parts=split_components(delta,basis,corpus_mean,references[entry["seed"]])
            for decomposition,part in SPECS:
                if part=="full":
                    state=full
                else:
                    name="pca32" if decomposition=="pca32_norm" else decomposition
                    component=parts[name]
                    if not torch.allclose(component+(delta-component),delta,atol=3e-5,rtol=1e-5):
                        raise ValueError("Decomposition failed reconstruction")
                    state=hbase+(component if part=="common" else delta-component)
                    if decomposition=="pca32_norm":
                        state=state*(full.norm(dim=-1,keepdim=True)/state.norm(dim=-1,keepdim=True).clamp_min(1e-8))
                labels=dict(scope=args.scope,model=entry["id"],method=method,seed=entry["seed"],
                            variant=entry["variant"],decomposition=decomposition,part=part)
                evaluate_state(args.root,labels,head,state,probes,letter_ids,
                               keep_items=part=="full" or decomposition=="pca32")
            print("READOUT",args.scope,entry["id"],flush=True)
        save_scope_metrics(args.root,args.scope)
        del states
    if args.scope=="full":
        check_full(args.root)
    write_json(args.root/f"{args.scope}-complete.json",dict(status="complete",probe_count=len(probes)))
    print("COMPONENT READOUT COMPLETE",args.scope,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/geometry-study-two-seeds"))
    p.add_argument("--root",type=Path,default=Path("runs/component-readout"))
    p.add_argument("--scope",choices=("probe","full"),required=True)
    args=p.parse_args()
    if not os.environ.get("GPU_POOL_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use the existing gpu-run session")
    run(args)


if __name__=="__main__":
    main()
