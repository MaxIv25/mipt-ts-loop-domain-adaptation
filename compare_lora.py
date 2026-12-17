"""Verify each LoRA's test predictions and compare against the zero-shot readout."""
import argparse
import csv
import json
import math
from pathlib import Path

from evaluate import verify_rows
from mcq import summarize

DOMAINS = ("medqa", "aqua", "arc")
VARIANTS = (*DOMAINS, "mixed")


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def compare(folder, baseline_folder):
    base = json.loads((baseline_folder/"metrics.json").read_text())["datasets"]
    baseline_rows = read_rows(baseline_folder/"predictions.csv")
    reference = {(r["dataset"],r["item"]):(r["gold"],r["choices"],r["tokens"])
                 for r in baseline_rows}
    config = json.loads(Path("lora.json").read_text())
    selection = json.loads((folder/"selection.json").read_text())
    n = selection["arc"]["selected"]
    if any(selection[d]["selected"] != n for d in DOMAINS):
        raise ValueError("Unbalanced sample counts")
    summary = {"base":{d:base[d]["accuracy"] for d in DOMAINS}}
    predictions = {"base": {(r["dataset"],r["item"]):r["l4"] for r in baseline_rows}}
    for variant in VARIANTS:
        run = folder/variant
        metadata = json.loads((run/"metrics.json").read_text())
        expected_examples = n * (3 if variant == "mixed" else 1)
        if metadata["train_examples"] != expected_examples or metadata["epochs"] != config["epochs"]:
            raise ValueError(f"Unexpected training budget: {variant}")
        rows = read_rows(run/"test.csv")
        if len(rows) != len(reference):
            raise ValueError(f"Unexpected row count: {variant}")
        for r in rows:
            if reference[(r["dataset"],r["item"])] != (r["gold"],r["choices"],r["tokens"]):
                raise ValueError(f"Evaluation input differs: {variant}/{r['item']}")
        predictions[variant] = {(r["dataset"],r["item"]):r["l4"] for r in rows}
        result = {}
        for d in DOMAINS:
            items = [r for r in rows if r["dataset"] == d]
            verify_rows(items, base[d]["n"])
            stats = summarize(items)
            if metadata["datasets"][d] != stats:
                raise ValueError(f"Metric mismatch: {variant}/{d}")
            result[d] = stats["accuracy"]
        summary[variant] = result
    for variant, data in summary.items():
        print(f"{variant:8s}", *(f"{100*data[d][-1]:.2f}%" for d in DOMAINS))
    (folder/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    # Paired comparisons at the fourth exit, on identical test questions.
    comparisons = {}
    for d in DOMAINS:
        keys = [key for key in reference if key[0] == d]
        comparisons[d] = {}
        for a,b in (("base",d),("base","mixed"),(d,"mixed")):
            fixed = sum(predictions[a][k] != reference[k][0] == predictions[b][k] for k in keys)
            lost = sum(predictions[a][k] == reference[k][0] != predictions[b][k] for k in keys)
            n = fixed+lost
            p = min(1.0,2*sum(math.comb(n,i) for i in range(min(fixed,lost)+1))/2**n)
            comparisons[d][f"{a}_to_{b}"] = dict(fixed=fixed,lost=lost,
                delta_pp=100*(fixed-lost)/len(keys),exact_mcnemar_p=p)
    (folder/"paired.json").write_text(json.dumps(comparisons,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--baseline",type=Path,default=Path("results/ouro-1.4b-zero-shot"))
    args = p.parse_args()
    compare(args.folder,args.baseline)
