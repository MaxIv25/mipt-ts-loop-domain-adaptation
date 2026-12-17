"""Validate all predictions and recompute the published counts without a GPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluate import verify_rows
from mcq import summarize


def verify(folder):
    config = Path("baseline.json")
    cfg = json.loads(config.read_text())
    results = json.loads((folder / "metrics.json").read_text())
    if results["run"]["config_sha256"] != hashlib.sha256(config.read_bytes()).hexdigest():
        raise ValueError("Config hash mismatch")
    with (folder / "predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["dataset"] for r in rows} != set(cfg["datasets"]) or set(results["datasets"]) != set(cfg["datasets"]):
        raise ValueError("Unexpected datasets")
    for name, spec in cfg["datasets"].items():
        group = [r for r in rows if r["dataset"] == name]
        verify_rows(group, spec["test_size"])
        stats = summarize(group)
        stats["prompt_tokens"] = sum(int(r["tokens"]) for r in group)
        if stats != results["datasets"][name]:
            raise ValueError(f"Summary mismatch: {name}")
        print(name, stats["n"], *(f"{x:.2%}" for x in stats["accuracy"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
