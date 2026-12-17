"""Repeat expanded LoRA training with a new RNG seed and identical data."""
import argparse
import csv
from pathlib import Path

from collect_all_results import metadata, parse_mask_file, read
from run_mask_study import evaluate, load_config, train, VARIANTS

MODES = ("all", "dropout", "pair")
MASKS = ("0000", "1111", "1100", "0011")
METRICS = ("accuracy", "choice_nll", "full_nll", "mean_choice_probability", "mean_full_probability")


def run_worker(args):
    import torch

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one allocated GPU")
    cfg, base, model_dir, encode = load_config(args.snapshot)
    cfg["seed"] = args.seed
    args.kind = "expanded"
    args.eval_part = "final"
    if read(args.study / "evaluation-scope.json")["scope"] != "four":
        raise ValueError("Expected exactly four loop masks")
    if args.action == "train":
        train(args, cfg, base, model_dir, encode)
    else:
        evaluate(args, cfg, base, model_dir, encode)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty replicated table: {path}")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(args):
    rows = []
    for seed, root in ((2026, args.original), (args.seed, args.study)):
        for variant in VARIANTS:
            for mode in MODES:
                name = f"expanded-{variant}-{mode}"
                plan = read(root / "training" / name / "complete.json")
                if plan["seed"] != seed:
                    raise ValueError(f"Seed mismatch: {root}/{name}")
                target = plan["checkpoint_targets"][-1]
                meta = metadata("lora", "expanded", variant, mode, target["step"],
                                target["input_tokens"], target["labels"], name)
                meta.update(seed=seed, revision=plan["revision"], pool_sha256=plan["pool_sha256"])
                output = root / "evaluations" / name / f"step-{target['step']:04d}"
                completion = read(output / "complete.json")
                meta["checkpoint_sha256"] = completion["checkpoint_sha256"]
                for mask in MASKS:
                    file = output / mask / "metrics.json"
                    if not file.exists():
                        raise ValueError(f"Missing final mask: {file}")
                    parse_mask_file(file, meta, rows, "test")
    if len(rows) != 2 * 12 * 4 * 5 * 4:
        raise ValueError(f"Expected 1920 rows, received {len(rows)}")
    index = {(r["seed"], r["variant"], r["method"], r["benchmark"], r["exit"], r["mask"]): r
             for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate replicated metric")
    pairs = []
    contrasts = []
    for variant in VARIANTS:
        for mode in MODES:
            for benchmark in ("medqa", "aqua", "arc", "mmlu_med", "mmlu_math"):
                for exit_ in range(1, 5):
                    for mask in MASKS:
                        key = (variant, mode, benchmark, exit_, mask)
                        first, second = index[2026, *key], index[args.seed, *key]
                        for field in ("n", "input_tokens", "answer_labels", "pool_sha256"):
                            if first[field] != second[field]:
                                raise ValueError(f"Replication changed {field}: {key}")
                        for metric in METRICS:
                            a, b = first[metric], second[metric]
                            pairs.append(dict(variant=variant, method=mode, benchmark=benchmark,
                                              exit=exit_, mask=mask, metric=metric, n=first["n"],
                                              seed2026=a, seed2027=b, seed_mean=(a+b)/2,
                                              seed_difference=b-a))
                    for metric in METRICS:
                        a = index[2026, variant, mode, benchmark, exit_, "1100"][metric] - index[2026, variant, mode, benchmark, exit_, "0011"][metric]
                        b = index[args.seed, variant, mode, benchmark, exit_, "1100"][metric] - index[args.seed, variant, mode, benchmark, exit_, "0011"][metric]
                        contrasts.append(dict(variant=variant, method=mode, benchmark=benchmark,
                                              exit=exit_, metric=metric, seed2026=a, seed2027=b,
                                              seed_mean=(a+b)/2, seed_difference=b-a,
                                              same_sign=(a*b>0)))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "replicated-metrics.csv", rows)
    write_csv(args.out / "seed-comparison.csv", pairs)
    write_csv(args.out / "early-minus-late.csv", contrasts)
    print(f"REPLICATION SUMMARY {len(rows)} metrics rows, {len(contrasts)} contrasts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "summarize"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--study", type=Path, default=Path("runs/mask-study-seed2027"))
    parser.add_argument("--original", type=Path, default=Path("runs/mask-study"))
    parser.add_argument("--out", type=Path, default=Path("runs/replication-summary"))
    parser.add_argument("--seed", type=int, choices=(2027,), default=2027)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.action == "summarize":
        summarize(args)
    else:
        if not all((args.snapshot, args.revision, args.variant, args.mode)):
            parser.error("Training/evaluation requires snapshot, revision, variant and mode")
        run_worker(args)


if __name__ == "__main__":
    main()
