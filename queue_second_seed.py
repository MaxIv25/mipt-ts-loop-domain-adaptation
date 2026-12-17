"""Repeat the expanded study, then compare both seeds' aligned geometry."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train_lora import write_json

TERMINAL = {"complete", "complete_with_failures", "attention", "deadline"}
MODES = ("all", "dropout", "pair")
VARIANTS = ("mixed", "medqa", "aqua", "arc")


def read(path):
    return json.loads(path.read_text())


def link_input(source, destination):
    if not source.is_file():
        raise ValueError(f"Missing frozen input {source}")
    if not destination.exists():
        destination.symlink_to(source.resolve())
    if destination.resolve() != source.resolve():
        raise ValueError(f"Replica input differs: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/mask-study-seed2027"))
    parser.add_argument("--original", type=Path, default=Path("runs/mask-study"))
    parser.add_argument("--geometry", type=Path, default=Path("runs/geometry-study-two-seeds"))
    args = parser.parse_args()
    deadline = dt.datetime.fromisoformat(args.deadline).timestamp()
    job = os.environ["GPU_POOL_JOB_ID"]
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Expected the existing explicitly allocated GPU")
    args.root.mkdir(parents=True, exist_ok=True)
    logs = args.root / "queue-logs"
    logs.mkdir(exist_ok=True)
    for name in ("expanded-pool.jsonl", "selection.json"):
        link_input(args.original / name, args.root / name)
    scope = args.root / "evaluation-scope.json"
    policy = {"scope": "four", "masks": ["0000", "1111", "1100", "0011"], "scale": 1}
    if scope.exists() and read(scope) != policy:
        raise ValueError("Evaluation scope changed")
    write_json(scope, policy)
    root = args.root
    state_path = root / "queue-state.json"
    state = dict(status="waiting_for_router", current=None, job=job, revision=args.revision,
                 seed=2027, total=29, tasks={}, started=time.time())
    if state_path.exists():
        state = read(state_path)
        if state["job"] != job or state["revision"] != args.revision:
            raise ValueError("Replica allocation or revision changed")

    def publish(status, key=None):
        state.update(status=status, current=key, updated=time.time())
        write_json(state_path, state)

    def wait_for_memory():
        while time.time() < deadline - 180:
            result = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=memory.free",
                                     "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, timeout=15)
            if not result.returncode and int(result.stdout.strip()) >= 55*1024:
                return True
            publish("waiting_for_memory", state.get("current"))
            time.sleep(30)
        return False

    def execute(key, command, gpu=True):
        if state["tasks"].get(key, {}).get("status") == "done":
            return True
        if time.time() >= deadline - 180:
            publish("deadline", key)
            return False
        if gpu and not wait_for_memory():
            publish("deadline", key)
            return False
        argv = [sys.executable, "-u", *map(str, command)]
        state["tasks"][key] = dict(status="running", argv=argv, started=time.time())
        publish("running", key)
        begin = time.monotonic()
        with (logs / f"{key}.log").open("a") as log:
            try:
                result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=max(1, deadline-time.time()))
            except subprocess.TimeoutExpired:
                state["tasks"][key].update(status="deadline", elapsed=round(time.monotonic()-begin, 2))
                publish("deadline", key)
                return False
        state["tasks"][key].update(status="done" if result.returncode == 0 else "failed",
                                    exit=result.returncode, elapsed=round(time.monotonic()-begin, 2))
        publish("running" if result.returncode == 0 else "attention", key)
        return result.returncode == 0

    # The router worker and mask worker already share this allocation.
    # Reuse the router's capacity once it has finished, without adding a third GPU process.
    router_state = args.original.parent / "router-study" / "queue-state.json"
    while time.time() < deadline - 180:
        if read(router_state)["status"] in TERMINAL:
            break
        publish("waiting_for_router")
        time.sleep(30)
    else:
        publish("deadline")
        return
    for mode in MODES:
        for variant in VARIANTS:
            for action in ("train", "evaluate"):
                key = f"expanded-{variant}-{mode}-{action}"
                command = ["seed_replication.py", action, "--snapshot", args.snapshot,
                           "--study", root, "--variant", variant, "--mode", mode,
                           "--seed", "2027", "--revision", args.revision]
                if not execute(key, command):
                    return
    if not execute("replication-summary", ["seed_replication.py", "summarize",
                                          "--study", root, "--original", args.original], gpu=False):
        return

    original_geometry = args.original.parent / "geometry-study"
    while time.time() < deadline - 180:
        path = original_geometry / "queue-state.json"
        if path.exists():
            old = read(path)
            if old["status"] in TERMINAL:
                if old.get("stages", {}).get("capture", {}).get("status") != "done":
                    publish("attention", "original-geometry-capture")
                    return
                break
        publish("waiting_for_geometry2026")
        time.sleep(30)
    else:
        publish("deadline")
        return

    stages = [
        ("geometry-capture", ["geometry_second_seed.py", "--snapshot", args.snapshot,
                             "--revision", args.revision, "--study", root, "--original", original_geometry]),
        ("geometry-weights", ["geometry_weights.py"]),
        ("geometry-hidden", ["geometry_hidden.py"]),
        ("geometry-summary", ["geometry_second_seed.py", "--summarize"]),
    ]
    for key, command in stages:
        if not execute(key, [*command, "--root", args.geometry], gpu=key != "geometry-summary"):
            return
    publish("complete")


if __name__ == "__main__":
    main()
