"""Queue the approved geometry diagnostics after both active training/eval queues."""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from train_lora import write_json

TERMINAL = {"complete", "complete_with_failures", "attention", "deadline"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/geometry-study"))
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    deadline = dt.datetime.fromisoformat(args.deadline).timestamp()
    job = os.environ["GPU_POOL_JOB_ID"]
    args.root.mkdir(parents=True, exist_ok=True)
    state_path = args.root / "queue-state.json"
    state = dict(status="waiting_for_studies", job=job, started=time.time(),
                 revision=args.revision,
                 stages={}, dependencies={})
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous["job"] != job or previous["revision"] != state["revision"]:
            raise ValueError("Geometry queue allocation or revision changed")
        state = previous

    def publish(status, current=None):
        state.update(status=status, current=current, updated=time.time())
        write_json(state_path, state)

    while time.time() < deadline:
        dependencies = {}
        for name in ("mask-study", "router-study"):
            path = args.root.parent / name / "queue-state.json"
            dependencies[name] = json.loads(path.read_text())["status"] if path.exists() else "missing"
        state["dependencies"] = dependencies
        if all(status in TERMINAL for status in dependencies.values()):
            break
        publish("waiting_for_studies")
        time.sleep(30)
    else:
        publish("deadline")
        return

    stages = [
        ("capture", ["geometry_capture.py", "--snapshot", args.snapshot, "--revision", args.revision]),
        ("weights", ["geometry_weights.py"]),
        ("hidden", ["geometry_hidden.py"]),
        ("plots", ["geometry_plots.py"]),
    ]
    for name, command in stages:
        if state["stages"].get(name, {}).get("status") == "done":
            continue
        remaining = deadline - time.time()
        if remaining < 180:
            publish("deadline", name)
            return
        argv = [sys.executable, "-u", *command, "--root", str(args.root)]
        state["stages"][name] = dict(status="running", argv=argv, started=time.time())
        publish("running", name)
        with (args.root / f"{name}.log").open("a") as log:
            try:
                result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=remaining)
            except subprocess.TimeoutExpired:
                state["stages"][name].update(status="deadline", finished=time.time())
                publish("deadline", name)
                return
        state["stages"][name].update(status="done" if result.returncode == 0 else "failed",
                                     exit=result.returncode, finished=time.time())
        if result.returncode:
            publish("attention", name)
            return
        publish("running", name)
    publish("complete")


if __name__ == "__main__":
    main()
