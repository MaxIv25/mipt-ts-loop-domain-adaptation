"""Select identical, disjoint-from-evaluation training examples for all LoRAs."""
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from evaluate import check_file, prepare
from mcq import normalize, prompt


def question_key(question):
    text = unicodedata.normalize("NFKC", question.text).casefold()
    return hashlib.sha256(" ".join(re.findall(r"\w+", text)).encode()).hexdigest()


def rows(name, split, spec, baseline):
    extension = "jsonl" if name == "aqua" else "parquet"
    path = Path("data", f"{name}-{split}.{extension}")
    if not path.exists():
        import requests
        url = baseline["url"]
        if name == "aqua":
            url = url.replace("test.json", "dev.json" if split == "validation" else "train.json")
        else:
            url = url.replace("/test-", f"/{split}-")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected download: {name}/{split}")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(response.content)
    check_file(path, spec["sha256"])
    if extension == "jsonl":
        with path.open() as source:
            records = [json.loads(line) for line in source]
    else:
        import pyarrow.parquet as pq
        records = pq.read_table(path, use_threads=False).to_pylist()
    if len(records) != spec["count"]:
        raise ValueError(f"Unexpected split size: {name}/{split}")
    return records


def prepare_training(config, baseline, encode):
    tests = {name: prepare(name, spec, encode) for name, spec in baseline["datasets"].items()}
    dev = {}
    for name in config["domains"]:
        records = rows(name, "validation", config["data"][name]["validation"], baseline["datasets"][name])
        dev[name] = [(i, q, encode(prompt(q))) for i, row in enumerate(records)
                     for q in [normalize(name, row)]]
    excluded = {question_key(q) for split in (tests, dev)
                for items in split.values() for _, q, _ in items}
    pools, counts = {}, {}
    for name in config["domains"]:
        records = rows(name, "train", config["data"][name]["train"], baseline["datasets"][name])
        indices = list(range(len(records)))
        random.Random(config["seed"]).shuffle(indices)
        seen = set(excluded)
        selected = []
        removed = Counter()
        for index in indices:
            q = normalize(name, records[index])
            key = question_key(q)
            if key in seen:
                removed["exact_duplicate_or_eval_overlap"] += 1
                continue
            seen.add(key)
            ids = encode(prompt(q))
            if len(ids) > config["max_train_tokens"]:
                removed["over_length_limit"] += 1
                continue
            selected.append((index, q, ids))
            if len(selected) == config["max_examples_per_domain"]:
                break
        pools[name] = selected
        counts[name] = dict(raw=len(records), inspected=len(selected)+sum(removed.values()),
                            removed=dict(removed), eligible_sample=len(selected))
    common = min(map(len, pools.values()))
    if common < 1:
        raise ValueError("Empty training pool")
    for name, items in pools.items():
        pools[name] = items[:common]
        counts[name].update(selected=common, tokens=sum(len(i[2]) for i in pools[name]),
                            indices=[i[0] for i in pools[name]],
                            label_counts=dict(Counter(i[1].gold for i in pools[name])))
    return pools, dev, tests, counts
