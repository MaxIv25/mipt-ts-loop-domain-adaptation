"""Pinned external MCQ data, common MMLU tests and larger deduplicated train pools.

Downloads are limited to train shards of the extra sources and test shards of
the eight predeclared MMLU subjects. Train pools use seeded source round-robin
sampling without replacement and retain stable source:row-index identifiers.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Callable, Iterator

from evaluate import check_file, prepare
from mcq import LETTERS, Question, normalize, prompt
from train_data import question_key, rows

Item = tuple[str | int, Question, list[int]]
Encode = Callable[[str], list[int]]

MMLU_SUBJECTS = {
    "mmlu_med": ("clinical_knowledge", "college_medicine", "professional_medicine"),
    "mmlu_math": (
        "abstract_algebra", "college_mathematics", "elementary_mathematics",
        "high_school_mathematics", "high_school_statistics",
    ),
}
TRAIN_SOURCES = {
    "medqa": ("medqa", "medmcqa"),
    "aqua": ("aqua", "gsm8k"),
    "arc": ("arc", "sciq", "openbookqa"),
}


def source_specs():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def external_path(name: str) -> Path:
    """Download only the pinned Parquet shard and verify its content hash."""
    spec = source_specs()[name]
    path = Path("data/expanded") / f"{name}.parquet"
    if not path.exists():
        import requests
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".partial")
        digest = hashlib.sha256()
        with requests.get(spec["url"], stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with pending.open("wb") as target:
                for chunk in response.iter_content(chunk_size=1024**2):
                    digest.update(chunk)
                    target.write(chunk)
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}; incomplete file left at {pending}")
        pending.replace(path)
    check_file(path, spec["sha256"])
    return path


def original_train_path(domain: str, cfg: dict, baseline: dict) -> Path:
    extension = "jsonl" if domain == "aqua" else "parquet"
    path = Path(f"data/{domain}-train.{extension}")
    if not path.exists():
        # Use the original loader to download the already pinned shard.
        rows(domain, "train", cfg["data"][domain]["train"], baseline["datasets"][domain])
    check_file(path, cfg["data"][domain]["train"]["sha256"])
    return path


def shuffled_rows(path: Path, expected_count: int, seed: int) -> Iterator[tuple[int, dict]]:
    """Shuffle JSONL offsets, or Parquet row groups then rows, in bounded memory."""
    rng = random.Random(seed)
    if path.suffix == ".jsonl":
        with path.open("rb") as source:
            offsets = []
            for line in source:
                if line.strip():
                    offsets.append(source.tell() - len(line))
            if len(offsets) != expected_count:
                raise ValueError(f"Unexpected row count in {path}")
            indices = list(range(len(offsets)))
            rng.shuffle(indices)
            for index in indices:
                source.seek(offsets[index])
                yield index, json.loads(source.readline())
    else:
        import pyarrow.parquet as pq
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != expected_count:
            raise ValueError(f"Unexpected row count in {path}")
        groups = list(range(parquet.num_row_groups))
        offsets = [0]
        for group in groups:
            offsets.append(offsets[-1] + parquet.metadata.row_group(group).num_rows)
        rng.shuffle(groups)
        for group in groups:
            data = parquet.read_row_group(group, use_threads=False).to_pylist()
            indices = list(range(len(data)))
            rng.shuffle(indices)
            for index in indices:
                yield offsets[group] + index, data[index]


def question_with_options(text, options, gold_index: int) -> Question:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing question text")
    if not 3 <= len(options) <= 5 or not 0 <= gold_index < len(options):
        raise ValueError("Invalid option count or answer index")
    if not all(isinstance(choice, str) and choice.strip() for choice in options):
        raise ValueError("Empty answer option")
    return Question(text.strip(), tuple(choice.strip() for choice in options), LETTERS[gold_index])


def number(value: str) -> Decimal:
    value = value.strip().replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", value):
        raise ValueError("Not a plain numeric answer")
    result = Decimal(value)
    if abs(result) > Decimal("1e15") or result.as_tuple().exponent < -8:
        raise ValueError("Unusually large or precise numeric answer")
    return result


def numeric_mcq(row: dict, item_seed: int) -> Question:
    """Use the final numeric answer, intermediate calculation errors and offsets.

    Intermediate values from the worked solution are eligible distractors, but
    neither solution text nor calculations enter the prompt. Fallback candidates
    use rounded relative/arithmetic perturbations. Every option is numerically
    distinct and compatible with the answer's integral/nonintegral format.
    """
    solution, marker, answer = row["answer"].rpartition("####")
    if not marker:
        raise ValueError("No final answer marker")
    gold = number(answer)
    precision = gold.normalize().as_tuple().exponent
    quantum = Decimal(1).scaleb(min(precision, 0))
    magnitude = max(abs(gold), quantum)
    candidates = []

    def add(value: Decimal):
        value = value.quantize(quantum)
        if value == gold or value in candidates:
            return
        if gold >= 0 and value < 0:
            return
        if abs(value) > max(magnitude * 10, quantum * 5):
            return
        candidates.append(value)

    rng = random.Random(item_seed)
    intermediate = re.findall(r"<<[^<>]*=([^<>]+)>>", solution)
    rng.shuffle(intermediate)
    for candidate in intermediate:
        try:
            value = number(candidate)
        except (ValueError, InvalidOperation):
            continue
        if value != value.quantize(quantum):
            continue
        if abs(value - gold) > magnitude * 3:
            continue
        add(value)
        if len(candidates) == 4:
            break

    if len(candidates) < 4:
        delta = max(quantum, (magnitude * Decimal("0.1")).quantize(quantum))
        fallbacks = [
            gold + delta, gold - delta, gold * 2, gold / 2,
            gold + quantum, gold - quantum, gold + 2 * delta,
            gold - 2 * delta, gold + 3 * delta, gold + 4 * delta,
        ]
        rng.shuffle(fallbacks)
        for value in fallbacks:
            add(value)
            if len(candidates) == 4:
                break
    if len(candidates) < 4:
        raise ValueError("Insufficient distinct distractors")

    options = [gold, *candidates[:4]]
    rng.shuffle(options)
    texts = [format(v.normalize(), "f") if v else "0" for v in options]
    return question_with_options(row["question"], texts, options.index(gold))


def external_question(source: str, row: dict, item_seed: int) -> Question:
    if source == "medmcqa":
        if row["choice_type"] != "single":
            raise ValueError("Not single-choice")
        return question_with_options(
            row["question"], [row[key] for key in ("opa", "opb", "opc", "opd")], int(row["cop"]),
        )
    if source == "sciq":
        options = [row["correct_answer"], *[row[f"distractor{i}"] for i in range(1, 4)]]
        # The source stores the correct answer in a separate field.
        order = list(range(4))
        random.Random(item_seed).shuffle(order)
        return question_with_options(row["question"], [options[i] for i in order], order.index(0))
    if source == "openbookqa":
        return normalize(
            "arc", {"question": row["question_stem"], "choices": row["choices"], "answerKey": row["answerKey"]},
        )
    if source == "gsm8k":
        return numeric_mcq(row, item_seed)
    raise ValueError(source)


def load_mmlu(encode: Encode) -> dict[str, list[Item]]:
    """Join the three medicine and five math test subjects in the fixed order."""
    import pyarrow.parquet as pq
    datasets = {}
    specs = source_specs()
    for domain, subjects in MMLU_SUBJECTS.items():
        items = []
        for subject in subjects:
            parquet = pq.ParquetFile(external_path(subject))
            if parquet.metadata.num_rows != specs[subject]["count"]:
                raise ValueError(f"Unexpected row count for {subject}")
            for batch in parquet.iter_batches(batch_size=256, use_threads=False):
                for row in batch.to_pylist():
                    if row["subject"] != subject or len(row["choices"]) != 4:
                        raise ValueError(f"Unexpected MMLU schema for {subject}")
                    q = question_with_options(row["question"], row["choices"], int(row["answer"]))
                    items.append((len(items), q, encode(prompt(q))))
        datasets[domain] = items
    return datasets


def excluded_questions(cfg: dict, baseline: dict, encode: Encode, eval_data: dict) -> set[str]:
    excluded = set()

    def add_items(data):
        if isinstance(data, dict):
            for values in data.values():
                add_items(values)
        else:
            for _, question, _ in data:
                excluded.add(question_key(question))

    add_items(eval_data)
    # Re-read the immutable original dev/test so every evaluation split is
    # excluded even when a caller supplies only test data or one domain.
    for domain in TRAIN_SOURCES:
        add_items(prepare(domain, baseline["datasets"][domain], encode))
        for row in rows(domain, "validation", cfg["data"][domain]["validation"], baseline["datasets"][domain]):
            excluded.add(question_key(normalize(domain, row)))
    add_items(load_mmlu(encode))
    return excluded


def prepare_extended(cfg: dict, baseline: dict, encode: Encode, eval_data: dict) -> tuple[dict, dict]:
    """Select enlarged domain pools, with one global normalized-text dedup set.

    Draw one question at a time across available sources, dropping exhausted
    sources. Stop at a whole-example boundary at or beyond the target token
    count or on exhaustion, with no repetition. Per-source records expose
    actual proportions, rejection counts, and selected stable row IDs.
    """
    target = int(cfg.get("extended_pool_tokens", 1_100_000))
    if target <= 0:
        raise ValueError("extended_pool_tokens must be positive")
    seen = excluded_questions(cfg, baseline, encode, eval_data)
    specs = source_specs()
    seed = int(cfg["seed"])
    pools, metadata = {}, {}
    excluded_count = len(seen)

    for domain, sources in TRAIN_SOURCES.items():
        selected, token_count = [], 0
        stats = {source: {"selected": 0, "tokens": 0, "removed": Counter()} for source in sources}

        def candidates(source):
            if source == domain:
                path = original_train_path(source, cfg, baseline)
                count = cfg["data"][source]["train"]["count"]
            else:
                path, count = external_path(source), specs[source]["count"]
            stats[source]["raw"] = count
            source_seed = seed + int(hashlib.sha256(source.encode()).hexdigest()[:12], 16)
            for index, record in shuffled_rows(path, count, source_seed):
                try:
                    q = normalize(source, record) if source == domain else external_question(source, record, source_seed+index)
                except (KeyError, TypeError, ValueError, InvalidOperation):
                    stats[source]["removed"]["invalid_or_unsupported"] += 1
                    continue
                options = [" ".join(choice.casefold().split()) for choice in q.options]
                if len(set(options)) != len(options):
                    stats[source]["removed"]["duplicate_options"] += 1
                    continue
                key = question_key(q)
                if key in seen:
                    stats[source]["removed"]["exact_duplicate_or_eval_overlap"] += 1
                    continue
                ids = encode(prompt(q))
                if len(ids) > cfg["max_train_tokens"]:
                    stats[source]["removed"]["over_length_limit"] += 1
                    continue
                seen.add(key)
                yield f"{source}:{index}", q, ids

        active = [(source, candidates(source)) for source in sources]
        while active and token_count < target:
            next_active = []
            for source, iterator in active:
                item = next(iterator, None)
                if item is None:
                    continue
                selected.append(item)
                length = len(item[2])
                token_count += length
                stats[source]["selected"] += 1
                stats[source]["tokens"] += length
                next_active.append((source, iterator))
                if token_count >= target:
                    break
            active = next_active

        if not selected:
            raise ValueError(f"No usable training questions for {domain}")
        pools[domain] = selected
        metadata[domain] = {
            "target_tokens": target,
            "selected": len(selected),
            "tokens": token_count,
            "label_counts": dict(Counter(item[1].gold for item in selected)),
            "source_counts": stats,
            "indices": [item[0] for item in selected],
            "initial_eval_question_hash_count": excluded_count,
        }
    return pools, metadata
