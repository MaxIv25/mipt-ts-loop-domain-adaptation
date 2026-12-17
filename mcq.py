"""Dataset normalization and metrics, independent of torch and transformers."""
from collections import Counter
from dataclasses import dataclass
import math

LETTERS = "ABCDE"
EXITS = ("l1", "l2", "l3", "l4")


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]
    gold: str


def normalize(name, row):
    if name == "medqa":
        pairs = sorted((x["key"], x["value"]) for x in row["options"])
        keys, values = zip(*pairs)
        gold = row["answer_idx"]
        if "".join(keys) != LETTERS or dict(pairs).get(gold) != row["answer"]:
            raise ValueError("Inconsistent MedQA key")
    elif name == "aqua":
        opts = row["options"]
        if [x[:2] for x in opts] != [c + ")" for c in LETTERS]:
            raise ValueError("Unexpected AQuA option labels")
        values, gold = [x[2:] for x in opts], row["correct"]
    elif name == "arc":
        keys, values = row["choices"]["label"], row["choices"]["text"]
        if len(set(keys)) != len(keys) or len(keys) != len(values) or not 3 <= len(keys) <= 5:
            raise ValueError("Invalid ARC choices")
        gold = LETTERS[keys.index(row["answerKey"])]
    else:
        raise ValueError(name)
    q = Question(row["question"].strip(), tuple(x.strip() for x in values), gold)
    if not q.text or not all(q.options) or len(gold) != 1 or gold not in LETTERS[:len(values)]:
        raise ValueError("Invalid MCQ or gold letter")
    return q


def prompt(q):
    choices = [f"{k}. {v}" for k, v in zip(LETTERS, q.options)]
    return "\n".join([f"Question: {q.text}", *choices, "Answer:"])


def label_ids(encode):
    text = "Question: Test?\nA. yes\nB. no\nAnswer:"
    prefix = encode(text)
    ids = []
    for c in LETTERS:
        answer = encode(text + " " + c)
        if answer[:-1] != prefix:
            raise ValueError("Completion is not a single token at this boundary")
        ids.append(answer[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Letter tokens must be unique")
    return ids


def select(scores, k):
    if not 3 <= k <= len(scores) or not all(map(math.isfinite, scores[:k])):
        raise ValueError("Invalid letter scores")
    return LETTERS[max(range(k), key=scores.__getitem__)]


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError("No observations")
    hits = [[r[key] == r["gold"] for r in rows] for key in EXITS]
    pairs = list(zip(hits, hits[1:]))
    return {
        "n": n,
        "chance": math.fsum(1 / int(r["choices"]) for r in rows) / n,
        "correct": [sum(h) for h in hits],
        "accuracy": [sum(h) / n for h in hits],
        "fixed": [sum(not x and y for x, y in zip(a, b)) for a, b in pairs],
        "lost": [sum(x and not y for x, y in zip(a, b)) for a, b in pairs],
        "changed": [sum(r[a] != r[b] for r in rows) for a, b in zip(EXITS, EXITS[1:])],
        "gold_counts": dict(Counter(r["gold"] for r in rows)),
        "pred_counts": [dict(Counter(r[k] for r in rows)) for k in EXITS],
        "choice_counts": dict(Counter(str(r["choices"]) for r in rows)),
    }
