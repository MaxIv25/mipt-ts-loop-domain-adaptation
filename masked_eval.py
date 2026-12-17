"""Four-exit evaluation of LoRA loop/layer masks using one recurrent model."""
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import time

from evaluate import batches, verify_rows
from mcq import EXITS, LETTERS, select, summarize


ALL_LAYERS = "1" * 24
LOOP_PAIRS = ("1100", "1010", "1001", "0110", "0101", "0011")
LAYER_THIRDS = {
    "1_8": "1" * 8 + "0" * 16,
    "9_16": "0" * 8 + "1" * 8 + "0" * 8,
    "17_24": "0" * 16 + "1" * 8,
}
NLL_FIELDS = tuple(f"{exit}_{kind}_nll" for exit in EXITS for kind in ("choice", "full"))
ROW_FIELDS = ("dataset", "item", "choices", "tokens", "gold", *EXITS, *NLL_FIELDS)


def mask_specs(mode="full", *, dropout=False):
    """Enumerate masks at matched numbers of active LoRA applications.

    Every mask preserves all 96 backbone layer applications. Only LoRA updates
    are gated. Layer masks refer to the 24 positions inside the repeated block.
    """
    if mode not in {"baseline", "core", "full"}:
        raise ValueError(f"Unknown evaluation mode: {mode}")
    specs = []

    def add(identifier, loops="1111", layers=ALL_LAYERS, scale=1.0):
        specs.append(dict(id=identifier, loops=loops, layers=layers, scale=scale))

    add("1111")
    if mode == "baseline":
        return specs
    add("0000", loops="0000")
    for bit in range(4):
        mask = "1" * bit + "0" + "1" * (3 - bit)
        add(mask, loops=mask)
    for loops in LOOP_PAIRS:
        add(loops, loops=loops)
    if mode == "full":
        for group, layers in LAYER_THIRDS.items():
            add(f"layers_{group}", layers=layers)
            add(f"drop_layers_{group}", layers=layers.translate(str.maketrans("01", "10")))
        for loops, (group, layers) in itertools.product(
            ("1100", "0011"), LAYER_THIRDS.items()
        ):
            add(f"{loops}_layers_{group}", loops=loops, layers=layers)
    if dropout:
        for loops in LOOP_PAIRS:
            add(f"{loops}_x2", loops=loops, scale=2.0)
    return specs


def _validate_mask(spec):
    if set(spec) != {"id", "loops", "layers", "scale"}:
        raise ValueError(f"Unexpected mask fields: {spec!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", spec["id"]):
        raise ValueError(f"Unsafe mask identifier: {spec['id']!r}")
    if not re.fullmatch(r"[01]{4}", spec["loops"]):
        raise ValueError(f"Invalid loop mask: {spec['loops']!r}")
    if not re.fullmatch(r"[01]{24}", spec["layers"]):
        raise ValueError(f"Invalid layer mask: {spec['layers']!r}")
    if not math.isfinite(spec["scale"]) or spec["scale"] <= 0:
        raise ValueError(f"Invalid LoRA scale: {spec['scale']!r}")


def _dataset_fingerprints(data):
    """Verify unique contiguous item IDs and hash the exact evaluation input."""
    fingerprints = {}
    refs = {}
    for name, items in data.items():
        if not items:
            raise ValueError(f"Empty evaluation dataset: {name}")
        digest = hashlib.sha256()
        ref = {}
        for item, q, ids in sorted(items, key=lambda entry: entry[0]):
            if item in ref or not ids:
                raise ValueError(f"Repeated ID or empty prompt: {name}/{item}")
            if (not 3 <= len(q.options) <= 5 or len(q.gold) != 1
                    or q.gold not in LETTERS[:len(q.options)]):
                raise ValueError(f"Invalid question metadata: {name}/{item}")
            ref[item] = (q.gold, len(q.options), len(ids))
            encoded = json.dumps([item, q.gold, len(q.options), list(ids)],
                                 separators=(",", ":")).encode()
            digest.update(encoded + b"\n")
        if sorted(ref) != list(range(len(items))):
            raise ValueError(f"Noncontiguous evaluation item IDs: {name}")
        fingerprints[name] = dict(n=len(items), sha256=digest.hexdigest())
        refs[name] = ref
    if not refs:
        raise ValueError("No evaluation datasets")
    return fingerprints, refs


def _score_batch(model, batch, letter_tokens, check):
    import torch

    width = max(len(ids) for _, _, ids in batch)
    ids = torch.tensor([t + [0] * (width - len(t)) for _, _, t in batch], device="cuda")
    lengths = torch.tensor([len(t) for _, _, t in batch], device="cuda")
    mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
    args = dict(input_ids=ids, attention_mask=mask, use_cache=False)
    _, states, _ = model.model(**args)
    if len(states) != 4:
        raise RuntimeError("Expected four post-norm states")

    index = torch.arange(len(batch), device="cuda")
    option_count = torch.tensor([len(q.options) for _, q, _ in batch], device="cuda")
    gold = torch.tensor([LETTERS.index(q.gold) for _, q, _ in batch], device="cuda")
    letter_mask = torch.arange(len(LETTERS), device="cuda")[None, :] < option_count[:, None]
    choice_scores = []
    losses = []
    for state in states:
        # Project one token per item and exit, not the entire padded sequence.
        logits = model.lm_head(state[index, lengths - 1]).float()
        scores = logits[:, letter_tokens]
        target = scores[index, gold]
        choice_loss = torch.logsumexp(scores.masked_fill(~letter_mask, -torch.inf), dim=1) - target
        full_loss = torch.logsumexp(logits, dim=1) - target
        choice_scores.append(scores)
        losses.append(torch.stack((choice_loss, full_loss), dim=1))

    if check:
        # As in evaluate.score_batch, verify manual fourth-exit logits against
        # the model's own top-level fourth-exit readout, with the same gates.
        positions = (lengths - 1).unique(sorted=True)
        official = model(**args, labels=None, exit_at_step=3, logits_to_keep=positions).logits
        each = torch.searchsorted(positions, lengths - 1)
        expected = official[index, each][:, letter_tokens].float()
        torch.testing.assert_close(choice_scores[-1], expected, atol=0.125, rtol=0)
        for a, b, (_, q, _) in zip(choice_scores[-1].tolist(), expected.tolist(), batch):
            if select(a, len(q.options)) != select(b, len(q.options)):
                raise RuntimeError("Official fourth-exit prediction disagrees")

    score_rows = torch.stack(choice_scores, dim=1).tolist()
    loss_rows = torch.stack(losses, dim=1).tolist()
    for (item, q, ids), scores, nll in zip(batch, score_rows, loss_rows, strict=True):
        k = len(q.options)
        row = dict(item=item, choices=k, tokens=len(ids), gold=q.gold)
        row.update({exit: select(s, k) for exit, s in zip(EXITS, scores, strict=True)})
        for exit, (choice, full) in zip(EXITS, nll, strict=True):
            if not all(math.isfinite(v) and v >= -1e-5 for v in (choice, full)):
                raise ValueError(f"Invalid NLL at {item}/{exit}")
            if full + 1e-5 < choice:
                raise ValueError(f"Full vocabulary NLL below choice NLL at {item}/{exit}")
            row[f"{exit}_choice_nll"] = max(0.0, choice)
            row[f"{exit}_full_nll"] = max(0.0, full)
        yield row


def _summaries(rows, refs):
    by_dataset = defaultdict(list)
    for row in rows:
        name = row["dataset"]
        if name not in refs:
            raise ValueError(f"Unexpected dataset: {name}")
        by_dataset[name].append(row)
    if set(by_dataset) != set(refs):
        raise ValueError("Missing or extra datasets in predictions")
    result = {}
    for name, ref in refs.items():
        items = by_dataset[name]
        verify_rows(items, len(ref))
        for r in items:
            item = int(r["item"])
            observed = (r["gold"], int(r["choices"]), int(r["tokens"]))
            if observed != ref[item]:
                raise ValueError(f"Prediction input mismatch: {name}/{item}")
            for exit in EXITS:
                choice, full = (float(r[f"{exit}_{kind}_nll"]) for kind in ("choice", "full"))
                if not all(math.isfinite(v) and v >= 0 for v in (choice, full)):
                    raise ValueError(f"Invalid NLL: {name}/{item}/{exit}")
                if full + 1e-5 < choice:
                    raise ValueError(f"Incompatible NLL values: {name}/{item}/{exit}")
        metrics = summarize(items)
        metrics["prompt_tokens"] = sum(int(r["tokens"]) for r in items)
        for kind in ("choice", "full"):
            metrics[f"{kind}_nll"] = [
                math.fsum(float(r[f"{exit}_{kind}_nll"]) for r in items) / len(items) for exit in EXITS
            ]
        result[name] = metrics
    return result


def _check_expected(mask_id, metrics, expected):
    if expected is None or mask_id not in expected:
        return
    for name, counts in expected[mask_id].items():
        if list(counts) != metrics[name]["correct"]:
            raise ValueError(f"Reference count mismatch: {mask_id}/{name}: "
                             f"{metrics[name]['correct']} vs {list(counts)}")


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _resume(mask_dir, spec, fingerprints, refs, expected):
    """A result is complete only if its final JSON and CSV both verify."""
    metrics_path = mask_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    result = json.loads(metrics_path.read_text())
    if result["mask"] != spec or result["data"] != fingerprints:
        raise ValueError(f"Existing mask or evaluation inputs differ: {mask_dir}")
    predictions = mask_dir / "predictions.csv"
    if not predictions.exists() or _file_sha256(predictions) != result["predictions_sha256"]:
        raise ValueError(f"Missing or corrupt mask predictions: {predictions}")
    with predictions.open(newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != ROW_FIELDS:
            raise ValueError(f"Unexpected CSV schema: {predictions}")
        metrics = _summaries(list(reader), refs)
    if metrics != result["datasets"]:
        raise ValueError(f"Existing aggregate metrics do not match CSV: {mask_dir}")
    _check_expected(spec["id"], metrics, expected)
    return result


def _atomic_json(path, result):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _test_performance_profile(output, base, expected):
    """Keep a checkpoint's existing nonzero-mask batch protocol consistent."""
    original = dict(max_batch_size=base["max_batch_size"],max_padded_tokens=base["max_padded_tokens"])
    is_test = "evaluations" in output.parts or output.name.startswith("test-")
    path = Path("runs/mask-study/evaluation-performance.json")
    if not is_test or not path.exists():
        return original, None
    policy = json.loads(path.read_text())
    proposed = dict(max_batch_size=int(policy["max_batch_size"]),
                    max_padded_tokens=int(policy["max_padded_tokens"]))
    if not 1 <= proposed["max_batch_size"] <= 1024 or not 1 <= proposed["max_padded_tokens"] <= 131072:
        raise ValueError("Invalid evaluation performance profile")
    if expected and "1111" in expected:
        proposed = original
    existing = []
    for file in output.glob("*/metrics.json"):
        previous = json.loads(file.read_text())
        if previous["mask"]["id"] != "0000":
            existing.append(previous.get("batch_profile",original))
    if existing:
        if any(p != existing[0] for p in existing):
            raise ValueError("Existing masks have inconsistent batch profiles")
        proposed = existing[0]
    source = Path(policy["reuse_base_from"]) if policy.get("reuse_base_from") else None
    return proposed, source


def _reuse_base_prediction(source, destination, spec, fingerprints, refs, expected):
    """Reuse the exact frozen-backbone evaluation for identical input tokens."""
    if source is None or spec["id"] != "0000" or set(spec["loops"]) != {"0"}:
        return None
    if source.resolve() == destination.resolve() or not (source/"metrics.json").exists():
        return None
    previous = json.loads((source/"metrics.json").read_text())
    if previous.get("data") != fingerprints or previous.get("mask") != spec:
        return None
    result = _resume(source,spec,fingerprints,refs,expected)
    if result is None:
        return None
    start=time.monotonic()
    target=destination/"predictions.csv"
    temporary=target.with_suffix(".csv.tmp")
    shutil.copyfile(source/"predictions.csv",temporary)
    if _file_sha256(temporary)!=result["predictions_sha256"]:
        raise ValueError("Copied base predictions differ")
    temporary.replace(target)
    copy=dict(result,reused_from=str(source),reused_elapsed_seconds=result["elapsed_seconds"],
              elapsed_seconds=round(time.monotonic()-start,2))
    _atomic_json(destination/"metrics.json",copy)
    return copy


def evaluate_masks(model, controller, data, base, output, masks, expected=None):
    """Evaluate all four exits for each mask, checkpointing completed masks.

    Each mask writes predictions.csv and an atomic, checksummed metrics.json in
    output/<mask_id>/. The caller must dedicate output to one fixed checkpoint.
    For interrupted evaluations the same call resumes already verified masks.
    Expected is an optional mapping {mask_id: {dataset: [correct by exit]}}.
    Returns a dictionary of the complete metrics records keyed by mask ID.
    """
    import torch

    output = Path(output)
    masks = list(masks)
    for spec in masks:
        _validate_mask(spec)
    if not masks or len({m["id"] for m in masks}) != len(masks):
        raise ValueError("Missing or duplicate mask identifiers")
    fingerprints, refs = _dataset_fingerprints(data)
    output.mkdir(parents=True, exist_ok=True)
    batch_profile,cache_source=_test_performance_profile(output,base,expected)
    print("EVAL_BATCH",batch_profile,flush=True)
    letter_tokens = torch.tensor(base["letter_ids"], device="cuda")
    model.eval()
    result = {}
    with torch.inference_mode():
        for spec in masks:
            mask_id = spec["id"]
            mask_dir = output / mask_id
            mask_dir.mkdir(exist_ok=True)
            completed = _resume(mask_dir, spec, fingerprints, refs, expected)
            if completed is not None:
                result[mask_id] = completed
                print("mask already verified", mask_id, flush=True)
                continue
            cached=_reuse_base_prediction(cache_source,mask_dir,spec,fingerprints,refs,expected)
            if cached is not None:
                result[mask_id]=cached
                print("mask reused",mask_id,cached["elapsed_seconds"],"seconds",flush=True)
                continue

            start = time.monotonic()
            controller.set_mask(spec["loops"], spec["layers"], scale=spec["scale"])
            all_rows = []
            for name, items in data.items():
                rows = []
                for i, batch in enumerate(batches(items,batch_profile["max_batch_size"],batch_profile["max_padded_tokens"])):
                    # A full-vocab official readout across all end positions is
                    # unnecessarily large for a very big batch.
                    if i==0 and len(batch)>24:
                        _score_batch(model,batch[:8],letter_tokens,check=True)
                        check=False
                    else:
                        check=i==0
                    rows.extend(_score_batch(model,batch,letter_tokens,check=check))
                verify_rows(rows, len(items))
                ordered = [dict(dataset=name, **r) for r in sorted(rows, key=lambda r: r["item"])]
                all_rows.extend(ordered)
                print("mask", mask_id, name, summarize(ordered)["correct"], flush=True)
            metrics = _summaries(all_rows, refs)
            _check_expected(mask_id, metrics, expected)
            path = mask_dir / "predictions.csv"
            temporary = path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="") as file:
                writer = csv.DictWriter(file, ROW_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(all_rows)
            temporary.replace(path)
            record = dict(mask=spec, data=fingerprints, datasets=metrics,
                          predictions_sha256=_file_sha256(path),
                          elapsed_seconds=round(time.monotonic() - start, 2),
                          batch_profile=batch_profile,
                          official_exit4_check="first batch (or its first eight items for large batches) passed")
            _atomic_json(mask_dir / "metrics.json", record)
            result[mask_id] = record
            print("mask complete", mask_id, record["elapsed_seconds"], "seconds", flush=True)
    _atomic_json(output / "metrics.json", result)
    return result
