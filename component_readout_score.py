"""Score altered recurrent exit states using Ouro's original MCQ readout."""

from collections import defaultdict

import torch

from mcq import LETTERS


@torch.inference_mode()
def score_states(head, states, probes, letter_ids, batch_size=256, return_items=False):
    """Read out every exit and aggregate answer metrics by test dataset.

    The states are [question, exit, hidden width], after the exit norm.
    Each chunk is projected in the original head dtype, then conditional
    choice NLL and full-vocabulary NLL are evaluated in float32, just as in
    masked_eval._score_batch. The batch size caps number of projected states
    (not questions). Returns (metrics rows, optional per-item rows).
    """
    if states.ndim != 3 or states.shape != (len(probes), 4, head.weight.shape[1]):
        raise ValueError(f"Expected [{len(probes)}, 4, {head.weight.shape[1]}] states")
    if not probes or batch_size < 1:
        raise ValueError("No observations or invalid batch size")
    if len(letter_ids) != len(LETTERS) or len(set(map(int, letter_ids))) != len(LETTERS):
        raise ValueError("Expected distinct token IDs for A through E")

    by_dataset = defaultdict(list)
    seen = set()
    option_counts = []
    golds = []
    for index, probe in enumerate(probes):
        dataset = probe["dataset"]
        item = probe["item"]
        gold = probe["gold"]
        choices = int(probe["choices"])
        if (dataset, item) in seen:
            raise ValueError(f"Duplicate observation {dataset}/{item}")
        if not 3 <= choices <= len(LETTERS) or gold not in LETTERS[:choices] or len(gold) != 1:
            raise ValueError(f"Invalid MCQ at {dataset}/{item}")
        seen.add((dataset, item))
        by_dataset[dataset].append(index)
        option_counts.append(choices)
        golds.append(LETTERS.index(gold))

    device = head.weight.device
    dtype = head.weight.dtype
    letter_tokens = torch.tensor(letter_ids, dtype=torch.long, device=device)
    if torch.any(letter_tokens < 0) or torch.any(letter_tokens >= head.weight.shape[0]):
        raise ValueError("Letter token IDs out of vocabulary")
    flat = states.reshape(-1, states.shape[-1])
    counts = torch.tensor(option_counts, device=device).repeat_interleave(4)
    gold_indices = torch.tensor(golds, device=device).repeat_interleave(4)
    letters = torch.arange(len(LETTERS), device=device)
    predictions = torch.empty(len(flat), dtype=torch.long, device=device)
    losses = torch.empty((len(flat), 2), dtype=torch.float32, device=device)
    for start in range(0, len(flat), batch_size):
        end = min(start + batch_size, len(flat))
        logits = head(flat[start:end].to(device=device, dtype=dtype)).float()
        scores = logits[:, letter_tokens]
        targets = scores.gather(1, gold_indices[start:end, None]).squeeze(1)
        masked = scores.masked_fill(letters[None] >= counts[start:end, None], -torch.inf)
        predictions[start:end] = masked.argmax(dim=1)
        losses[start:end, 0] = torch.logsumexp(masked, dim=1) - targets
        losses[start:end, 1] = torch.logsumexp(logits, dim=1) - targets

    if not bool(torch.isfinite(losses).all()) or bool((losses < -1e-5).any()):
        raise ValueError("Invalid component-readout NLL")
    if bool((losses[:, 1] + 1e-5 < losses[:, 0]).any()):
        raise ValueError("Full-vocabulary NLL below choice NLL")
    losses = losses.clamp_min(0).reshape(len(probes), 4, 2).cpu().double()
    predictions = predictions.reshape(len(probes), 4).cpu()
    gold_indices = torch.tensor(golds)
    hits = predictions == gold_indices[:, None]

    metrics_rows = []
    item_rows = []
    for dataset, indices in by_dataset.items():
        subset_loss = losses[indices]
        subset_hits = hits[indices]
        n = len(indices)
        mean_nll = subset_loss.mean(dim=0)
        mean_probability = (-subset_loss).exp().mean(dim=0)
        correct = subset_hits.sum(dim=0).tolist()
        for t in range(4):
            metrics_rows.append(
                dict(dataset=dataset, exit=t + 1, n=n, correct=correct[t],
                     accuracy=correct[t] / n,
                     mean_choice_probability=float(mean_probability[t, 0]),
                     mean_full_probability=float(mean_probability[t, 1]),
                     choice_nll=float(mean_nll[t, 0]), full_nll=float(mean_nll[t, 1]))
            )
    if return_items:
        loss_values = losses.tolist()
        pred_values = predictions.tolist()
        hit_values = hits.tolist()
        for i, probe in enumerate(probes):
            for t in range(4):
                item_rows.append(
                    dict(dataset=probe["dataset"], item=probe["item"], exit=t + 1,
                         correct=int(hit_values[i][t]), pred=LETTERS[pred_values[i][t]],
                         gold=probe["gold"], choice_nll=loss_values[i][t][0],
                         full_nll=loss_values[i][t][1])
                )
    return metrics_rows, item_rows
