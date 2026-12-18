"""Train residual linear answer-logit heads on train, select on independent dev."""
import torch
import torch.nn.functional as F

PENALTIES = (.01, .1, 1.0)
STEPS = 80
VALIDATE_EVERY = 10


def _correction(features, weight, bias):
    """Keep the mean shift across the five answer-letter logits at zero."""
    shift = features @ weight + bias[:, None, :]
    return shift - shift.mean(dim=-1, keepdim=True)


def _loss_by_loop(source, shift, target, mask):
    logp = F.log_softmax((source + shift).masked_fill(~mask[None], -1e9), dim=-1)
    return -(target * logp).sum(-1).mean(-1)


def fit_large_choice(
    train_h: torch.Tensor,
    dev_h: torch.Tensor,
    test_h: torch.Tensor,
    train_source_logits: torch.Tensor,
    dev_source_logits: torch.Tensor,
    train_target_prob: torch.Tensor,
    dev_target_prob: torch.Tensor,
    train_mask: torch.Tensor,
    dev_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[tuple[float, int, float]]]:
    """Fit four independent affine logit corrections.

    Inputs use [question, exit, feature] and [question, exit, letter] layouts.
    The target distribution can be frozen-teacher probabilities or one-hot gold
    labels. Fit normalization and parameters on train, and select the penalty
    and checkpoint independently per exit using dev cross entropy. No test
    labels or test statistics enter either fitting or selection.
    """
    if train_h.ndim != 3 or train_h.shape[1] != 4:
        raise ValueError("Expected train hidden states [N,4,D]")
    if any(x.ndim != 3 or x.shape[1:] != train_h.shape[1:] for x in (dev_h, test_h)):
        raise ValueError("Train/dev/test features must share exit and feature dimensions")
    for h, source, target, mask in (
        (train_h, train_source_logits, train_target_prob, train_mask),
        (dev_h, dev_source_logits, dev_target_prob, dev_mask),
    ):
        if len(h) == 0 or source.shape != (len(h), 4, 5) or target.shape != source.shape:
            raise ValueError("Invalid train/dev logit or probability shape")
        if mask.shape != (len(h), 5) or not bool(mask.any(dim=1).all()):
            raise ValueError("Each question must have at least one valid answer letter")
    device = train_h.device

    # Work with ordinary detached tensors even when invoked by an inference
    # runner. Shape [4,N,D] keeps all four independent heads vectorized.
    with torch.inference_mode(False), torch.enable_grad():
        train = train_h.detach().to(dtype=torch.float32).transpose(0, 1).contiguous()
        mean = train.mean(dim=1, keepdim=True)
        x = train - mean
        scale = x.square().sum(-1).mean(1).sqrt().clamp_min(1e-6)[:, None, None]
        x.div_(scale)
        dev_x = (dev_h.detach().to(device=device, dtype=torch.float32).transpose(0, 1) - mean) / scale
        test_x = (test_h.detach().to(device=device, dtype=torch.float32).transpose(0, 1) - mean) / scale

        source = train_source_logits.detach().to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
        target = train_target_prob.detach().to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
        mask = train_mask.detach().to(device=device, dtype=torch.bool).clone()
        dev_source = dev_source_logits.detach().to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
        dev_target = dev_target_prob.detach().to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
        dev_mask = dev_mask.detach().to(device=device, dtype=torch.bool).clone()

        best_loss = torch.full((4,), float("inf"), device=device)
        best_w = torch.zeros((4, x.shape[-1], 5), device=device)
        best_b = torch.zeros((4, 5), device=device)
        best_penalty = torch.zeros(4, device=device)
        best_step = torch.zeros(4, device=device, dtype=torch.int64)

        for penalty in PENALTIES:
            w = torch.nn.Parameter(torch.zeros_like(best_w))
            b = torch.nn.Parameter(torch.zeros_like(best_b))
            opt = torch.optim.Adam((w, b), lr=.03)
            for step in range(STEPS + 1):
                if step % VALIDATE_EVERY == 0 or step == STEPS:
                    with torch.no_grad():
                        val_loss = _loss_by_loop(
                            dev_source, _correction(dev_x, w, b), dev_target, dev_mask
                        )
                        improved = val_loss < best_loss
                        best_loss = torch.minimum(best_loss, val_loss)
                        # Avoid GPU synchronization associated with boolean indexing.
                        best_w = torch.where(improved[:, None, None], w.detach(), best_w)
                        best_b = torch.where(improved[:, None], b.detach(), best_b)
                        best_penalty = torch.where(improved, penalty, best_penalty)
                        best_step = torch.where(improved, step, best_step)
                if step == STEPS:
                    break
                shift = _correction(x, w, b)
                loss = _loss_by_loop(source, shift, target, mask).mean()
                loss = loss + penalty * shift.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        with torch.no_grad():
            predicted = _correction(test_x, best_w, best_b).transpose(0, 1).contiguous()

    fit = [
        (float(p), int(s), float(v))
        for p, s, v in zip(best_penalty.tolist(), best_step.tolist(), best_loss.tolist())
    ]
    return predicted, fit
