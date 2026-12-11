"""Soft-capped cross-entropy for the LM head, fused by hand into one autograd.Function.

For a small model the training loss over the (tokens x vocab) logits is mostly memory traffic. Plain autograd over
`cap * tanh(h @ W.T)` and `cross_entropy` makes ~23 full passes over the logits per micro-batch and keeps several
full-size tensors for backward. Here the gradient with respect to the pre-tanh logits is built in place during the
forward pass, and the per-token factors (softmax normalizer, upstream gradient) are folded into the small
(tokens x d_model) operands of the two backward matmuls: ~15 passes and one saved full-size tensor.

The same loss can run as a sampled softmax over a subset of the vocabulary (see `sample_columns`), which shrinks the
logits and every pass over them by V / n.

`CopyMixture` is the loss of the copy pointer's mixture with the LM head (`CopyHead` in bm/models/baseline.py), fused
for a different reason: its tensors are small, and a d6 step is limited by kernel launches, of which plain autograd
spends ~80 per micro-batch on the pointer.
"""

import math

import torch


class SoftcapCrossEntropy(torch.autograd.Function):
    """Per-token cross-entropy of the logits cap * tanh(h @ weight.T). h: (N, d), weight: (V, d), targets: (N,).

    With `columns` (n,) and `log_weight` (n,), only those rows of weight are scored, each logit plus its log-weight,
    and targets must all be among the columns.
    """

    @staticmethod
    def forward(ctx, h, weight, targets, cap, columns, log_weight):
        vocab_size = weight.size(0)
        if columns is not None:
            weight = weight.index_select(0, columns)
            position = torch.full((vocab_size,), -1, dtype=torch.long, device=columns.device)
            position[columns] = torch.arange(columns.numel(), device=columns.device)
            targets = position[targets]
        t = (h @ weight.t()).tanh_()
        acc = torch.promote_types(t.dtype, torch.float32)
        tgt = targets[:, None]
        t_tgt = t.gather(1, tgt).to(acc)
        # Unshifted, the terms exp(cap * t) of a row sum to at most V * e^cap (sampled columns too, since their
        # weights sum to at most V). Where that fits in the dtype (bf16 and fp32 at cap = 15) no shift is needed.
        # fp16 tops out at ~e^11, so there each row is shifted by its max as in a standard softmax, keeping every
        # term <= 1 and the sum <= V; that costs two more passes. A fixed shift by cap would instead push most terms
        # of a flat row below fp16's range. With log-weights the shift is a bound on the row max, within the spread
        # of the log-weights (a few nats) of it.
        if cap + math.log(vocab_size) < math.log(torch.finfo(t.dtype).max):
            z = torch.mul(t, cap)
            shift = 0.0
        else:
            row_max = cap * t.amax(1, keepdim=True)
            if log_weight is not None:
                row_max = row_max + log_weight.amax()
            z = torch.add(-row_max, t, alpha=cap)
            shift = row_max.squeeze(1).to(acc)
        if log_weight is not None:
            z += log_weight
        s = z.exp_()
        denom = s.sum(1, dtype=acc)
        loss = denom.log() + shift - cap * t_tgt.squeeze(1)

        # d loss / d (h @ W.T) = cap * (1 - t^2) * (s / denom - onehot). g holds that times denom / cap; the
        # per-row factor cap / denom is applied in backward to the small operands.
        s_tgt = s.gather(1, tgt).to(acc)
        g = s.addcmul_(s, t.square_(), value=-1)
        # The target entry is written from full-precision values: s_tgt - denom cancels when the target's probability
        # is near 1, and adding a rounded -denom to a rounded s_tgt would lose that difference.
        g.scatter_(1, tgt, ((1 - t_tgt.square()) * (s_tgt - denom[:, None])).to(g.dtype))
        ctx.save_for_backward(g, h, weight, denom, columns)
        ctx.cap, ctx.vocab_size = cap, vocab_size
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        g, h, weight, denom, columns = ctx.saved_tensors
        row = (grad_loss * ctx.cap / denom).to(g.dtype)[:, None]
        grad_weight = g.t() @ (h * row)
        if columns is not None:
            grad_weight = grad_weight.new_zeros(ctx.vocab_size, grad_weight.size(1)).index_copy_(0, columns, grad_weight)
        return (g @ weight) * row, grad_weight, None, None, None, None


def softcap_cross_entropy(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, cap: float,
                          columns: torch.Tensor | None = None, log_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Per-token losses of the logits cap * tanh(h @ weight.T), computed in the autocast dtype if one is active.

    h: (..., d) with the cap already divided out, weight: (V, d), targets: (...). Passing `columns` and `log_weight`
    from `sample_columns` gives the sampled-softmax loss. Returns fp32 (or fp64) losses of shape (N,).
    """
    device = h.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else h.dtype
    h, weight = h.reshape(-1, h.size(-1)).to(dtype), weight.to(dtype)
    return SoftcapCrossEntropy.apply(h, weight, targets.reshape(-1), cap, columns, log_weight)


def sample_columns(targets: torch.Tensor, counts: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Picks n vocabulary columns for a sampled softmax over one batch, and their log importance weights.

    The columns come from three classes in priority order: every distinct target, the n / 2 ids with the highest
    `counts` (V,), then the rest. Within the class where the n slots run out, columns are drawn uniformly without
    replacement, so weighting each column by (class size / columns taken from the class) makes the weighted sum of
    exp-logits an unbiased estimate of the full softmax normalizer. Targets keep weight 1 and must all fit, so n has
    to exceed the batch's distinct targets. Rare ids stay represented through the random tail; dropping them would
    let their logits drift up, since they would never receive a negative gradient. Fixed shapes, no host sync.
    """
    device = counts.device
    vocab_size = counts.numel()
    cls = torch.zeros(vocab_size, dtype=torch.long, device=device)
    cls[counts.topk(n // 2, sorted=False).indices] = 1
    cls[targets] = 2
    # Classes 2 apart, so a uniform draw rounded up to 1.0 cannot reach the next class.
    columns = (2 * cls + torch.rand(vocab_size, device=device)).topk(n, sorted=False).indices
    picked = cls[columns]
    size = torch.zeros(3, device=device).index_add_(0, cls, torch.ones(vocab_size, device=device))
    taken = torch.zeros(3, device=device).index_add_(0, picked, torch.ones(n, device=device))
    return columns, (size / taken.clamp(min=1)).log()[picked]


class CopyMixture(torch.autograd.Function):
    """Per-token loss -log p(y) of the mixture p(y) = (1 - g + g a_sink) p_lm(y) + g c(y), all in fp32.

    Inputs: scores (B, T, W) over the window positions (masked ones a large negative number), the sink logit (scalar),
    match (B, T, W), true where a position proposes the target, gate logits z (B, T) with g = sigmoid(z), and the LM
    head's per-token loss ce (B, T) = -log p_lm(y). With E = exp(scores - m) for a row shift m, Z = sum E +
    exp(sink - m), a_sink = exp(sink - m) / Z and c = (sum of E over matches) / Z. Masked positions have E = 0 exactly,
    so they need no further masking, and a target absent from the window gives c = 0.

    Backward, with u = -grad / p and keep = 1 - g (1 - a_sink):
        d ce     = grad * keep * p_lm / p
        d z      = u * g (1 - g) * (c - (1 - a_sink) p_lm)
        d scores = u * g / Z * E * (match - c - p_lm a_sink)
        d sink   = sum of u * g * a_sink * (p_lm (1 - a_sink) - c)
    Also returns the effective copy weight g (1 - a_sink), a diagnostic without gradient.
    """

    @staticmethod
    def forward(ctx, scores, sink, match, z, ce):
        shift = torch.maximum(scores.amax(-1), sink)
        e = (scores - shift[..., None]).exp_()
        sink_e = (sink - shift).exp()
        Z = e.sum(-1) + sink_e
        a_sink = sink_e / Z
        c = torch.where(match, e, 0).sum(-1) / Z
        g = z.sigmoid()
        p_lm = (-ce).exp()
        keep = 1 - g * (1 - a_sink)
        p = keep * p_lm + g * c
        ctx.save_for_backward(e, match, Z, a_sink, c, g, p_lm, keep, p)
        gate = g * (1 - a_sink)
        ctx.mark_non_differentiable(gate)
        return -p.log(), gate

    @staticmethod
    def backward(ctx, grad, _):
        e, match, Z, a_sink, c, g, p_lm, keep, p = ctx.saved_tensors
        u = -grad / p
        d_ce = grad * keep * p_lm / p
        d_z = u * g * (1 - g) * (c - (1 - a_sink) * p_lm)
        row = (u * g / Z)[..., None]
        beta = (c + p_lm * a_sink)[..., None]
        d_scores = e * torch.where(match, row * (1 - beta), -row * beta)
        d_sink = (u * g * a_sink * (p_lm * (1 - a_sink) - c)).sum()
        return d_scores, d_sink, None, d_z, d_ce
