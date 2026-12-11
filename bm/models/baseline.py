"""Tuned baseline: a modern decoder-only transformer.

Every new architecture has to beat this one at the same training budget.
It uses only ideas with solid evidence at small scale:

- RMSNorm (no learned weight), pre-norm residual blocks
- Rotary position embeddings
- QK-norm (normalize queries and keys before attention)
- ReLU^2 MLP
- Value residual: later layers mix in the first layer's attention values
- x0 mixing: each block can blend the original embedding back in
- Logit soft-capping, with a fused soft-capped training loss (bm/losses.py)
- Training loss in the autocast dtype (evaluation stays fp32)
- Sampled softmax (4,096 of the 16k columns) for the training loss, full softmax for the last 10% of training and
  for evaluation
- Zero-initialized output projections and LM head
- Bigram hash embedding: a hashed (previous, current) token table added before every block
- Value embeddings: token tables added to the attention values, each shared by a layer and its mirror
- Copy pointer: a one-head attention over the window whose weights become a distribution over the window's tokens,
  mixed with the LM head's distribution through a learned per-token gate; a second key set's positions propose
  the token after them

Each tweak has a config flag so it can be ablated.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from bm.losses import CopyMixture, sample_columns, softcap_cross_entropy

# Fraction of training after which a sampled-softmax run switches to the full softmax, so the head ends up calibrated
# for the full-softmax evaluation.
SAMPLED_SOFTMAX_UNTIL = 0.9


@dataclass
class BaselineConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    mlp_ratio: float = 4.0
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    logit_softcap: float = 15.0  # 0 disables
    tie_embeddings: bool = False
    qk_norm: bool = True
    value_residual: bool = True
    x0_mixing: bool = True
    fp32_train_loss: bool = False  # True upcasts the training logits and loss to fp32
    bigram_rows: int = 81920  # rows of the bigram hash table (5 x the 16k vocab); 0 disables
    value_embeds: int = 2  # value-embedding tables, table j feeding layers j and n_layers-1-j; 0 disables
    # Vocabulary columns in the sampled training loss, used with the fused loss (logit_softcap > 0 and
    # fp32_train_loss=False); 0 trains on the full softmax.
    sampled_softmax: int = 4096
    copy_dim: int = 64  # query/key width of the copy pointer; 0 disables it
    # A second set of copy candidates under the same softmax: position tau < t proposes the token after it.
    copy_next: bool = True


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def value_embed_index(cfg: BaselineConfig, layer_idx: int) -> int | None:
    """Value-embedding table used by a layer, or None. Tables are shared U-net style: layer j and its mirror."""
    j = min(layer_idx, cfg.n_layers - 1 - layer_idx)
    return j if j < cfg.value_embeds else None


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        # shape (1, T, 1, head_dim/2) to broadcast over (B, T, H, head_dim/2)
        self.register_buffer("cos", freqs.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        cos = self.cos[:, :T].to(x.dtype)
        sin = self.sin[:, :T].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: BaselineConfig, layer_idx: int):
        super().__init__()
        d = cfg.d_model
        assert d % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.qk_norm = cfg.qk_norm
        # Separate q/k/v so Muon orthogonalizes each matrix on its own.
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.rotary = Rotary(self.head_dim, cfg.max_seq_len, cfg.rope_base)
        self.use_vres = cfg.value_residual and layer_idx > 0
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))
        if value_embed_index(cfg, layer_idx) is not None:
            self.ve_lambda = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, v1, ve):
        B, T, C = x.shape
        shape = (B, T, self.n_heads, self.head_dim)
        q, k, v = self.q(x).view(shape), self.k(x).view(shape), self.v(x).view(shape)
        # Added before the value-residual mix, so v1 is exactly the values layer 0 attends over and the mix
        # interpolates between complete value sets. Layer 0's table thereby also reaches the middle layers via v1.
        if ve is not None:
            v = v + self.ve_lambda * ve.view(shape).type_as(v)
        if v1 is None:
            v1 = v
        elif self.use_vres:
            v = self.v_lambda * v + (1 - self.v_lambda) * v1
        if self.qk_norm:
            q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), v1


class MLP(nn.Module):
    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        hidden = int(cfg.mlp_ratio * cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: BaselineConfig, layer_idx: int):
        super().__init__()
        self.attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.x0_mixing = cfg.x0_mixing
        if self.x0_mixing:
            self.lambdas = nn.Parameter(torch.tensor([1.0, 0.0]))
        # Largest |output| of the attention and MLP projections during evaluation. They are computed in the autocast
        # dtype, so under fp16 this has to stay well below 65,504.
        self.register_buffer("out_max", torch.zeros(()), persistent=False)

    def forward(self, x, x0, v1, ve):
        if self.x0_mixing:
            x = self.lambdas[0] * x + self.lambdas[1] * x0
        a, v1 = self.attn(norm(x), v1, ve)
        x = x + a
        m = self.mlp(norm(x))
        x = x + m
        if not self.training:
            self.out_max = torch.maximum(self.out_max, torch.maximum(a.abs().amax(), m.abs().amax()).float())
        return x, v1


class CopyHead(nn.Module):
    """Copy pointer mixed with the LM head (Copy-Paste LM; modded-nanogpt PR #379).

    From the final normed state h, a single RMS-normed query q_t and keys k_tau give causal attention weights a_t(tau)
    over positions tau <= t plus a learned sink logit, and each position proposes its own token x_tau. A per-token gate
    g_t = sigmoid(w . h_t + b) decides how much to trust the pointer, and the sink's weight goes back to the LM head:

        p(y) = (1 - g + g a_sink) p_lm(y) + g c(y),    c(y) = sum over tau <= t with x_tau = y of a(tau)

    This sums to 1 over the vocabulary because the weights a(tau) and a_sink sum to 1.

    With `copy_next`, a second set of keys k'_tau (its own projection) adds candidates that propose the token after
    their position, x_tau+1, under the same softmax and gate: "what followed a context like this one". Those exist only
    for tau < t, because the one at tau = t would propose x_t+1, the target itself. The two sets are concatenated along
    the window axis, so c(y) sums the weights of both and the loss below is unchanged.

    The loss -log p(y_t) needs only the target's terms: p_lm(y) = exp(-ce) from the LM head's per-token loss ce, and
    c(y) from the pointer weights of the positions that propose y (`CopyMixture` in bm/losses.py, which derives the
    gradients). So any LM loss that returns per-token values composes unchanged: the fused soft-capped loss, the sampled
    softmax (whose estimate of p_lm then flows through the mixture), and the fp32 evaluation loss, where the result is
    exactly -log p(y) and bits-per-byte stays exact. Without targets the full mixed distribution is built by scattering
    a(tau) onto the vocabulary, for sampling.

    Scores and the mixture are computed in fp32 (the score matrix is tokens x window, small next to the logits), so the
    head behaves the same under bf16 and fp16 autocast. Future positions are masked with a large finite negative score,
    which keeps every intermediate finite and still gives them a weight of exactly 0.
    """

    MASKED = -1e4

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.scale = cfg.copy_dim ** -0.5
        self.q = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.k_next = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False) if cfg.copy_next else None
        self.gate = nn.Linear(cfg.d_model, 1, bias=False)
        # The pointer logits blow up on some seeds without QK-norm plus a learnable query gain (PR #379).
        self.q_gain = nn.Parameter(torch.tensor(1.0))
        self.sink = nn.Parameter(torch.tensor(0.0))
        # Starts the gate at sigmoid(-2) = 0.12: the pointer gets a training signal from the first step, while the LM
        # head keeps most of the weight.
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))
        ones = torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool)
        self.register_buffer("mask_bias", torch.zeros(ones.shape).masked_fill_(ones.triu(1), self.MASKED),
                             persistent=False)
        if cfg.copy_next:
            self.register_buffer("next_mask_bias", torch.zeros(ones.shape).masked_fill_(ones.triu(0), self.MASKED),
                                 persistent=False)
        # Sums over evaluation tokens of the effective copy weight g (1 - a_sink) and of the copy share of p(target).
        self.register_buffer("stat_sums", torch.zeros(3, dtype=torch.float64), persistent=False)

    def _pointer(self, h, idx):
        """Masked fp32 scores (B, T, W), the token each of the W candidates proposes (B, W), and gate logits (B, T).

        W is the window length T, or 2T with `copy_next`."""
        T = idx.size(1)
        q = norm(self.q(h)).float() * (self.q_gain * self.scale)
        k = norm(self.k(h)).float()
        bias, tokens = self.mask_bias[:T, :T], idx
        if self.k_next is not None:
            k = torch.cat([k, norm(self.k_next(h)).float()], 1)
            bias = torch.cat([bias, self.next_mask_bias[:T, :T]], 1)
            # The last position has no next token in the window; its candidate is always masked, so any id will do.
            tokens = torch.cat([idx, F.pad(idx[:, 1:], (0, 1))], 1)
        # Autocast would run the matmul in bf16/fp16; in fp32 it is still tiny (tokens x window x copy_dim).
        with torch.autocast(h.device.type, enabled=False):
            scores = torch.baddbmm(bias, q, k.transpose(1, 2))
        z = self.gate(h).float().squeeze(-1) + self.gate_bias
        return scores, tokens, z

    def mixed_loss(self, h, idx, targets, ce):
        """Per-token loss -log p(target) of the mixture, given the LM head's per-token loss ce, all (B, T)."""
        scores, tokens, z = self._pointer(h, idx)
        match = tokens[:, None, :] == targets[:, :, None]
        loss, gate = CopyMixture.apply(scores, self.sink, match, z, ce)
        if not self.training:
            with torch.no_grad():
                share = 1 - (loss - ce).exp() * (1 - gate)  # 1 - keep p_lm / p
                self.stat_sums += torch.stack([torch.tensor(gate.numel(), device=gate.device, dtype=torch.float64),
                                               gate.sum(dtype=torch.float64), share.sum(dtype=torch.float64)])
        return loss

    def mixed_logits(self, h, idx, logits):
        """Log-probabilities (B, T, V) of the mixture, given the LM head's logits."""
        scores, tokens, z = self._pointer(h, idx)
        weights = torch.cat([scores, self.sink.expand(*scores.shape[:2], 1)], -1).softmax(-1)
        g = z.sigmoid()[..., None]
        keep = 1 - g * (1 - weights[..., -1:])
        tokens = tokens[:, None, :].expand_as(scores)
        c = torch.zeros_like(logits, dtype=torch.float32).scatter_add_(2, tokens, weights[..., :-1])
        return (keep * logits.float().softmax(-1) + g * c).log()

    def stats(self) -> dict[str, float]:
        """Mean effective copy weight and mean copy share of p(target) over evaluation tokens since the last call."""
        n, gate, share = self.stat_sums.tolist()
        self.stat_sums.zero_()
        return dict(copy_gate=gate / max(n, 1), copy_share=share / max(n, 1))


class Baseline(nn.Module):
    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.config = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.bigram_rows:
            self.bigram_embed = nn.Embedding(cfg.bigram_rows, cfg.d_model)
            self.bigram_lambdas = nn.Parameter(torch.full((cfg.n_layers,), 0.1))
        assert cfg.value_embeds <= (cfg.n_layers + 1) // 2, "more value-embedding tables than layer pairs"
        self.value_embeds = nn.ModuleList(nn.Embedding(cfg.vocab_size, cfg.d_model) for _ in range(cfg.value_embeds))
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.copy_head = CopyHead(cfg) if cfg.copy_dim else None
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        if cfg.sampled_softmax:
            # How often each id has been a target, which ranks the frequent ids the sampled softmax always scores.
            self.register_buffer("target_counts", torch.zeros(cfg.vocab_size, dtype=torch.long), persistent=False)
        self.progress = 0.0  # fraction of training done, set by the harness
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self):
        for name, p in self.named_parameters():
            if name.startswith(("bigram_embed", "value_embeds")):
                # Zero, so the model starts out identical to the baseline and the table only holds what the loss puts
                # there; its gradient flows through the nonzero per-layer scales. Those start small (0.1) because
                # AdamW moves every table entry at the full embedding learning rate from the first step.
                nn.init.zeros_(p)
            elif name.startswith("embed"):
                std = 0.02 if self.config.tie_embeddings else 1.0
                nn.init.normal_(p, std=std)
            elif name.startswith("lm_head") or name == "copy_head.gate.weight":
                nn.init.zeros_(p)
            elif p.ndim == 2:
                if name.endswith("proj.weight"):
                    nn.init.zeros_(p)  # output projections start as identity residual
                else:
                    nn.init.normal_(p, std=0.5 * p.size(1) ** -0.5)

    def bigram_ids(self, idx: torch.Tensor) -> torch.Tensor:
        """Hash each (previous, current) token pair to a table row; row 0 is reserved for a window's first token."""
        # Multiplying by odd primes before the xor spreads frequent pairs across rows as evenly as random hashing.
        h = torch.bitwise_xor(36313 * idx[:, 1:], 27191 * idx[:, :-1]) % (self.config.bigram_rows - 1) + 1
        return F.pad(h, (1, 0))

    def forward(self, idx, targets=None, reduction="mean"):
        x = x0 = norm(self.embed(idx))
        bigram = self.bigram_embed(self.bigram_ids(idx)) if self.config.bigram_rows else None
        ves = [table(idx) for table in self.value_embeds]
        v1 = None
        for i, block in enumerate(self.blocks):
            if bigram is not None:
                x = x + self.bigram_lambdas[i] * bigram
            j = value_embed_index(self.config, i)
            x, v1 = block(x, x0, v1, None if j is None else ves[j])
        h = norm(x)
        cap = self.config.logit_softcap
        # cap * tanh(lm_head(h / cap)) is the same function as cap * tanh(lm_head(h) / cap), but divides the
        # (tokens x d_model) input instead of the (tokens x vocab) logits.
        head_in = h / cap if cap > 0 else h
        # The (tokens x vocab) logits and the loss on them are a large share of a small model's step, so training keeps
        # them in the autocast dtype. Evaluation always upcasts so bits-per-byte is exact.
        fp32_logits = not self.training or self.config.fp32_train_loss
        if targets is not None and cap > 0 and not fp32_logits:
            columns = log_weight = None
            if self.config.sampled_softmax and self.progress < SAMPLED_SOFTMAX_UNTIL:
                flat = targets.reshape(-1)
                self.target_counts.index_add_(0, flat, torch.ones_like(flat))
                columns, log_weight = sample_columns(flat, self.target_counts, self.config.sampled_softmax)
            loss = softcap_cross_entropy(head_in, self.lm_head.weight, targets, cap, columns, log_weight)
        else:
            logits = self.lm_head(head_in)
            if fp32_logits:
                logits = logits.float()
            if cap > 0:
                logits = cap * torch.tanh(logits)
            if targets is None:
                return logits if self.copy_head is None else self.copy_head.mixed_logits(h, idx, logits)
            # Autocast would otherwise run cross_entropy on an fp32 copy of the logits. The per-token losses are
            # averaged in fp32 because a bf16 mean is too coarse to log (its step is ~0.016 at a loss of 3).
            with torch.autocast(logits.device.type, enabled=False):
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction="none").float()
        if self.copy_head is not None:
            loss = self.copy_head.mixed_loss(h, idx, targets, loss.view(targets.shape)).view(-1)
        return loss.mean() if reduction == "mean" else loss

    def eval_stats(self) -> dict[str, float]:
        """Diagnostics gathered during evaluation since the last call."""
        stats = dict(out_max=max(block.out_max.item() for block in self.blocks))
        for block in self.blocks:
            block.out_max.zero_()
        if self.copy_head is not None:
            stats.update(self.copy_head.stats())
        return stats
