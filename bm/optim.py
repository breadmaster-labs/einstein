"""Optimizers: Muon for hidden weight matrices, AdamW for everything else.

Muon takes the momentum-averaged gradient of each 2D weight matrix and replaces
it with the nearest (semi-)orthogonal matrix, computed with a few Newton-Schulz
iterations. Every direction in the update then gets a similar step size.
Embeddings, the LM head and scalar parameters don't suit this, so they use AdamW.
"""

import torch
import torch.nn as nn

from bm.runtime import has_native_bf16


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int, dtype: torch.dtype) -> torch.Tensor:
    # Quintic iteration with coefficients tuned to converge quickly from a normalized start.
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon with Nesterov momentum and decoupled weight decay.

    Each update has a fixed spectral size, so without decay the weight norms grow steadily for as long as the learning
    rate stays high. The network is scale-invariant (every block reads a normed input), so the loss never pushes back,
    and the block outputs grow with the weights until they overflow fp16 (max 65,504) on GPUs without bf16: the d8
    preset reached 39k in its last MLP after 217M tokens at full learning rate. Decay `p -= lr * wd * p` holds the norms
    at an equilibrium instead.

    The growth also acts as a learning-rate decay (each fixed-size update is smaller relative to a larger weight), and
    strong decay gives that up: at 400M tokens with a flat schedule, d8 reached 1.0933 bpb without decay, 1.0976 at
    wd 0.01, 1.1075 at 0.03 and 1.1297 at 0.1, with the largest block output at 57k, 19k, 5.7k and 0.5k. The harness
    default of 0.01 keeps about 3x headroom below the fp16 limit at no measurable cost at 200M tokens.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay))
        device = self.param_groups[0]["params"][0].device
        self.ns_dtype = torch.bfloat16 if has_native_bf16(device) else torch.float32

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"])
                update = zeropower_via_newtonschulz5(g, group["ns_steps"], self.ns_dtype)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.to(p.dtype), alpha=-group["lr"] * scale)


def build_optimizers(model: nn.Module, matrix_lr=0.02, embed_lr=0.2, head_lr=0.004, scalar_lr=0.04, muon_wd=0.0):
    """Split parameters into Muon (hidden matrices) and AdamW (embeddings, head, scalars).

    AdamW learning rates for embeddings and head are scaled by 1/sqrt(d_model/768),
    so the same defaults work across model widths.
    """
    embed_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    embed, head, matrix, scalar = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in embed_ids:
            embed.append(p)
        elif name.startswith("lm_head"):
            head.append(p)
        elif p.ndim >= 2:
            matrix.append(p)
        else:
            scalar.append(p)

    d_model = model.config.d_model
    scale = (d_model / 768) ** -0.5
    adam_groups = [
        dict(params=embed, lr=embed_lr * scale),
        dict(params=head, lr=head_lr * scale),
        dict(params=scalar, lr=scalar_lr),
    ]
    adam_groups = [g for g in adam_groups if g["params"]]
    fused = next(model.parameters()).is_cuda
    adam = torch.optim.AdamW(adam_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, fused=fused)
    optimizers = [adam]
    if matrix:
        optimizers.append(Muon(matrix, lr=matrix_lr, momentum=0.95, weight_decay=muon_wd))
    for opt in optimizers:
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]
    return optimizers
