"""Time the matrix multiplies of one training step in fp16 and in int8, on the current GPU.

Training's matmuls come in three shapes per linear layer (tokens M, input width K, output width N): the forward
X[M,K] @ W[K,N], the input gradient dY[M,N] @ W.T[N,K], and the weight gradient X.T[K,M] @ dY[M,N]. For each, this
prints fp16 TFLOP/s, raw int8 TOP/s (torch._int_mm, int32 output), and the int8 rate including the work an int8
linear layer adds around it: per-row absmax scales, rounding to int8, and rescaling the int32 result, both as
separate PyTorch ops and fused by torch.compile (where Triton is installed). The fused number is what int8 training
could gain at best, before any loss in quality.

Usage:
  python scripts/bench_matmul.py [--tokens 4096] [--widths 384 768 1024]
"""

import argparse

import torch


def timed(fn, iters: int = 50) -> float:
    """Seconds per call, after warm-up."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1e3 / iters


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 values and per-row scales with x ~= q * scale."""
    scale = x.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-8) / 127
    return (x.float() / scale).round().to(torch.int8), scale


def int8_linear(a: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    """a[M,K] @ b_t[N,K].T with both operands quantized per row, the way an int8 layer would run in training."""
    qa, sa = quantize_rows(a)
    qb, sb = quantize_rows(b_t)
    return (torch._int_mm(qa, qb.T) * sa * sb.T).half()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096, help="tokens per micro-batch")
    ap.add_argument("--widths", type=int, nargs="+", default=[384, 768, 1024], help="model widths d_model")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch._dynamo.config.recompile_limit = 64  # one specialization per shape; the default 8 falls back to eager
    fused = torch.compile(int8_linear, dynamic=False)
    print(f"{torch.cuda.get_device_name(dev)}, torch {torch.__version__}")
    print(f"{'d':>5} {'layer':>5} {'matmul':>8} {'M':>6} {'K':>6} {'N':>6} | {'fp16 TF/s':>9} {'int8 TOP/s':>10} "
          f"{'+quant':>7} {'fused':>6} | {'raw x':>5} {'quant x':>7} {'fused x':>7}")
    m = args.tokens
    for d in args.widths:
        for layer, k, n in [("attn", d, d), ("fc", d, 4 * d), ("proj", 4 * d, d)]:
            for kind, (mm, kk, nn) in [("forward", (m, k, n)), ("grad_in", (m, n, k)), ("grad_w", (k, m, n))]:
                a = torch.randn(mm, kk, device=dev, dtype=torch.float16)
                b = torch.randn(kk, nn, device=dev, dtype=torch.float16)
                b_t = b.T.contiguous()
                qa, qb = a.to(torch.int8), b_t.to(torch.int8).T
                flops = 2 * mm * kk * nn
                t16 = timed(lambda: a @ b)
                try:
                    t8 = timed(lambda: torch._int_mm(qa, qb))
                    t8q = timed(lambda: int8_linear(a, b_t))
                except RuntimeError as e:
                    print(f"int8 matmul unavailable: {e}")
                    return
                t8f = float("nan")
                if fused is not None:
                    try:
                        t8f = timed(lambda: fused(a, b_t))
                    except Exception as e:  # torch.compile raises several error types when Triton is missing
                        print(f"torch.compile unavailable ({type(e).__name__}); fused column skipped")
                        fused = None
                print(f"{d:5d} {layer:>5} {kind:>8} {mm:6d} {kk:6d} {nn:6d} | {flops / t16 / 1e12:9.1f} "
                      f"{flops / t8 / 1e12:10.1f} {flops / t8q / 1e12:7.1f} {flops / t8f / 1e12:6.1f} | "
                      f"{t16 / t8:5.2f} {t16 / t8q:7.2f} {t16 / t8f:7.2f}")


if __name__ == "__main__":
    main()
