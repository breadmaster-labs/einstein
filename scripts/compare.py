"""Summarize experiment results: mean and spread of val bits-per-byte per tag, and mean BLiMP accuracy.

Usage:
  python scripts/compare.py              # all runs
  python scripts/compare.py --budget 10  # only 10-minute runs
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results.jsonl")
    ap.add_argument("--budget", type=float, default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    groups = defaultdict(list)
    with open(args.results) as f:
        for line in f:
            r = json.loads(line)
            if args.budget is not None and r["budget_min"] != args.budget:
                continue
            # Time budgets mean different amounts of training on different GPUs, so group by GPU too.
            # Entries without a gpu field come from the local RTX 3050.
            gpu = r.get("gpu", "NVIDIA GeForce RTX 3050 Laptop GPU")
            groups[(r["tag"], r["budget_min"], r["max_tokens"], gpu)].append(r)

    rows = []
    for (tag, budget, max_tokens, gpu), runs in groups.items():
        bpbs = [r["val_bpb"] for r in runs]
        # Runs without the BLiMP file, and runs from before BLiMP was scored, have no score.
        blimps = [r["blimp"] for r in runs if r.get("blimp") is not None]
        rows.append(dict(
            tag=tag,
            gpu=gpu.removeprefix("NVIDIA ").removeprefix("GeForce "),
            budget=f"{budget:g}m" if budget else f"{max_tokens / 1e6:g}M tok",
            n=len(runs),
            bpb=statistics.mean(bpbs),
            sd=statistics.stdev(bpbs) if len(bpbs) > 1 else float("nan"),
            params=runs[0]["n_params"] / 1e6,
            tok_s=statistics.mean(r["tok_per_s"] for r in runs) / 1e3,
            tokens=statistics.mean(r["tokens"] for r in runs) / 1e6,
            blimp=statistics.mean(blimps) if blimps else None,
        ))
    rows.sort(key=lambda r: (r["gpu"], r["budget"], r["bpb"]))

    width = max([len(r["tag"]) for r in rows] + [3])
    gpu_width = max([len(r["gpu"]) for r in rows] + [3])
    print(f"{'tag':<{width}}  {'gpu':<{gpu_width}}  budget    n  val bpb   ± sd    params  k tok/s  M tokens   blimp")
    for r in rows:
        print(f"{r['tag']:<{width}}  {r['gpu']:<{gpu_width}}  {r['budget']:<8} {r['n']:>2}  {r['bpb']:.4f}  "
              f"{r['sd']:.4f}  {r['params']:6.2f}M  {r['tok_s']:7.1f}  {r['tokens']:8.1f}  "
              + (f"{r['blimp']:6.2%}" if r["blimp"] is not None else "      -"))


if __name__ == "__main__":
    main()
