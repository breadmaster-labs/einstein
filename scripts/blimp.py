"""Score a trained checkpoint on BLiMP: overall accuracy and the weakest paradigms.

Needs data/blimp.tsv from scripts/prepare_blimp.py.

Usage:
  python scripts/blimp.py runs/<run>/model.pt
"""

import argparse
import os
import sys
import time

import torch
from tokenizers import Tokenizer

# Run as a file from the repository root, where `bm` is not on the import path by default.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm.data import load_meta
from bm.evaluate import BLIMP_PATH, blimp_accuracy, load_blimp
from bm.models import model_from_config
from bm.runtime import setup_runtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--blimp", default=BLIMP_PATH)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rt = setup_runtime()
    ckpt = torch.load(args.checkpoint, map_location=rt.device)
    data_dir = ckpt["run_config"]["data"]
    tokenizer = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
    model = model_from_config(ckpt["model_name"], ckpt["config"]).to(rt.device)
    model.load_state_dict(ckpt["model"])

    pairs = load_blimp(args.blimp)
    t0 = time.perf_counter()
    acc, by_paradigm = blimp_accuracy(model, pairs, tokenizer, load_meta(data_dir)["eot_id"], rt.device, rt.autocast)
    seconds = time.perf_counter() - t0
    print("weakest paradigms:")
    for paradigm, score in sorted(by_paradigm.items(), key=lambda kv: kv[1])[:10]:
        print(f"  {score:6.1%}  {paradigm}")
    # Last, because the job queue's status shows a job's final line.
    print(f"blimp {acc:.2%} on {len(pairs):,} pairs ({seconds:.1f} s)")


if __name__ == "__main__":
    main()
