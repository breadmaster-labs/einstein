"""Download BLiMP (67 paradigms of 1,000 grammatical/ungrammatical minimal pairs) into one TSV file.

Each line is: paradigm <TAB> grammatical sentence <TAB> ungrammatical sentence.
train.py and scripts/blimp.py score models on it (see bm/evaluate.py).

Usage:
  python scripts/prepare_blimp.py
"""

import argparse
import os

from datasets import get_dataset_config_names, load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/blimp.tsv")
    ap.add_argument("--dataset", default="nyu-mll/blimp")
    args = ap.parse_args()

    paradigms = get_dataset_config_names(args.dataset)
    lines = []
    for paradigm in paradigms:
        for row in load_dataset(args.dataset, paradigm, split="train"):
            good, bad = row["sentence_good"].strip(), row["sentence_bad"].strip()
            assert not any(c in s for s in (good, bad) for c in "\t\n"), "sentences must fit the TSV format"
            lines.append(f"{paradigm}\t{good}\t{bad}\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    print(f"wrote {len(lines):,} pairs from {len(paradigms)} paradigms to {args.out}")


if __name__ == "__main__":
    main()
