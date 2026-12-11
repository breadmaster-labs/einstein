"""Generate text from a trained checkpoint.

Usage:
  python sample.py runs/<run>/model.pt "Once upon a time"
  python sample.py runs/<run>/model.pt "What is your favorite season?" --chat
  python sample.py runs/<run>/checkpoint.pt "Once upon a time"    # a run still in training

For a back-and-forth conversation, use chat.py.
"""

import argparse
import sys

import torch

from bm.generate import generate, load_for_generation
from bm.runtime import setup_runtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("prompt")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--no-repeat-ngram", type=int, default=4, help="never repeat an n-token sequence (0 = off)")
    ap.add_argument("--chat", action="store_true",
                    help="send the prompt as a user turn and print the assistant's reply")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rt = setup_runtime()
    model, tokenizer, meta = load_for_generation(args.checkpoint, rt.device)

    eot, end = meta["eot_id"], meta["special_tokens"]["<|end|>"]
    prompt = f"<|user|>{args.prompt}<|end|><|assistant|>" if args.chat else args.prompt
    prompt_ids = [eot] + tokenizer.encode(prompt).ids
    for _ in range(args.n):
        ids = torch.tensor([prompt_ids], device=rt.device)
        out = generate(model, ids, args.tokens, args.temperature, args.top_k, stop_ids=(eot, end),
                       autocast=rt.autocast, no_repeat_ngram=args.no_repeat_ngram)
        # In chat mode only the reply is printed; otherwise the prompt and its continuation.
        print(tokenizer.decode(out[0, len(prompt_ids) if args.chat else 1 :].tolist()))
        print("---")


if __name__ == "__main__":
    main()
