"""Run the fixed test conversations in chat/eval_conversations.jsonl through a chat model and write the transcripts as
Markdown, for judging chat behaviour by reading and for comparing chat fine-tuning runs side by side.

The user turns of each conversation are fixed; the model's replies are sampled and stay in the history, as in chat.py.
Each conversation is run several times, since one sample says little about a model that samples.

Usage:
  python scripts/chat_eval.py runs/<sft run>/model.pt                # writes runs/<sft run>/chat_eval.md
  python scripts/chat_eval.py runs/<sft run>/model.pt --samples 5 --temperature 0.7
"""

import argparse
import json
import os
import sys

import torch

# Run as a file from the repository root, where `bm` is not on the import path by default.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm.chat import CHAT_DIR, encode_chat
from bm.generate import load_for_generation, stream
from bm.runtime import setup_runtime

CONVERSATIONS = os.path.join(CHAT_DIR, "eval_conversations.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="model.pt of a chat fine-tuned run")
    ap.add_argument("--conversations", default=CONVERSATIONS)
    ap.add_argument("--samples", type=int, default=3, help="runs of each conversation")
    ap.add_argument("--max-reply", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=0.4, help="the terminal chat's default")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="Markdown file to write (default: chat_eval.md beside the checkpoint)")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), "chat_eval.md")

    rt = setup_runtime()
    torch.manual_seed(args.seed)
    model, tokenizer, meta = load_for_generation(args.checkpoint, rt.device)
    eot, end = meta["eot_id"], meta["special_tokens"]["<|end|>"]
    assistant = tokenizer.token_to_id("<|assistant|>")
    with open(args.conversations, encoding="utf-8") as f:
        tests = [json.loads(line) for line in f if line.strip()]

    lines = [f"# Chat evaluation of `{args.checkpoint}`", "",
             f"{len(tests)} conversations, {args.samples} samples each, temperature {args.temperature}, "
             f"top-k {args.top_k}, no-repeat n-gram {args.no_repeat_ngram}.", ""]
    for test in tests:
        lines += [f"## {test['category']} / {test['id']}", ""]
        if test.get("system"):
            lines += [f"*system:* {test['system']}", ""]
        for sample in range(args.samples):
            lines += [f"**sample {sample + 1}**", ""]
            messages = [{"role": "system", "content": test["system"]}] if test.get("system") else []
            for turn in test["turns"]:
                messages.append({"role": "user", "content": turn})
                ids = torch.tensor([encode_chat(tokenizer, messages)[0] + [assistant]], device=rt.device)
                reply = [t for t in stream(model, ids, args.max_reply, args.temperature, args.top_k,
                                           stop_ids=(eot, end), autocast=rt.autocast,
                                           no_repeat_ngram=args.no_repeat_ngram) if t not in (eot, end)]
                text = tokenizer.decode(reply).strip()
                messages.append({"role": "assistant", "content": text})
                quoted = "\n".join("> " + line for line in text.splitlines()) or "> (empty)"
                lines += [f"**user:** {turn}", "", quoted, ""]
        print(f"{test['id']} done", flush=True)

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
