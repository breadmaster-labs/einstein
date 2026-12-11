"""Tokenize SmolTalk conversations for fine-tuning, with a mask that marks the assistant's replies.

Uses the tokenizer of an existing pretraining dataset and writes into its directory, or into --out to keep differently
filtered builds apart (finetune.py --data <out> takes only the chat files from there):
  sft_train.bin, sft_val.bin             uint16 token ids in the format of bm/chat.py
  sft_train_mask.bin, sft_val_mask.bin   uint8, 1 on the tokens the model learns to write (bm/chat.py)
  sft_meta.json                          the filters, and conversation and token counts per SmolTalk source

Training conversations come from SmolTalk's train split, validation from the start of its test split. The persona
conversations are not part of these files: finetune.py reads chat/persona.jsonl itself and mixes it in by weight, so
editing it needs no rebuild.

The filters apply to the training conversations only, so validation loss stays comparable across builds:
  --drop-roleplay        skips conversations that open by casting the assistant as a person ("You are a 40-year-old
                         baker…", 7% of SmolTalk), which teach a small model to claim a human life and other names
  --max-reply-words N    skips conversations with an assistant reply longer than N words (the median reply is
                         ~210 words; a small model's long answers drift and pile up errors)
  --max-conversation-tokens N
                         skips conversations longer than N tokens: fine-tuning trains on windows of the model's context
                         (1,024 tokens), so a longer one is only ever seen in pieces, mostly the user's pasted documents
  --repeat SOURCE=K      writes each conversation of a SmolTalk source K times, e.g. everyday-conversations, the only
                         small-talk source (0.5% of conversations); K = 0 leaves a source out

Usage:
  python scripts/prepare_chat.py --data data/mix32k --max-tokens 50e6
  python scripts/prepare_chat.py --data data/final32k --out data/chat-short --drop-roleplay
      --max-reply-words 300 --max-conversation-tokens 1024 --repeat everyday-conversations=8    (one line)
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm.chat import encode_chat  # noqa: E402

SMOLTALK = "HuggingFaceTB/smol-smoltalk"
# An opening that casts the assistant as someone, unless it is still cast as an assistant or an AI.
CASTING = re.compile(r"^\s*(you are|you're|imagine you are|pretend|act as|assume the role|take on the role)", re.I)
STILL_ASSISTANT = re.compile(r"\b(assistant|AI|helpful)\b")


def is_roleplay(messages: list[dict]) -> bool:
    opening = next((m["content"] for m in messages if m["role"] in ("system", "user")), "")
    return bool(CASTING.match(opening)) and not STILL_ASSISTANT.search(opening[:150])


def longest_reply(messages: list[dict]) -> int:
    return max((len(m["content"].split()) for m in messages if m["role"] == "assistant"), default=0)


def write(path: str, conversations, max_tokens: float) -> dict:
    n_conv = n_tokens = n_learn = 0
    per_source = Counter()
    with open(f"{path}.bin", "wb") as f, open(f"{path}_mask.bin", "wb") as fm:
        for source, (ids, mask) in conversations:
            np.array(ids, dtype=np.uint16).tofile(f)
            np.array(mask, dtype=np.uint8).tofile(fm)
            n_conv += 1
            n_tokens += len(ids)
            n_learn += sum(mask)
            per_source[source] += len(ids)
            if n_tokens >= max_tokens:
                break
    print(f"{path}: {n_conv:,} conversations, {n_tokens:,} tokens ({n_learn / n_tokens:.0%} assistant)", flush=True)
    return dict(conversations=n_conv, tokens=n_tokens, assistant_tokens=n_learn,
                tokens_per_source=dict(per_source.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="pretraining dataset whose tokenizer is used, and where files go")
    ap.add_argument("--out", default=None, help="directory for the chat files (default: --data)")
    ap.add_argument("--max-tokens", type=float, default=float("inf"), help="cap on training tokens")
    ap.add_argument("--val-tokens", type=float, default=2e6)
    ap.add_argument("--drop-roleplay", action="store_true", help="skip conversations casting the assistant as a person")
    ap.add_argument("--max-reply-words", type=int, default=0, help="skip conversations with a longer reply (0 = off)")
    ap.add_argument("--max-conversation-tokens", type=int, default=0,
                    help="skip conversations with more tokens (0 = off)")
    ap.add_argument("--repeat", nargs="*", default=[], metavar="SOURCE=K",
                    help="write each conversation of a SmolTalk source K times")
    args = ap.parse_args()
    repeat = {k: int(v) for k, v in (pair.split("=") for pair in args.repeat)}

    out = args.out or args.data
    os.makedirs(out, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    skipped = Counter()

    def conversations(split: str, filtered: bool):
        for r in load_dataset(SMOLTALK, split=split, streaming=True):
            messages, source = r["messages"], r.get("source", "")
            if filtered:
                if args.drop_roleplay and is_roleplay(messages):
                    skipped["roleplay"] += 1
                    continue
                if args.max_reply_words and longest_reply(messages) > args.max_reply_words:
                    skipped["long_reply"] += 1
                    continue
            encoded = encode_chat(tok, messages)
            if filtered and args.max_conversation_tokens and len(encoded[0]) > args.max_conversation_tokens:
                skipped["long_conversation"] += 1
                continue
            for _ in range(repeat.get(source, 1) if filtered else 1):
                yield source, encoded

    filters = dict(drop_roleplay=args.drop_roleplay, max_reply_words=args.max_reply_words,
                   max_conversation_tokens=args.max_conversation_tokens, repeat=repeat)
    meta = dict(filters=filters,
                train=write(os.path.join(out, "sft_train"), conversations("train", True), args.max_tokens),
                val=write(os.path.join(out, "sft_val"), conversations("test", False), args.val_tokens))
    meta["train"]["skipped"] = dict(skipped)
    print(f"skipped: {dict(skipped)}", flush=True)
    with open(os.path.join(out, "sft_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
    # Streamed datasets abandoned mid-shard can keep the interpreter alive (see prepare_data.py).
    os._exit(0)
