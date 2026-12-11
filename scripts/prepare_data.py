"""Stream text sources, train one byte-level BPE tokenizer on all of them, and write token files per source.

Outputs (in --out):
  tokenizer.json        the BPE tokenizer, with chat special tokens reserved
  train_<source>.bin    uint16 token ids of each training source, documents separated by <|endoftext|>;
                        train.py mixes the sources by weight (--mix)
  val.bin               held-out FineWeb-Edu documents: the headline validation set, comparable across datasets
  val_<source>.bin      held-out documents of every other source, scored next to it
  token_bytes.npy       UTF-8 byte length of every token id (0 for special tokens),
                        used to compute tokenizer-independent bits-per-byte
  meta.json             vocab size, special token ids, and token and byte counts per source

Every source holds out its first documents for validation, then lends the next ones to the tokenizer sample (in
proportion to its training tokens), then fills its training file. Sources named with 0 tokens are validation only.

Usage:
  python scripts/prepare_data.py --out data/mix32k --vocab-size 32768 --sources fineweb=200e6 synth=50e6 chat=0
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
HEADLINE = "fineweb"


def chat(turns: list[tuple[str, str]]) -> str:
    """A conversation in the chat format the model is trained on: each turn is <|role|>text<|end|>."""
    return "".join(f"<|{role}|>{text.strip()}<|end|>" for role, text in turns)


def synth_text(r: dict) -> str | None:
    # English only. Retrieval exercises answer from sources given in the prompt, with citation markup the model
    # would never see in chat. The reasoning traces are skipped: they are written in a terse symbolic notation, and
    # the chatbot answers directly.
    if r["language"] != "en" or r["exercise"] == "rag" or not r["synthetic_answer"]:
        return None
    return chat([("user", r["query"]), ("assistant", r["synthetic_answer"])])


def soda_text(r: dict) -> str:
    # Two people talking, not a user and an assistant, so it stays plain text: the narrative, then one line per turn.
    lines = [f"{who}: {said}" for who, said in zip(r["speakers"], r["dialogue"])]
    return r["narrative"] + "\n\n" + "\n".join(lines)


def simplewiki_text(r: dict) -> str | None:
    # Stubs are mostly lists of facts; 1,000 characters keeps articles with some explanation.
    return r["text"] if len(r["text"]) >= 1000 else None


def smoltalk_text(r: dict) -> str | None:
    turns = [(m["role"], m["content"]) for m in r["messages"] if m["role"] in ("user", "assistant")]
    return chat(turns) if turns else None


@dataclass
class Source:
    dataset: str
    config: str | None
    text: Callable[[dict], str | None]


SOURCES = {
    "fineweb": Source("HuggingFaceFW/fineweb-edu", "sample-10BT", lambda r: r["text"]),
    "synth": Source("PleIAs/SYNTH", None, synth_text),
    "cosmopedia": Source("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", lambda r: r["text"]),
    "simplewiki": Source("wikimedia/wikipedia", "20231101.simple", simplewiki_text),
    "soda": Source("allenai/soda", None, soda_text),
    "tinystories": Source("roneneldan/TinyStories", None, lambda r: r["text"]),
    # Chat conversations written for small models; used to measure how well a model predicts assistant-style text.
    "chat": Source("HuggingFaceTB/smol-smoltalk", None, smoltalk_text),
}


def documents(source: Source):
    for r in load_dataset(source.dataset, name=source.config, split="train", streaming=True):
        text = source.text(r)
        if text:
            yield text


def take_chars(stream, n_chars: int) -> list[str]:
    docs, total = [], 0
    for doc in stream:
        docs.append(doc)
        total += len(doc)
        if total >= n_chars:
            break
    return docs


def take_docs(stream, n: int) -> list[str]:
    docs = []
    for doc in stream:
        docs.append(doc)
        if len(docs) >= n:
            break
    return docs


def parse_sources(pairs: list[str]) -> dict[str, int]:
    out = {}
    for pair in pairs:
        name, _, tokens = pair.partition("=")
        if name not in SOURCES:
            sys.exit(f"unknown source {name}; known: {sorted(SOURCES)}")
        out[name] = int(float(tokens))
    if HEADLINE not in out:
        sys.exit(f"the sources must include {HEADLINE}, whose held-out documents are the headline validation set")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", required=True, metavar="NAME=TOKENS",
                    help=f"training tokens per source (0 = validation only); known: {', '.join(SOURCES)}")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--val-chars", type=float, default=5e6, help="held-out characters per source (~1.2M tokens)")
    ap.add_argument("--tokenizer-chars", type=float, default=150e6, help="tokenizer sample, split by training tokens")
    ap.add_argument("--batch-docs", type=int, default=1_000)
    args = ap.parse_args()
    assert args.vocab_size <= 65536, "token ids are stored as uint16"
    os.makedirs(args.out, exist_ok=True)
    targets = parse_sources(args.sources)
    total = sum(targets.values())

    streams, val_docs, tok_docs = {}, {}, {}
    for name, tokens in targets.items():
        print(f"streaming {name} ({SOURCES[name].dataset})", flush=True)
        streams[name] = documents(SOURCES[name])
        val_docs[name] = take_chars(streams[name], int(args.val_chars))
        tok_docs[name] = take_chars(streams[name], int(args.tokenizer_chars * tokens / total)) if tokens else []

    sample = [doc for docs in tok_docs.values() for doc in docs]
    print(f"training BPE tokenizer (vocab {args.vocab_size}) on {len(sample):,} docs", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(sample, trainer=trainer)
    del sample
    tok.save(os.path.join(args.out, "tokenizer.json"))
    vocab_size = tok.get_vocab_size()
    eot = tok.token_to_id("<|endoftext|>")

    # With byte-level BPE every character of a token string stands for exactly one byte.
    token_bytes = np.zeros(vocab_size, dtype=np.int32)
    for s, i in tok.get_vocab().items():
        token_bytes[i] = 0 if s in SPECIAL_TOKENS else len(s)
    np.save(os.path.join(args.out, "token_bytes.npy"), token_bytes)

    def encode(texts):
        ids = []
        for enc in tok.encode_batch(texts):
            ids.append(eot)  # every document starts with <|endoftext|>
            ids.extend(enc.ids)
        return np.array(ids, dtype=np.uint16)

    meta_sources = {}
    for name, target in targets.items():
        val = encode(val_docs[name])
        val.tofile(os.path.join(args.out, "val.bin" if name == HEADLINE else f"val_{name}.bin"))
        info = dict(val_tokens=int(len(val)), val_bytes=int(token_bytes[val].sum()), train_tokens=0, train_docs=0)
        meta_sources[name] = info
        if not target:
            print(f"{name}: val {info['val_tokens']:,} tokens", flush=True)
            continue
        t0, pending = time.time(), tok_docs[name]
        with open(os.path.join(args.out, f"train_{name}.bin"), "wb") as f:
            while info["train_tokens"] < target:
                if not pending:
                    pending = take_docs(streams[name], args.batch_docs)
                    if not pending:
                        print(f"\n{name} exhausted", flush=True)
                        break
                for i in range(0, len(pending), args.batch_docs):
                    # Cut at the target, so a source's share of the file matches what was asked for.
                    ids = encode(pending[i : i + args.batch_docs])[: target - info["train_tokens"]]
                    ids.tofile(f)
                    info["train_tokens"] += len(ids)
                    if info["train_tokens"] >= target:
                        break
                info["train_docs"] += len(pending)
                pending = []
                rate = info["train_tokens"] / (time.time() - t0)
                print(f"\r{name}: train {info['train_tokens']:,} tokens, {info['train_docs']:,} docs, "
                      f"{rate:,.0f} tok/s", end="", flush=True)
        print(f" | val {info['val_tokens']:,} tokens", flush=True)

    meta = dict(
        sources={name: dict(dataset=SOURCES[name].dataset, config=SOURCES[name].config, **info)
                 for name, info in meta_sources.items()},
        vocab_size=vocab_size,
        special_tokens={s: tok.token_to_id(s) for s in SPECIAL_TOKENS},
        eot_id=eot,
    )
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
    # The streamed datasets are abandoned mid-shard, and their download threads can keep the interpreter alive
    # indefinitely after main() returns (seen on Kaggle). Everything is written and closed by now.
    sys.stdout.flush()
    os._exit(0)
