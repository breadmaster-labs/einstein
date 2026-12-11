"""Score a language model on held-out text and zero-shot benchmarks, to compare Einstein with other models.

The model is an Einstein checkpoint (model.pt or an exported model.safetensors), or a Hugging Face model written as
hf:<repo>, which needs `transformers` and a byte-level BPE tokenizer. Every model is scored the same way:
- FineWeb-Edu: bits per byte on the held-out documents of data/final32k, in non-overlapping windows of the model's
  context length, at most 1,024 tokens. Each document follows the model's end-of-text token, as in training. Bits per
  byte doesn't depend on the tokenizer, so models with different tokenizers are compared on the same text.
- BLiMP (data/blimp.tsv): whether the grammatical sentence of each pair gets the higher log-probability.
- HellaSwag (validation), ARC-Easy (test) and PIQA (validation): whether the correct answer gets the highest
  log-probability, with the prompts of EleutherAI's lm-evaluation-harness. HellaSwag divides each answer's
  log-probability by its length in characters, like the harness's acc_norm.
- LAMBADA (OpenAI's version, test): whether greedy decoding gives the passage's last word.
Every example starts with the model's end-of-text token. The scores are appended to runs/benchmarks.jsonl.

Usage:
  python scripts/benchmark.py runs/final/model.pt
  python scripts/benchmark.py hf:openai-community/gpt2
"""

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

# Run as a file from the repository root, where `bm` is not on the import path by default.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm.data import load_meta
from bm.evaluate import BLIMP_PATH, load_blimp
from bm.generate import load_for_generation

VAL_DATA = "data/final32k"
# Einstein's context length. Models with longer contexts are held to it, so every model predicts each token of the
# held-out text from at most as much earlier text.
MAX_CONTEXT = 1024
# Tokens per batch. The (tokens x vocab) fp32 log-probabilities, and the copy head's mixture of them, dominate memory.
BATCH_TOKENS = 1024


def byte_level_alphabet() -> set[str]:
    """The 256 characters GPT-2's byte-level BPE uses for the 256 byte values: printable bytes stand for themselves,
    and the rest are mapped to the characters from U+0100 on."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    return {chr(b) for b in printable} | {chr(256 + i) for i in range(256 - len(printable))}


class Model:
    """A causal LM behind one interface: token ids for a string, and log-probabilities for a batch of ids."""

    def __init__(self, name: str, device: torch.device):
        self.device = device
        if name.startswith("hf:"):
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.net = AutoModelForCausalLM.from_pretrained(name[3:], dtype=torch.float32).to(device).eval()
            tok = AutoTokenizer.from_pretrained(name[3:])
            self.encode = lambda s: tok(s, add_special_tokens=False).input_ids
            self.eot = tok.eos_token_id
            self.context = min(self.net.config.max_position_embeddings, MAX_CONTEXT)
            # Byte-level BPE writes each byte as one printable character, so a token's length in characters is its
            # length in bytes. Added tokens (Pythia's runs of spaces) are stored as plain text instead, and special
            # tokens stand for no text.
            byte_chars = byte_level_alphabet()
            pieces = tok.convert_ids_to_tokens(range(len(tok)))
            special = set(tok.all_special_ids)
            added = {i: t.content for i, t in tok.added_tokens_decoder.items() if i not in special}
            assert all(c in byte_chars for i, p in enumerate(pieces) if i not in special and i not in added for c in p)
            self.token_bytes = torch.tensor(
                [0 if i in special else len(added[i].encode()) if i in added else len(pieces[i])
                 for i in range(len(pieces))], device=device)
        else:
            self.net, tok, meta = load_for_generation(name, device)
            self.encode = lambda s: tok.encode(s).ids
            self.eot = meta["eot_id"]
            self.context = self.net.config.max_seq_len
            self.token_bytes = torch.from_numpy(np.load(os.path.join(VAL_DATA, "token_bytes.npy"))).to(device)
        self.hf = name.startswith("hf:")

    @torch.no_grad()
    def log_probs(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x).logits if self.hf else self.net(x)
        return out.float().log_softmax(-1)


def val_documents() -> list[str]:
    """The held-out FineWeb-Edu documents, as text: val.bin holds <|endoftext|> before each one."""
    tok = Tokenizer.from_file(os.path.join(VAL_DATA, "tokenizer.json"))
    tokens = np.fromfile(os.path.join(VAL_DATA, "val.bin"), dtype=np.uint16)
    bounds = np.flatnonzero(tokens == load_meta(VAL_DATA)["eot_id"]).tolist() + [len(tokens)]
    return [tok.decode(tokens[a + 1 : b].tolist(), skip_special_tokens=False) for a, b in zip(bounds, bounds[1:])]


@torch.no_grad()
def bits_per_byte(model: Model, docs: list[str]) -> float:
    tokens = []
    for doc in docs:
        tokens += [model.eot] + model.encode(doc)
    tokens = torch.tensor(tokens, device=model.device)
    n = model.context
    total_bits, total_bytes = 0.0, 0
    for start in range(0, len(tokens) - n, n):
        x, y = tokens[start : start + n], tokens[start + 1 : start + n + 1]
        nll = -model.log_probs(x[None])[0].gather(1, y[:, None]).squeeze(1).double()
        nbytes = model.token_bytes[y]
        total_bits += ((nll * (nbytes > 0)).sum() / math.log(2)).item()
        total_bytes += nbytes.sum().item()
    return total_bits / total_bytes


@torch.no_grad()
def score(model: Model, requests: list[tuple[str, str]]) -> tuple[list[float], list[bool]]:
    """Log-probability of each continuation after its context, and whether greedy decoding would produce it.

    The continuation's tokens are those that encoding context + continuation adds after the context's own tokens.
    """
    seqs, starts = [], []
    for context, continuation in requests:
        ctx = [model.eot] + model.encode(context)
        whole = [model.eot] + model.encode(context + continuation)
        # Long contexts lose their start, so the sequence fits the model's context with the continuation kept whole.
        cut = max(0, len(whole) - model.context)
        seqs.append(whole[cut:])
        starts.append(len(ctx) - cut)
    logprob, greedy = [0.0] * len(seqs), [False] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    batches = []
    for i in order:
        if batches and (len(batches[-1]) + 1) * len(seqs[batches[-1][0]]) <= BATCH_TOKENS:
            batches[-1].append(i)
        else:
            batches.append([i])
    for idx in batches:
        width = len(seqs[idx[0]])
        batch = torch.full((len(idx), width), model.eot, dtype=torch.long)
        for row, j in enumerate(idx):
            batch[row, : len(seqs[j])] = torch.tensor(seqs[j])
        # Causal attention keeps the right padding from affecting the real tokens before it.
        lp = model.log_probs(batch[:, :-1].to(model.device))
        for row, j in enumerate(idx):
            targets = torch.tensor(seqs[j][starts[j] :], device=model.device)
            rows = lp[row, starts[j] - 1 : len(seqs[j]) - 1]
            logprob[j] = rows.gather(1, targets[:, None]).sum().item()
            greedy[j] = bool((rows.argmax(1) == targets).all())
    return logprob, greedy


def multiple_choice(model: Model, examples: list[tuple[str, list[str], int]], normalize: bool) -> float:
    """Accuracy over (context, answers, correct index) examples, each answer following the context after a space."""
    requests = [(ctx, " " + a) for ctx, answers, _ in examples for a in answers]
    logprob, _ = score(model, requests)
    correct, k = 0, 0
    for _, answers, gold in examples:
        lps = logprob[k : k + len(answers)]
        if normalize:
            lps = [lp / len(a) for lp, a in zip(lps, answers)]
        correct += int(np.argmax(lps)) == gold
        k += len(answers)
    return correct / len(examples)


def hellaswag_text(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def tasks() -> dict:
    from datasets import load_dataset

    hellaswag = [
        (hellaswag_text(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize()),
         [hellaswag_text(e) for e in d["endings"]], int(d["label"]))
        for d in load_dataset("Rowan/hellaswag", split="validation")]
    arc = [(f"Question: {d['question']}\nAnswer:", d["choices"]["text"], d["choices"]["label"].index(d["answerKey"]))
           for d in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")]
    piqa = [(f"Question: {d['goal']}\nAnswer:", [d["sol1"], d["sol2"]], int(d["label"]))
            for d in load_dataset("baber/piqa", split="validation")]
    lambada = [tuple(d["text"].rsplit(" ", 1)) for d in load_dataset("EleutherAI/lambada_openai", "default",
                                                                      split="test")]
    return dict(hellaswag=hellaswag, arc_easy=arc, piqa=piqa, lambada=lambada)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Einstein model.pt / model.safetensors, or hf:<repo>")
    ap.add_argument("--out", default="runs/benchmarks.jsonl")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    model = Model(args.model, device)
    data = tasks()
    results = dict(fineweb_bpb=bits_per_byte(model, val_documents()))
    print(f"fineweb bpb {results['fineweb_bpb']:.4f}", flush=True)

    pairs = load_blimp(BLIMP_PATH)
    logprob, _ = score(model, [("", g) for _, g, _ in pairs] + [("", b) for _, _, b in pairs])
    results["blimp"] = sum(lg > lb for lg, lb in zip(logprob[: len(pairs)], logprob[len(pairs) :])) / len(pairs)
    print(f"blimp {results['blimp']:.2%}", flush=True)
    results["hellaswag"] = multiple_choice(model, data["hellaswag"], normalize=True)
    results["arc_easy"] = multiple_choice(model, data["arc_easy"], normalize=False)
    results["piqa"] = multiple_choice(model, data["piqa"], normalize=False)
    _, greedy = score(model, [(ctx, " " + word) for ctx, word in data["lambada"]])
    results["lambada"] = sum(greedy) / len(greedy)

    minutes = (time.perf_counter() - t0) / 60
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(dict(model=args.model, minutes=round(minutes, 1), **results)) + "\n")
    # Last, because the job queue's status shows a job's final line.
    print(" | ".join(f"{k} {v:.4f}" for k, v in results.items()) + f" ({minutes:.1f} min)")


if __name__ == "__main__":
    main()
