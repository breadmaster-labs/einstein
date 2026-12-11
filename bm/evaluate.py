"""Evaluation: validation bits-per-byte, and BLiMP grammatical acceptability."""

import math
from collections import defaultdict

import numpy as np
import torch

# Written by scripts/prepare_blimp.py; the harness skips BLiMP when it is missing.
BLIMP_PATH = "data/blimp.tsv"


@torch.no_grad()
def bits_per_byte(model, tokens: np.ndarray, token_bytes: torch.Tensor, seq_len: int, batch_size: int,
                  max_tokens: int, autocast) -> float:
    """Validation loss in bits per UTF-8 byte of text.

    Unlike per-token loss, this doesn't depend on the tokenizer, so models that
    tokenize or chunk text differently can be compared fairly. Special tokens
    (zero bytes) are left out of both the loss and the byte count.

    Uses the same fixed, non-overlapping windows on every call.
    """
    was_training = model.training
    model.eval()
    device = token_bytes.device
    n = min(len(tokens) - 1, max_tokens)
    starts = list(range(0, n - seq_len + 1, seq_len))
    total_bits = torch.zeros((), device=device, dtype=torch.float64)
    total_bytes = torch.zeros((), device=device, dtype=torch.int64)
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        batch = torch.from_numpy(np.stack([tokens[s : s + seq_len + 1] for s in chunk]).astype(np.int64)).to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        with autocast:
            loss = model(x, y, reduction="none").view(-1)
        nbytes = token_bytes[y.reshape(-1)]
        total_bits += (loss.double() * (nbytes > 0)).sum() / math.log(2)
        total_bytes += nbytes.sum()
    if was_training:
        model.train()
    return (total_bits / total_bytes).item()


def load_blimp(path: str) -> list[tuple[str, str, str]]:
    """(paradigm, grammatical sentence, ungrammatical sentence) for every BLiMP pair."""
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f]


@torch.no_grad()
def blimp_accuracy(model, pairs: list[tuple[str, str, str]], tokenizer, eot_id: int, device: torch.device,
                   autocast, batch_tokens: int = 4096) -> tuple[float, dict[str, float]]:
    """Fraction of BLiMP pairs where the grammatical sentence gets the higher total log-probability.

    Each sentence is scored as a document of its own, after <|endoftext|>, by the model's evaluation forward pass
    (full softmax, fp32 logits). Returns the overall accuracy and the accuracy of each paradigm.
    """
    was_training = model.training
    model.eval()
    sentences = [s for _, good, bad in pairs for s in (good, bad)]
    seqs = [[eot_id] + enc.ids for enc in tokenizer.encode_batch(sentences)]
    # Batching sentences of similar length keeps padding, which is computed but masked out, to a minimum.
    # Capping each batch's padded size bounds the fp32 (tokens x vocab) logits, as in bits_per_byte. Longest first,
    # so the first batch is about the largest and every later one fits in the memory the allocator already cached:
    # batches that keep growing make it reserve new blocks each time, which on Windows spills past the VRAM into
    # system RAM (over ten times slower at d6) instead of failing.
    batches = []
    for i in sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True):
        if batches and (len(batches[-1]) + 1) * len(seqs[batches[-1][0]]) <= batch_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    logprob = torch.empty(len(seqs), device=device, dtype=torch.float64)
    for idx in batches:
        lengths = torch.tensor([len(seqs[j]) for j in idx], device=device)
        batch = np.zeros((len(idx), len(seqs[idx[0]])), dtype=np.int64)
        for row, j in enumerate(idx):
            batch[row, : len(seqs[j])] = seqs[j]
        batch = torch.from_numpy(batch).to(device)
        # Causal attention keeps the right padding from affecting the real tokens before it.
        with autocast:
            loss = model(batch[:, :-1], batch[:, 1:], reduction="none").view(len(idx), -1)
        mask = torch.arange(loss.size(1), device=device) < (lengths[:, None] - 1)
        logprob[idx] = -(loss.double() * mask).sum(1)
    if was_training:
        model.train()

    correct = (logprob[0::2] > logprob[1::2]).cpu().tolist()
    by_paradigm = defaultdict(list)
    for (paradigm, _, _), ok in zip(pairs, correct):
        by_paradigm[paradigm].append(ok)
    return sum(correct) / len(correct), {p: sum(v) / len(v) for p, v in by_paradigm.items()}
