"""Chat format shared by data preparation and fine-tuning: how conversations become tokens and a loss mask."""

import json
import os

import numpy as np
from tokenizers import Tokenizer

ROLES = ("system", "user", "assistant")
CHAT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat")
PERSONA = os.path.join(CHAT_DIR, "persona.jsonl")
# Held-out questions about the persona, worded differently from the training ones, to measure whether it generalizes.
PERSONA_VAL = os.path.join(CHAT_DIR, "persona_val.jsonl")
# Generated casual chats in Einstein's voice (scripts/gen_chat.py, collected by scripts/collect_chat.py), and a
# held-out set of them.
CASUAL = os.path.join(CHAT_DIR, "casual.jsonl")
CASUAL_VAL = os.path.join(CHAT_DIR, "casual_val.jsonl")


def encode_chat(tok: Tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids of one conversation, `<|endoftext|>` then `<|role|>text<|end|>` per turn, and a mask that is 1 on the
    tokens the model learns to write: the text of assistant turns and the `<|end|>` that closes them. An assistant
    turn with `"learn": false` stays in the context but is not learned, such as a wrong answer that the next turns
    correct."""
    ids, mask = [tok.token_to_id("<|endoftext|>")], [0]
    end = tok.token_to_id("<|end|>")
    for m in messages:
        if m["role"] not in ROLES:
            continue
        text = tok.encode(m["content"].strip()).ids
        learn = int(m["role"] == "assistant" and m.get("learn", True))
        ids += [tok.token_to_id(f"<|{m['role']}|>"), *text, end]
        mask += [0] + [learn] * (len(text) + 1)
    return ids, mask


def encode_chat_file(path: str, tok: Tokenizer) -> list[tuple[list[int], list[int]]]:
    """Every conversation of a JSON-lines file (one {"messages": [...]} per line), encoded."""
    with open(path, encoding="utf-8") as f:
        return [encode_chat(tok, json.loads(line)["messages"]) for line in f if line.strip()]


def load_chat_file(path: str, tok: Tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """The conversations of a JSON-lines file packed into one token array and its mask."""
    ids, mask = [], []
    for i, m in encode_chat_file(path, tok):
        ids += i
        mask += m
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)
