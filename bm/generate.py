"""Text generation: loading a checkpoint for inference and sampling tokens from it."""

import json
import os
from collections.abc import Iterator

import torch
from tokenizers import Tokenizer

from bm.data import load_meta
from bm.models import model_from_config


def load_for_generation(checkpoint: str, device: torch.device) -> tuple[torch.nn.Module, Tokenizer, dict]:
    """The model, tokenizer and dataset metadata of a finished model (model.pt), a run still in training
    (checkpoint.pt), or an exported model (model.safetensors, with config.json, tokenizer.json and meta.json beside
    it, written by scripts/export_hf.py)."""
    if checkpoint.endswith(".safetensors"):
        from safetensors.torch import load_file  # imported here so training doesn't need safetensors

        folder = os.path.dirname(os.path.abspath(checkpoint))
        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
        model = model_from_config(config["model_name"], config["config"]).to(device)
        model.load_state_dict(load_file(checkpoint, device=str(device)))
        model.eval()
        return model, Tokenizer.from_file(os.path.join(folder, "tokenizer.json")), load_meta(folder)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "run_config" in ckpt:
        model_name, config, data_dir = ckpt["model_name"], ckpt["config"], ckpt["run_config"]["data"]
    else:
        # A training checkpoint (train.py's checkpoint.pt) keeps the model's shape in config.json beside it.
        with open(os.path.join(os.path.dirname(checkpoint), "config.json")) as f:
            run_config = json.load(f)
        model_name, config, data_dir = run_config["model"], run_config["model_config"], run_config["data"]
    model = model_from_config(model_name, config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
    return model, tokenizer, load_meta(data_dir)


def banned_tokens(tokens: list[int], n: int) -> list[int]:
    """Tokens that would complete an n-gram already present in `tokens`."""
    if len(tokens) < n:
        return []
    prefix = tokens[len(tokens) - n + 1 :]
    return [tokens[i + n - 1] for i in range(len(tokens) - n + 1) if tokens[i : i + n - 1] == prefix]


@torch.no_grad()
def stream(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 50,
           stop_ids=(), autocast=None, no_repeat_ngram: int = 0) -> Iterator[int]:
    """Sample up to `max_new_tokens` tokens after idx, a (1, T) tensor of ids, yielding each one as it is drawn.
    A token in `stop_ids` is yielded and ends the stream. There is no KV cache: every step re-runs the model on the
    last max_seq_len tokens.

    With `no_repeat_ngram` = n > 0, no n-token sequence appears twice among the generated tokens: a token that would
    complete an n-gram already generated is never drawn. This breaks the loops small models fall into. A penalty on
    recently seen tokens barely works here, because the copy pointer's output is log-probabilities: scaling the
    log-probability of a token the model is sure of (close to 0) hardly changes it.
    """
    was_training = model.training
    model.eval()
    max_len = model.config.max_seq_len
    generated: list[int] = []
    try:
        for _ in range(max_new_tokens):
            ctx = idx[:, -max_len:]
            if autocast is not None:
                with autocast:
                    logits = model(ctx)
            else:
                logits = model(ctx)
            logits = logits[:, -1, :].float()
            if no_repeat_ngram:
                logits[:, banned_tokens(generated, no_repeat_ngram)] = -float("inf")
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            token = nxt.item()
            generated.append(token)
            yield token
            if token in stop_ids:
                break
    finally:
        if was_training:
            model.train()


def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 50,
             stop_ids=(), autocast=None, no_repeat_ngram: int = 0) -> torch.Tensor:
    """idx followed by the sampled tokens, as one (1, T') tensor; see `stream` for the arguments."""
    new = list(stream(model, idx, max_new_tokens, temperature, top_k, stop_ids, autocast, no_repeat_ngram))
    return torch.cat([idx, torch.tensor([new], dtype=idx.dtype, device=idx.device)], dim=1)
