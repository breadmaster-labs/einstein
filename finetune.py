"""Fine-tune a pretrained model on chat conversations: the instruction-following and persona stage.

The loss covers only the tokens the assistant writes (the masks from scripts/prepare_chat.py), so the model learns to
answer and to end its turn, not to imitate the user. The persona conversations (chat/persona.jsonl) are a fixed share
of the training windows (--persona-weight): as a share of a large conversation file they would be too rare to learn.
The generated casual chats in Einstein's voice (chat/casual.jsonl) are another such share (--casual-weight).
Training samples random windows of the packed conversations, as pretraining does, with train.py's optimizers at a
fraction of the pretraining learning rates (--lr-scale), a short warmup and a linear decay to zero.

Each run writes model.pt (readable by sample.py), log.jsonl and samples.txt to runs/<tag>-s<seed>-<time>/, and one row
to runs/finetune.jsonl: loss on held-out conversations, on held-out persona questions (chat/persona_val.jsonl) and on
held-out casual chats (chat/casual_val.jsonl), in nats per assistant token, before and after, and bpb on the
pretraining validation set and BLiMP after, which show how much general language ability the stage costs.

Usage:
  python finetune.py runs/<run>/model.pt --max-tokens 20e6 --tag sft
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from tokenizers import Tokenizer

from bm.chat import CASUAL, CASUAL_VAL, PERSONA, PERSONA_VAL, encode_chat_file, load_chat_file
from bm.data import load_meta, load_tokens
from bm.evaluate import BLIMP_PATH, bits_per_byte, blimp_accuracy, load_blimp
from bm.generate import generate
from bm.models import model_from_config
from bm.optim import build_optimizers
from bm.runtime import setup_runtime

# Apart from the first, none of these is in chat/persona.jsonl, so the replies show what the model learned rather than
# what it memorized; the second is a held-out persona question.
CHAT_PROMPTS = [
    "Hi! Who are you?",
    "What should I call you?",
    "Why do cats purr?",
    "What is the best part about Minecraft?",
    "Write a short poem about the ocean.",
    "Give me three tips for sleeping better.",
]


class MaskedWindows:
    """Random (input, target, target mask) windows, each from a token file drawn by weight. A file without a mask
    (pretraining text) is learned in full. Windows wrap around the end of a file, so every token is equally likely to
    be learned: the persona file is only a few windows long, and without wrapping its first and last conversations
    would be trained a small fraction as often as the rest."""

    def __init__(self, sources: list[tuple[np.ndarray, np.ndarray | None]], weights: list[float], seq_len: int,
                 batch_size: int, device: torch.device, seed: int):
        self.sources, self.seq_len, self.batch_size, self.device = sources, seq_len, batch_size, device
        self.p = np.array(weights, dtype=np.float64) / sum(weights)
        self.rng = np.random.default_rng(seed)

    def next(self):
        T = self.seq_len
        xs, ms = [], []
        for i in self.rng.choice(len(self.sources), self.batch_size, p=self.p):
            tokens, mask = self.sources[i]
            s = self.rng.integers(0, len(tokens))
            span = range(s, s + T + 1)
            xs.append(np.take(tokens, span, mode="wrap"))
            ms.append(np.ones(T, dtype=np.uint8) if mask is None else np.take(mask, span[1:], mode="wrap"))
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(self.device, non_blocking=True)
        m = torch.from_numpy(np.stack(ms).astype(np.float32)).to(self.device, non_blocking=True)
        return x[:, :-1], x[:, 1:], m


def masked_loss_sum(model, x, y, m, autocast):
    with autocast:
        per_token = model(x, y, reduction="none")
    return (per_token.float() * m.reshape(-1)).sum(), m.sum()


@torch.no_grad()
def chat_loss(model, tokens: np.ndarray, mask: np.ndarray, seq_len: int, batch_size: int, device, autocast) -> float:
    """Mean loss in nats per assistant token over consecutive windows of the held-out conversations."""
    model.eval()
    starts = list(range(0, len(tokens) - seq_len - 1, seq_len))
    total = count = 0.0
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        x = torch.from_numpy(np.stack([tokens[s : s + seq_len + 1] for s in chunk]).astype(np.int64)).to(device)
        m = torch.from_numpy(np.stack([mask[s + 1 : s + seq_len + 1] for s in chunk]).astype(np.float32)).to(device)
        loss, n = masked_loss_sum(model, x[:, :-1], x[:, 1:], m, autocast)
        total += loss.item()
        count += n.item()
    model.train()
    return total / count


@torch.no_grad()
def conversation_loss(model, conversations: list[tuple[list[int], list[int]]], seq_len: int, device,
                      autocast) -> float:
    """Mean loss in nats per assistant token over conversations, each scored on its own over its first seq_len
    tokens, as far as the model's context reaches."""
    model.eval()
    total = count = 0.0
    for ids, mask in conversations:
        x = torch.tensor([ids[: seq_len + 1]], device=device)
        m = torch.tensor([mask[1 : seq_len + 1]], dtype=torch.float32, device=device)
        loss, n = masked_loss_sum(model, x[:, :-1], x[:, 1:], m, autocast)
        total += loss.item()
        count += n.item()
    model.train()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="model.pt of a pretraining run")
    ap.add_argument("--data", default=None, help="dataset with sft_*.bin files (default: the checkpoint's dataset)")
    ap.add_argument("--tag", default="sft")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--max-tokens", type=float, default=20e6, help="training tokens (all of them, not only replies)")
    ap.add_argument("--device-batch", type=int, default=4)
    ap.add_argument("--total-batch", type=int, default=32768, help="tokens per optimizer step")
    ap.add_argument("--lr-scale", type=float, default=0.3, help="fraction of the pretraining learning rates")
    ap.add_argument("--freeze", nargs="*", default=[], metavar="PREFIX",
                    help="keep parameters whose names start with these fixed, e.g. bigram_embed: its 113M parameters "
                         "need ~1.4 GB for gradients and optimizer state, more than a 4 GB GPU can spare")
    ap.add_argument("--replay", nargs="*", default=[], metavar="SOURCE=WEIGHT",
                    help="pretraining sources (train_<source>.bin) mixed into the conversations, as a share of all "
                         "windows, e.g. fineweb=0.1 cosmopedia=0.1; learned in full, to forget less of pretraining")
    ap.add_argument("--persona", default=PERSONA, help="conversations that teach the model who it is")
    ap.add_argument("--persona-weight", type=float, default=0.06, help="share of windows from the persona file")
    ap.add_argument("--casual", default=CASUAL, help="generated casual chats in Einstein's voice")
    ap.add_argument("--casual-weight", type=float, default=0.0, help="share of windows from the casual chats")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=float, default=0.25, help="fraction of training between evaluations")
    ap.add_argument("--val-tokens", type=int, default=1_000_000, help="pretraining validation tokens scored at the end")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(args.seed)
    rt = setup_runtime(args.precision)
    device = rt.device
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    base = ckpt["run_config"]
    # The tokenizer, the replayed text and the evaluation come from the pretraining dataset; only the chat files may
    # come from a separate build (prepare_chat.py --out).
    data = base["data"]
    chat = args.data or data
    seq_len = base["seq_len"]
    meta = load_meta(data)
    tokenizer = Tokenizer.from_file(os.path.join(data, "tokenizer.json"))
    token_bytes = torch.from_numpy(np.load(os.path.join(data, "token_bytes.npy"))).to(device)
    train_tokens, val_tokens = load_tokens(chat, "sft_train"), load_tokens(chat, "sft_val")
    train_mask = np.memmap(os.path.join(chat, "sft_train_mask.bin"), dtype=np.uint8, mode="r")
    val_mask = np.memmap(os.path.join(chat, "sft_val_mask.bin"), dtype=np.uint8, mode="r")

    model_name = ckpt["model_name"]
    model = model_from_config(model_name, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    del ckpt
    # Full softmax: the sampled softmax of pretraining only pays off early, while most of the vocabulary is unseen.
    model.progress = 1.0
    for name, p in model.named_parameters():
        if name.startswith(tuple(args.freeze)):
            p.requires_grad_(False)

    s = args.lr_scale
    optimizers = build_optimizers(model, base["matrix_lr"] * s, base["embed_lr"] * s, base["head_lr"] * s,
                                  base["scalar_lr"] * s, base["muon_wd"])
    scaler = torch.amp.GradScaler("cuda") if rt.needs_grad_scaler else None
    micro_tokens = args.device_batch * seq_len
    assert args.total_batch % micro_tokens == 0, "total-batch must be a multiple of device-batch * seq-len"
    accum = args.total_batch // micro_tokens
    total_steps = max(1, math.ceil(args.max_tokens / args.total_batch))
    replay = {k: float(v) for k, v in (pair.split("=") for pair in args.replay)}
    shares = [args.persona_weight, args.casual_weight, *replay.values()]
    assert sum(shares) < 1, "persona, casual and replay weights are shares of all windows and must leave room for " \
        "conversations"
    persona_val = encode_chat_file(PERSONA_VAL, tokenizer)
    casual_val = encode_chat_file(CASUAL_VAL, tokenizer)
    sources = [(train_tokens, train_mask), load_chat_file(args.persona, tokenizer),
               load_chat_file(args.casual, tokenizer)]
    sources += [(load_tokens(data, f"train_{k}"), None) for k in replay]
    loader = MaskedWindows(sources, [1 - sum(shares), *shares], seq_len, args.device_batch, device, args.seed)

    run_name = f"{args.tag}-s{args.seed}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = os.path.join(args.out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_file = open(os.path.join(run_dir, "log.jsonl"), "w")

    def log(row):
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()

    def evaluate(step):
        loss = chat_loss(model, val_tokens, val_mask, seq_len, args.device_batch, device, rt.autocast)
        persona_loss = conversation_loss(model, persona_val, seq_len, device, rt.autocast)
        casual_loss = conversation_loss(model, casual_val, seq_len, device, rt.autocast)
        print(f"  eval @ step {step}: chat val loss {loss:.4f} | persona val loss {persona_loss:.4f} | "
              f"casual val loss {casual_loss:.4f}")
        log(dict(type="eval", step=step, chat_val_loss=loss, persona_val_loss=persona_loss,
                 casual_val_loss=casual_loss))
        return loss, persona_loss, casual_loss

    print(f"fine-tuning {args.checkpoint} on {chat}: {total_steps} steps of {args.total_batch:,} tokens, "
          f"lr x{args.lr_scale}, {rt.dtype}")
    loss_before, persona_before, casual_before = evaluate(0)
    eval_steps = {round(total_steps * args.eval_every * k) for k in range(1, int(1 / args.eval_every))}
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        p = (step - 1) / total_steps
        lr_mult = p / args.warmup_frac if p < args.warmup_frac else (1 - p) / (1 - args.warmup_frac)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * max(lr_mult, 0.01)
        loss_sum = count_sum = 0.0
        for _ in range(accum):
            x, y, m = loader.next()
            loss, count = masked_loss_sum(model, x, y, m, rt.autocast)
            loss_sum += loss.item()
            count_sum += count.item()
            # Each micro-batch is averaged over its own reply tokens; windows without any contribute nothing.
            loss = loss / count.clamp(min=1) / accum
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            for opt in optimizers:
                scaler.unscale_(opt)
            for opt in optimizers:
                scaler.step(opt)
            scaler.update()
        else:
            for opt in optimizers:
                opt.step()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            train_loss = loss_sum / max(count_sum, 1)
            print(f"step {step:5d}/{total_steps} | loss {train_loss:.4f} | "
                  f"{step * args.total_batch / elapsed / 1e3:6.1f}k tok/s | {elapsed / 60:.1f} min")
            log(dict(type="train", step=step, loss=train_loss))
        if step in eval_steps:
            evaluate(step)
    train_min = (time.perf_counter() - t_start) / 60
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    loss_after, persona_after, casual_after = evaluate(total_steps)
    pretrain_val = load_tokens(data, "val")
    val_bpb = bits_per_byte(model, pretrain_val, token_bytes, seq_len, args.device_batch, args.val_tokens, rt.autocast)
    blimp, _ = blimp_accuracy(model, load_blimp(BLIMP_PATH), tokenizer, meta["eot_id"], device, rt.autocast)
    print(f"final: chat val loss {loss_before:.4f} -> {loss_after:.4f} | "
          f"persona val loss {persona_before:.4f} -> {persona_after:.4f} | "
          f"casual val loss {casual_before:.4f} -> {casual_after:.4f} | val bpb {val_bpb:.4f} | "
          f"blimp {blimp:.2%} | {train_min:.1f} min | peak mem {peak_gb:.2f} GB")

    run_config = dict(base, data=data, finetune=dict(vars(args)))
    torch.save(dict(model=model.state_dict(), model_name=model_name, config=dataclasses.asdict(model.config),
                    run_config=run_config), os.path.join(run_dir, "model.pt"))

    eot, end = meta["eot_id"], meta["special_tokens"]["<|end|>"]
    lines = []
    for prompt in CHAT_PROMPTS:
        prompt_ids = [eot] + tokenizer.encode(f"<|user|>{prompt}<|end|><|assistant|>").ids
        out = generate(model, torch.tensor([prompt_ids], device=device), 200, temperature=0.7, top_k=50,
                       stop_ids=(eot, end), autocast=rt.autocast, no_repeat_ngram=4)
        reply = tokenizer.decode(out[0, len(prompt_ids) :].tolist())
        lines.append(f"> {prompt}\n{reply}")
        print(f"--- > {prompt}\n{reply}")
    with open(os.path.join(run_dir, "samples.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines) + "\n")

    result = dict(time=datetime.now().isoformat(timespec="seconds"), tag=args.tag, base=args.checkpoint, seed=args.seed,
                  tokens=total_steps * args.total_batch, lr_scale=args.lr_scale, persona_weight=args.persona_weight,
                  casual_weight=args.casual_weight, chat_data=chat, replay=replay, train_min=train_min,
                  chat_val_loss_before=loss_before, chat_val_loss=loss_after, persona_val_loss_before=persona_before,
                  persona_val_loss=persona_after, casual_val_loss_before=casual_before, casual_val_loss=casual_after,
                  val_bpb=val_bpb, blimp=blimp,
                  peak_mem_gb=peak_gb, gpu=rt.gpu_name, dtype=str(rt.dtype), run_dir=run_dir)
    with open(os.path.join(args.out, "finetune.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
