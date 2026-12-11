"""Training harness: train any registered model for a fixed budget, then report bits-per-byte.

The budget is wall-clock training time on the current GPU (evaluation time
excluded) and/or a token count. The learning-rate schedule follows budget
progress, so every model gets a full warmup/cooldown no matter how fast it runs.
Under a time budget, faster architectures see more tokens, and that is part of
the comparison.

Long runs can checkpoint periodically, stop cleanly before a session limit
(e.g. Kaggle's 12 hours), and continue later with --resume, also on a machine
with a different number of GPUs. While the learning rate is flat, a resumed
run can also get a new --max-tokens.

Started with torchrun, one model trains data-parallel on all the GPUs: each
process draws its own windows, and --total-batch stays the global batch.

Examples:
  python train.py --preset d6 --budget-min 10
  python train.py --preset d6 --budget-min 10 --set value_residual=False --tag no-vres
  python train.py --preset d8 --budget-min 0 --max-tokens 500e6 --ckpt-every-min 30 --session-hours 11.5
  python train.py --resume runs/<run>/checkpoint.pt --session-hours 11.5
  python train.py --resume runs/<run>/checkpoint.pt --max-tokens 4e9
  torchrun --standalone --nproc_per_node 2 train.py --preset d8 --budget-min 0 --max-tokens 500e6
"""

import argparse
import ast
import contextlib
import dataclasses
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tokenizers import Tokenizer

from bm.data import RandomWindows, load_meta, load_tokens, source_files
from bm.evaluate import BLIMP_PATH, bits_per_byte, blimp_accuracy, load_blimp
from bm.generate import generate
from bm.models import build_model
from bm.optim import build_optimizers
from bm.runtime import setup_runtime

SAMPLE_PROMPTS = [
    "The most important thing to know about photosynthesis is",
    "In 1492,",
    "Here is a simple way to explain gravity to a child:",
    "The best advice I ever got was",
    # Pretraining data includes chat-format text, so even a base model shows how it would answer a question.
    "<|user|>What is your favorite season, and why?<|end|><|assistant|>",
]
UNTIMED_STEPS = 3  # kernel warm-up / compilation is not charged to the budget
# These describe the machine, not the experiment, so --resume accepts new values for them.
ENVIRONMENT_ARGS = ("out", "data", "session_hours", "ckpt_every_min", "compile")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--preset", default="d6")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="model config overrides")
    ap.add_argument("--tag", default=None, help="experiment label used to group results")
    ap.add_argument("--data", default="data/fineweb-edu")
    ap.add_argument("--mix", nargs="*", default=[], metavar="SOURCE=WEIGHT",
                    help="training sources of a multi-source dataset and their sampling weights "
                         "(default: every source, in proportion to its size)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--budget-min", type=float, default=10.0, help="training minutes (0 = no time limit)")
    ap.add_argument("--max-tokens", type=float, default=0, help="token cap (0 = none)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--device-batch", type=int, default=8, help="sequences per micro-step (lower if memory spills)")
    ap.add_argument("--total-batch", type=int, default=32768, help="tokens per optimizer step")
    ap.add_argument("--matrix-lr", type=float, default=0.02)
    ap.add_argument("--embed-lr", type=float, default=0.2)
    ap.add_argument("--head-lr", type=float, default=0.004)
    ap.add_argument("--scalar-lr", type=float, default=0.04)
    ap.add_argument("--muon-wd", type=float, default=0.01, help="decoupled weight decay of the Muon matrices")
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--cooldown-frac", type=float, default=0.4)
    ap.add_argument("--eval-every", type=float, default=0.25, help="evaluate every this fraction of the budget")
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-samples", action="store_true")
    ap.add_argument("--ckpt-every-min", type=float, default=0, help="checkpoint every N training minutes (0 = off)")
    ap.add_argument("--session-hours", type=float, default=0,
                    help="save a checkpoint and exit after this much wall-clock time (0 = no limit)")
    ap.add_argument("--resume", default=None, help="checkpoint.pt to continue from")
    return ap


def parse_args():
    """Returns the parsed arguments and the names of those given explicitly on the command line."""
    ap = build_parser()
    args = ap.parse_args()
    given = [arg.split("=", 1)[0] for arg in sys.argv[1:] if arg.startswith("--")]
    explicit = {a.dest for a in ap._actions if any(opt in given for opt in a.option_strings)}
    if args.budget_min <= 0 and args.max_tokens <= 0:
        sys.exit("set --budget-min and/or --max-tokens")
    return args, explicit


def parse_overrides(pairs):
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def lr_multiplier(p, warmup_frac, cooldown_frac):
    if warmup_frac > 0 and p < warmup_frac:
        return max(p / warmup_frac, 0.01)
    if p > 1 - cooldown_frac:
        return max((1 - p) / cooldown_frac, 0.0)
    return 1.0


def check_new_token_budget(saved: dict, tokens: int, max_tokens: float) -> None:
    """A resumed run may get a new token budget, so a long run can use however much GPU time turns up, but only while
    the learning rate is flat both before and after the change: warmup and cooldown are fractions of the budget, so a
    change anywhere else would make the learning rate jump."""
    if saved["budget_min"] > 0 or saved["max_tokens"] <= 0:
        sys.exit("only a run with a token budget alone (--budget-min 0) can change --max-tokens on resume")
    for budget in (saved["max_tokens"], max_tokens):
        p = tokens / budget
        if not saved["warmup_frac"] <= p <= 1 - saved["cooldown_frac"]:
            sys.exit(f"--max-tokens {budget:.4g} puts the run at {p:.0%} of its budget, outside the flat learning-rate "
                     f"phase ({saved['warmup_frac']:.0%}-{1 - saved['cooldown_frac']:.0%}), so it can't change now")


def main():
    session_start = time.time()
    args, explicit = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        if rank > 0:
            sys.stdout = open(os.devnull, "w")

    ckpt, new_budget = None, False
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        ignored = explicit - set(ENVIRONMENT_ARGS) - {"resume", "max_tokens"}
        if ignored:
            print(f"ignoring {sorted(ignored)}: a resumed run keeps its original experiment settings")
        saved = ckpt["args"]
        if "max_tokens" in explicit and args.max_tokens != saved["max_tokens"]:
            check_new_token_budget(saved, ckpt["tokens"], args.max_tokens)
            print(f"token budget {saved['max_tokens'] / 1e6:.0f}M -> {args.max_tokens / 1e6:.0f}M")
            saved["max_tokens"], new_budget = args.max_tokens, True
        saved.update({k: getattr(args, k) for k in ENVIRONMENT_ARGS if k in explicit})
        saved["session_hours"] = args.session_hours  # a session limit only ever applies to the current session
        saved["resume"] = args.resume
        args = argparse.Namespace(**saved)
        run_name = ckpt["run_name"]
    else:
        run_name = None

    overrides = parse_overrides(args.set)
    tag = args.tag or "-".join([args.model, args.preset] + args.set)
    run_name = run_name or f"{tag}-s{args.seed}-{datetime.now():%Y%m%d-%H%M%S}".replace("=", "_")
    if world > 1:
        names = [run_name]
        dist.broadcast_object_list(names)  # the processes' timestamps can differ by a second
        run_name = names[0]
    run_dir = os.path.join(args.out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    if ckpt is not None and rank == 0:
        # A resumed session may write to a different directory (e.g. a fresh Kaggle session),
        # so carry the earlier run files over.
        src_dir = os.path.dirname(os.path.abspath(args.resume))
        for name in ("config.json", "log.jsonl"):
            src, dst = os.path.join(src_dir, name), os.path.join(run_dir, name)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy(src, dst)

    torch.manual_seed(args.seed)
    rt = setup_runtime(args.precision)
    device = rt.device
    gpu = rt.gpu_name if world == 1 else f"{world}x {rt.gpu_name}"
    scaler = torch.amp.GradScaler("cuda") if rt.needs_grad_scaler else None

    meta = load_meta(args.data)
    train_sources = source_files(args.data, "train")
    mix = {k: float(v) for k, v in parse_overrides(args.mix).items()} or {k: len(v) for k, v in train_sources.items()}
    unknown = set(mix) - set(train_sources)
    if unknown:
        sys.exit(f"--mix names {sorted(unknown)}; {args.data} has training sources {sorted(train_sources)}")
    val_tokens = load_tokens(args.data, "val")
    val_extra = {k: v for k, v in source_files(args.data, "val").items() if k}
    token_bytes = torch.from_numpy(np.load(os.path.join(args.data, "token_bytes.npy"))).to(device)
    tokenizer = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))

    model = build_model(args.model, args.preset, vocab_size=meta["vocab_size"], max_seq_len=args.seq_len, **overrides)
    model.to(device)
    if world > 1:
        # Every process builds the same initial model from args.seed; after that the processes need their own random
        # streams, or the sampled softmax draws the same random columns on every GPU and the averaged gradient is
        # noisier than one from a single GPU (+0.006 bpb at 50M tokens on two seeds).
        torch.manual_seed(args.seed + 1_000_003 * rank)
    raw_model = model
    n_params = sum(p.numel() for p in model.parameters())
    n_embed = sum(p.numel() for n, p in model.named_parameters()
                  if "embed" in n.split(".")[0] or n.startswith("lm_head"))
    print(f"model {args.model}/{args.preset}  params {n_params / 1e6:.2f}M  (non-embedding {(n_params - n_embed) / 1e6:.2f}M)")
    print(f"config {dataclasses.asdict(model.config)}")
    print(f"device {gpu}, {rt.dtype}")

    optimizers = build_optimizers(raw_model, args.matrix_lr, args.embed_lr, args.head_lr, args.scalar_lr, args.muon_wd)
    muon = optimizers[1] if len(optimizers) > 1 else None
    micro_tokens = args.device_batch * args.seq_len
    assert args.total_batch % (micro_tokens * world) == 0, \
        "total-batch must be a multiple of device-batch * seq-len * number of GPUs"
    accum = args.total_batch // (micro_tokens * world)
    # Model init uses the same torch seed in every process; only the data differs.
    loader = RandomWindows([train_sources[k] for k in mix], list(mix.values()), args.seq_len, args.device_batch,
                           device, args.seed + 1_000_003 * rank)
    if len(train_sources) > 1:
        print("mix " + ", ".join(f"{k} {w / sum(mix.values()):.0%}" for k, w in mix.items()))

    step, tokens, train_time, next_eval = 0, 0, 0.0, args.eval_every
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(state)
        if scaler is not None and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if len(ckpt["loader_rng"]) == world:
            loader.rng.bit_generator.state = ckpt["loader_rng"][rank]
        else:
            # A run can move between machines with different GPU counts (one Colab T4, then Kaggle's two). Windows are
            # drawn at random from billions of tokens, so fresh streams, distinct from the earlier ones, serve as well.
            loader.rng = np.random.default_rng([args.seed, rank, ckpt["step"]])
            print(f"checkpoint has {len(ckpt['loader_rng'])} data streams for {world} GPU(s); starting fresh ones")
        step, tokens, train_time, next_eval = ckpt["step"], ckpt["tokens"], ckpt["train_time"], ckpt["next_eval"]
        if new_budget:
            p = tokens / args.max_tokens
            next_eval = (math.floor(p / args.eval_every) + 1) * args.eval_every
        print(f"resumed from {args.resume} at step {step}, {tokens / 1e6:.1f}M tokens, {train_time / 60:.1f} min")
        del ckpt
    ddp = None
    if world > 1:
        # Buffers stay per process: they are statistics (sampled-softmax target counts, evaluation diagnostics), not
        # state the processes have to agree on.
        model = ddp = DistributedDataParallel(model, broadcast_buffers=False, gradient_as_bucket_view=True)
    if args.compile:
        model = torch.compile(model)

    budget_s = args.budget_min * 60
    max_tokens = int(args.max_tokens)

    def progress():
        p = 0.0
        if budget_s > 0:
            p = max(p, train_time / budget_s)
        if max_tokens > 0:
            p = max(p, tokens / max_tokens)
        return p

    def evaluate():
        """Validation bpb, the model's diagnostics from that pass (see bm/models/__init__.py), and bpb on the
        dataset's other validation sources as `val_bpb_<source>`.

        Every process runs the same evaluation on identical weights, which keeps them in step without a barrier.
        """
        def score(tokens):
            return bits_per_byte(model, tokens, token_bytes, args.seq_len, args.device_batch, args.val_tokens,
                                 rt.autocast)

        has_stats = hasattr(raw_model, "eval_stats")
        bpb = score(val_tokens)
        stats = raw_model.eval_stats() if has_stats else {}
        for name, tokens in val_extra.items():
            stats[f"val_bpb_{name}"] = score(tokens)
        if has_stats:
            raw_model.eval_stats()  # discard the diagnostics of the extra passes
        return bpb, stats

    def describe(stats):
        return "".join(f" | {k} {v:.4g}" for k, v in stats.items())

    checkpoint_path = os.path.join(run_dir, "checkpoint.pt")

    def save_checkpoint():
        loader_rng = [loader.rng.bit_generator.state] * world
        if world > 1:
            dist.all_gather_object(loader_rng, loader.rng.bit_generator.state)
        if rank > 0:
            return
        state = dict(args=vars(args), run_name=run_name, model=raw_model.state_dict(),
                     optimizers=[opt.state_dict() for opt in optimizers],
                     scaler=scaler.state_dict() if scaler is not None else None,
                     loader_rng=loader_rng,
                     step=step, tokens=tokens, train_time=train_time, next_eval=next_eval)
        tmp = checkpoint_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, checkpoint_path)  # never leave a half-written checkpoint behind

    run_config = dict(vars(args), tag=tag, overrides=overrides, model_config=dataclasses.asdict(raw_model.config),
                      n_params=n_params, n_params_non_embedding=n_params - n_embed, accum=accum,
                      dtype=str(rt.dtype), gpu=gpu)
    if not args.resume and rank == 0:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(run_config, f, indent=2)
    log_file = open(os.path.join(run_dir, "log.jsonl") if rank == 0 else os.devnull, "a")

    def log(record):
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    print(f"budget {args.budget_min} min, max tokens {max_tokens or 'none'}, {accum} micro-steps of {micro_tokens} tokens")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    session_steps = 0
    session_elapsed = 0.0
    last_ckpt_time = train_time
    while True:
        p = progress()
        if p >= 1:
            break
        if args.session_hours > 0 and session_elapsed >= args.session_hours * 3600:
            save_checkpoint()
            print(f"session limit reached; continue with: python train.py --resume {checkpoint_path}")
            if world > 1:
                dist.destroy_process_group()
            return
        if args.ckpt_every_min > 0 and train_time - last_ckpt_time >= args.ckpt_every_min * 60:
            save_checkpoint()
            last_ckpt_time = train_time
        if p >= next_eval:
            bpb, stats = evaluate()
            print(f"  eval @ {p:.0%}: val bpb {bpb:.4f}{describe(stats)}")
            log(dict(type="eval", step=step, tokens=tokens, train_time=train_time, progress=p, val_bpb=bpb, **stats))
            next_eval += args.eval_every

        t0 = time.perf_counter()
        raw_model.progress = p
        lr_mult = lr_multiplier(p, args.warmup_frac, args.cooldown_frac)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * lr_mult
        if muon is not None:
            frac = min(step / 300, 1.0)
            for g in muon.param_groups:
                g["momentum"] = (1 - frac) * 0.85 + frac * 0.95

        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = loader.next()
            # Gradients are averaged across GPUs once per step, during the last micro-step's backward.
            sync = ddp is None or micro == accum - 1
            with contextlib.nullcontext() if sync else ddp.no_sync():
                with rt.autocast:
                    loss = model(x, y)
                loss_sum += loss.detach()
                loss = loss / accum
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
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        session_elapsed = time.time() - session_start
        if world > 1:
            # Every stop, checkpoint and eval decision depends on these, so all processes use the slowest one's.
            clocks = torch.tensor([dt, session_elapsed], device=device, dtype=torch.float64)
            dist.all_reduce(clocks, op=dist.ReduceOp.MAX)
            dt, session_elapsed = clocks.tolist()
        session_steps += 1
        if session_steps > UNTIMED_STEPS:
            train_time += dt
        tokens += args.total_batch
        step += 1

        if session_steps == UNTIMED_STEPS and device.type == "cuda":
            # On Windows the driver spills to system RAM instead of raising OOM, which is very slow.
            peak = torch.cuda.max_memory_allocated() / torch.cuda.get_device_properties(device).total_memory
            if peak > 0.85:
                print(f"WARNING: peak memory is {peak:.0%} of VRAM; lower --device-batch to avoid slow spilling")
        if step % args.log_every == 0 or session_steps == 1:
            if world > 1:
                dist.all_reduce(loss_sum)
            train_loss = loss_sum.item() / (accum * world)
            if not math.isfinite(train_loss):
                sys.exit(f"loss is {train_loss} at step {step}; stopping")
            tok_s = args.total_batch / dt
            print(f"step {step:5d} | loss {train_loss:.4f} | lr x{lr_mult:.3f} | {tok_s / 1e3:6.1f}k tok/s "
                  f"| {train_time / 60:5.1f} min | {tokens / 1e6:7.1f}M tok | {p:4.0%}")
            log(dict(type="train", step=step, tokens=tokens, train_time=train_time, progress=p,
                     loss=train_loss, lr_mult=lr_mult, tok_per_s=tok_s))

    final_bpb, final_stats = evaluate()
    if world > 1:
        dist.destroy_process_group()
        if rank > 0:
            return
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    # Optional, so runs on machines without the BLiMP file (e.g. Kaggle) still work.
    blimp, blimp_note = None, ""
    if os.path.exists(BLIMP_PATH):
        blimp, _ = blimp_accuracy(raw_model, load_blimp(BLIMP_PATH), tokenizer, meta["eot_id"], device, rt.autocast)
        blimp_note = f" | blimp {blimp:.2%}"
    print(f"final: val bpb {final_bpb:.4f} | {step} steps | {tokens / 1e6:.1f}M tokens | "
          f"{train_time / 60:.1f} min | peak mem {peak_gb:.2f} GB{blimp_note}{describe(final_stats)}")
    log(dict(type="eval", step=step, tokens=tokens, train_time=train_time, progress=1.0, val_bpb=final_bpb,
             blimp=blimp, **final_stats))
    log_file.close()

    torch.save(dict(model=raw_model.state_dict(), model_name=args.model,
                    config=dataclasses.asdict(raw_model.config), run_config=run_config),
               os.path.join(run_dir, "model.pt"))
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)  # model.pt replaces it; optimizer state is no longer needed

    if not args.no_samples:
        eot, end = meta["eot_id"], meta["special_tokens"]["<|end|>"]
        lines = []
        for prompt in SAMPLE_PROMPTS:
            ids = torch.tensor([[eot] + tokenizer.encode(prompt).ids], device=device)
            out = generate(raw_model, ids, 60, temperature=0.8, top_k=50, stop_ids=(eot, end), autocast=rt.autocast)
            text = tokenizer.decode(out[0, 1:].tolist(), skip_special_tokens=False)
            lines.append(text)
            print(f"--- {text}")
        with open(os.path.join(run_dir, "samples.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(lines) + "\n")

    result = dict(time=datetime.now().isoformat(timespec="seconds"), tag=tag, model=args.model, preset=args.preset,
                  overrides=overrides, seed=args.seed, n_params=n_params, n_params_non_embedding=n_params - n_embed,
                  budget_min=args.budget_min, max_tokens=max_tokens, train_min=train_time / 60, steps=step,
                  tokens=tokens, tok_per_s=tokens / max(train_time, 1e-9), val_bpb=final_bpb, blimp=blimp,
                  peak_mem_gb=peak_gb, gpu=gpu, dtype=str(rt.dtype), run_dir=run_dir, **final_stats)
    with open(os.path.join(args.out, "results.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
