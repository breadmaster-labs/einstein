"""Export a base or chat model as a self-contained folder for the Hugging Face Hub.

Writes the weights as model.safetensors (a pickle file like model.pt can run code when loaded, so the Hub flags it),
the model's shape as config.json, the tokenizer and its special token ids, the license, and a copy of the code that
runs it: the parts of `bm` that load the model and generate text, plus chat.py and the chat format for a chat
fine-tuned model.
The checkpoint's training settings stay behind, since they hold local paths. The folder's README.md (the model card)
is written by hand and left as it is.

Usage:
  python scripts/export_hf.py runs/final/model.pt --out hf/Einstein-249M
  python scripts/export_hf.py runs/sft6-c10/model.pt --out hf/Einstein-Instruct-249M
"""

import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["bm/__init__.py", "bm/data.py", "bm/generate.py", "bm/losses.py", "bm/runtime.py", "bm/models/__init__.py",
        "bm/models/baseline.py"]
CHAT_CODE = ["chat.py", "bm/chat.py"]
REQUIREMENTS = ["torch>=2.5", "numpy", "tokenizers", "safetensors"]
CHAT_REQUIREMENTS = ["rich"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="model.pt of a finished pretraining or chat fine-tuning run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    chat = bool(ckpt["run_config"].get("finetune"))
    data_dir = os.path.join(ROOT, ckpt["run_config"]["data"])
    os.makedirs(args.out, exist_ok=True)
    # safetensors refuses tensors that share memory or are views, so each is saved as its own contiguous copy.
    save_file({k: v.detach().clone().contiguous() for k, v in ckpt["model"].items()},
              os.path.join(args.out, "model.safetensors"), metadata=dict(format="pt"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(model_name=ckpt["model_name"], config=ckpt["config"]), f, indent=1)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({k: meta[k] for k in ("vocab_size", "special_tokens", "eot_id")}, f, indent=1)
    shutil.copy(os.path.join(data_dir, "tokenizer.json"), args.out)
    shutil.copy(os.path.join(ROOT, "LICENSE"), args.out)
    for path in CODE + (CHAT_CODE if chat else []):
        os.makedirs(os.path.join(args.out, os.path.dirname(path)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, path), os.path.join(args.out, path))
    with open(os.path.join(args.out, "requirements.txt"), "w") as f:
        f.write("\n".join(REQUIREMENTS + (CHAT_REQUIREMENTS if chat else [])) + "\n")
    n = sum(v.numel() for v in ckpt["model"].values())
    print(f"exported {'chat' if chat else 'base'} model, {n / 1e6:.2f}M parameters, to {args.out}")


if __name__ == "__main__":
    main()
