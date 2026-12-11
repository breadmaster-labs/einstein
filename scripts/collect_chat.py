"""Collect the conversations judge_chat.py kept in gen_chat.py runs into the chat files fine-tuning reads.

Every reply is checked again with gen_chat.py's current rules, so a rule added after a run applies to its
conversations too, and only the messages are kept. A fixed random set is held out to measure how well fine-tuning
learns this kind of chat.

Writes chat/casual.jsonl and chat/casual_val.jsonl.

Usage:
  python scripts/collect_chat.py runs/kaggle/gen-chat/runs/gen-chat-*
"""

import argparse
import json
import os
import random
from collections import Counter

from gen_chat import ROOT, check_reply

VAL_CONVERSATIONS = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", help="gen_chat.py run directories with a kept.jsonl")
    args = ap.parse_args()

    kept, dropped = [], Counter()
    for run_dir in args.run_dirs:
        with open(os.path.join(run_dir, "kept.jsonl"), encoding="utf-8") as f:
            for line in filter(str.strip, f):
                messages = json.loads(line)["messages"]
                system = messages[0]["content"] if messages[0]["role"] == "system" else None
                reasons = {check_reply(m["content"], system) for m in messages if m["role"] == "assistant"} - {"ok"}
                if reasons:
                    dropped.update(reasons)
                else:
                    kept.append(dict(messages=messages))
    random.Random(0).shuffle(kept)
    for name, part in (("casual_val.jsonl", kept[:VAL_CONVERSATIONS]), ("casual.jsonl", kept[VAL_CONVERSATIONS:])):
        with open(os.path.join(ROOT, "chat", name), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in part)
    print(f"kept {len(kept)} conversations ({VAL_CONVERSATIONS} held out), dropped {dict(dropped)}")


if __name__ == "__main__":
    main()
