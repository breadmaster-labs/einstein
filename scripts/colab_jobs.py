"""Run script jobs such as fine-tuning on a free Colab GPU, one after another, saving each one's results in its own
private Kaggle dataset.

Run by the notebook that `scripts/kaggle.py colab` writes for a jobs file of `--script` lines. Colab wipes its disk
when a session ends, so each session downloads what the jobs need from Kaggle: the files of each dataset built by
`kaggle.py data` or `kaggle.py chat` (only the token files the jobs read), BLiMP, and the finished models (model.pt and
config.json) in the outputs of earlier pushes. They are linked as on Kaggle (scripts/kaggle_run.py), so the job lines
are the same: `--script finetune.py ckpt/<run>/model.pt --data data/<chat files> --tag <tag> ...`.

Each job writes its run directory to `--out` as `<tag>-s<seed>-<time>`, as finetune.py and gen_chat.py do. When the job
finishes, every file in that directory goes to the dataset bm-<tag>, with its result row for a fine-tuning job. A job
whose dataset already exists is skipped, so running the notebook again after Colab ends a session early continues with
the jobs that are left.

Usage (inside the notebook):
  python scripts/colab_jobs.py --user <kaggle user> --data final32k --data chat-short --input final-k3 --jobs jobs.json
"""

import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colab_run import dataset_exists, kaggle, upload, wait_ready  # noqa: E402
from kaggle_run import link_inputs  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/content/bm-work"
INPUTS = "/content/bm-inputs"
OUT = "/content/bm-runs"


def option(job: list[str], name: str) -> str | None:
    return job[job.index(name) + 1] if name in job else None


def with_option(job: list[str], name: str, value: str) -> list[str]:
    if name in job:
        i = job.index(name)
        return [*job[:i + 1], value, *job[i + 2:]]
    return [*job, name, value]


def replay_sources(jobs: list[list[str]]) -> set[str]:
    sources = set()
    for job in jobs:
        if "--replay" in job:
            for arg in job[job.index("--replay") + 1:]:
                if arg.startswith("--"):
                    break
                sources.add(arg.split("=")[0])
    return sources


def download(user: str, data: list[str], inputs: list[str], sources: set[str]) -> None:
    # Of the pretraining token files only the replayed sources and the validation file are read; chat files come too.
    train = "|".join(sorted(sources)) or "none"
    data_files = (rf"(^|/)(meta\.json|tokenizer\.json|token_bytes\.npy|val\.bin|sft_\w+\.(bin|json)"
                  rf"|train_({train})\.bin)$")
    for name in data:
        print(f"downloading {name}", flush=True)
        kaggle("kernels", "output", f"{user}/bm-data-{name}", "-p", os.path.join(INPUTS, name),
               "--file-pattern", data_files)
    kaggle("kernels", "output", f"{user}/bm-data-blimp", "-p", os.path.join(INPUTS, "blimp"),
           "--file-pattern", r"blimp\.tsv$")
    for name in inputs:
        print(f"downloading the model from {name}", flush=True)
        kaggle("kernels", "output", f"{user}/bm-{name}", "-p", os.path.join(INPUTS, name),
               "--file-pattern", r"(^|/)(model\.pt|config\.json)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Kaggle account that owns the datasets")
    ap.add_argument("--data", action="append", default=[], help="dataset built by kaggle.py data or chat (repeatable)")
    ap.add_argument("--input", action="append", default=[], help="earlier push whose models the jobs use (repeatable)")
    ap.add_argument("--jobs", required=True, help="JSON list of jobs, each a --script command line")
    args = ap.parse_args()
    with open(args.jobs) as f:
        jobs = json.load(f)
    for job in jobs:
        if job[:1] != ["--script"] or not option(job, "--tag"):
            sys.exit(f"each Colab job is a --script line with a --tag, not: {' '.join(job)}")

    import torch  # imported here so a missing GPU is reported before the long downloads
    if not torch.cuda.is_available():
        sys.exit("no GPU: choose Runtime > Change runtime type > T4 GPU, then run the notebook again")

    todo = [job for job in jobs if not dataset_exists(f"{args.user}/bm-{option(job, '--tag')}")]
    for job in jobs:
        if job not in todo:
            tag = option(job, "--tag")
            print(f"{tag}: already saved in {args.user}/bm-{tag}, skipped", flush=True)
    if not todo:
        print("all jobs are done", flush=True)
        return

    download(args.user, args.data, args.input, replay_sources(todo))
    print("linked:", link_inputs(INPUTS, WORK), flush=True)

    failed = []
    for job in todo:
        tag = option(job, "--tag")
        command = [sys.executable, os.path.join(SRC, job[1]), *with_option(job[2:], "--out", OUT)]
        print(f"=== {tag}: {' '.join(job[1:])}", flush=True)
        code = subprocess.call(command, cwd=WORK, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        runs = sorted(glob.glob(os.path.join(OUT, f"{tag}-s*")), key=os.path.getmtime)
        if code != 0 or not runs:
            print(f"{tag} failed (exit code {code}); its results are not uploaded", flush=True)
            failed.append(tag)
            continue
        results = os.path.join(OUT, "finetune.jsonl")
        if os.path.exists(results):
            with open(results) as f:
                rows = [row for row in map(json.loads, filter(str.strip, f)) if row.get("tag") == tag]
            if rows:
                with open(os.path.join(runs[-1], "result.json"), "w") as f:
                    json.dump(rows[-1], f, indent=1)
        ref = f"{args.user}/bm-{tag}"
        upload(runs[-1], ref, tag, tuple(sorted(os.listdir(runs[-1]))))
        wait_ready(ref)
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")
    print("all jobs are done and saved", flush=True)


if __name__ == "__main__":
    main()
