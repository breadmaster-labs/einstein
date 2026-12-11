"""Run experiments on Kaggle GPUs: build the dataset there, push job lists, and pull the results back.

Each push packages the current code (bm/, scripts/, the top-level scripts and chat/) with a list of jobs into a single
private script notebook that runs them two at a time on a T4 x2 machine (scripts/kaggle_run.py). `pull` downloads the
logs, samples and result rows, and appends the rows to the local runs/results.jsonl, so scripts/compare.py lists them,
grouped by GPU. Model checkpoints stay on Kaggle.

A jobs file has one job per line, written like a `scripts/jobs.py add` command line; blank lines and lines starting
with # are skipped. Training jobs name their dataset, e.g. `--data data/fw16k`.

`colab` writes a Colab notebook instead, for one training run on a free Colab GPU that keeps its checkpoint in a
private Kaggle dataset (scripts/colab_run.py), so it can continue on Kaggle and in later Colab sessions.

Needs the Kaggle CLI (`uv tool install kaggle`) signed in (`kaggle auth login`), and KAGGLE_USERNAME set to the
account name.

Usage:
  python scripts/kaggle.py blimp                                               # notebook bm-data-blimp, once
  python scripts/kaggle.py data mix32k --sources fineweb=1e9 synth=300e6 chat=0   # notebook bm-data-mix32k
  python scripts/kaggle.py push lr-sweep jobs.txt --data fw16k                 # BLiMP is attached to every push
  python scripts/kaggle.py push final-2 jobs.txt --data mix32k --input final-1    # resume: see kaggle_run.py
  python scripts/kaggle.py push gen-pilot jobs.txt --pip vllm                  # installs packages, internet on
  python scripts/kaggle.py colab final job.txt --data final32k                 # writes runs/colab/final.ipynb
  python scripts/kaggle.py colab gen-pilot jobs.txt --pip vllm                # script jobs needing extra packages
  python scripts/kaggle.py push final-k1 jobs.txt --data final32k --dataset ckpt-final   # continue it on Kaggle
  python scripts/kaggle.py upload-casual                                       # after scripts/collect_chat.py
  python scripts/kaggle.py status lr-sweep
  python scripts/kaggle.py pull lr-sweep
"""

import argparse
import base64
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

from colab_run import dataset_exists

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PULL_DIR = os.path.join(ROOT, "runs", "kaggle")
RESULTS = os.path.join(ROOT, "runs", "results.jsonl")
# Small files only: checkpoints (model.pt, checkpoint.pt) would take minutes to download for no use here.
PULL_PATTERN = r".*\.(jsonl|json|txt|log)$"

# Kaggle refuses a notebook script over about 1 MB, so the generated casual chats (~6 MB) go to every push as a private
# dataset instead of in the code, and kaggle_run.py links them back into chat/. `upload-casual` publishes them.
CASUAL = os.path.join(ROOT, "chat", "casual.jsonl")
CASUAL_DATASET = "casual-chats"

COLAB_DIR = os.path.join(ROOT, "runs", "colab")
COLAB_INTRO = """\
# bm-{name} on a free Colab T4

Trains one run, session after session. Its checkpoint is kept in the private Kaggle dataset `{user}/bm-ckpt-{name}`
and uploaded every 30 minutes, so a session that ends or is cut off loses at most about half an hour of training.

**Once:** in the key icon on the left (Secrets), add your Kaggle API token as `KAGGLE_API_TOKEN` (or the legacy
`KAGGLE_USERNAME` and `KAGGLE_KEY`) and turn on notebook access. Check that Runtime > Change runtime type shows T4 GPU.

**Every session:** Runtime > Run all, and keep this tab open; Colab disconnects tabs that look abandoned. Each session
downloads the dataset (~10 GB, several minutes), continues from the last uploaded checkpoint and stops itself before
Colab's 12-hour limit.
"""
COLAB_SETTINGS = """\
SESSION_HOURS = 11  # Colab ends free sessions after at most 12 hours; this leaves time for downloads and uploads
MAX_TOKENS = None  # e.g. 5e9 gives the run a new token budget (only allowed while its learning rate is flat)
"""
COLAB_RUN = """\
import base64, io, os, subprocess, sys, zipfile
from google.colab import userdata

for secret in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        os.environ[secret] = userdata.get(secret)
    except userdata.SecretNotFoundError:
        pass
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
CODE = {code!r}
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/content/bm-src")
command = [sys.executable, "/content/bm-src/scripts/colab_run.py", "--user", {user!r}, "--name", {name!r},
           "--data", {data!r}, "--session-hours", str(SESSION_HOURS)]
if MAX_TOKENS:
    command += ["--max-tokens", str(MAX_TOKENS)]
command += ["--", *{train_args!r}]
# Piped and printed line by line, because a notebook does not show what a child process writes to its own output.
proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
print("exit code", proc.wait())
"""
COLAB_JOBS_INTRO = """\
# bm-{name} on a free Colab T4

Runs {n} job(s) one after another: {tags}. Each finished job's results are saved in its own private Kaggle dataset,
`{user}/bm-<tag>`.

**Once:** in the key icon on the left (Secrets), add your Kaggle API token as `KAGGLE_API_TOKEN` (or the legacy
`KAGGLE_USERNAME` and `KAGGLE_KEY`) and turn on notebook access. Check that Runtime > Change runtime type shows T4 GPU.

**Run:** Runtime > Run all, and keep this tab open; Colab disconnects tabs that look abandoned. The session downloads
the data and models it needs (several GB, a few minutes). If Colab ends the session early, Run all again later: jobs
already saved are skipped.
"""
COLAB_JOBS_RUN = """\
import base64, io, os, subprocess, sys, zipfile
from google.colab import userdata

for secret in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        os.environ[secret] = userdata.get(secret)
    except userdata.SecretNotFoundError:
        pass
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "uv"], check=True)
# uv instead of pip for the extra packages, which pip takes many minutes to resolve and install.
PIP = {pip!r}
if PIP:
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "-q", *PIP], check=True)
CODE = {code!r}
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/content/bm-src")
command = [sys.executable, "/content/bm-src/scripts/colab_jobs.py", "--user", {user!r}, *{sources!r},
           "--jobs", "/content/bm-src/jobs.json"]
# Piped and printed line by line, because a notebook does not show what a child process writes to its own output.
proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
print("exit code", proc.wait())
"""

BOOTSTRAP = """\
import base64, io, subprocess, sys, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/bm-src")
# uv instead of pip: pip took 18 minutes of GPU quota to install vLLM on Kaggle.
if PIP:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "-q", *PIP], check=True)
sys.exit(subprocess.call([sys.executable, "/tmp/bm-src/scripts/kaggle_run.py", "/tmp/bm-src/jobs.json"]))
"""


def user() -> str:
    name = os.environ.get("KAGGLE_USERNAME")
    if not name:
        sys.exit("set KAGGLE_USERNAME to your Kaggle account name")
    return name


def slug(name: str) -> str:
    return f"bm-{name}"


def kaggle(*args: str) -> None:
    exe = shutil.which("kaggle")
    if exe is None:
        sys.exit("the Kaggle CLI is not installed: uv tool install kaggle")
    subprocess.run([exe, *args], check=True)


def code_archive(extra: dict[str, str], leave_out: tuple[str, ...] = ()) -> str:
    """The project code, plus `extra` files by name and without the `leave_out` paths, as a base64 zip."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("bm", "scripts", "chat"):
            for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, folder)):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                for f in filenames:
                    path = os.path.join(dirpath, f)
                    name = os.path.relpath(path, ROOT).replace(os.sep, "/")
                    if f.endswith((".py", ".jsonl", ".md")) and name not in leave_out:
                        z.write(path, name)
        for path in ("train.py", "finetune.py", "sample.py"):
            z.write(os.path.join(ROOT, path), path)
        for name, text in extra.items():
            z.writestr(name, text)
    return base64.b64encode(buf.getvalue()).decode()


def upload_casual() -> None:
    """Publishes chat/casual.jsonl as a new version of the private dataset bm-casual-chats, or creates it."""
    ref = f"{user()}/{slug(CASUAL_DATASET)}"
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(CASUAL, folder)
        with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
            json.dump(dict(title=slug(CASUAL_DATASET), id=ref, licenses=[dict(name="unknown")]), f)
        command = ["version", "-m", "casual chats", "--delete-old-versions"] if dataset_exists(ref) else ["create"]
        out = subprocess.run([shutil.which("kaggle"), "datasets", *command, "-p", folder], capture_output=True,
                             text=True).stdout
    # The CLI exits successfully even when Kaggle refuses the dataset, e.g. when a notebook already has its name.
    if "error" in out.lower():
        sys.exit(f"Kaggle refused the upload to {ref}: {out.strip()}")
    print(f"uploaded {CASUAL} to {ref}; push attaches it")


def push(name: str, jobs: list[list[str]], data: list[str], gpu: bool, internet: bool, inputs=(), datasets=(),
         pip=()) -> None:
    kernel = slug(name)
    with tempfile.TemporaryDirectory() as folder:
        code = code_archive({"jobs.json": json.dumps(jobs)}, leave_out=("chat/casual.jsonl",))
        with open(os.path.join(folder, "run.py"), "w") as f:
            f.write(f"CODE = {code!r}\nPIP = {list(pip)!r}\n{BOOTSTRAP}")
        metadata = dict(id=f"{user()}/{kernel}", title=kernel, code_file="run.py", language="python",
                        kernel_type="script", is_private=True, enable_gpu=gpu, enable_internet=internet,
                        dataset_sources=[f"{user()}/{slug(d)}" for d in (*datasets, CASUAL_DATASET)],
                        competition_sources=[],
                        model_sources=[],
                        kernel_sources=[f"{user()}/{slug('data-' + d)}" for d in data]
                        + [f"{user()}/{slug(i)}" for i in inputs])
        if gpu:
            metadata["machine_shape"] = "NvidiaTeslaT4"
        with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
            json.dump(metadata, f, indent=1)
        kaggle("kernels", "push", "-p", folder)
    print(f"pushed {len(jobs)} job(s) as {user()}/{kernel}; check with: python scripts/kaggle.py status {name}")


def notebook_cell(kind: str, text: str) -> dict:
    out = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    return out if kind == "markdown" else dict(out, execution_count=None, outputs=[])


def write_colab(name: str, data: str, train_args: list[str]) -> None:
    """A notebook that unpacks the code it carries and runs scripts/colab_run.py; colab_run.py sets --data."""
    train_args = [a for i, a in enumerate(train_args) if a != "--data" and train_args[i - 1:i] != ["--data"]]
    run = COLAB_RUN.format(code=code_archive({}), user=user(), name=name, data=data, train_args=train_args)
    write_notebook(name, [notebook_cell("markdown", COLAB_INTRO.format(name=name, user=user())),
                          notebook_cell("code", COLAB_SETTINGS), notebook_cell("code", run)])


def write_colab_jobs(name: str, data: list[str], inputs: list[str], jobs: list[list[str]], pip: list[str]) -> None:
    """A notebook that unpacks the code it carries, with the jobs, and runs scripts/colab_jobs.py."""
    sources = [a for d in data for a in ("--data", d)] + [a for i in inputs for a in ("--input", i)]
    run = COLAB_JOBS_RUN.format(code=code_archive({"jobs.json": json.dumps(jobs)}), user=user(), sources=sources,
                                pip=pip)
    tags = ", ".join(job[job.index("--tag") + 1] for job in jobs)
    intro = COLAB_JOBS_INTRO.format(name=name, n=len(jobs), tags=tags, user=user())
    write_notebook(name, [notebook_cell("markdown", intro), notebook_cell("code", run)])


def write_notebook(name: str, cells: list[dict]) -> None:
    notebook = dict(nbformat=4, nbformat_minor=0, cells=cells,
                    metadata=dict(accelerator="GPU", colab=dict(gpuType="T4", provenance=[]),
                                  kernelspec=dict(name="python3", display_name="Python 3"),
                                  language_info=dict(name="python")))
    os.makedirs(COLAB_DIR, exist_ok=True)
    path = os.path.join(COLAB_DIR, f"{name}.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"wrote {os.path.relpath(path, ROOT)}; open it at colab.research.google.com (File > Upload notebook)")


def read_jobs(path: str) -> list[list[str]]:
    with open(path) as f:
        lines = [line.strip() for line in f]
    jobs = [shlex.split(line) for line in lines if line and not line.startswith("#")]
    for job in jobs:
        if job[:1] != ["--script"] and "--data" not in job:
            sys.exit(f"training job without --data: {' '.join(job)}")
    return jobs


def pull(name: str) -> None:
    dest = os.path.join(PULL_DIR, name)
    os.makedirs(dest, exist_ok=True)
    kaggle("kernels", "output", f"{user()}/{slug(name)}", "-p", dest, "-o", "--file-pattern", PULL_PATTERN)
    pulled = os.path.join(dest, "runs", "results.jsonl")
    if not os.path.exists(pulled):
        print("no result rows yet")
        return
    seen = set()
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            seen = {json.loads(line)["run_dir"] for line in f if line.strip()}
    new = []
    with open(pulled) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                # Point run_dir at the pulled copy, which also makes rows from one pull recognizable on the next.
                row["run_dir"] = os.path.relpath(os.path.join(dest, "runs", os.path.basename(row["run_dir"])), ROOT)
                if row["run_dir"] not in seen:
                    new.append(row)
    with open(RESULTS, "a") as f:
        for row in new:
            f.write(json.dumps(row) + "\n")
    print(f"appended {len(new)} new result row(s) to {os.path.relpath(RESULTS, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("blimp", help="download BLiMP on Kaggle, for the grammar score of every run")
    d = sub.add_parser("data", help="build a tokenized dataset on Kaggle")
    d.add_argument("name", help="dataset name, used as --data data/<name> and in push --data <name>")
    d.add_argument("--vocab-size", type=int, default=32768)
    d.add_argument("--sources", nargs="+", required=True, metavar="NAME=TOKENS",
                   help="training tokens per source, as in scripts/prepare_data.py")
    d.add_argument("--chat-tokens", type=float, default=0,
                   help="also write chat fine-tuning files with this many training tokens (scripts/prepare_chat.py)")
    ch = sub.add_parser("chat", help="build chat fine-tuning files on Kaggle from a dataset's tokenizer")
    ch.add_argument("name", help="name of the chat files' dataset, used as finetune.py --data data/<name>")
    ch.add_argument("--data", required=True, help="pretraining dataset whose tokenizer is used, e.g. final32k")
    ch.epilog = "Further options go to scripts/prepare_chat.py, e.g. --max-tokens 200e6 --drop-roleplay."
    p = sub.add_parser("push", help="run a jobs file on a T4 x2 notebook")
    p.add_argument("name")
    p.add_argument("jobs")
    p.add_argument("--data", action="append", default=[], help="dataset name, e.g. fw16k (repeatable)")
    p.add_argument("--pip", nargs="*", default=[],
                   help="extra packages to install first, e.g. vllm; turns on the notebook's internet access")
    p.add_argument("--input", action="append", default=[],
                   help="earlier push whose output to attach, e.g. the previous session of a long run (repeatable)")
    p.add_argument("--dataset", action="append", default=[],
                   help="private dataset to attach, e.g. ckpt-final for the checkpoint of a Colab run (repeatable)")
    c = sub.add_parser("colab", help="write a Colab notebook for one long training run or a list of script jobs")
    c.add_argument("name", help="notebook name; a training run keeps its checkpoint in the dataset bm-ckpt-<name>")
    c.add_argument("job", help="jobs file: one train.py command line (no --ddp), or --script lines each with a --tag")
    c.add_argument("--data", action="append", default=[], help="dataset name, e.g. final32k (repeatable)")
    c.add_argument("--input", action="append", default=[],
                   help="for script jobs: earlier push whose models they use, e.g. final-k3 (repeatable)")
    c.add_argument("--pip", nargs="*", default=[], help="for script jobs: extra packages to install, e.g. vllm")
    for name in ("status", "pull"):
        sub.add_parser(name).add_argument("name")
    sub.add_parser("upload-casual", help="publish chat/casual.jsonl as the dataset every push attaches")
    # Options the chat command doesn't know are passed on to scripts/prepare_chat.py.
    args, extra = ap.parse_known_args()
    if extra and args.command != "chat":
        ap.error(f"unrecognized arguments: {' '.join(extra)}")

    if args.command == "blimp":
        jobs = [["--script", "scripts/prepare_blimp.py", "--out", "/kaggle/working/data/blimp.tsv"]]
        push("data-blimp", jobs, data=[], gpu=False, internet=True)
    elif args.command == "data":
        out = f"/kaggle/working/data/{args.name}"
        jobs = [["--script", "scripts/prepare_data.py", "--out", out, "--vocab-size", str(args.vocab_size),
                 "--sources", *args.sources]]
        if args.chat_tokens:
            jobs.append(["--script", "scripts/prepare_chat.py", "--data", out, "--max-tokens", str(args.chat_tokens)])
        push(f"data-{args.name}", jobs, data=[], gpu=False, internet=True)
    elif args.command == "chat":
        job = ["--script", "scripts/prepare_chat.py", "--data", f"data/{args.data}",
               "--out", f"/kaggle/working/data/{args.name}", *extra]
        push(f"data-{args.name}", [job], data=[args.data], gpu=False, internet=True)
    elif args.command == "push":
        push(args.name, read_jobs(args.jobs), [*args.data, "blimp"], gpu=True, internet=bool(args.pip),
             inputs=args.input, datasets=args.dataset, pip=args.pip)
    elif args.command == "upload-casual":
        upload_casual()
    elif args.command == "colab":
        jobs = read_jobs(args.job)
        if all(job[:1] == ["--script"] for job in jobs):
            if not all("--tag" in job for job in jobs):
                sys.exit("each script job needs a --tag, which names the dataset its results are saved in")
            write_colab_jobs(args.name, args.data, args.input, jobs, args.pip)
        elif len(jobs) == 1 and jobs[0][:1] != ["--ddp"] and len(args.data) == 1:
            write_colab(args.name, args.data[0], jobs[0])
        else:
            sys.exit("a Colab jobs file holds one train.py command line (no --ddp, one --data) or --script lines")
    elif args.command == "status":
        kaggle("kernels", "status", f"{user()}/{slug(args.name)}")
    else:
        pull(args.name)


if __name__ == "__main__":
    main()
