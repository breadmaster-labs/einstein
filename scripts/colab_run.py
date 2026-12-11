"""Train one long run on a free Colab GPU, session after session, keeping its checkpoint in a private Kaggle dataset.

Run by the notebook that `scripts/kaggle.py colab` writes. Colab wipes its disk when a session ends, so each session
downloads the tokenized dataset from the Kaggle notebook that built it (`kaggle.py data`), resumes from the checkpoint
in the dataset bm-ckpt-<name> if there is one, and uploads every new checkpoint as a new version of that dataset; older
versions are deleted, so the dataset holds one checkpoint. A Kaggle session continues the run by attaching the dataset:
`kaggle.py push <push> <jobs> --data <data> --dataset ckpt-<name>`, with the job
`--ddp --resume ckpt/bm-ckpt-<name>/checkpoint.pt --data data/<data> --session-hours 11.5`.

Needs the Kaggle CLI signed in; in Colab, the notebook reads the credentials from its secrets.

Usage (inside the notebook):
  python scripts/colab_run.py --user <kaggle user> --name final --data final32k -- <train.py args for a new run>
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/content/bm-work"
DOWNLOAD = "/content/bm-data"
CKPT = "/content/bm-ckpt"
OUT = "/content/bm-runs"
STAGE = "/content/bm-upload"
# Pretraining files only: the chat fine-tuning files (sft_*) are not needed here.
DATA_PATTERN = r"(^|/)((train|val)\w*\.bin|meta\.json|tokenizer\.json|token_bytes\.npy)$"
RUN_FILES = ("checkpoint.pt", "model.pt", "config.json", "log.jsonl", "samples.txt", "result.json")


def kaggle_command(*args: str) -> list[str]:
    exe = shutil.which("kaggle")
    if exe is None:
        sys.exit("the Kaggle CLI is not installed: pip install kaggle")
    return [exe, *args]


def kaggle(*args: str, capture: bool = False, cwd: str | None = None) -> str:
    out = subprocess.run(kaggle_command(*args), check=True, text=True, capture_output=capture, cwd=cwd)
    return out.stdout if capture else ""


def dataset_exists(ref: str) -> bool:
    """Whether the dataset exists. Getting this wrong would start the run over, so a refused status request (also the
    answer for a missing dataset) is checked against the account's dataset list, which fails on bad credentials; the
    list alone is not enough, because a new dataset takes a few minutes to appear in it."""
    if subprocess.run(kaggle_command("datasets", "status", ref), capture_output=True).returncode == 0:
        return True
    listing = kaggle("datasets", "list", "--mine", "--csv", capture=True)
    return any(line.split(",")[0] == ref for line in listing.splitlines())


def download_data(user: str, data: str) -> str:
    kaggle("kernels", "output", f"{user}/bm-data-{data}", "-p", DOWNLOAD, "--file-pattern", DATA_PATTERN)
    path = os.path.join(DOWNLOAD, "data", data)
    if not os.path.exists(os.path.join(path, "meta.json")):
        sys.exit(f"no dataset in the output of {user}/bm-data-{data}")
    return path


def upload(run_dir: str, ref: str, message: str, files: tuple[str, ...] = RUN_FILES) -> None:
    """Publishes the given files of the run directory as a new version of the private dataset `ref`, or creates the
    dataset."""
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)
    for name in files:
        src = os.path.join(run_dir, name)
        if os.path.exists(src):
            # A hard link keeps the checkpoint being uploaded intact while train.py replaces checkpoint.pt with a newer
            # one; the log is still being appended to, so it is copied.
            (os.link if name.endswith(".pt") else shutil.copy)(src, os.path.join(STAGE, name))
    slug = ref.split("/")[1]
    with open(os.path.join(STAGE, "dataset-metadata.json"), "w") as f:
        json.dump(dict(title=slug, id=ref, licenses=[dict(name="unknown")]), f)
    # Quiet, because the upload runs beside training and its progress bars would bury the training log. Run from the
    # folder itself: the CLI names its upload-resume files after the folder path and fails on some absolute paths.
    if dataset_exists(ref):
        out = kaggle("datasets", "version", "-p", ".", "-m", message, "--delete-old-versions", "--quiet",
                     "--keep-tabular", capture=True, cwd=STAGE)
    else:
        out = kaggle("datasets", "create", "-p", ".", "--quiet", "--keep-tabular", capture=True, cwd=STAGE)
    # The CLI exits successfully even when Kaggle refuses the dataset: when it is empty, or when one of the account's
    # notebooks already has its name (a push named like a Colab job's tag).
    if "error" in out.lower():
        sys.exit(f"Kaggle refused the upload to {ref}: {out.strip()}")
    print(f"uploaded {message} to {ref}", flush=True)


def wait_ready(ref: str, minutes: float = 30) -> None:
    """Waits until Kaggle has processed the dataset's latest version; until then it can't be downloaded, and with old
    versions deleted there is no other version to fall back on. A dataset created moments ago refuses status requests
    for a few minutes, so a refusal counts as still processing."""
    deadline = time.time() + minutes * 60

    def status() -> str:
        out = subprocess.run(kaggle_command("datasets", "status", ref), capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else "not visible yet"

    while (state := status()) != "ready":
        if time.time() > deadline:
            sys.exit(f"{ref} is still '{state}' after {minutes:.0f} minutes; check it on kaggle.com and try again")
        print(f"{ref} is {state}; waiting", flush=True)
        time.sleep(30)


def download_checkpoint(ref: str) -> None:
    """Downloads the run files of the dataset into CKPT, file by file (a whole-dataset download needs an archive that
    Kaggle builds only some time after each new version)."""
    wait_ready(ref)
    listing = kaggle("datasets", "files", ref, capture=True)
    for name in RUN_FILES:
        if any(line.split()[:1] == [name] for line in listing.splitlines()):
            kaggle("datasets", "download", ref, "-f", name, "-p", CKPT)


def latest(run_dir_glob: str) -> tuple[str, float, str] | None:
    """The run directory, the time and a description of its newest saved state (checkpoint or final model)."""
    found = []
    for name in ("model.pt", "checkpoint.pt"):
        for path in glob.glob(os.path.join(run_dir_glob, name)):
            found.append((os.path.getmtime(path), os.path.dirname(path), name))
    if not found:
        return None
    mtime, run_dir, name = max(found)
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(mtime))
    return run_dir, mtime, f"{os.path.basename(run_dir)}/{name} of {when}"


class Uploader:
    """Uploads each checkpoint train.py saves while it trains, one upload at a time, without stopping training."""

    def __init__(self, ref: str, run_dir_glob: str):
        self.ref, self.run_dir_glob, self.uploaded = ref, run_dir_glob, 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def try_upload(self) -> bool:
        state = latest(self.run_dir_glob)
        if state is None or state[1] <= self.uploaded:
            return True
        run_dir, mtime, message = state
        try:
            upload(run_dir, self.ref, message)
        except subprocess.CalledProcessError as e:
            print(f"upload failed ({e}); retrying with the next check", flush=True)
            return False
        self.uploaded = mtime
        return True

    def watch(self) -> None:
        while not self.stop.wait(60):
            self.try_upload()

    def finish(self) -> None:
        self.stop.set()
        self.thread.join()
        for _ in range(3):
            if self.try_upload():
                if self.uploaded:
                    wait_ready(self.ref)
                    print(f"{self.ref} is ready; this session's training is saved", flush=True)
                return
            time.sleep(60)
        sys.exit(f"could not upload the last checkpoint; {self.ref} keeps the one uploaded before it")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Kaggle account that owns the datasets")
    ap.add_argument("--name", required=True, help="run name; its checkpoint lives in the dataset bm-ckpt-<name>")
    ap.add_argument("--data", required=True, help="dataset built by `kaggle.py data <name>`, e.g. final32k")
    ap.add_argument("--session-hours", type=float, default=11)
    ap.add_argument("--ckpt-every-min", type=float, default=30)
    ap.add_argument("--max-tokens", default=None, help="new token budget for a resumed run (see train.py)")
    ap.add_argument("train_args", nargs=argparse.REMAINDER, help="after --: train.py arguments for a new run")
    args = ap.parse_args()
    train_args = args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args

    import torch  # imported here so a missing GPU is reported before the long downloads
    if not torch.cuda.is_available():
        sys.exit("no GPU: choose Runtime > Change runtime type > T4 GPU, then run the notebook again")

    ref = f"{args.user}/bm-ckpt-{args.name}"
    print(f"downloading {args.data} from Kaggle", flush=True)
    start = time.time()
    data_dir = download_data(args.user, args.data)
    print(f"dataset ready in {(time.time() - start) / 60:.0f} min", flush=True)
    os.makedirs(os.path.join(WORK, "data"), exist_ok=True)
    link = os.path.join(WORK, "data", args.data)
    if not os.path.exists(link):
        os.symlink(data_dir, link)

    common = ["--data", f"data/{args.data}", "--out", OUT, "--session-hours", str(args.session_hours),
              "--ckpt-every-min", str(args.ckpt_every_min)]
    if dataset_exists(ref):
        print(f"downloading the checkpoint from {ref}", flush=True)
        download_checkpoint(ref)
        if not os.path.exists(os.path.join(CKPT, "checkpoint.pt")):
            sys.exit(f"{ref} holds a finished run (model.pt), nothing to continue")
        command = ["--resume", os.path.join(CKPT, "checkpoint.pt"), *common]
        if args.max_tokens:
            command += ["--max-tokens", args.max_tokens]
    else:
        if not train_args:
            sys.exit(f"{ref} does not exist yet, and no train.py arguments were given to start the run")
        print(f"starting a new run; its checkpoints go to {ref}", flush=True)
        command = [*train_args, *common]

    uploader = Uploader(ref, os.path.join(OUT, "*"))
    uploader.thread.start()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    code = subprocess.call([sys.executable, os.path.join(SRC, "train.py"), *command], cwd=WORK, env=env)
    print(f"train.py exited with code {code}; uploading the last checkpoint", flush=True)
    uploader.finish()
    sys.exit(code)


if __name__ == "__main__":
    main()
