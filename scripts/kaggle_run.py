"""Run a list of jobs inside a Kaggle notebook, one worker per GPU. Pushed and started by scripts/kaggle.py.

Each job is a train.py command line, `--ddp <train.py args>` for one run data-parallel on all the GPUs, or
`--script <path> <args>` for another project script. Jobs run from a scratch
directory whose `data/` links to the datasets attached to the notebook, so the relative paths train.py uses locally
(`--data data/<name>`, `data/blimp.tsv`) work unchanged. A run stopped at the session limit continues in a new push
that attaches the old one (`kaggle.py push ... --input <old push>`): its run directory appears as `ckpt/<run>`, so
the job line is `--ddp --resume ckpt/<run>/checkpoint.pt --data data/<name> --session-hours 11.5`. Training output goes to
/kaggle/working/runs, which Kaggle keeps as the notebook's output.

Job i runs on GPU i mod (number of GPUs), in order. A `--ddp` job waits for the jobs before it and runs alone; the
jobs after it start when it is done. Speed differs between Kaggle machines and even between the two
T4s of one machine (by ~4-5%), so a time-budget run is only comparable with a reference from the same batch on the
same GPU: put each reference at a position with the same parity as the runs it serves.

Usage (inside the notebook):
  python scripts/kaggle_run.py jobs.json
"""

import json
import os
import subprocess
import sys
import threading
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/tmp/bm-work"
OUTPUT = "/kaggle/working"
INPUT = "/kaggle/input"


def link_inputs(inputs: str = INPUT, work: str = WORK) -> list[str]:
    """Link every attached dataset directory (one with a meta.json or chat files) and the BLiMP file into work/data,
    every run directory with a checkpoint.pt or model.pt (from an earlier push attached with --input, or a
    checkpoint dataset attached with --dataset) into work/ckpt, and the generated casual chats into chat/."""
    data, ckpt = os.path.join(work, "data"), os.path.join(work, "ckpt")
    os.makedirs(data, exist_ok=True)
    os.makedirs(ckpt, exist_ok=True)
    linked = []
    for root, dirs, files in os.walk(inputs):
        name = os.path.basename(root)
        if ("checkpoint.pt" in files or "model.pt" in files) and not os.path.exists(os.path.join(ckpt, name)):
            os.symlink(root, os.path.join(ckpt, name))
            linked.append(f"ckpt/{name}")
        if ("meta.json" in files or "sft_meta.json" in files) and not os.path.exists(os.path.join(data, name)):
            os.symlink(root, os.path.join(data, name))
            linked.append(name)
        # The generated casual chats come as a dataset (kaggle.py upload-casual), too large to travel with the code.
        casual = os.path.join(SRC, "chat", "casual.jsonl")
        if "casual.jsonl" in files and not os.path.exists(casual):
            os.symlink(os.path.join(root, "casual.jsonl"), casual)
            linked.append("chat/casual.jsonl")
        if "blimp.tsv" in files and not os.path.exists(os.path.join(data, "blimp.tsv")):
            os.symlink(os.path.join(root, "blimp.tsv"), os.path.join(data, "blimp.tsv"))
            linked.append("blimp.tsv")
    return linked


def warm_cache() -> None:
    """Read every attached token file once, so all runs see it in the page cache.

    Attached datasets live on network storage. Without this, the first run on each dataset reads its random training
    windows from there and trains at about 60% of the speed of later runs, which skews time-budget comparisons.
    """
    start, total = time.time(), 0
    for root, _, files in os.walk(INPUT):
        for name in files:
            if name.endswith(".bin"):
                with open(os.path.join(root, name), "rb") as f:
                    while chunk := f.read(64 << 20):
                        total += len(chunk)
    print(f"read {total / 1e9:.1f} GB of token files into the page cache in {time.time() - start:.0f} s", flush=True)


def command(job: list[str], n_gpus: int) -> list[str]:
    if job[:1] == ["--script"]:
        return [sys.executable, os.path.join(SRC, job[1]), *job[2:]]
    launcher = [sys.executable]
    if job[:1] == ["--ddp"]:
        launcher += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}"]
        job = job[1:]
    out = [] if "--out" in job else ["--out", os.path.join(OUTPUT, "runs")]
    return [*launcher, os.path.join(SRC, "train.py"), *job, *out]


def run_job(job_id: int, job: list[str], gpus: list[int], status: dict, lock: threading.Lock) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), PYTHONUNBUFFERED="1")
    where = f"gpu {gpus[0]}" if len(gpus) == 1 else f"gpus {','.join(map(str, gpus))}"
    start = time.time()
    with open(os.path.join(OUTPUT, "logs", f"{job_id:03d}.log"), "w", encoding="utf-8") as log:
        log.write(f"# {where}: {' '.join(job)}\n")
        log.flush()
        proc = subprocess.Popen(command(job, len(gpus)), cwd=WORK, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        # Echoed to the notebook as well, because Kaggle shows a running notebook's printed lines but none of its
        # output files until the session ends.
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[job {job_id}] {line}", end="", flush=True)
        code = proc.wait()
    with lock:
        status[job_id] = dict(job=job, gpus=gpus, exit_code=code, minutes=round((time.time() - start) / 60, 1))
        with open(os.path.join(OUTPUT, "status.json"), "w") as f:
            json.dump(status, f, indent=1)
    print(f"job {job_id} on {where}: exit {code}", flush=True)


def run_parallel(jobs: list[tuple[int, list[str]]], n_gpus: int, status: dict, lock: threading.Lock) -> None:
    """Single-GPU jobs: job i on GPU i mod n_gpus, each GPU working through its share in order."""
    def worker(gpu: int) -> None:
        for job_id, job in jobs:
            if job_id % n_gpus == gpu:
                run_job(job_id, job, [gpu], status, lock)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    with open(sys.argv[1]) as f:
        job_list = json.load(f)
    os.makedirs(os.path.join(OUTPUT, "logs"), exist_ok=True)
    attached = sorted(os.listdir(INPUT)) if os.path.isdir(INPUT) else []
    print("attached:", attached, "linked:", link_inputs(), flush=True)
    warm_cache()
    import torch  # imported here so the notebook reports the data links before the slower torch import

    n_gpus = max(torch.cuda.device_count(), 1)
    status, lock = {}, threading.Lock()
    pending = []
    for job_id, job in enumerate(job_list):
        if job[:1] == ["--ddp"]:
            run_parallel(pending, n_gpus, status, lock)
            pending = []
            run_job(job_id, job, list(range(n_gpus)), status, lock)
        else:
            pending.append((job_id, job))
    run_parallel(pending, n_gpus, status, lock)
    failed = [i for i, s in status.items() if s["exit_code"] != 0]
    print(f"{len(status)} jobs finished on {n_gpus} GPU(s); failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
