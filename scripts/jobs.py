"""Queue of training runs and other GPU jobs, executed one at a time on frozen code and an otherwise idle machine.

Timed runs are only comparable when nothing else competes for the CPU or GPU: eager PyTorch on Windows is limited
by how fast Python launches kernels. The runner waits until the machine is quiet before each job, watches the CPU
use of every other process while the job runs, and restarts the job when the CPU gets busy or another Python process
of this project (such as a training run started by hand) keeps running. A restarted attempt leaves no result row,
because train.py appends to runs/results.jsonl only when it finishes. GPU work from other programs (an image
generator, a game) uses little CPU and is not detected.

Adding a job copies its script (train.py unless --script names another), bm/ and chat/ (the persona conversations
fine-tuning reads) as they are at that moment, so code can be edited while the queue runs. Probes and evaluations go through the queue too: run by hand between jobs, they
would get the next job started in a quiet gap and then restarted when they resume.
Windows only (it reads CPU times through the Win32 API); Kaggle runs call train.py directly.

Usage:
  python scripts/jobs.py add --preset d6 --budget-min 10 --seed 0 --tag wd-d6 --set weight_decay=0.1
  python scripts/jobs.py add --script scripts/blimp.py runs/<run>/model.pt
  python scripts/jobs.py run          # runs pending jobs until none are left; jobs added meanwhile are picked up
  python scripts/jobs.py status
  python scripts/jobs.py wait 3 4 5   # blocks until those jobs finish, then prints their final lines
"""

import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict, deque
from ctypes import byref, wintypes
from datetime import datetime

QUEUE_DIR = os.path.join("runs", "queue")
JOBS_FILE = os.path.join(QUEUE_DIR, "jobs.jsonl")
LOCK_FILE = os.path.join(QUEUE_DIR, "runner.pid")
SAMPLE_SEC = 10
WINDOW = 6  # samples averaged before judging the CPU busy, so short bursts (a tool call, a page load) are tolerated
# Average CPU of all other processes, in cores, above which a run counts as contended. Ordinary desktop use (a
# browser, chat apps) measured 0.6-1.6 cores during clean d6 runs; a PyTorch job on the CPU takes several cores.
BUSY_CORES = 2.5
# Another training run of this project shares the GPU while using well under a core, so any sustained CPU use by
# this venv's other Python processes counts. Short commands (compare.py, a status query) average out in the window.
PROJECT_CORES = 0.1
MAX_ATTEMPTS = 4
VENV_PYTHON = os.path.normcase(os.path.abspath(sys.executable))

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.OpenProcess.restype = wintypes.HANDLE
TH32CS_SNAPPROCESS = 0x2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259


class ProcessEntry(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


def _seconds(ft: wintypes.FILETIME) -> float:
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7


def list_processes() -> dict[int, int]:
    """Parent pid of every running process, keyed by pid."""
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    entry = ProcessEntry()
    entry.dwSize = ctypes.sizeof(entry)
    parents = {}
    ok = kernel32.Process32FirstW(snapshot, byref(entry))
    while ok:
        parents[entry.th32ProcessID] = entry.th32ParentProcessID
        ok = kernel32.Process32NextW(snapshot, byref(entry))
    kernel32.CloseHandle(snapshot)
    return parents


def process_tree(root: int, parents: dict[int, int]) -> set[int]:
    """The process and all its descendants. The venv's python.exe is a launcher that starts the real interpreter
    as a child, so the training work happens one level below the process the runner starts."""
    children = defaultdict(list)
    for pid, parent in parents.items():
        children[parent].append(pid)
    tree, stack = set(), [root]
    while stack:
        pid = stack.pop()
        if pid not in tree:
            tree.add(pid)
            stack.extend(children[pid])
    return tree


def cpu_seconds(pid: int) -> float:
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return 0.0
    times = [wintypes.FILETIME() for _ in range(4)]  # creation, exit, kernel, user
    ok = kernel32.GetProcessTimes(handle, *map(byref, times))
    kernel32.CloseHandle(handle)
    return _seconds(times[2]) + _seconds(times[3]) if ok else 0.0


def alive(pid: int) -> bool:
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    code = wintypes.DWORD()
    kernel32.GetExitCodeProcess(handle, byref(code))
    kernel32.CloseHandle(handle)
    return code.value == STILL_ACTIVE


def image_path(pid: int) -> str:
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
    ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, byref(size))
    kernel32.CloseHandle(handle)
    return os.path.normcase(buf.value) if ok else ""


def measure_load(seconds: float) -> tuple[float, float]:
    """Average CPU use, in cores, over the next `seconds`: of all processes outside this runner and its job, and of
    the other Python processes started from this project's venv among them.

    Summed per process rather than read from the system total: a CUDA job keeps the driver's interrupt and DPC
    handling busy for one to two cores that belong to no process, and would otherwise look like contention."""
    before = {pid: cpu_seconds(pid) for pid in list_processes()}
    time.sleep(seconds)
    parents = list_processes()
    # The runner, the job it runs, and the venv launcher that started the runner.
    ours = process_tree(os.getpid(), parents) | {os.getppid()}
    # Pid 0 is the idle process. A process that started during the interval is counted from the next one.
    used = {pid: cpu_seconds(pid) - before[pid] for pid in parents if pid in before and pid not in ours and pid}
    launchers = [pid for pid in used if image_path(pid) == VENV_PYTHON]
    project = set().union(*(process_tree(pid, parents) for pid in launchers))
    return sum(used.values()) / seconds, sum(used.get(pid, 0.0) for pid in project) / seconds


def contention(loads: deque) -> str | None:
    """Why the averaged load is too high for a timed run, or None."""
    project = statistics.mean(p for _, p in loads)
    if project > PROJECT_CORES:
        return f"another Python job of this project is running ({project:.2f} cores)"
    cores = statistics.mean(c for c, _ in loads)
    if cores > BUSY_CORES:
        return f"other processes use {cores:.1f} cores"
    return None


def load_jobs() -> list[dict]:
    if not os.path.exists(JOBS_FILE):
        return []
    with open(JOBS_FILE) as f:
        return [json.loads(line) for line in f if line.strip()]


def job_dir(job_id: int) -> str:
    return os.path.join(QUEUE_DIR, f"{job_id:04d}")


def job_status(job_id: int) -> dict | None:
    path = os.path.join(job_dir(job_id), "status.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def describe(job: dict) -> str:
    script = job.get("script", "train.py")
    return " ".join(job["args"] if script == "train.py" else [script, *job["args"]])


def add(args: list[str]) -> None:
    script = "train.py"
    if args[:1] == ["--script"]:
        script, args = args[1], args[2:]
    os.makedirs(QUEUE_DIR, exist_ok=True)
    job_id = len(load_jobs())
    src = os.path.join(job_dir(job_id), "src")
    shutil.copytree("bm", os.path.join(src, "bm"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree("chat", os.path.join(src, "chat"))
    # Copied next to bm/, so the script imports the frozen package rather than the live one.
    shutil.copy2(script, src)
    added = datetime.now().isoformat(timespec="seconds")
    job = dict(id=job_id, script=os.path.basename(script), args=args, added=added)
    with open(JOBS_FILE, "a") as f:
        f.write(json.dumps(job) + "\n")
    print(f"job {job_id}: {describe(job)}")


def wait_for_idle(log) -> None:
    loads, reported = deque(maxlen=WINDOW // 2), False
    while True:
        loads.append(measure_load(SAMPLE_SEC))
        if len(loads) < loads.maxlen:
            continue
        reason = contention(loads)
        if reason is None:
            return
        if not reported:
            log.write(f"# waiting: {reason}\n")
            log.flush()
            reported = True


def run_job(job: dict) -> dict:
    """Run one job, restarting it whenever another process competes with it."""
    script = os.path.join(job_dir(job["id"]), "src", job.get("script", "train.py"))
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(os.path.join(job_dir(job["id"]), "output.log"), "a", encoding="utf-8") as log:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait_for_idle(log)
            log.write(f"# attempt {attempt} at {datetime.now().isoformat(timespec='seconds')}\n")
            log.flush()
            proc = subprocess.Popen([sys.executable, script, *job["args"]], stdout=log, stderr=subprocess.STDOUT,
                                    env=env)
            loads, peak = deque(maxlen=WINDOW), 0.0
            while proc.poll() is None:
                loads.append(measure_load(SAMPLE_SEC))
                if len(loads) < WINDOW:
                    continue
                peak = max(peak, statistics.mean(c for c, _ in loads))
                if reason := contention(loads):
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                    proc.wait()
                    log.write(f"# stopped: {reason}; the run will restart\n")
                    log.flush()
                    break
            else:
                state = "done" if proc.returncode == 0 else "failed"
                return dict(state=state, exit_code=proc.returncode, attempts=attempt, other_cores_peak=round(peak, 2))
    return dict(state="failed", reason="every attempt was disturbed by other processes", attempts=MAX_ATTEMPTS)


def run() -> None:
    os.makedirs(QUEUE_DIR, exist_ok=True)
    if os.path.exists(LOCK_FILE):
        with open(LOCK_FILE) as f:
            pid = int(f.read())
        if alive(pid):
            sys.exit(f"a runner is already working through the queue (pid {pid}); added jobs will be picked up")
    with open(LOCK_FILE, "w") as f:
        f.write(str(os.getpid()))
    try:
        while pending := [j for j in load_jobs() if job_status(j["id"]) is None]:
            job = pending[0]
            print(f"job {job['id']}: {describe(job)}", flush=True)
            status = run_job(job)
            status["finished"] = datetime.now().isoformat(timespec="seconds")
            with open(os.path.join(job_dir(job["id"]), "status.json"), "w") as f:
                json.dump(status, f)
            print(f"job {job['id']}: {status['state']}", flush=True)
    finally:
        os.remove(LOCK_FILE)


def final_line(job_id: int) -> str:
    path = os.path.join(job_dir(job_id), "output.log")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    finals = [line for line in lines if line.startswith("final:")]
    return finals[-1] if finals else (lines[-1] if lines else "")


def status() -> None:
    for job in load_jobs():
        s = job_status(job["id"])
        state = s["state"] if s else "pending"
        print(f"{job['id']:4d}  {state:8s}  {describe(job)}  {final_line(job['id'])}")


def wait(job_ids: list[int]) -> None:
    known = len(load_jobs())
    if unknown := [i for i in job_ids if not 0 <= i < known]:
        sys.exit(f"no such jobs: {unknown}")
    while any(job_status(i) is None for i in job_ids):
        time.sleep(SAMPLE_SEC)
    jobs = {j["id"]: j for j in load_jobs()}
    for i in job_ids:
        print(f"{i:4d}  {job_status(i)['state']:8s}  {describe(jobs[i])}  {final_line(i)}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("add", "run", "status", "wait"):
        sys.exit(__doc__)
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "add":
        add(rest)
    elif command == "run":
        run()
    elif command == "status":
        status()
    else:
        wait([int(i) for i in rest])


if __name__ == "__main__":
    main()
