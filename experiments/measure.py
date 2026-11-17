"""Shared measurement helpers: run solver calls in worker processes, time them, trace memory.

Used by experiments/run_scaling.py and experiments/tsplib_check.py.

Why worker processes
--------------------
* A hard timeout. A Python function cannot be stopped from outside once it is running,
  but a process can be killed. Every solver call runs in a worker process; if no result
  arrives within the timeout, the worker is killed and the run is recorded as "timeout".
* Clean measurements. Each worker is a fresh Python with nothing else in it, so one
  run's memory cannot leak into the next run's numbers.
* A memory backstop. On Linux each worker caps its own address space (RLIMIT_AS), so a
  run that would need far more memory than planned fails with MemoryError inside the
  worker instead of pushing the whole laptop out of memory.
* The "spawn" start method (a brand-new interpreter, not a copy of this one), because
  that is the only method on Windows and the default on macOS: teammates on any OS get
  the same behaviour.

Workers set OMP_NUM_THREADS=1 (and the other BLAS thread variables) before NumPy loads,
so every run uses exactly one core and parallel pool runs do not fight over cores.

What is measured (and what is not)
----------------------------------
time_s       time.perf_counter() around the solver call only, inside the worker. Not
             included: starting the process, importing modules, loading the instance and
             building its cost matrix, checking the result. Each worker first solves a
             tiny 4-song warm-up matrix once, so one-time costs (first-call setup inside
             NumPy, lazily imported code) are not charged to the first real run.
memory pass  a separate run of the same call under tracemalloc, which records every
             allocation Python makes, NumPy arrays included. The peak is the most memory
             the call held at once, on top of what existed before it started (the input
             matrix is not counted). tracemalloc slows allocation-heavy pure-Python code
             several times over, so these runs are never used for timing.
maxrss       the worker's resource.getrusage().ru_maxrss: the most physical memory the
             whole process (interpreter + NumPy + the run) ever used. Recorded in the
             memory pass, where each run has its own fresh worker. Unavailable on Windows.

Every result is validated inside the worker (each song exactly once, reported cost =
recomputed cost) before it is returned; an invalid result is recorded as "invalid".
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import multiprocessing
import os
import platform
import signal
import subprocess
import sys
import time
import tracemalloc
from collections import deque
from datetime import datetime, timezone
from multiprocessing import connection
from pathlib import Path

import numpy as np

# Make `import src...` work when this file is imported from a script in experiments/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.cost import path_cost  # noqa: E402
from src.common.instances import load_instance  # noqa: E402
from src.common.validate import check_order, check_result  # noqa: E402

START_METHOD = "spawn"
DEFAULT_TIMEOUT_S = 15 * 60  # safety net for one run; the stop rules act long before
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")

# The proposal's 4-song example, rounded: solved once per worker before any timed run.
WARMUP_COST = np.array([[0.0, 6.0, 41.0, 36.0],
                        [6.0, 0.0, 53.0, 25.0],
                        [41.0, 53.0, 0.0, 70.0],
                        [36.0, 25.0, 70.0, 0.0]])

# Stats keys that hold a per-generation list; only kept when a task asks for it.
HISTORY_KEYS = ("best_cost_history", "history")


# --- environment ------------------------------------------------------------------------
def use_single_thread_libraries() -> None:
    """Make every worker started from now on use one thread in NumPy's math libraries.

    Spawned workers inherit this process's environment and import NumPy afterwards, so
    setting the variables here is enough.
    """
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"


def available_memory_bytes() -> int | None:
    """Memory the OS could give us right now without swapping (psutil), or None."""
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def _cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Linux":
            fields = {}
            text = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
            for line in text.splitlines():
                key, _, value = line.partition(":")
                fields.setdefault(key.strip(), value.strip())
            model, vendor = fields.get("Model name", ""), fields.get("Vendor ID", "")
            if vendor and vendor not in ("GenuineIntel", "AuthenticAMD") and vendor.lower() not in model.lower():
                model = f"{vendor} {model}".strip()
            if model:
                return model
        elif system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def environment_info(workers: int | None = None) -> dict:
    """Hardware and software facts for results/environment.json."""
    info = {
        "date": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "cpu_model": _cpu_model(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "start_method": START_METHOD,
        "thread_variables": {variable: "1" for variable in THREAD_VARIABLES},
    }
    if hasattr(os, "sched_getaffinity"):
        info["usable_cpus"] = len(os.sched_getaffinity(0))
    if workers is not None:
        info["workers"] = workers
    try:
        import psutil

        memory = psutil.virtual_memory()
        info["psutil"] = psutil.__version__
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_total_bytes"] = int(memory.total)
        info["ram_available_bytes_at_start"] = int(memory.available)
        frequency = psutil.cpu_freq()
        if frequency is not None and frequency.max:
            info["cpu_max_mhz"] = round(frequency.max)
    except ImportError:
        info["psutil"] = None
    return info


# --- inside a worker -----------------------------------------------------------------------
def _limit_address_space(cap_bytes: int | None) -> None:
    """Linux only: let this process grow by at most cap_bytes of address space.

    Past that, allocations fail with MemoryError (caught and recorded) instead of the
    system running out of memory. Best effort: silently skipped where unsupported.
    """
    if not cap_bytes or not sys.platform.startswith("linux"):
        return
    try:
        import resource

        with open("/proc/self/statm") as statm:
            current = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = current + int(cap_bytes)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except (ImportError, OSError, ValueError):
        pass


def _maxrss_bytes() -> int | None:
    """Peak resident memory of this process (ru_maxrss: KiB on Linux, bytes on macOS)."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _rss_bytes() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


def _jsonable(value):
    """NumPy scalars/arrays -> plain Python, so stats survive JSON and CSV."""
    return json.loads(json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def _load_function(solver):
    module_name, function_name = solver
    return getattr(importlib.import_module(module_name), function_name)


def _validate(result, cost, kind: str) -> float:
    """Return the recomputed cost; raise ValueError if the result is not valid."""
    if kind == "tour":
        check_order(result.order, len(cost))
        order = list(result.order)
        closed = path_cost(cost, order) + (float(cost[order[-1], order[0]]) if order else 0.0)
        if not math.isclose(result.cost, closed, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"reported tour cost {result.cost!r} != recomputed {closed!r}")
        return closed
    return check_result(result, cost)


def execute_task(task: dict, warmed: set | None = None) -> dict:
    """Run one task in this process and return its measurements (see run_tasks)."""
    warmed = set() if warmed is None else warmed
    out = {"status": "error", "time_s": None, "cost": None, "operations": None, "order": None,
           "stats": {}, "history": None, "tracemalloc_peak_bytes": None, "maxrss_bytes": None,
           "rss_before_bytes": None, "note": "", "pid": os.getpid()}
    try:
        solver = _load_function(task["solver"])
        if task.get("cost") is not None:
            cost = np.asarray(task["cost"], dtype=np.float64)
        else:
            cost = load_instance(task["instance_path"])[1]
        kwargs = dict(task.get("kwargs") or {})
        if task.get("takes_seed"):
            kwargs["seed"] = task.get("seed")

        if task.get("warmup", True) and tuple(task["solver"]) not in warmed:
            solver(WARMUP_COST, **kwargs)
            warmed.add(tuple(task["solver"]))

        gc.collect()
        out["rss_before_bytes"] = _rss_bytes()
        if task.get("mode") == "memory":
            tracemalloc.start()
            start = time.perf_counter()
            result = solver(cost, **kwargs)
            elapsed = time.perf_counter() - start
            out["tracemalloc_peak_bytes"] = int(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        else:
            start = time.perf_counter()
            result = solver(cost, **kwargs)
            elapsed = time.perf_counter() - start
        out["maxrss_bytes"] = _maxrss_bytes()
        out["time_s"] = elapsed

        stats = dict(result.stats or {})
        history = None
        for key in HISTORY_KEYS:
            if key in stats:
                history = stats.pop(key)
        out["stats"] = _jsonable(stats)
        if task.get("keep_history") and history is not None:
            out["history"] = _jsonable(history)
        out["order"] = [int(song) for song in result.order]
        out["operations"] = int(result.operations)
        out["cost"] = float(result.cost)
        try:
            _validate(result, cost, task.get("validate", "path"))
        except ValueError as error:
            out["status"], out["note"] = "invalid", f"invalid result: {error}"
            return out
        out["status"] = "ok"
    except MemoryError:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        out["note"] = "MemoryError: the run needed more memory than the worker's cap"
    except Exception as error:  # recorded, not raised: one broken run must not stop the rest
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        out["note"] = f"{type(error).__name__}: {error}"
    return out


def _worker_loop(conn, memory_cap_bytes) -> None:
    """Worker process body: receive tasks, send back results, until told to stop."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the parent's job
    _limit_address_space(memory_cap_bytes)
    warmed: set = set()
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            return
        if task is None:
            return
        conn.send(execute_task(task, warmed))


# --- in the parent: a small process pool with per-run timeouts ----------------------------
class _Worker:
    """One worker process and its pipe."""

    def __init__(self, context, memory_cap_bytes):
        self.conn, child_end = context.Pipe()
        self.process = context.Process(target=_worker_loop, args=(child_end, memory_cap_bytes),
                                       daemon=True)
        self.process.start()
        child_end.close()
        self.task = None
        self.deadline = math.inf

    def start(self, task: dict, timeout_s: float) -> None:
        self.task = task
        self.deadline = time.monotonic() + timeout_s
        self.conn.send(task)

    def stop(self) -> None:
        """Ask the worker to exit; kill it if it does not."""
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass
        self.process.join(timeout=5)
        self.kill()

    def kill(self) -> None:
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.conn.close()


def failure_result(status: str, note: str) -> dict:
    """A result for a run that produced no answer (timeout, crash, skipped)."""
    return {"status": status, "time_s": None, "cost": None, "operations": None, "order": None,
            "stats": {}, "history": None, "tracemalloc_peak_bytes": None, "maxrss_bytes": None,
            "rss_before_bytes": None, "note": note, "pid": None}


def run_tasks(tasks, *, workers: int = 1, timeout_s: float = DEFAULT_TIMEOUT_S,
              fresh_process: bool = False, memory_cap_bytes: int | None = None):
    """Run tasks in `workers` worker processes; yield (task, result) as each one finishes.

    A task is a dict:
      algorithm      label, e.g. "held-karp" (passed through, not used here)
      solver         (module name, function name), e.g. ("src.held_karp.held_karp", "held_karp")
      takes_seed     True if the function takes seed=...
      seed           the seed (random methods), else None
      instance_path  an instance JSON file ...
      cost           ... or a cost matrix (used instead of instance_path when given)
      kwargs         extra keyword arguments for the solver (e.g. the GA settings)
      mode           "time" (default) or "memory" (run under tracemalloc)
      validate       "path" (default; check_result) or "tour" (a closed round trip)
      keep_history   send back the per-generation history the solver recorded
      warmup         solve WARMUP_COST once per worker first (default True)

    The result is a dict with status ("ok", "invalid", "error", "timeout"), time_s,
    cost, operations, order, stats, history, tracemalloc_peak_bytes, maxrss_bytes,
    rss_before_bytes and note.

    fresh_process=True gives every task its own new worker (needed when the per-process
    peak memory is recorded); otherwise workers are reused. A run that has not answered
    after timeout_s seconds is killed and reported as "timeout"; its worker is replaced.
    """
    use_single_thread_libraries()
    context = multiprocessing.get_context(START_METHOD)
    pending = deque(tasks)
    idle: list[_Worker] = []
    busy: list[_Worker] = []
    try:
        while pending or busy:
            while pending and len(busy) < workers:
                worker = idle.pop() if idle else _Worker(context, memory_cap_bytes)
                worker.start(pending.popleft(), timeout_s)
                busy.append(worker)
            wait_s = max(0.0, min(worker.deadline for worker in busy) - time.monotonic())
            ready = connection.wait([worker.conn for worker in busy], timeout=wait_s)
            for worker in list(busy):
                if worker.conn in ready:
                    busy.remove(worker)
                    try:
                        result = worker.conn.recv()
                    except (EOFError, OSError):
                        worker.process.join(timeout=5)
                        result = failure_result("error", f"worker process died (exit code "
                                                   f"{worker.process.exitcode}); out of memory?")
                        worker.kill()
                    else:
                        if fresh_process:
                            worker.stop()
                        else:
                            idle.append(worker)
                    yield worker.task, result
                elif time.monotonic() >= worker.deadline:
                    busy.remove(worker)
                    worker.kill()
                    yield worker.task, failure_result("timeout", f"no result after {timeout_s:g} s; worker killed")
    finally:
        for worker in idle + busy:
            if worker in busy:
                worker.kill()
            else:
                worker.stop()


def run_one(task: dict, *, timeout_s: float = DEFAULT_TIMEOUT_S,
            memory_cap_bytes: int | None = None) -> dict:
    """Run a single task in its own fresh worker process and return its result."""
    for _, result in run_tasks([task], workers=1, timeout_s=timeout_s, fresh_process=True,
                               memory_cap_bytes=memory_cap_bytes):
        return result
    raise RuntimeError("run_tasks returned no result")  # unreachable


def format_bytes(count: float | None) -> str:
    """1536 -> '1.5 KB' (decimal units, as RAM is advertised: 8 GB = 8e9 bytes)."""
    if count is None:
        return "-"
    if abs(count) >= 1e15:  # beyond TB the unit stops helping; e.g. Held-Karp at n = 100
        return f"{count:.1e} bytes"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(count) < 1000 or unit == "TB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} TB"

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
