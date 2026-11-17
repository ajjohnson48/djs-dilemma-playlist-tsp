"""Main scaling experiment (RQ1 + RQ2): every algorithm on every main instance.

    python3 experiments/run_scaling.py                     # or: make experiments
    python3 experiments/run_scaling.py --quick             # smoke test: n <= 8, 2 seeds, results/tmp/quick/
    python3 experiments/run_scaling.py --only held-karp    # one algorithm (several allowed)
    python3 experiments/run_scaling.py --max-n 15 --workers 6

The protocol is written out in docs/experiments.md; in short:

Phase 1, exact methods (brute force, then Held-Karp), one run at a time with nothing
  else running, lengths in increasing order, 5 instances per length. Stop rule: once a
  method's median time over a length's 5 instances exceeds 60 s, it is not run at any
  larger length; those rows are recorded as "skipped_time", for the analysis to
  project. Held-Karp is also skipped ("skipped_memory") when its table
  (estimate_table_bytes) would need more than 50% of the memory available at that
  moment. Every run has a hard 15-minute timeout ("timeout") as a safety net.
Phase 2, the genetic algorithm (10 seeds per instance), greedy (once) and random
  shuffle (10 seeds) on all 140 instances, through a pool of --workers processes
  (default 4), largest instances first. GA settings: the proposal's fixed values plus
  the mutation rate and patience chosen by the pilot (experiments/ga_settings.json).
Phase 3, memory pass: one instance per length (nNNN_1, replicate 0) per algorithm,
  re-run under tracemalloc in a fresh process (brute force only up to n = 9; Held-Karp
  wherever it was timed).

Seeds: replicate r (0-9) on an instance uses seed = instance seed * 100 + r, the same
rule as the GA pilot, so every seed is fixed, unique and written in the CSV.

Outputs (results/ for a real run, results/tmp/quick/ for --quick):
  raw_data/scaling_runs.csv     one row per timed run (columns in docs/experiments.md)
  raw_data/scaling_memory.csv   one row per memory-pass run
  raw_data/ga_convergence.json  best cost per generation, GA on nNNN_1 replicate 0
  environment.json              machine, software and settings of every session

Resumable: rows are appended as runs finish. Running the script again skips every run
already in the CSVs (rows with status "error" or "invalid", and a half-written last
line, are dropped and redone). Delete a CSV, or rows from it, to redo those runs.
Projections beyond the stop rules are not made here; they belong in the analysis, which
can derive seconds per operation and bytes per table entry from these CSVs.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Make `import src...` and `import experiments...` work when run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import measure  # noqa: E402
from src.common.instances import INSTANCES_DIR, read_instance  # noqa: E402
from src.held_karp.held_karp import estimate_table_bytes  # noqa: E402
from src.solve import SOLVERS  # noqa: E402  (algorithm name -> module, function, takes seed)

ALGORITHMS = ("brute-force", "held-karp", "genetic", "greedy", "shuffle")
EXACT = ("brute-force", "held-karp")  # phase 1: alone, increasing n, stop rules
POOLED = ("genetic", "greedy", "shuffle")  # phase 2: many short runs in parallel

REPLICATES = 10  # seeded runs per instance for the random methods (genetic, shuffle)
QUICK_REPLICATES = 2
QUICK_MAX_N = 8
TIME_LIMIT_S = 60.0  # proposal: "practical" = median run time at most a minute
MEMORY_FRACTION = 0.5  # Held-Karp runs only if its table needs <= 50% of available memory
MEMORY_CAP_FRACTION = 0.8  # backstop: a worker may grow by at most 80% of available memory
BRUTE_FORCE_MEMORY_MAX_N = 9  # tracemalloc slows brute force's Python loop several times
DEFAULT_WORKERS = 4

# Proposal section 7; the pilot only chooses mutation_rate and patience.
GA_PROPOSAL_SETTINGS = {
    "population_size": 100,
    "tournament_size": 3,
    "crossover_rate": 0.9,
    "elite_count": 2,
    "max_generations": 3000,
}
GA_SETTINGS_PATH = REPO_ROOT / "experiments" / "ga_settings.json"
RESULTS_DIR = REPO_ROOT / "results"
QUICK_RESULTS_DIR = RESULTS_DIR / "tmp" / "quick"  # git-ignored

RETRY_STATUSES = {"error", "invalid"}  # redone on the next run (after a fix)

RUN_FIELDS = ("algorithm", "instance", "n", "replicate", "seed", "status", "time_s", "cost",
              "operations", "generations", "evaluations", "table_bytes", "workers", "timeout_s",
              "order", "stats", "note", "finished_at")
MEMORY_FIELDS = ("algorithm", "instance", "n", "replicate", "seed", "status",
                 "tracemalloc_peak_bytes", "maxrss_bytes", "rss_before_bytes", "table_bytes",
                 "traced_time_s", "cost", "operations", "note", "finished_at")


@dataclass(frozen=True)
class Instance:
    name: str  # "n015_3"
    n: int
    k: int  # instance number within its length, 1-5
    seed: int  # the instance's own seed (src/common/instances.py)
    path: Path


def run_seed(instance_seed: int, replicate: int) -> int:
    """Seed of replicate r (0-9) on an instance (the same rule as experiments/ga_pilot.py)."""
    return instance_seed * 100 + replicate


def shown_path(path: Path) -> str:
    """A path relative to the repository when it is inside it (shorter output)."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --- resumable CSV files ---------------------------------------------------------------
def _cell(value) -> str:
    """How one value is written to the CSV."""
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)  # full precision; repr(inf) == "inf"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


class ResultsFile:
    """A CSV that rows are appended to as runs finish, and that a re-run resumes from."""

    def __init__(self, path: Path, fields: tuple[str, ...]):
        self.path, self.fields = path, fields
        self.rows: list[dict] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            with open(path, newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                if list(reader.fieldnames or []) != list(fields):
                    raise SystemExit(f"error: {path} has different columns than this script writes; "
                                     f"move it away to start a new file")
                rows = list(reader)
            # A row without its last column was cut off mid-write; error/invalid rows
            # are redone. Rewrite the file without them (atomically).
            kept = [row for row in rows if row.get(fields[-1]) and row["status"] not in RETRY_STATUSES]
            if len(kept) != len(rows):
                print(f"{self._show()}: dropping {len(rows) - len(kept)} unfinished/error rows to redo them")
                self._rewrite(kept)
            self.rows = kept
        else:
            self._rewrite([])
        self.by_key = {self.key(row): row for row in self.rows}

    @staticmethod
    def key(row: dict) -> tuple[str, str, str]:
        return (str(row["algorithm"]), str(row["instance"]), str(row.get("replicate", "")))

    def __contains__(self, key) -> bool:
        return key in self.by_key

    def get(self, key):
        return self.by_key.get(key)

    def append(self, row: dict) -> None:
        cells = {field: _cell(row.get(field)) for field in self.fields}
        cells["finished_at"] = cells["finished_at"] or now()
        with open(self.path, "a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=self.fields).writerow(cells)
        self.rows.append(cells)
        self.by_key[self.key(cells)] = cells

    def _rewrite(self, rows) -> None:
        temporary = self.path.with_suffix(".tmp")
        with open(temporary, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, self.path)

    def _show(self) -> str:
        return shown_path(self.path)


class Convergence:
    """results/raw_data/ga_convergence.json: one GA run's best cost per generation, per length."""

    def __init__(self, path: Path, ga_kwargs: dict):
        self.path = path
        self.data = {"description": "Best cost per generation (index 0 = the random first "
                                    "generation) of the genetic algorithm on instance nNNN_1, "
                                    "replicate 0, for every length.",
                     "ga_settings": ga_kwargs, "runs": {}}
        if path.exists():
            self.data["runs"] = json.loads(path.read_text(encoding="utf-8")).get("runs", {})

    def has(self, instance: str) -> bool:
        return instance in self.data["runs"]

    def add(self, task: dict, result: dict) -> None:
        self.data["runs"][task["instance"]] = {
            "n": task["n"], "replicate": task["replicate"], "seed": task["seed"],
            "status": result["status"], "cost": result["cost"],
            "generations": result["stats"].get("generations"), "history": result["history"],
        }
        self.data["runs"] = dict(sorted(self.data["runs"].items()))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1) + "\n", encoding="utf-8")


# --- building tasks and rows -----------------------------------------------------------
def find_instances(max_n: int | None) -> dict[int, list[Instance]]:
    """The main instances by length, each length's list ordered by instance number."""
    by_length: dict[int, list[Instance]] = {}
    for path in sorted(INSTANCES_DIR.glob("n*_*.json")):
        meta = read_instance(path)
        n, k = meta["n"], int(path.stem.split("_")[1])
        if max_n is None or n <= max_n:
            by_length.setdefault(n, []).append(Instance(path.stem, n, k, meta["seed"], path))
    return {n: sorted(group, key=lambda inst: inst.k) for n, group in sorted(by_length.items())}


def make_task(algorithm: str, instance: Instance, replicate, ga_kwargs: dict, mode: str = "time",
              keep_history: bool = False) -> dict:
    module, function, takes_seed = SOLVERS[algorithm]
    return {
        "algorithm": algorithm, "instance": instance.name, "n": instance.n,
        "replicate": "" if replicate is None else replicate,
        "seed": run_seed(instance.seed, replicate) if takes_seed else None,
        "solver": (module, function), "takes_seed": takes_seed,
        "instance_path": str(instance.path),
        "kwargs": ga_kwargs if algorithm == "genetic" else {},
        "mode": mode, "keep_history": keep_history,
    }


def run_row(task: dict, result: dict, workers: int, timeout_s: float) -> dict:
    stats = dict(result.get("stats") or {})
    evaluations = stats.get("evaluations")
    if evaluations is None and task["algorithm"] == "genetic":
        evaluations = result.get("operations")  # the GA's operations are its evaluations
    return {
        "algorithm": task["algorithm"], "instance": task["instance"], "n": task["n"],
        "replicate": task["replicate"], "seed": task["seed"], "status": result["status"],
        "time_s": result["time_s"], "cost": result["cost"], "operations": result["operations"],
        "generations": stats.get("generations"), "evaluations": evaluations,
        "table_bytes": stats.get("table_bytes"), "workers": workers, "timeout_s": timeout_s,
        "order": " ".join(map(str, result["order"])) if result.get("order") is not None else None,
        "stats": stats, "note": result.get("note"),
    }


def memory_row(task: dict, result: dict) -> dict:
    return {
        "algorithm": task["algorithm"], "instance": task["instance"], "n": task["n"],
        "replicate": task["replicate"], "seed": task["seed"], "status": result["status"],
        "tracemalloc_peak_bytes": result["tracemalloc_peak_bytes"],
        "maxrss_bytes": result["maxrss_bytes"], "rss_before_bytes": result["rss_before_bytes"],
        "table_bytes": (result.get("stats") or {}).get("table_bytes"),
        "traced_time_s": result["time_s"], "cost": result["cost"],
        "operations": result["operations"], "note": result.get("note"),
    }


def memory_cap(share: float = 1.0) -> int | None:
    available = measure.available_memory_bytes()
    return int(MEMORY_CAP_FRACTION * available * share) if available else None


def held_karp_memory_check(n: int, fraction: float):
    """None if Held-Karp's table fits; otherwise the reason it does not."""
    available = measure.available_memory_bytes()
    needed = estimate_table_bytes(n)
    if available is not None and needed > fraction * available:
        return (f"table {measure.format_bytes(needed)} > {fraction:.0%} of "
                f"{measure.format_bytes(available)} available")
    return None


def median_time(runs: ResultsFile, algorithm: str, instances: list[Instance]):
    """Median time over one length's runs; a timeout counts as infinitely slow."""
    times = []
    for instance in instances:
        row = runs.get((algorithm, instance.name, ""))
        if row is None:
            continue
        if row["status"] == "ok":
            times.append(float(row["time_s"]))
        elif row["status"] == "timeout":
            times.append(math.inf)
    return statistics.median(times) if times else None


def show_time(seconds) -> str:
    if seconds in (None, ""):
        return "-"
    seconds = float(seconds)
    if math.isinf(seconds):
        return "timeout"
    return f"{seconds * 1000:.2f} ms" if seconds < 1 else f"{seconds:.2f} s"


# --- the three phases ------------------------------------------------------------------
def run_exact(algorithm: str, by_length: dict[int, list[Instance]], runs: ResultsFile, args) -> None:
    """Phase 1 for one exact method: one run at a time, increasing n, with the stop rules."""
    total = sum(len(group) for group in by_length.values())
    position, stop_note = 0, None
    print(f"\n== {algorithm}: one run at a time, stop when a length's median exceeds {args.time_limit:g} s")
    for n, instances in by_length.items():
        for instance in instances:
            position += 1
            key = (algorithm, instance.name, "")
            if key in runs:
                continue
            task = make_task(algorithm, instance, None, {})
            if stop_note:
                runs.append(run_row(task, {"status": "skipped_time", "time_s": None, "cost": None,
                                           "operations": None, "note": stop_note}, 1, args.timeout))
                continue
            if algorithm == "held-karp":
                reason = held_karp_memory_check(n, args.memory_fraction)
                if reason:
                    runs.append(run_row(task, {"status": "skipped_memory", "time_s": None, "cost": None,
                                               "operations": None, "note": reason,
                                               "stats": {"table_bytes": estimate_table_bytes(n)}},
                                        1, args.timeout))
                    print(f"[{algorithm}] {instance.name} n={n:>3}  skipped: memory ({reason})")
                    continue
            result = measure.run_one(task, timeout_s=args.timeout, memory_cap_bytes=memory_cap())
            runs.append(run_row(task, result, 1, args.timeout))
            extra = f"  {result['note']}" if result.get("note") else ""
            cost = f"cost={result['cost']:.4f}" if result["cost"] is not None else ""
            ops = f"ops={result['operations']:,}" if result["operations"] is not None else ""
            print(f"[{algorithm}] {instance.name} n={n:>3}  {result['status']:<7} "
                  f"{show_time(result['time_s']):>10}  {cost}  {ops}  ({position}/{total}){extra}", flush=True)
        if stop_note is None:
            median = median_time(runs, algorithm, instances)
            if median is not None and median > args.time_limit:
                stop_note = (f"not run: median time {show_time(median)} at n = {n} exceeded the "
                             f"{args.time_limit:g} s limit")
                print(f"[{algorithm}] median at n = {n} is {show_time(median)} > {args.time_limit:g} s: "
                      f"larger lengths are skipped (skipped_time)")


def run_pooled(algorithms, by_length, runs: ResultsFile, convergence: Convergence, ga_kwargs, args) -> None:
    """Phase 2: the GA and the baselines through the worker pool, largest instances first."""
    instances = [inst for group in by_length.values() for inst in group]
    tasks = []
    for instance in sorted(instances, key=lambda inst: (-inst.n, inst.k)):
        for algorithm in algorithms:
            takes_seed = SOLVERS[algorithm][2]
            for replicate in (range(args.replicates) if takes_seed else [None]):
                representative = algorithm == "genetic" and instance.k == 1 and replicate == 0
                task = make_task(algorithm, instance, replicate, ga_kwargs, keep_history=representative)
                if ResultsFile.key(task) in runs:
                    if representative and not convergence.has(instance.name):
                        task["history_only"] = True  # same seed -> the same run; just its history
                        tasks.append(task)
                    continue
                tasks.append(task)
    if not tasks:
        return
    print(f"\n== {', '.join(algorithms)}: {len(tasks)} runs on {args.workers} workers")
    started, last_print, finished = time.monotonic(), 0.0, 0
    cap = memory_cap(1.0 / args.workers)
    for task, result in measure.run_tasks(tasks, workers=args.workers, timeout_s=args.timeout,
                                          memory_cap_bytes=cap):
        finished += 1
        if result.get("history") is not None:
            convergence.add(task, result)
        if not task.get("history_only"):
            runs.append(run_row(task, result, args.workers, args.timeout))
        elapsed = time.monotonic() - started
        if result["status"] != "ok" or elapsed - last_print >= 5 or finished == len(tasks):
            last_print = elapsed
            note = f"  {result['status']}: {result['note']}" if result["status"] != "ok" else ""
            print(f"[pool] {finished}/{len(tasks)} done in {elapsed:.0f} s; last: {task['algorithm']} "
                  f"{task['instance']} r={task['replicate']} {show_time(result['time_s'])}{note}", flush=True)


def run_memory_pass(algorithms, by_length, runs: ResultsFile, memory: ResultsFile, ga_kwargs, args) -> None:
    """Phase 3: peak memory under tracemalloc, one instance per length, fresh process each."""
    exact_tasks, pooled_tasks = [], []
    for n, instances in by_length.items():
        instance = instances[0]  # nNNN_1
        for algorithm in algorithms:
            takes_seed = SOLVERS[algorithm][2]
            task = make_task(algorithm, instance, 0 if takes_seed else None, ga_kwargs, mode="memory")
            if ResultsFile.key(task) in memory:
                continue
            if algorithm in EXACT:
                timed = runs.get(ResultsFile.key(task))
                if timed is None or timed["status"] != "ok":
                    continue  # only where the method was timed successfully
                if algorithm == "brute-force" and n > args.bf_memory_max_n:
                    continue
                exact_tasks.append(task)
            else:
                pooled_tasks.append(task)
    if not exact_tasks and not pooled_tasks:
        return
    print(f"\n== memory pass (tracemalloc): {len(exact_tasks) + len(pooled_tasks)} runs")
    for task in exact_tasks:
        if task["algorithm"] == "held-karp":
            reason = held_karp_memory_check(task["n"], args.memory_fraction)
            if reason:
                memory.append(memory_row(task, measure.failure_result("skipped_memory", reason)))
                continue
        result = measure.run_one(task, timeout_s=args.timeout, memory_cap_bytes=memory_cap())
        memory.append(memory_row(task, result))
        print(f"[memory] {task['algorithm']} {task['instance']}  {result['status']}  "
              f"peak {measure.format_bytes(result['tracemalloc_peak_bytes'])}  "
              f"maxrss {measure.format_bytes(result['maxrss_bytes'])}", flush=True)
    pooled_tasks.sort(key=lambda task: -task["n"])
    for task, result in measure.run_tasks(pooled_tasks, workers=args.workers, timeout_s=args.timeout,
                                          fresh_process=True, memory_cap_bytes=memory_cap(1.0 / args.workers)):
        memory.append(memory_row(task, result))
        print(f"[memory] {task['algorithm']} {task['instance']}  {result['status']}  "
              f"peak {measure.format_bytes(result['tracemalloc_peak_bytes'])}  "
              f"maxrss {measure.format_bytes(result['maxrss_bytes'])}", flush=True)


# --- setup and summary ------------------------------------------------------------------
def load_ga_settings(path: Path) -> dict:
    """The GA keyword arguments: proposal values + the pilot's mutation rate and patience."""
    if not path.exists():
        raise SystemExit(f"error: {shown_path(path)} "
                         f"not found. Run the GA pilot first (make pilot), which chooses the "
                         f"mutation rate and patience, or leave the GA out with --only.")
    pilot = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("mutation_rate", "patience") if key not in pilot]
    if missing:
        raise SystemExit(f"error: {path} has no {', '.join(missing)}")
    for key, value in (pilot.get("fixed_parameters") or {}).items():
        if key in GA_PROPOSAL_SETTINGS and GA_PROPOSAL_SETTINGS[key] != value:
            print(f"warning: the pilot used {key} = {value}, this experiment uses "
                  f"{GA_PROPOSAL_SETTINGS[key]} (the proposal's value)")
    return {**GA_PROPOSAL_SETTINGS, "mutation_rate": pilot["mutation_rate"], "patience": pilot["patience"]}


def available_algorithms(selected) -> list[str]:
    """Drop algorithms whose module is not written yet (with a warning)."""
    present = []
    for algorithm in selected:
        module = SOLVERS[algorithm][0]
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            found = False
        if found:
            present.append(algorithm)
        else:
            print(f"warning: {algorithm} is not implemented yet ({module}); it is not run")
    return present


def record_environment(results_dir: Path, args, algorithms, ga_kwargs) -> None:
    path = results_dir / "environment.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "description": "Machine and settings of every session of experiments/run_scaling.py "
                       "(a resumed experiment has several sessions).", "sessions": []}
    session = measure.environment_info(workers=args.workers)
    session["command"] = " ".join(["python3", "experiments/run_scaling.py", *sys.argv[1:]])
    session["algorithms"] = algorithms
    session["settings"] = {
        "replicates": args.replicates, "seed_rule": "instance seed * 100 + replicate",
        "time_limit_s": args.time_limit, "timeout_s": args.timeout,
        "memory_fraction": args.memory_fraction, "memory_cap_fraction": MEMORY_CAP_FRACTION,
        "brute_force_memory_max_n": args.bf_memory_max_n, "max_n": args.max_n,
        "ga": ga_kwargs or None,
    }
    data["sessions"].append(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def print_summary(algorithms, by_length, runs: ResultsFile) -> None:
    print("\n== summary (all sessions)")
    names = {inst.name for group in by_length.values() for inst in group}
    for algorithm in algorithms:
        rows = [row for row in runs.rows if row["algorithm"] == algorithm and row["instance"] in names]
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(f"{algorithm:<12} {len(rows):>5} rows: "
              + ", ".join(f"{status} {count}" for status, count in sorted(counts.items())))
        if algorithm in EXACT:
            line = []
            for n, instances in by_length.items():
                median = median_time(runs, algorithm, instances)
                if median is not None:
                    line.append(f"n={n}: {show_time(median)}")
            if line:
                print("             median time: " + ", ".join(line))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Main scaling experiment (RQ1 + RQ2).")
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke test: n <= {QUICK_MAX_N}, {QUICK_REPLICATES} seeds, output in results/tmp/quick/")
    parser.add_argument("--only", nargs="+", choices=ALGORITHMS, metavar="ALGO",
                        help=f"run only these algorithms ({', '.join(ALGORITHMS)})")
    parser.add_argument("--max-n", type=int, default=None, help="only instances with at most this many songs")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"parallel workers for the GA and baselines (default {DEFAULT_WORKERS})")
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT_S,
                        help="stop rule for exact methods: median seconds per length (default 60)")
    parser.add_argument("--timeout", type=float, default=measure.DEFAULT_TIMEOUT_S,
                        help="hard limit for any single run in seconds (default 900)")
    parser.add_argument("--memory-fraction", type=float, default=MEMORY_FRACTION,
                        help="skip Held-Karp when its table needs more than this share of available memory")
    parser.add_argument("--bf-memory-max-n", type=int, default=BRUTE_FORCE_MEMORY_MAX_N,
                        help="largest n for brute force's tracemalloc run (default 9)")
    parser.add_argument("--skip-memory-pass", action="store_true", help="do not run phase 3")
    parser.add_argument("--ga-settings", type=Path, default=GA_SETTINGS_PATH,
                        help="the GA pilot's output (default experiments/ga_settings.json)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="where to write (default results/, or results/tmp/quick/ with --quick)")
    args = parser.parse_args(argv)

    args.replicates = QUICK_REPLICATES if args.quick else REPLICATES
    if args.quick:
        args.max_n = QUICK_MAX_N if args.max_n is None else min(args.max_n, QUICK_MAX_N)
    results_dir = args.results_dir or (QUICK_RESULTS_DIR if args.quick else RESULTS_DIR)
    raw_dir = results_dir / "raw_data"

    algorithms = available_algorithms(args.only or ALGORITHMS)
    ga_kwargs = load_ga_settings(args.ga_settings) if "genetic" in algorithms else {}
    by_length = find_instances(args.max_n)
    if not algorithms or not by_length:
        print("nothing to run")
        return 1

    runs = ResultsFile(raw_dir / "scaling_runs.csv", RUN_FIELDS)
    memory = ResultsFile(raw_dir / "scaling_memory.csv", MEMORY_FIELDS)
    convergence = Convergence(raw_dir / "ga_convergence.json", ga_kwargs)
    record_environment(results_dir, args, algorithms, ga_kwargs)
    print(f"Instances: {sum(map(len, by_length.values()))} (n = {min(by_length)}..{max(by_length)}); "
          f"algorithms: {', '.join(algorithms)}; writing to {shown_path(raw_dir)}/")
    if ga_kwargs:
        print(f"GA settings: {ga_kwargs}")

    started = time.monotonic()
    for algorithm in (a for a in EXACT if a in algorithms):
        run_exact(algorithm, by_length, runs, args)
    pooled = [a for a in POOLED if a in algorithms]
    if pooled:
        run_pooled(pooled, by_length, runs, convergence, ga_kwargs, args)
    if not args.skip_memory_pass:
        run_memory_pass(algorithms, by_length, runs, memory, ga_kwargs, args)
    print_summary(algorithms, by_length, runs)
    print(f"\nFinished in {time.monotonic() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
