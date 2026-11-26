"""GA pilot study: choose the mutation rate and patience on the pilot instances only.

    python3 experiments/ga_pilot.py              # or: make pilot
    python3 experiments/ga_pilot.py --workers 2  # fewer parallel runs (default 4)
    python3 experiments/ga_pilot.py --quick      # smoke test; writes only to results/tmp/

Why a pilot: the proposal (section 7) fixes every GA parameter except two, the mutation
rate and the patience (how many generations without improvement before stopping
early). Those two are tuned here, on the 6 pilot instances in tests/test_inputs/pilot/
(n = 15 and n = 30, 3 each). The pilot playlists never appear in the main instance
set, so the settings are not tuned on the songs they are later evaluated on.

Design
------
Grid: mutation rate in MUTATION_RATES x patience in PATIENCES (18 settings), every
other parameter at the proposal's value (FIXED_PARAMETERS), 10 seeded runs per setting
per instance: 18 x 6 x 10 = 1,080 runs. Replicate r on an instance uses the seed
run_seed(instance seed, r), the same for every setting, so all settings start from the
same random first generation (common random numbers make the comparison fairer).

Reference cost per instance: the Held-Karp optimum for n = 15 (cached in
results/raw_data/ga_optima.json; if src/held_karp/ is missing, the best cost any pilot
run found, and the output says so); for n = 30, the best cost any pilot run found.
Gap (%) = 100 x (cost - reference) / reference.

SELECTION RULE (fixed on 2026-11-03, before any pilot run; the same text is in
SELECTION_RULE below, in ga_settings.json and in docs/experiments.md):
  1. For each setting, the mean gap over its 30 runs on the n = 30 pilot instances.
  2. Keep the settings whose mean gap is within 0.5 percentage points of the lowest.
  3. Of those, choose the one with the lowest median wall time on its n = 30 runs.
  4. Remaining ties: the smaller patience, then the smaller mutation rate.
(choose_setting() applies it.)

Outputs
-------
results/raw_data/ga_pilot.csv   one row per run (raw costs, times, generations, ...)
experiments/ga_settings.json    the chosen mutation rate and patience, the rule, the
                                reference costs and the summary table; read by
                                experiments/run_scaling.py and experiments/ga_parameters.py
A summary table is printed at the end.

Resuming: rows are appended to the CSV as runs finish. Run the script again after an
interruption and it skips every run already in the CSV (a half-written last line is
dropped). Delete the CSV to start over.

experiments/ga_parameters.py (RQ3) reuses the run/resume helpers defined here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

# Make `import src...` work when this file is run as a script from any directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.instances import PILOT_DIR, load_instance, read_instance  # noqa: E402
from src.common.validate import check_result  # noqa: E402
from src.genetic.genetic import genetic_algorithm  # noqa: E402
from src.solve import load_solver  # noqa: E402

# --- where things go ------------------------------------------------------------------
RAW_DIR = REPO_ROOT / "results" / "raw_data"
TMP_DIR = REPO_ROOT / "results" / "tmp"  # git-ignored; --quick writes only here
SETTINGS_PATH = REPO_ROOT / "experiments" / "ga_settings.json"
OPTIMA_NAME = "ga_optima.json"  # Held-Karp optimum per instance, computed once

# --- the design -----------------------------------------------------------------------
MUTATION_RATES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)
PATIENCES = (100, 200, 400)
REPLICATES = 10
FIXED_PARAMETERS = {  # proposal section 7
    "population_size": 100,
    "tournament_size": 3,
    "crossover_rate": 0.9,
    "elite_count": 2,
    "max_generations": 3000,
}
SELECTION_LENGTH = 30  # the rule looks at the harder pilot instances
GAP_MARGIN = 0.5  # percentage points
SELECTION_RULE = (
    "Lowest mean gap on the n = 30 pilot instances (3 instances x 10 seeds, gap to the best "
    "cost any pilot run found on that instance); among the settings whose mean gap is within "
    "0.5 percentage points of that lowest one, the one with the lowest median wall time on "
    "those n = 30 runs. Remaining ties: smaller patience, then smaller mutation rate."
)

# Same tolerance for "reached the reference" everywhere: an order and its reverse have
# the same cost on paper but can differ in the last floating-point digit.
SUCCESS_REL_TOL = 1e-9

DEFAULT_WORKERS = 4

PILOT_FIELDS = [
    "instance", "n", "mutation_rate", "patience", "population_size", "tournament_size",
    "crossover_rate", "elite_count", "max_generations", "replicate", "seed",
    "cost", "seconds", "cpu_seconds", "generations", "evaluations", "stopped_by",
    "best_generation",
]


# --- shared helpers (also used by ga_parameters.py) ----------------------------------
def run_seed(instance_seed: int, replicate: int) -> int:
    """Seed of replicate r (0-9) on an instance: unique per instance and replicate."""
    return instance_seed * 100 + replicate


def instance_key(path: Path) -> str:
    """A unique name for an instance file: "pilot/n015_1" or "main/n020_3"."""
    meta = read_instance(path)
    return f"{meta['set']}/{meta['name']}"


@lru_cache(maxsize=None)
def _cost_matrix(path: str):
    """Each worker process builds an instance's cost matrix once and reuses it."""
    return load_instance(Path(path))[1]


def run_ga_task(task: dict) -> dict:
    """Worker: one GA run. `task` = the CSV row so far (instance, path, parameters, seed).

    Times only the genetic_algorithm call (wall clock and this process's CPU time),
    checks the result, and returns the finished CSV row.
    """
    cost = _cost_matrix(task["path"])
    parameters = {name: task[name] for name in ("population_size", "tournament_size",
                                                "crossover_rate", "mutation_rate",
                                                "elite_count", "max_generations", "patience")}
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    result = genetic_algorithm(cost, **parameters, seed=task["seed"], record_history=False)
    seconds, cpu_seconds = time.perf_counter() - wall_start, time.process_time() - cpu_start
    check_result(result, cost)  # never record an invalid playlist
    row = {key: value for key, value in task.items() if key != "path"}
    row.update(
        cost=repr(result.cost),  # repr keeps every digit
        seconds=f"{seconds:.6f}",
        cpu_seconds=f"{cpu_seconds:.6f}",
        generations=result.stats["generations"],
        evaluations=result.operations,
        stopped_by=result.stats["stopped_by"],
        best_generation=result.stats["best_generation"],
    )
    return row


def held_karp_task(path: str) -> dict:
    """Worker: the exact optimum of one instance with Held-Karp (src/held_karp/)."""
    solver, _ = load_solver("held-karp")
    cost = _cost_matrix(path)
    start = time.perf_counter()
    result = solver(cost)
    seconds = time.perf_counter() - start
    check_result(result, cost)
    return {"key": instance_key(Path(path)), "cost": result.cost,
            "order": [int(song) for song in result.order], "seconds": round(seconds, 3),
            "method": "held_karp"}


def held_karp_available() -> bool:
    try:
        load_solver("held-karp")
    except NotImplementedError:
        return False
    return True


def process_pool(workers: int) -> ProcessPoolExecutor:
    """A pool of fresh ("spawn") worker processes: same start-up on every platform."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def ensure_optima(paths, optima_path: Path, workers: int) -> dict:
    """Held-Karp optimum of each instance in `paths`, computed once and cached in JSON.

    Returns {instance_key: cost}. Instances already in the cache are not recomputed. If
    src/held_karp/ does not exist yet, prints a warning and returns what the cache has.
    """
    optima = json.loads(optima_path.read_text()) if optima_path.exists() else {}
    keys = {instance_key(path): str(path) for path in paths}
    missing = [path for key, path in keys.items() if key not in optima]
    if missing and not held_karp_available():
        print("warning: src/held_karp/held_karp.py is not there yet, so no exact optimum; "
              "gaps use the best cost found instead", file=sys.stderr)
        missing = []
    if missing:
        print(f"Held-Karp optimum for {len(missing)} instance(s) ...", flush=True)
        with process_pool(min(workers, len(missing))) as pool:
            for entry in pool.map(held_karp_task, missing):
                key = entry.pop("key")
                optima[key] = entry
                print(f"  {key}: {entry['cost']:.4f} ({entry['seconds']} s)", flush=True)
        optima_path.parent.mkdir(parents=True, exist_ok=True)
        optima_path.write_text(json.dumps(optima, indent=2, sort_keys=True) + "\n")
    return {key: optima[key]["cost"] for key in keys if key in optima}


def read_finished_rows(csv_path: Path, fields: list[str]) -> list[dict]:
    """Rows already in the CSV. A row cut off by an interruption is dropped (and the file
    rewritten without it), so its run is simply done again."""
    if not csv_path.exists():
        return []
    lines = csv_path.read_text().splitlines(keepends=True)
    cut_off = bool(lines) and not lines[-1].endswith("\n")  # interrupted mid-row
    if cut_off:
        lines = lines[:-1]
    reader = csv.DictReader(lines)
    if reader.fieldnames != fields:
        raise SystemExit(f"error: {_show(csv_path)} has different columns; move it away to start over")
    rows = list(reader)
    complete = [row for row in rows if all(row.get(name) not in (None, "") for name in fields)]
    if cut_off or len(complete) != len(rows):
        dropped = len(rows) - len(complete) + cut_off
        print(f"note: dropping {dropped} incomplete row(s) from {_show(csv_path)}")
        write_rows(csv_path, fields, complete)
    return complete


def write_rows(csv_path: Path, fields: list[str], rows: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_key(row: dict, key_fields) -> tuple:
    """What identifies one run, as text (so CSV rows and new tasks compare equal)."""
    return tuple(str(row[name]) for name in key_fields)


def run_all(tasks: list[dict], csv_path: Path, fields: list[str], key_fields, workers: int) -> list[dict]:
    """Run every task not already in the CSV, appending each row as it finishes.

    Returns all rows (old and new) as written in the CSV (values are text).
    """
    finished = read_finished_rows(csv_path, fields)
    done = {run_key(row, key_fields) for row in finished}
    todo = [task for task in tasks if run_key(task, key_fields) not in done]
    print(f"{len(tasks)} runs in the design, {len(tasks) - len(todo)} already in {_show(csv_path)}, "
          f"{len(todo)} to do with {workers} worker(s)", flush=True)
    if not todo:
        return finished
    if not csv_path.exists():
        write_rows(csv_path, fields, [])
    start = time.perf_counter()
    new_rows = []
    with process_pool(workers) as pool, open(csv_path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        futures = [pool.submit(run_ga_task, task) for task in todo]
        report_every = max(1, len(todo) // 20)
        for count, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            writer.writerow(row)
            file.flush()  # so an interruption loses at most the runs in progress
            new_rows.append({key: str(value) for key, value in row.items()})
            if count % report_every == 0 or count == len(todo):
                elapsed = time.perf_counter() - start
                remaining = elapsed / count * (len(todo) - count)
                print(f"  {count}/{len(todo)} runs, {elapsed / 60:.1f} min so far, "
                      f"about {remaining / 60:.1f} min left", flush=True)
    return finished + new_rows


def gap_percent(cost: float, reference: float) -> float:
    return 100.0 * (cost - reference) / reference


def reached(cost: float, reference: float) -> bool:
    """Did a run reach the reference cost (up to floating-point rounding)?"""
    return math.isclose(cost, reference, rel_tol=SUCCESS_REL_TOL) or cost < reference


def warn_if_below_optimum(rows, optima) -> None:
    """A GA cost below the exact optimum would mean a bug in one of the two solvers."""
    for row in rows:
        optimum = optima.get(row["instance"])
        if optimum is not None and float(row["cost"]) < optimum * (1 - SUCCESS_REL_TOL):
            print(f"WARNING: {row['instance']} seed {row['seed']}: GA cost {row['cost']} is below "
                  f"the Held-Karp optimum {optimum}; check both solvers", file=sys.stderr)


def best_found(rows) -> dict:
    """Lowest cost any run found, per instance."""
    best = {}
    for row in rows:
        best[row["instance"]] = min(best.get(row["instance"], math.inf), float(row["cost"]))
    return best


def _show(path: Path) -> str:
    """A path relative to the repository, for messages."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# --- the pilot --------------------------------------------------------------------------
def pilot_tasks(instance_paths, mutation_rates, patiences, replicates, fixed) -> list[dict]:
    tasks = []
    for path in instance_paths:
        meta = read_instance(path)
        for mutation_rate in mutation_rates:
            for patience in patiences:
                for replicate in range(replicates):
                    tasks.append({
                        "instance": instance_key(path), "path": str(path), "n": meta["n"],
                        "mutation_rate": mutation_rate, "patience": patience, **fixed,
                        "replicate": replicate, "seed": run_seed(meta["seed"], replicate),
                    })
    return tasks


def summarize(rows, references) -> list[dict]:
    """One summary line per (mutation rate, patience) setting."""
    groups = {}
    for row in rows:
        groups.setdefault((float(row["mutation_rate"]), int(row["patience"])), []).append(row)
    summary = []
    for (mutation_rate, patience), group in sorted(groups.items()):
        line = {"mutation_rate": mutation_rate, "patience": patience}
        for n in sorted({int(row["n"]) for row in group}):
            runs = [row for row in group if int(row["n"]) == n]
            gaps = [gap_percent(float(row["cost"]), references[row["instance"]]) for row in runs]
            line[f"n{n}_runs"] = len(runs)
            line[f"n{n}_mean_gap"] = statistics.mean(gaps)
            line[f"n{n}_sd_gap"] = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
            line[f"n{n}_success"] = sum(reached(float(row["cost"]), references[row["instance"]])
                                        for row in runs) / len(runs)
            line[f"n{n}_median_seconds"] = statistics.median(float(row["seconds"]) for row in runs)
            line[f"n{n}_mean_generations"] = statistics.mean(int(row["generations"]) for row in runs)
            line[f"n{n}_patience_stops"] = sum(row["stopped_by"] == "patience" for row in runs) / len(runs)
        summary.append(line)
    return summary


def choose_setting(summary, selection_length=SELECTION_LENGTH, margin=GAP_MARGIN) -> dict:
    """Apply SELECTION_RULE to the summary lines."""
    gap = f"n{selection_length}_mean_gap"
    seconds = f"n{selection_length}_median_seconds"
    lowest_gap = min(line[gap] for line in summary)
    candidates = [line for line in summary if line[gap] <= lowest_gap + margin]
    return min(candidates, key=lambda line: (line[seconds], line["patience"], line["mutation_rate"]))


def print_summary(summary, lengths, reference_kinds, chosen) -> None:
    print("\nGA pilot summary (gap = % above the reference cost; time = median wall seconds per run)")
    for n in lengths:
        print(f"  n = {n}: reference = {reference_kinds[n]}")
    header = f"{'mutation':>8} {'patience':>8}"
    for n in lengths:
        header += f" | n={n}: {'gap%':>6} {'sd':>5} {'hit%':>5} {'time s':>7} {'gens':>6} {'pat%':>5}"
    print(header)
    for line in summary:
        text = f"{line['mutation_rate']:>8} {line['patience']:>8}"
        for n in lengths:
            text += (f" |       {line[f'n{n}_mean_gap']:6.2f} {line[f'n{n}_sd_gap']:5.2f}"
                     f" {100 * line[f'n{n}_success']:5.0f} {line[f'n{n}_median_seconds']:7.3f}"
                     f" {line[f'n{n}_mean_generations']:6.0f} {100 * line[f'n{n}_patience_stops']:5.0f}")
        if line is chosen:
            text += "   <- chosen"
        print(text)
    print("hit% = runs that reached the reference cost; pat% = runs stopped by patience "
          "(the rest hit the generation limit)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GA pilot study: tune mutation rate and patience.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"parallel runs (default {DEFAULT_WORKERS})")
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke test (2 instances, 2 settings, 2 seeds); writes only to results/tmp/")
    args = parser.parse_args(argv)

    instance_paths = sorted(PILOT_DIR.glob("n*.json"))
    mutation_rates, patiences, replicates, fixed = MUTATION_RATES, PATIENCES, REPLICATES, FIXED_PARAMETERS
    csv_path, settings_path, optima_path = RAW_DIR / "ga_pilot.csv", SETTINGS_PATH, RAW_DIR / OPTIMA_NAME
    if args.quick:
        instance_paths = [PILOT_DIR / "n015_1.json", PILOT_DIR / f"n{SELECTION_LENGTH:03d}_1.json"]
        mutation_rates, patiences, replicates = (0.1, 0.5), (50,), 2
        fixed = {**FIXED_PARAMETERS, "max_generations": 300}
        csv_path = TMP_DIR / "ga_pilot_quick.csv"
        settings_path = TMP_DIR / "ga_settings_quick.json"
        optima_path = TMP_DIR / OPTIMA_NAME

    lengths = sorted({read_instance(path)["n"] for path in instance_paths})
    optima = ensure_optima([path for path in instance_paths if read_instance(path)["n"] < SELECTION_LENGTH],
                           optima_path, args.workers)

    tasks = pilot_tasks(instance_paths, mutation_rates, patiences, replicates, fixed)
    key_fields = ("instance", "mutation_rate", "patience", "replicate")
    rows = run_all(tasks, csv_path, PILOT_FIELDS, key_fields, args.workers)
    wanted = {run_key(task, key_fields) for task in tasks}
    rows = [row for row in rows if run_key(row, key_fields) in wanted]

    # Reference costs: Held-Karp optimum where we have it, otherwise the best found.
    references = best_found(rows)
    reference_kinds = {n: f"best cost found by any pilot run (n = {n})" for n in lengths}
    warn_if_below_optimum(rows, optima)
    for key, optimum in optima.items():
        references[key] = optimum
    for n in lengths:
        if n < SELECTION_LENGTH and optima:
            reference_kinds[n] = "Held-Karp optimum"
        elif n < SELECTION_LENGTH:
            reference_kinds[n] += "; Held-Karp was not available"

    summary = summarize(rows, references)
    chosen = choose_setting(summary)
    print_summary(summary, lengths, reference_kinds, chosen)

    settings = {
        "mutation_rate": chosen["mutation_rate"],
        "patience": chosen["patience"],
        "chosen_by": SELECTION_RULE,
        "pilot_csv": _show(csv_path),
        "fixed_parameters": fixed,
        "grid": {"mutation_rate": list(mutation_rates), "patience": list(patiences),
                 "replicates": replicates},
        "reference_costs": {key: references[key] for key in sorted(references)},
        "reference_kind": {f"n{n}": kind for n, kind in reference_kinds.items()},
        "summary": [{key: (round(value, 6) if isinstance(value, float) else value)
                     for key, value in line.items()} for line in summary],
        "quick": args.quick,
    }
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"\nChosen: mutation rate {chosen['mutation_rate']}, patience {chosen['patience']} "
          f"-> {_show(settings_path)}")
    print(f"Raw runs: {_show(csv_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
