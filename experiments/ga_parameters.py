"""RQ3: how the GA's population size and mutation rate trade solution quality against time.

    python3 experiments/ga_parameters.py              # or: make rq3   (run make pilot first)
    python3 experiments/ga_parameters.py --workers 2  # fewer parallel runs (default 4)
    python3 experiments/ga_parameters.py --quick      # smoke test; writes only to results/tmp/

Design (proposal section 7, "GA settings (RQ3)")
------------------------------------------------
Instances: the main instances with n = 20 and n = 50 (5 each).
Two one-at-a-time sweeps, each starting from the pilot study's choice:
  (a) population size in POPULATION_SIZES, mutation rate = the pilot's choice
  (b) mutation rate in MUTATION_RATES (the chance that a child gets one inversion),
      population size 100
Everything else as in the main runs: patience = the pilot's choice
(experiments/ga_settings.json), tournament 3, crossover 0.9, 2 elites, at most 3,000
generations. 10 seeded runs per setting per instance; replicate r on an instance uses
the same seed in every setting (run_seed in ga_pilot.py). The setting the two sweeps
share (population 100 at the chosen mutation rate) is run once and labeled
"population+mutation" in the `sweep` column. That is (6 + 8 - 1) settings x 10
instances x 10 seeds = 1,300 runs.

Recorded per run: cost (raw), wall and CPU seconds, generations, fitness evaluations,
stopped_by, and the generation that found the final best.

Reference costs: for n = 20, the Held-Karp optimum, computed once per instance and
cached in results/raw_data/ga_optima.json. For n = 50 no optimum is known; the printed
summary uses the best cost any run of this experiment found, but the analysis should
use the best cost known across all experiments, so only raw costs go in the CSV.

Output: results/raw_data/ga_parameters.csv (one row per run) and a printed summary.
Resumable like ga_pilot.py: rerun after an interruption and finished runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# Make `import src...` and `import ga_pilot` work when run as a script from any directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
for folder in (REPO_ROOT, REPO_ROOT / "experiments"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from src.common.instances import INSTANCES_DIR, read_instance  # noqa: E402
from src.genetic.genetic import DEFAULT_MUTATION_RATE, DEFAULT_PATIENCE  # noqa: E402

from ga_pilot import (  # noqa: E402
    DEFAULT_WORKERS,
    FIXED_PARAMETERS,
    OPTIMA_NAME,
    RAW_DIR,
    SETTINGS_PATH,
    TMP_DIR,
    _show,
    best_found,
    ensure_optima,
    gap_percent,
    instance_key,
    reached,
    run_all,
    run_seed,
    warn_if_below_optimum,
)

# --- the design -----------------------------------------------------------------------
LENGTHS = (20, 50)
INSTANCES_PER_LENGTH = 5
POPULATION_SIZES = (10, 25, 50, 100, 200, 400)
MUTATION_RATES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
BASE_POPULATION = 100  # the mutation sweep's population (proposal section 7)
REPLICATES = 10
EXACT_UP_TO = 20  # Held-Karp gives the optimum for these lengths

FIELDS = [
    "sweep", "instance", "n", "population_size", "mutation_rate", "patience",
    "tournament_size", "crossover_rate", "elite_count", "max_generations", "replicate", "seed",
    "cost", "seconds", "cpu_seconds", "generations", "evaluations", "stopped_by",
    "best_generation",
]
KEY_FIELDS = ("instance", "population_size", "mutation_rate", "replicate")


def load_settings(path: Path, quick: bool) -> dict:
    """The pilot's choice of mutation rate and patience.

    A real run needs experiments/ga_settings.json (from `make pilot`). The smoke test
    falls back to the GA's defaults in src/genetic/genetic.py when it is missing.
    """
    if path.exists():
        settings = json.loads(path.read_text())
        if settings.get("quick") and not quick:
            raise SystemExit(f"error: {_show(path)} came from a --quick pilot; run the full pilot first")
        return {"mutation_rate": settings["mutation_rate"], "patience": settings["patience"],
                "source": _show(path)}
    if not quick:
        raise SystemExit(f"error: {_show(path)} not found; run the pilot first (make pilot)")
    return {"mutation_rate": DEFAULT_MUTATION_RATE, "patience": DEFAULT_PATIENCE,
            "source": "the defaults in src/genetic/genetic.py (no ga_settings.json)"}


def sweep_settings(population_sizes, mutation_rates, chosen_mutation, base_population) -> dict:
    """{(population_size, mutation_rate): sweep label} for both sweeps, shared setting once."""
    settings = {}
    for population_size in population_sizes:
        settings[(population_size, chosen_mutation)] = "population"
    for mutation_rate in mutation_rates:
        key = (base_population, mutation_rate)
        settings[key] = "population+mutation" if key in settings else "mutation"
    return settings


def make_tasks(instance_paths, settings, patience, fixed, replicates) -> list[dict]:
    tasks = []
    for path in instance_paths:
        meta = read_instance(path)
        for (population_size, mutation_rate), sweep in settings.items():
            for replicate in range(replicates):
                tasks.append({
                    "sweep": sweep, "instance": instance_key(path), "path": str(path),
                    "n": meta["n"], **fixed, "population_size": population_size,
                    "mutation_rate": mutation_rate, "patience": patience,
                    "replicate": replicate, "seed": run_seed(meta["seed"], replicate),
                })
    return tasks


def print_summary(rows, references, reference_kinds) -> None:
    """Per sweep and length: mean gap, success rate, median time, generations, evaluations."""
    sweeps = (("population", "population_size", "Population size"),
              ("mutation", "mutation_rate", "Mutation rate"))
    for sweep, column, title in sweeps:
        print(f"\n{title} sweep (gap = % above the reference; time = median wall seconds per run)")
        for n in sorted({int(row["n"]) for row in rows}):
            print(f"  n = {n}, reference = {reference_kinds[n]}")
            print(f"  {column:>16} {'runs':>5} {'gap%':>7} {'sd':>6} {'hit%':>5} {'time s':>8} "
                  f"{'gens':>6} {'evals':>8} {'pat%':>5}")
            in_sweep = [row for row in rows if sweep in row["sweep"].split("+") and int(row["n"]) == n]
            for value in sorted({float(row[column]) for row in in_sweep}):
                runs = [row for row in in_sweep if float(row[column]) == value]
                gaps = [gap_percent(float(row["cost"]), references[row["instance"]]) for row in runs]
                hits = sum(reached(float(row["cost"]), references[row["instance"]]) for row in runs)
                shown = int(value) if column == "population_size" else value
                print(f"  {shown:>16} {len(runs):>5} {statistics.mean(gaps):7.2f} "
                      f"{(statistics.stdev(gaps) if len(gaps) > 1 else 0.0):6.2f} "
                      f"{100 * hits / len(runs):5.0f} "
                      f"{statistics.median(float(row['seconds']) for row in runs):8.3f} "
                      f"{statistics.mean(int(row['generations']) for row in runs):6.0f} "
                      f"{statistics.mean(int(row['evaluations']) for row in runs):8.0f} "
                      f"{100 * sum(row['stopped_by'] == 'patience' for row in runs) / len(runs):5.0f}")
    print("\nhit% = runs that reached the reference cost; pat% = runs stopped by patience")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RQ3: GA population size and mutation rate.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"parallel runs (default {DEFAULT_WORKERS})")
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke test (2 instances, 4 settings, 2 seeds); writes only to results/tmp/")
    args = parser.parse_args(argv)

    instance_paths = [INSTANCES_DIR / f"n{n:03d}_{k}.json"
                      for n in LENGTHS for k in range(1, INSTANCES_PER_LENGTH + 1)]
    population_sizes, mutation_rates, replicates = POPULATION_SIZES, MUTATION_RATES, REPLICATES
    fixed = {name: FIXED_PARAMETERS[name] for name in
             ("tournament_size", "crossover_rate", "elite_count", "max_generations")}
    csv_path, settings_path, optima_path = RAW_DIR / "ga_parameters.csv", SETTINGS_PATH, RAW_DIR / OPTIMA_NAME
    if args.quick:
        instance_paths = [INSTANCES_DIR / f"n{n:03d}_1.json" for n in LENGTHS]
        population_sizes, mutation_rates, replicates = (10, BASE_POPULATION), (0.0, 0.5), 2
        fixed["max_generations"] = 200
        csv_path = TMP_DIR / "ga_parameters_quick.csv"
        optima_path = TMP_DIR / OPTIMA_NAME
        if not settings_path.exists():
            settings_path = TMP_DIR / "ga_settings_quick.json"

    chosen = load_settings(settings_path, args.quick)
    print(f"Mutation rate {chosen['mutation_rate']}, patience {chosen['patience']} "
          f"(from {chosen['source']})")
    settings = sweep_settings(population_sizes, mutation_rates, chosen["mutation_rate"], BASE_POPULATION)

    exact_paths = [path for path in instance_paths if read_instance(path)["n"] <= EXACT_UP_TO]
    optima = ensure_optima(exact_paths, optima_path, args.workers)

    tasks = make_tasks(instance_paths, settings, chosen["patience"], fixed, replicates)
    rows = run_all(tasks, csv_path, FIELDS, KEY_FIELDS, args.workers)
    wanted = {tuple(str(task[name]) for name in KEY_FIELDS) for task in tasks}
    rows = [row for row in rows if tuple(row[name] for name in KEY_FIELDS) in wanted]

    references = best_found(rows)
    warn_if_below_optimum(rows, optima)
    references.update(optima)
    lengths = sorted({int(row["n"]) for row in rows})
    reference_kinds = {}
    for n in lengths:
        has_optimum = any(read_instance(path)["n"] == n and instance_key(path) in optima
                          for path in instance_paths)
        reference_kinds[n] = ("Held-Karp optimum" if has_optimum else
                              "best cost found in this experiment (the analysis should use the "
                              "best known across all experiments)")
    print_summary(rows, references, reference_kinds)
    print(f"\nRaw runs: {_show(csv_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
