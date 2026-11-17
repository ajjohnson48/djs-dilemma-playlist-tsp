"""Shared helpers for reading the experiment CSVs and comparing costs.

Every plotting/summary script uses these, so "optimum", "best known" and "gap" mean
the same thing in every graph and table:

* optimum      the cost found by an exact method (brute force or Held-Karp) on that
               instance; only exists where an exact method finished (n <= 23).
* best known   the lowest cost any run of any algorithm found on that instance, across
               the scaling experiment and the RQ3 sweeps. Equals the optimum wherever
               the optimum is known.
* gap          100 * (cost - reference) / reference, in percent above the reference.
* hit          the cost equals the reference within a relative tolerance of 1e-9 (an
               order and its reverse can differ in the last floating-point digit).
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "results" / "raw_data"
GRAPHS_DIR = REPO_ROOT / "results" / "graphs"

EXACT_ALGORITHMS = ("brute-force", "held-karp")
HIT_TOLERANCE = 1e-9

_FLOAT_FIELDS = {"time_s", "cost", "seconds", "cpu_seconds", "traced_time_s", "mutation_rate",
                 "crossover_rate"}
_INT_FIELDS = {"n", "replicate", "seed", "operations", "generations", "evaluations", "table_bytes",
               "tracemalloc_peak_bytes", "maxrss_bytes", "rss_before_bytes", "population_size",
               "patience", "tournament_size", "elite_count", "max_generations", "best_generation"}


def _typed(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if value in ("", None):
            out[key] = None
        elif key in _FLOAT_FIELDS:
            out[key] = float(value)
        elif key in _INT_FIELDS:
            out[key] = int(float(value))
        else:
            out[key] = value
    return out


def read_csv(name: str) -> list[dict]:
    """Rows of results/raw_data/<name> with numeric columns converted."""
    with open(RAW_DIR / name, newline="", encoding="utf-8") as f:
        return [_typed(row) for row in csv.DictReader(f)]


def scaling_runs(status: str | None = "ok") -> list[dict]:
    """scaling_runs.csv, by default only the runs that finished."""
    rows = read_csv("scaling_runs.csv")
    return [r for r in rows if status is None or r["status"] == status]


def scaling_memory() -> list[dict]:
    return [r for r in read_csv("scaling_memory.csv") if r["status"] == "ok"]


def ga_parameter_runs() -> list[dict]:
    """ga_parameters.csv (RQ3). Instance names there look like 'main/n020_1'."""
    rows = read_csv("ga_parameters.csv")
    for r in rows:
        r["instance"] = r["instance"].split("/")[-1]
    return rows


def optimum_costs(runs: list[dict] | None = None) -> dict[str, float]:
    """instance -> optimal cost, from the exact methods' finished runs."""
    runs = scaling_runs() if runs is None else runs
    optimum: dict[str, float] = {}
    for r in runs:
        if r["algorithm"] in EXACT_ALGORITHMS and r["status"] == "ok":
            optimum[r["instance"]] = min(optimum.get(r["instance"], float("inf")), r["cost"])
    return optimum


def best_known_costs() -> dict[str, float]:
    """instance -> lowest cost found by any run in any experiment."""
    best: dict[str, float] = defaultdict(lambda: float("inf"))
    for r in scaling_runs():
        best[r["instance"]] = min(best[r["instance"]], r["cost"])
    for r in ga_parameter_runs():
        best[r["instance"]] = min(best[r["instance"]], r["cost"])
    return dict(best)


def gap_percent(cost: float, reference: float) -> float:
    return 100.0 * (cost - reference) / reference


def is_hit(cost: float, reference: float) -> bool:
    return cost <= reference * (1 + HIT_TOLERANCE)


def group(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    """Group rows by the given columns (keys are tuples, in key order)."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(out)


def median(values) -> float:
    return statistics.median(values)


def mean_sd(values) -> tuple[float, float]:
    values = list(values)
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
