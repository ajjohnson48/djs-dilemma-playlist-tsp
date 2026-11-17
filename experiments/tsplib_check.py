"""Check Held-Karp against published optimal tours from TSPLIB.

    python3 experiments/tsplib_check.py          # or: make tsplib

Runs Held-Karp's round-trip version (held_karp_tour, city 0 as the depot) on the five
TSPLIB files in tests/test_inputs/tsplib/ and compares each tour length with the
published optimum. TSPLIB optima are round trips, so the silence node is not used here;
the playlist (path) version shares the same table-filling code.

Published optima: TSPLIB, G. Reinelt, Universitaet Heidelberg, "Optimal solutions for
symmetric TSPs", http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html
(library: Reinelt 1991, ORSA Journal on Computing 3(4), 376-384).

Memory guard: a file is skipped (not failed) when its Held-Karp table would need more
than half of the memory available right now (psutil). gr24 needs about 1.7 GB.
Each file runs in its own worker process with a hard timeout (experiments/measure.py).

Writes results/raw_data/tsplib_check.csv and exits with status 1 if any computed tour
length differs from the published optimum (or a run fails), 0 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Make `import src...` and `import experiments...` work when run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import measure  # noqa: E402
from src.held_karp.held_karp import estimate_table_bytes, operations_formula  # noqa: E402
from src.held_karp.tsplib import load_tsplib  # noqa: E402

TSPLIB_DIR = REPO_ROOT / "tests" / "test_inputs" / "tsplib"
OUTPUT_PATH = REPO_ROOT / "results" / "raw_data" / "tsplib_check.csv"
SOURCE = "http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html"

# Published optimal tour lengths (TSP-BEST page above), smallest first.
PUBLISHED_OPTIMA = {
    "ulysses16": 6859,
    "gr17": 2085,
    "gr21": 2707,
    "ulysses22": 7013,
    "gr24": 1272,
}

FIELDS = ("instance", "n", "edge_weight_type", "published_optimum", "held_karp_cost", "match",
          "status", "time_s", "operations", "table_bytes", "maxrss_bytes", "tour", "note")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check Held-Karp against TSPLIB optimal tours.")
    parser.add_argument("--memory-fraction", type=float, default=0.5,
                        help="skip a file whose table needs more than this share of available memory")
    parser.add_argument("--timeout", type=float, default=measure.DEFAULT_TIMEOUT_S,
                        help="hard limit per file in seconds (default 900)")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)

    rows, failures = [], 0
    print(f"Held-Karp round trips vs TSPLIB optima ({SOURCE})\n")
    print(f"{'instance':<10} {'n':>3} {'type':<8} {'optimum':>8} {'Held-Karp':>10}  "
          f"{'time':>8}  {'table':>8}  result")
    for name, optimum in PUBLISHED_OPTIMA.items():
        problem = load_tsplib(TSPLIB_DIR / f"{name}.tsp")
        n = problem.dimension
        row = {"instance": name, "n": n, "edge_weight_type": problem.edge_weight_type,
               "published_optimum": optimum, "operations": operations_formula(n, tour=True),
               "table_bytes": estimate_table_bytes(n, tour=True)}

        available = measure.available_memory_bytes()
        needed = estimate_table_bytes(n, tour=True)
        if available is not None and needed > args.memory_fraction * available:
            row.update(status="skipped_memory", match="skipped",
                       note=f"table {measure.format_bytes(needed)} > {args.memory_fraction:.0%} of "
                            f"{measure.format_bytes(available)} available")
        else:
            cap = int(0.8 * available) if available else None
            result = measure.run_one(
                {"algorithm": "held-karp-tour", "solver": ("src.held_karp.held_karp", "held_karp_tour"),
                 "cost": problem.distances, "validate": "tour"},
                timeout_s=args.timeout, memory_cap_bytes=cap)
            row.update(status=result["status"], time_s=result["time_s"], note=result["note"],
                       maxrss_bytes=result["maxrss_bytes"])
            if result["status"] == "ok":
                row["held_karp_cost"] = result["cost"]
                row["operations"] = result["operations"]
                row["table_bytes"] = result["stats"]["table_bytes"]
                row["tour"] = " ".join(str(city + 1) for city in result["order"])  # TSPLIB numbers cities from 1
                row["match"] = "yes" if result["cost"] == optimum else "NO"
            else:
                row["match"] = "NO"
        if row["match"] == "NO":
            failures += 1
        rows.append(row)

        shown_cost = f"{row['held_karp_cost']:.0f}" if "held_karp_cost" in row else "-"
        shown_time = f"{row['time_s']:.2f} s" if row.get("time_s") is not None else "-"
        verdict = {"yes": "match", "NO": "MISMATCH", "skipped": "skipped"}[row["match"]]
        if row.get("note"):
            verdict += f" ({row['note']})"
        print(f"{name:<10} {n:>3} {problem.edge_weight_type:<8} {optimum:>8} {shown_cost:>10}  "
              f"{shown_time:>8}  {measure.format_bytes(row['table_bytes']):>8}  {verdict}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
    checked = sum(row["match"] == "yes" for row in rows)
    skipped = sum(row["match"] == "skipped" for row in rows)
    shown = args.output.relative_to(REPO_ROOT) if args.output.is_relative_to(REPO_ROOT) else args.output
    print(f"\n{checked} of {len(rows)} match the published optimum, {skipped} skipped, "
          f"{failures} failed. Wrote {shown}.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
