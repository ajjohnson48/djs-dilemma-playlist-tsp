"""Scaling graphs (RQ1): run time, peak memory and computational effort by playlist length.

    python3 experiments/plots_scaling.py     # writes the light/repo set to results/graphs/

experiments/make_plots.py calls make_graphs() (light/repo for the repository, dark/slide
for the deck) and key_numbers() (the numbers quoted in the README and the slides).

Graphs
------
runtime_vs_n.png   median wall time per length, all five algorithms, log scale, with
                   the 60-second "practical" limit
memory_vs_n.png    peak traced memory (tracemalloc) per length: Held-Karp against the
                   8 GB laptop line, with brute force and the GA for contrast
effort_vs_n.png    each algorithm's own unit of work: orders checked (brute force),
                   table updates (Held-Karp), fitness evaluations (GA)

Measured vs projected
---------------------
Solid lines with markers are measurements (results/raw_data/scaling_*.csv). Dashed
lines without markers are projections for lengths an exact method was not run at:

* time:   seconds per operation x operation count. Seconds per operation is the median
          of time_s / operations over every run at the FIT_LENGTHS largest measured
          lengths (brute force n = 10-12, Held-Karp n = 21-23: 15 runs each). Operation
          counts are exact formulas: n!/2 orders for brute force, n(n-1)2^(n-2) table
          updates for Held-Karp. Brute force's time per order still grows slowly with
          n (each order is n - 1 additions), so its projections are lower bounds.
          Held-Karp's projected times assume a machine with enough memory to hold the
          table (ours did not have it from n = 24 on).
* memory: (tracemalloc peak bytes per table entry at the largest measured length) x
          n * 2^n entries. The table itself is exactly 9 bytes per entry; the rest is
          working arrays, whose share shrinks as n grows, so this slightly overestimates.
* effort: the same exact formulas, no fitting.
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

# Make `import src...` and `import experiments...` work when run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter  # noqa: E402

from experiments import analysis  # noqa: E402
from experiments import plot_style as style  # noqa: E402
from src.brute_force.brute_force import distinct_orders  # noqa: E402
from src.held_karp.held_karp import BYTES_PER_ENTRY, operations_formula  # noqa: E402

GRAPHS_DIR = analysis.GRAPHS_DIR
TIME_LIMIT_S = 60.0  # proposal: practical = median time at most a minute
MEMORY_LIMIT_BYTES = 8e9  # proposal: at most the memory of an 8 GB laptop
FIT_LENGTHS = 3  # seconds per operation is fitted on this many largest measured lengths
TIME_PROJECTION_TO = {"brute-force": 16, "held-karp": 30}
EFFORT_PROJECTION_TO = {"brute-force": 20, "held-karp": 30}
MEMORY_PROJECTION_TO = 30
EXACT = ("brute-force", "held-karp")
PROJECTION_DASH = (0, (4, 3))  # dashed = projected
THRESHOLD_DASH = (0, (1.5, 2.5))  # dotted-dash = a limit, drawn in ink, never a series color


# --- data -------------------------------------------------------------------------------
def operation_count(algorithm: str, n: int) -> int:
    """Exact operation count of an exact method at length n."""
    if algorithm == "brute-force":
        return distinct_orders(n)
    if algorithm == "held-karp":
        return operations_formula(n)
    raise ValueError(algorithm)


def median_by_length(rows, column: str) -> dict[str, dict[int, float]]:
    """algorithm -> {n: median of `column` over that length's runs}."""
    out: dict[str, dict[int, float]] = {}
    for (algorithm, n), group in analysis.group(rows, "algorithm", "n").items():
        values = [row[column] for row in group if row[column] is not None]
        if values:
            out.setdefault(algorithm, {})[n] = analysis.median(values)
    return {algorithm: dict(sorted(points.items())) for algorithm, points in out.items()}


def seconds_per_operation(runs, algorithm: str) -> tuple[float, list[int]]:
    """Median time_s / operations over every run at the FIT_LENGTHS largest measured lengths."""
    lengths = sorted({row["n"] for row in runs if row["algorithm"] == algorithm})[-FIT_LENGTHS:]
    ratios = [row["time_s"] / row["operations"] for row in runs
              if row["algorithm"] == algorithm and row["n"] in lengths]
    return analysis.median(ratios), lengths


def peak_bytes_per_entry(memory_rows) -> tuple[float, int]:
    """Held-Karp's tracemalloc peak per table entry at its largest measured length."""
    rows = [row for row in memory_rows if row["algorithm"] == "held-karp"]
    largest = max(rows, key=lambda row: row["n"])
    return largest["tracemalloc_peak_bytes"] / (largest["n"] * 2 ** largest["n"]), largest["n"]


def projected_time(runs, algorithm: str, n: int) -> float:
    rate, _ = seconds_per_operation(runs, algorithm)
    return rate * operation_count(algorithm, n)


def first_length_over(values: dict[int, float], limit: float):
    """The smallest n whose value exceeds the limit (None if none does)."""
    over = [n for n, value in sorted(values.items()) if value > limit]
    return over[0] if over else None


def crossing_x(values: dict[int, float], limit: float) -> float:
    """Where the line through `values` crosses `limit`, interpolated on the log scale."""
    over = first_length_over(values, limit)
    below = max(n for n in values if n < over)
    a, b = math.log(values[below]), math.log(values[over])
    return below + (over - below) * (math.log(limit) - a) / (b - a)


def human_time(seconds: float) -> str:
    """12.3 -> '12 s', 2.9e11 -> '9,200 years' (two significant figures)."""
    def two(value: float) -> str:
        if value >= 100:
            digits = int(math.floor(math.log10(value))) - 1
            return f"{round(value, -digits):,.0f}"
        return f"{value:.2g}"
    for unit, size in (("years", 365.25 * 86400), ("days", 86400), ("hours", 3600), ("minutes", 600)):
        if seconds >= size:
            return f"{two(seconds / (60 if unit == 'minutes' else size))} {unit}"
    if seconds >= 100:
        return f"{seconds:.0f} s"
    if seconds >= 1:
        return f"{two(seconds)} s"
    if seconds >= 1e-3:
        return f"{two(seconds * 1e3)} ms"
    return f"{two(seconds * 1e6)} µs"


def human_bytes(count: float) -> str:
    for unit, size in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if count >= size:
            return f"{count / size:.3g} {unit}"
    return f"{count:.0f} B"


def _memory_guard_bytes(all_runs):
    """The memory guard's limit from the first Held-Karp skip note, e.g. '50% of 5.9 GB available'."""
    for row in all_runs:
        if row["algorithm"] == "held-karp" and row["status"] == "skipped_memory" and row["note"]:
            match = re.search(r"> (\d+)% of ([\d.]+) GB available", row["note"])
            if match:
                return int(match.group(1)) / 100 * float(match.group(2)) * 1e9, float(match.group(2)) * 1e9
    return None, None


# --- shared drawing helpers ---------------------------------------------------------------
def _decade_ticks(ax, low_exp: int, high_exp: int, labels: dict[int, str], step: int = 1) -> None:
    """Log-scale y ticks at chosen powers of ten, labeled in words/units; minor ticks unlabeled."""
    exps = list(range(low_exp, high_exp + 1, step))
    ax.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in exps]))
    ax.set_yticklabels([labels.get(e, f"$10^{{{e}}}$") for e in exps])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(10.0 ** low_exp, 10.0 ** high_exp)


def _x_axis(ax) -> None:
    ax.set_xlim(0, 104)
    ax.set_xticks([4, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Songs in the playlist (n)")


def _title(ax, title: str, sub: str) -> None:
    font = plt.rcParams["font.size"]
    ax.set_title(title, pad=font * 2.4)  # room for the subtitle line under it
    style.subtitle(ax, sub)


MARKER_STEP = 4  # lengths 4-25 are one song apart: a marker on each reads as a dotted line


def _marker_positions(lengths: list[int]) -> list[int]:
    """Indices that get a marker: every length above 25, and up to 25 every MARKER_STEP-th
    length counting back from the series' last measured one (so the last always has one).
    The line itself still passes through every measured length."""
    dense = [n for n in lengths if n <= 25]
    marked = set(n for n in lengths if n > 25)
    if dense:
        marked.update(n for n in dense if (dense[-1] - n) % MARKER_STEP == 0)
    marked.add(lengths[-1])
    return [i for i, n in enumerate(lengths) if n in marked]


def _measured(ax, algorithm: str, points: dict[int, float]) -> None:
    """A measured series: solid line through every length, markers as above."""
    lengths = list(points)
    ax.plot(lengths, list(points.values()), color=style.color(algorithm), marker="o",
            markevery=_marker_positions(lengths), zorder=3)


def _legend(ax, handles, loc) -> None:
    legend = ax.legend(handles=handles, loc=loc, labelcolor=style.ink("secondary"), handlelength=3.2,
                       frameon=True, framealpha=1.0, borderpad=0.5,
                       borderaxespad=0.0 if loc.startswith("upper") else 0.5)
    legend.get_frame().set_facecolor(style.ink("surface"))  # hide the grid behind the text
    legend.get_frame().set_edgecolor(style.ink("surface"))


def _algorithm_handles(algorithms, labels=None) -> list[Line2D]:
    labels = labels or style.LABELS
    return [Line2D([], [], color=style.color(a), marker="o", label=labels[a]) for a in algorithms]


def _projected_handle(label: str = "dashed: projected, not measured") -> Line2D:
    return Line2D([], [], color=style.ink("secondary"), linestyle=PROJECTION_DASH, label=label)


def _threshold(ax, y: float, text: str, above: bool = True) -> None:
    """A horizontal limit line (ink, dotted) labeled at the right end of the plot."""
    ax.axhline(y, color=style.ink("secondary"), linestyle=THRESHOLD_DASH, linewidth=1.3, zorder=1)
    ax.annotate(text, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 5 if above else -5),
                textcoords="offset points", ha="right", va="bottom" if above else "top",
                color=style.ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.85)


def _crossing(ax, x: float, y: float, text: str, above: bool, left: bool = False) -> None:
    """Mark where a curve crosses a limit: a short ink tick and an 'n = ...' label."""
    ax.plot([x, x], [y / 1.6, y * 1.6], color=style.ink("primary"), linewidth=1.2, zorder=4)
    ax.annotate(text, (x, y), xytext=(-6 if left else 6, 7 if above else -7), textcoords="offset points",
                ha="right" if left else "left", va="bottom" if above else "top", color=style.ink("primary"),
                fontsize=plt.rcParams["font.size"] * 0.85, fontweight="semibold")


# --- graph 1: run time --------------------------------------------------------------------
def runtime_graph(theme: str, size: str, out_dir) -> Path:
    style.apply(theme, size)
    runs = analysis.scaling_runs()
    medians = median_by_length(runs, "time_s")
    fig, ax = plt.subplots()
    ends = {}
    for algorithm in style.ALGORITHMS:
        points = medians.get(algorithm)
        if not points:
            continue
        lengths = list(points)
        _measured(ax, algorithm, points)
        ends[algorithm] = (lengths[-1], points[lengths[-1]])
        if algorithm in EXACT:
            last = lengths[-1]
            extra = range(last + 1, TIME_PROJECTION_TO[algorithm] + 1)
            xs = [last] + list(extra)
            ys = [points[last]] + [projected_time(runs, algorithm, n) for n in extra]
            ax.plot(xs, ys, color=style.color(algorithm), linestyle=PROJECTION_DASH, zorder=2)
            ends[algorithm] = (xs[-1], ys[-1])
    for algorithm, (x, y) in ends.items():
        style.label_end(ax, x, y, style.LABELS[algorithm])

    _threshold(ax, TIME_LIMIT_S, "60 s: practical limit", above=False)  # the legend sits above it
    # Where each exact method first goes over the limit (its first length above 60 s).
    bf_over = first_length_over(medians["brute-force"], TIME_LIMIT_S)
    if bf_over:
        _crossing(ax, crossing_x(medians["brute-force"], TIME_LIMIT_S), TIME_LIMIT_S,
                  f"n = {bf_over}", above=True)
    hk_all = {**medians["held-karp"], **{n: projected_time(runs, "held-karp", n) for n in
                                         range(max(medians["held-karp"]) + 1, TIME_PROJECTION_TO["held-karp"] + 1)}}
    hk_over = first_length_over(hk_all, TIME_LIMIT_S)
    if hk_over:
        _crossing(ax, crossing_x(hk_all, TIME_LIMIT_S), TIME_LIMIT_S,
                  f"n ≈ {hk_over} (projected)" if hk_over > max(medians["held-karp"]) else f"n = {hk_over}",
                  above=False)

    ax.set_yscale("log")
    # Time units a reader knows, instead of powers of ten.
    ax.yaxis.set_major_locator(FixedLocator([1e-5, 1e-3, 1, 60, 3600, 86400, 30 * 86400]))
    ax.set_yticklabels(["10 µs", "1 ms", "1 s", "1 min", "1 hour", "1 day", "1 month"])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(5e-6, 2e7)
    _x_axis(ax)
    ax.set_ylabel("Median run time (log scale)")
    _title(ax, "Run time by playlist length",
           "Median of 5 playlists per length (GA, shuffle: median of 50 runs). Dashed: projected.")
    _legend(ax, _algorithm_handles([a for a in style.ALGORITHMS if a in medians]) + [_projected_handle()],
            loc="upper right")
    return style.save(fig, "runtime_vs_n", out_dir)


# --- graph 2: memory ----------------------------------------------------------------------
def memory_graph(theme: str, size: str, out_dir) -> Path:
    style.apply(theme, size)
    memory = analysis.scaling_memory()
    peaks = median_by_length(memory, "tracemalloc_peak_bytes")  # one row per length: the value itself
    per_entry, fitted_at = peak_bytes_per_entry(memory)
    fig, ax = plt.subplots()
    shown = [a for a in ("brute-force", "held-karp", "genetic") if a in peaks]
    for algorithm in shown:
        points = peaks[algorithm]
        lengths = list(points)
        _measured(ax, algorithm, points)
        end = (lengths[-1], points[lengths[-1]])
        if algorithm == "held-karp":
            last = lengths[-1]
            xs = [last] + list(range(last + 1, MEMORY_PROJECTION_TO + 1))
            ys = [points[last]] + [per_entry * n * 2 ** n for n in xs[1:]]
            ax.plot(xs, ys, color=style.color(algorithm), linestyle=PROJECTION_DASH, zorder=2)
            end = (xs[-1], ys[-1])
        style.label_end(ax, *end, style.LABELS[algorithm])

    _threshold(ax, MEMORY_LIMIT_BYTES, "8 GB: a typical laptop")
    all_runs = analysis.scaling_runs(status=None)
    guard, available = _memory_guard_bytes(all_runs)
    if guard:
        first_skipped = min(r["n"] for r in all_runs
                            if r["algorithm"] == "held-karp" and r["status"] == "skipped_memory")
        _threshold(ax, guard, f"our run's limit: half of the {available / 1e9:.1f} GB free "
                              f"(not run from n = {first_skipped})", above=False)
    hk_all = {**peaks["held-karp"], **{n: per_entry * n * 2 ** n
                                       for n in range(fitted_at + 1, MEMORY_PROJECTION_TO + 1)}}
    over = first_length_over(hk_all, MEMORY_LIMIT_BYTES)
    if over:
        _crossing(ax, crossing_x(hk_all, MEMORY_LIMIT_BYTES), MEMORY_LIMIT_BYTES,
                  f"n = {over} (projected)" if over > fitted_at else f"n = {over}", above=True,
                  left=True)  # the projection climbs through the space to the right

    ax.set_yscale("log")
    _decade_ticks(ax, 3, 12, {3: "1 KB", 4: "10 KB", 5: "100 KB", 6: "1 MB", 7: "10 MB",
                              8: "100 MB", 9: "1 GB", 10: "10 GB", 11: "100 GB", 12: "1 TB"})
    ax.set_ylim(5e2, 2e12)
    _x_axis(ax)
    ax.set_ylabel("Peak memory of one run (log scale)")
    _title(ax, "Peak memory by playlist length",
           f"tracemalloc peak, one playlist per length. Dashed: projected at "
           f"{per_entry:.1f} bytes per table entry.")
    _legend(ax, _algorithm_handles(shown) + [_projected_handle()], loc="lower right")
    return style.save(fig, "memory_vs_n", out_dir)


# --- graph 3: computational effort ----------------------------------------------------------
EFFORT_LABELS = {
    "brute-force": "Brute force: orders checked",
    "held-karp": "Held-Karp: table updates",
    "genetic": "GA: fitness evaluations",
}


def effort_graph(theme: str, size: str, out_dir) -> Path:
    style.apply(theme, size)
    runs = analysis.scaling_runs()
    operations = median_by_length(runs, "operations")
    fig, ax = plt.subplots()
    shown = [a for a in ("brute-force", "held-karp", "genetic") if a in operations]
    for algorithm in shown:
        points = operations[algorithm]
        lengths = list(points)
        _measured(ax, algorithm, points)
        end = (lengths[-1], points[lengths[-1]])
        if algorithm in EXACT:
            last = lengths[-1]
            xs = [last] + list(range(last + 1, EFFORT_PROJECTION_TO[algorithm] + 1))
            ys = [operation_count(algorithm, n) for n in xs]
            ax.plot(xs, ys, color=style.color(algorithm), linestyle=PROJECTION_DASH, zorder=2)
            end = (xs[-1], ys[-1])
        style.label_end(ax, *end, EFFORT_LABELS[algorithm].split(":")[0])

    ax.set_yscale("log")
    _decade_ticks(ax, 0, 18, {0: "1", 3: "1 thousand", 6: "1 million", 9: "1 billion",
                              12: "1 trillion", 15: "1 quadrillion", 18: "1 quintillion"}, step=3)
    ax.set_ylim(1, 1e19)
    _x_axis(ax)
    ax.set_ylabel("Operations (each algorithm's own unit, log scale)")
    _title(ax, "Computational effort by playlist length",
           "Each algorithm counts its own unit (legend), so compare growth, not height. "
           "GA: median of 50 runs.")
    _legend(ax, _algorithm_handles(shown, EFFORT_LABELS) + [_projected_handle("dashed: exact formula, not run")],
            loc="center right")
    return style.save(fig, "effort_vs_n", out_dir)


def make_graphs(theme: str = "light", size: str = "repo", out_dir=GRAPHS_DIR) -> list[Path]:
    """Draw the three scaling graphs; return the PNG paths."""
    return [runtime_graph(theme, size, out_dir), memory_graph(theme, size, out_dir),
            effort_graph(theme, size, out_dir)]


# --- the numbers quoted in the write-up ------------------------------------------------------
def key_numbers() -> dict:
    """RQ1 numbers for the README and slides (JSON-serializable)."""
    runs = analysis.scaling_runs()
    all_runs = analysis.scaling_runs(status=None)
    memory = analysis.scaling_memory()
    medians = median_by_length(runs, "time_s")

    bf = medians["brute-force"]
    bf_rate, bf_fit = seconds_per_operation(runs, "brute-force")
    bf_over = first_length_over(bf, TIME_LIMIT_S)
    bf_ok = max(n for n, t in bf.items() if t <= TIME_LIMIT_S)
    bf_projection = {n: bf_rate * distinct_orders(n) for n in (13, 14, 15, 16, 20)}

    hk = medians["held-karp"]
    hk_rate, hk_fit = seconds_per_operation(runs, "held-karp")
    hk_last = max(hk)
    hk_time = {n: hk_rate * operations_formula(n) for n in range(hk_last + 1, 41)}
    hk_time_over = first_length_over(hk_time, TIME_LIMIT_S)
    per_entry, fitted_at = peak_bytes_per_entry(memory)
    table_bytes = {n: BYTES_PER_ENTRY * n * 2 ** n for n in range(4, 41)}
    peak_projection = {n: per_entry * n * 2 ** n for n in range(fitted_at + 1, 41)}
    table_over = first_length_over(table_bytes, MEMORY_LIMIT_BYTES)
    peak_over = first_length_over(peak_projection, MEMORY_LIMIT_BYTES)
    largest_memory = max((r for r in memory if r["algorithm"] == "held-karp"), key=lambda r: r["n"])
    if hk_time_over < peak_over:
        first = f"time (n = {hk_time_over}) before memory (n = {peak_over})"
    elif peak_over < hk_time_over:
        first = f"memory (n = {peak_over}) before time (n = {hk_time_over})"
    else:
        first = f"both at the same length, n = {hk_time_over}"
    guard, available = _memory_guard_bytes(all_runs)
    skipped_memory = sorted({r["n"] for r in all_runs if r["algorithm"] == "held-karp"
                             and r["status"] == "skipped_memory"})
    crossover = min(n for n in hk if n in bf and all(hk[m] < bf[m] for m in hk if m in bf and m >= n))

    tsplib = analysis.read_csv("tsplib_check.csv")
    environment = json.loads((REPO_ROOT / "results" / "environment.json").read_text(encoding="utf-8"))
    session = environment["sessions"][-1]
    stamps = sorted([r["finished_at"] for r in all_runs] + [r["finished_at"] for r in memory])  # incl. memory pass

    def at(points, n):
        return {"n": n, "median_s": round(points[n], 6), "readable": human_time(points[n])}

    return {
        "brute_force": {
            "largest_practical": at(bf, bf_ok),
            "first_over_limit": at(bf, bf_over),
            "ns_per_order": round(bf_rate * 1e9, 1),
            "ns_per_order_fitted_on_n": bf_fit,
            "ns_per_order_at_largest_n": round(analysis.median(
                [r["time_s"] / r["operations"] for r in runs
                 if r["algorithm"] == "brute-force" and r["n"] == max(bf)]) * 1e9, 1),
            "projected": {str(n): {"seconds": t, "readable": human_time(t)} for n, t in bf_projection.items()},
            "projection_note": "lower bounds: time per order grows slowly with n",
        },
        "held_karp": {
            "largest_measured": at(hk, hk_last),
            "ns_per_update": round(hk_rate * 1e9, 2),
            "ns_per_update_fitted_on_n": hk_fit,
            "projected_time_s": {str(n): round(hk_time[n], 1) for n in range(hk_last + 1, 31)},
            "projected_first_n_over_60s": hk_time_over,
            "projected_first_n_table_over_8GB": table_over,
            "projected_first_n_peak_over_8GB": peak_over,
            "limit_reached_first_on_8GB_laptop": first,
            "on_this_machine": (f"memory: n >= {skipped_memory[0]} skipped, table "
                                f"{human_bytes(table_bytes[skipped_memory[0]])} > {guard / 1e9:.2f} GB "
                                f"(half of the {available / 1e9:.1f} GB free)") if skipped_memory and guard else None,
            "table_bytes_per_entry": BYTES_PER_ENTRY,
            "peak_bytes_per_entry": round(per_entry, 2),
            "peak_bytes_per_entry_at_n": fitted_at,
            "measured_peak_at_largest_n": {
                "n": largest_memory["n"],
                "tracemalloc_peak_bytes": largest_memory["tracemalloc_peak_bytes"],
                "readable": human_bytes(largest_memory["tracemalloc_peak_bytes"]),
                "table_bytes": largest_memory["table_bytes"],
                "maxrss_bytes": largest_memory["maxrss_bytes"],
            },
            "projected_table_bytes": {str(n): table_bytes[n] for n in (24, 25, 26, 30)},
        },
        "exact_crossover": {
            "held_karp_faster_from_n": crossover,
            "speedup_at_largest_brute_force_n": round(bf[max(bf)] / hk[max(bf)]),
        },
        "heuristics_at_largest_n": {
            algorithm: at(medians[algorithm], max(medians[algorithm]))
            for algorithm in ("genetic", "greedy", "shuffle") if algorithm in medians
        },
        "tsplib": {
            "matched": sum(r["match"] == "yes" for r in tsplib),
            "checked": len(tsplib),
            "all_matched": all(r["match"] == "yes" for r in tsplib),
            "instances": {r["instance"]: {"n": r["n"], "optimum": int(float(r["published_optimum"])),
                                          "held_karp": int(float(r["held_karp_cost"])),
                                          "time_s": round(r["time_s"], 3)}
                          for r in tsplib},
        },
        "run": {
            "rows": len(all_runs),
            "status_counts": {status: sum(r["status"] == status for r in all_runs)
                              for status in sorted({r["status"] for r in all_runs})},
            "first_row_at": stamps[0], "last_row_at": stamps[-1],
            "duration_minutes": round((datetime.fromisoformat(stamps[-1])
                                       - datetime.fromisoformat(stamps[0])).total_seconds() / 60, 1),
        },
        "environment": {
            "cpu": session.get("cpu_model"),
            "logical_cpus": session.get("logical_cpus"),
            "physical_cores": session.get("physical_cores"),
            "ram_total_gb": round(session["ram_total_bytes"] / 1e9, 1) if session.get("ram_total_bytes") else None,
            "ram_total_gib": round(session["ram_total_bytes"] / 2 ** 30, 1) if session.get("ram_total_bytes") else None,
            "ram_available_gb_at_start": (round(session["ram_available_bytes_at_start"] / 1e9, 1)
                                          if session.get("ram_available_bytes_at_start") else None),
            "os": session.get("os"),
            "python": session.get("python"),
            "numpy": session.get("numpy"),
            "workers": session.get("workers"),
            "date": session.get("date"),
        },
    }


def main() -> int:
    for path in make_graphs():
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    print(json.dumps(key_numbers(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
