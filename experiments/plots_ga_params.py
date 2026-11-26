"""RQ3 and pilot graphs and numbers: how the GA's settings trade quality against time.

    python3 experiments/plots_ga_params.py                # light/repo graphs -> results/graphs/
    python3 experiments/plots_ga_params.py --theme dark --size slide --out-dir DIR
    python3 experiments/plots_ga_params.py --numbers      # print key_numbers() as JSON

experiments/make_plots.py calls make_graphs(theme, size, out_dir) and key_numbers().

Graphs (results/graphs/):
  ga_population.png  RQ3 (a): population size 10-400 at the pilot's mutation rate; mean gap
                     (top) and median time per run (bottom), n = 20 and n = 50
  ga_mutation.png    RQ3 (b): mutation rate 0-1 at population 100, same layout
  ga_pilot.png       the pilot grid (mutation rate x patience) as two heatmaps of mean gap,
                     n = 15 and n = 30, with the chosen setting marked

Data: results/raw_data/ga_parameters.csv (RQ3), experiments/ga_settings.json (the pilot's
summary and choice), scaling_runs.csv (optima and best-known costs, via analysis.py).
Reference cost: the optimum for n = 20, the best cost known from any experiment for n = 50.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MultipleLocator, NullLocator

EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import plot_style as style  # noqa: E402
from analysis import (  # noqa: E402
    GRAPHS_DIR,
    best_known_costs,
    gap_percent,
    ga_parameter_runs,
    is_hit,
    mean_sd,
    median,
    optimum_costs,
)
from plots_quality import add_header, ga_colors, note, percent_axis, tall_figure_height, top_margin  # noqa: E402

SETTINGS_PATH = EXPERIMENTS_DIR / "ga_settings.json"
MAIN_POPULATION = 100


# --- the numbers ----------------------------------------------------------------------
@lru_cache(maxsize=1)
def _settings() -> dict:
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def rq3_table() -> list[dict]:
    """One row per (sweep, n, setting value) with the RQ3 summary numbers."""
    rows = ga_parameter_runs()
    optimum, best_known = optimum_costs(), best_known_costs()
    table = []
    for sweep, column in (("population", "population_size"), ("mutation", "mutation_rate")):
        for n in sorted({row["n"] for row in rows}):
            in_sweep = [row for row in rows if sweep in row["sweep"].split("+") and row["n"] == n]
            for value in sorted({row[column] for row in in_sweep}):
                runs = [row for row in in_sweep if row[column] == value]
                ref = {row["instance"]: optimum.get(row["instance"], best_known[row["instance"]])
                       for row in runs}
                gaps = [gap_percent(row["cost"], ref[row["instance"]]) for row in runs]
                mean_gap, sd_gap = mean_sd(gaps)
                table.append({
                    "sweep": sweep, "n": n, "value": value,
                    "population_size": runs[0]["population_size"], "mutation_rate": runs[0]["mutation_rate"],
                    "reference": "optimum" if all(i in optimum for i in ref) else "best known",
                    "runs": len(runs),
                    "mean_gap": mean_gap, "sd_gap": sd_gap,
                    "ci95_gap": 1.96 * sd_gap / math.sqrt(len(runs)),
                    "hit_pct": 100 * sum(is_hit(row["cost"], ref[row["instance"]]) for row in runs) / len(runs),
                    "median_seconds": median(row["seconds"] for row in runs),
                    "mean_generations": statistics.fmean(row["generations"] for row in runs),
                    "mean_evaluations": statistics.fmean(row["evaluations"] for row in runs),
                    "cap_pct": 100 * sum(row["stopped_by"] == "max_generations" for row in runs) / len(runs),
                })
    return table


def _rounded(row: dict) -> dict:
    keep = ("value", "mean_gap", "sd_gap", "ci95_gap", "hit_pct", "median_seconds", "mean_generations",
            "mean_evaluations", "cap_pct")
    digits = {"median_seconds": 3, "mean_generations": 0, "mean_evaluations": 0, "hit_pct": 1, "cap_pct": 1}
    return {key: (round(row[key], digits.get(key, 2)) if isinstance(row[key], float) else row[key])
            for key in keep}


def key_numbers() -> dict:
    """RQ3 and pilot numbers quoted in the docs and slides (JSON-serializable)."""
    table = rq3_table()
    settings = _settings()
    out = {"rq3": {}, "pilot": {}}
    for sweep in ("population", "mutation"):
        for n in sorted({row["n"] for row in table}):
            rows = [row for row in table if row["sweep"] == sweep and row["n"] == n]
            best = min(rows, key=lambda row: row["mean_gap"])
            near = [row for row in rows if row["mean_gap"] <= best["mean_gap"] + 0.5]
            fastest_near = min(near, key=lambda row: row["median_seconds"])
            out["rq3"][f"{sweep}_n{n}"] = {
                "reference": rows[0]["reference"],
                "held_fixed": ({"mutation_rate": rows[0]["mutation_rate"]} if sweep == "population"
                               else {"population_size": rows[0]["population_size"]}),
                "best_by_mean_gap": _rounded(best),
                "fastest_within_0_5_points_of_best": _rounded(fastest_near),
                "cap_pct_by_value": {str(row["value"]): round(row["cap_pct"], 1) for row in rows},
                "table": [_rounded(row) for row in rows],
            }
    summary = settings["summary"]
    chosen = next(line for line in summary if line["mutation_rate"] == settings["mutation_rate"]
                  and line["patience"] == settings["patience"])
    ranked = sorted(summary, key=lambda line: line["n30_mean_gap"])
    out["pilot"] = {
        "chosen": {"mutation_rate": settings["mutation_rate"], "patience": settings["patience"]},
        "rule": settings["chosen_by"],
        "chosen_n30_mean_gap_pct": round(chosen["n30_mean_gap"], 2),
        "chosen_n15_mean_gap_pct": round(chosen["n15_mean_gap"], 2),
        "chosen_n15_success_pct": round(100 * chosen["n15_success"], 1),
        "chosen_n30_median_seconds": round(chosen["n30_median_seconds"], 3),
        "runner_up": {"mutation_rate": ranked[1]["mutation_rate"], "patience": ranked[1]["patience"],
                      "n30_mean_gap_pct": round(ranked[1]["n30_mean_gap"], 2)},
        "margin_rule_applied": ranked[1]["n30_mean_gap"] <= ranked[0]["n30_mean_gap"] + 0.5,
        "chosen_mutation_gap_by_patience_n30": {
            str(line["patience"]): round(line["n30_mean_gap"], 2) for line in summary
            if line["mutation_rate"] == settings["mutation_rate"]},
        "patience_at_grid_edge": settings["patience"] == max(settings["grid"]["patience"]),
        "grid_n30_mean_gap_range_pct": [round(ranked[0]["n30_mean_gap"], 2),
                                        round(ranked[-1]["n30_mean_gap"], 2)],
    }
    return out


# --- the graphs -----------------------------------------------------------------------
def _sweep_graph(theme: str, out_dir, sweep: str) -> Path:
    """Three panels sharing x: mean gap, share of runs stopped by the generation cap, and
    median time per run; one line each for n = 20 and n = 50."""
    table = [row for row in rq3_table() if row["sweep"] == sweep]
    lengths = sorted({row["n"] for row in table})
    colors = dict(zip(lengths, ga_colors(theme)))
    markers = dict(zip(lengths, ("o", "s")))
    settings = _settings()
    main_value = MAIN_POPULATION if sweep == "population" else settings["mutation_rate"]
    width, height = plt.rcParams["figure.figsize"]
    fig, (top, middle, bottom) = plt.subplots(
        3, 1, sharex=True, figsize=(width * 1.05, tall_figure_height(1.45, 1.2)),
        gridspec_kw={"height_ratios": [1.7, 0.75, 1.1], "hspace": 0.16})
    fig.subplots_adjust(top=top_margin(fig, 2, legend=True), right=0.86, bottom=0.09)
    gap_cap = 20.0  # mutation 0 at n = 50 (73%) would flatten everything else: drawn off-scale
    handles = []
    for n in lengths:
        rows = [row for row in table if row["n"] == n]
        xs = [row["value"] for row in rows]
        style_kwargs = dict(color=colors[n], marker=markers[n], markerfacecolor=colors[n],
                            markeredgecolor=style.ink("surface"))
        kind = "optimum" if rows[0]["reference"] == "optimum" else "best known"
        line = top.errorbar(xs, [row["mean_gap"] for row in rows], yerr=[row["ci95_gap"] for row in rows],
                            elinewidth=1.2, capsize=0, label=f"n = {n} (gap vs the {kind})", **style_kwargs)
        handles.append(line)
        middle.plot(xs, [row["cap_pct"] for row in rows], **style_kwargs)
        bottom.plot(xs, [row["median_seconds"] for row in rows], **style_kwargs)
        last = rows[-1]
        style.label_end(top, last["value"], min(last["mean_gap"], gap_cap), f"n = {n}")
        style.label_end(bottom, last["value"], last["median_seconds"], f"n = {n}")
        for row in rows:
            if row["mean_gap"] > gap_cap:  # off the top of the scale: say its value
                top.annotate(f"n = {n}: {row['mean_gap']:.0f}% (off the scale)", (0.07, gap_cap),
                             xytext=(0, -3), textcoords="offset points", ha="left", va="top",
                             color=style.ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.75)
    for n in lengths:
        last = [row for row in table if row["n"] == n][-1]
        style.label_end(middle, last["value"], last["cap_pct"], f"n = {n}")
    top.set_ylim(0, gap_cap)
    top.yaxis.set_major_locator(MultipleLocator(5))
    percent_axis(top)
    top.set_ylabel("Mean gap")
    middle.set_ylim(-5, 105)
    middle.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    percent_axis(middle)
    middle.set_ylabel("Hit the limit")
    bottom.set_yscale("log")
    bottom.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    bottom.yaxis.set_minor_locator(NullLocator())
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g} s"))
    bottom.set_ylabel("Median time")
    for ax in (top, middle, bottom):
        ax.axvline(main_value, color=style.ink("muted"), linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    top.annotate("main-experiment setting", (main_value, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(5, -4), textcoords="offset points", ha="left", va="top",
                 color=style.ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.8)
    values = sorted({row["value"] for row in table})
    if sweep == "population":
        bottom.set_xscale("log")
        bottom.set_xlim(8, 480)
        bottom.set_xlabel("Population size (playlists per generation, log scale)")
        fixed = f"mutation rate {settings['mutation_rate']}"
        title = "Bigger populations cost time and, under a fixed budget, lose quality"
    else:
        bottom.set_xlim(-0.04, 1.04)
        bottom.set_xlabel("Mutation rate (chance that a child gets one inversion)")
        fixed = f"population {MAIN_POPULATION}"
        title = "No mutation stalls the GA; too much needs more generations than allowed"
    bottom.xaxis.set_major_locator(FixedLocator([v for v in values if v != 0.05]))
    bottom.xaxis.set_minor_locator(NullLocator())
    bottom.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    add_header(fig, title,
               f"RQ3: {fixed}, patience {settings['patience']}, at most 3,000 generations; 50 runs per point "
               f"(5 playlists × 10 seeds). Top: mean %\nabove the reference, bars = 95% confidence interval. "
               f"Middle: share of runs stopped by the 3,000-generation limit. Bottom: median time.",
               subtitle_lines=2, legend_handles=handles)
    return style.save(fig, f"ga_{sweep}", out_dir)


def graph_population(theme: str, out_dir) -> Path:
    return _sweep_graph(theme, out_dir, "population")


def graph_mutation(theme: str, out_dir) -> Path:
    return _sweep_graph(theme, out_dir, "mutation")


def _text_on(fill) -> str:
    """Primary ink or white, whichever reads on this cell color (relative luminance)."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill))
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.18 else "#0b0b0b"


def graph_pilot(theme: str, out_dir) -> Path:
    settings = _settings()
    summary = settings["summary"]
    mutations = settings["grid"]["mutation_rate"]
    patiences = sorted(settings["grid"]["patience"], reverse=True)  # longest patience on top
    cmap = LinearSegmentedColormap.from_list("blue", style.SEQUENTIAL_BLUE)
    vmax = max(max(line["n15_mean_gap"], line["n30_mean_gap"]) for line in summary)
    norm = Normalize(0, math.ceil(vmax))
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(1, 2, figsize=(width * 1.1, height * 0.95))
    fig.subplots_adjust(top=top_margin(fig, 2, extra_pt=plt.rcParams["font.size"]), bottom=0.2,
                        wspace=0.08, left=0.1, right=0.88)
    lookup = {(line["mutation_rate"], line["patience"]): line for line in summary}
    for ax, n, kind in ((axes[0], 15, "vs the optimum"), (axes[1], 30, "vs the best found in the pilot")):
        grid = [[lookup[(m, p)][f"n{n}_mean_gap"] for m in mutations] for p in patiences]
        image = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for i, p in enumerate(patiences):
            for j, m in enumerate(mutations):
                value = grid[i][j]
                ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                        color=_text_on(cmap(norm(value))), fontsize=plt.rcParams["font.size"] * 0.85)
        chosen = (mutations.index(settings["mutation_rate"]), patiences.index(settings["patience"]))
        ax.add_patch(Rectangle((chosen[0] - 0.5, chosen[1] - 0.5), 1, 1, fill=False,
                               edgecolor=style.ink("primary"), linewidth=2.5))
        ax.set_xticks(range(len(mutations)), [f"{m:g}" for m in mutations])
        ax.set_yticks(range(len(patiences)), [str(p) for p in patiences])
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"n = {n} ({kind})", loc="left", fontsize=plt.rcParams["font.size"],
                     fontweight="semibold", pad=6)
        ax.set_xlabel("Mutation rate")
    axes[0].set_ylabel("Patience (generations)")
    axes[1].set_yticklabels([])
    colorbar = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    colorbar.set_label("Mean % above the reference", color=style.ink("secondary"))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0)
    note(axes[0], "Outlined: the setting the pre-registered rule chose (lowest mean gap at n = 30; "
                  f"no other setting within 0.5 points). Patience {settings['patience']} is the largest "
                  "value tried.")
    add_header(fig, "GA pilot study: mean gap for every mutation rate and patience",
               "Pilot playlists only (never used in the main experiment), 3 per length × 10 seeds = 30 "
               "runs per cell;\npopulation 100, tournament 3, crossover 0.9, 2 elites, at most 3,000 "
               "generations. Darker = farther from the reference.", subtitle_lines=2)
    return style.save(fig, "ga_pilot", out_dir)


def make_graphs(theme: str = "light", size: str = "repo", out_dir=GRAPHS_DIR) -> list[Path]:
    """Draw the RQ3 and pilot graphs in the given theme and size; returns the PNG paths."""
    style.apply(theme, size)
    return [graph(theme, out_dir) for graph in (graph_population, graph_mutation, graph_pilot)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GA parameter (RQ3) and pilot graphs.")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    parser.add_argument("--size", choices=("repo", "slide"), default="repo")
    parser.add_argument("--out-dir", type=Path, default=GRAPHS_DIR)
    parser.add_argument("--numbers", action="store_true", help="print key_numbers() as JSON and exit")
    args = parser.parse_args(argv)
    if args.numbers:
        print(json.dumps(key_numbers(), indent=2))
        return 0
    for path in make_graphs(args.theme, args.size, args.out_dir):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
