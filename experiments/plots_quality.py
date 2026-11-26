"""Solution-quality graphs and numbers: how close the genetic algorithm gets (RQ2, RQ1).

    python3 experiments/plots_quality.py                 # light/repo graphs -> results/graphs/
    python3 experiments/plots_quality.py --theme dark --size slide --out-dir DIR
    python3 experiments/plots_quality.py --numbers       # print key_numbers() as JSON

experiments/make_plots.py calls make_graphs(theme, size, out_dir) and key_numbers().

Graphs (results/graphs/):
  ga_gap_vs_n.png       n <= 23: mean % above the optimum, GA (band = middle 80% of
                        its 50 runs) and greedy; random shuffle stated in a note
  ga_success_vs_n.png   n <= 23: % of GA runs that reach the optimum, % of instances
                        where the best of 10 GA runs does, and greedy for comparison
  quality_all_n.png     every length: % above the best cost known; GA mean of 10 runs,
                        GA best of 10, greedy (top panel) and shuffle (own panel/scale)
  ga_convergence.png    best cost per generation, one run each at n = 20, 50, 100

Data: results/raw_data/scaling_runs.csv (main experiment), ga_convergence.json and
ga_parameters.csv (only for the best-known costs). "Optimum", "best known", "gap" and
"hit" are defined once, in experiments/analysis.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, NullLocator

# Make `import analysis` / `import plot_style` work when run as a script.
EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import plot_style as style  # noqa: E402
from analysis import (  # noqa: E402
    GRAPHS_DIR,
    RAW_DIR,
    best_known_costs,
    gap_percent,
    is_hit,
    mean_sd,
    median,
    optimum_costs,
    scaling_runs,
)

CONVERGENCE_LENGTHS = (20, 50, 100)  # small (optimum known), medium, the largest

# A second lightness step of the GA's aqua, for a second GA series in the same chart
# (the step is validated as a one-hue ordinal pair with the base color; series also
# differ by marker shape and are direct-labeled). Light: darker step; dark: lighter.
GA_SECOND_STEP = {"light": "#0d7a53", "dark": "#64d1a6"}


# --- small shared drawing helpers (also used by plots_ga_params.py) ----------------
def ga_colors(theme: str) -> tuple[str, str]:
    """(base GA color, second GA step) for the theme."""
    return style.color("genetic", theme), GA_SECOND_STEP[theme]


def add_header(fig, title: str, subtitle: str, *, subtitle_lines: int = 1, legend_handles=None,
               left: float | None = None) -> None:
    """Title, subtitle and (optionally) a one-row legend at the top left, above every panel.

    Call after fig.subplots_adjust(top=top_margin(...)) with the same subtitle_lines and
    legend flag; `left` defaults to the panels' left edge. All text is in text ink.
    """
    x = fig.subplotpars.left if left is None else left
    height_pt = fig.get_size_inches()[1] * 72
    title_size = plt.rcParams["axes.titlesize"]
    sub_size = plt.rcParams["font.size"] * 0.85
    y = 0.995
    fig.text(x, y, title, ha="left", va="top", fontsize=title_size, fontweight="semibold",
             color=style.ink("primary"))
    y -= title_size * 1.45 / height_pt
    fig.text(x, y, subtitle, ha="left", va="top", fontsize=sub_size, color=style.ink("secondary"),
             linespacing=1.3)
    y -= sub_size * 1.3 * subtitle_lines / height_pt
    if legend_handles:
        fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(x, y - 4 / height_pt),
                   ncol=len(legend_handles), frameon=False, handlelength=2.6, borderaxespad=0,
                   borderpad=0, columnspacing=1.6, labelcolor=style.ink("secondary"))


def top_margin(fig, subtitle_lines: int = 1, legend: bool = False, extra_pt: float = 0) -> float:
    """subplots_adjust(top=...) that leaves room for add_header() (plus extra_pt points)."""
    title_size = plt.rcParams["axes.titlesize"]
    sub_size = plt.rcParams["font.size"] * 0.85
    needed_pt = title_size * 1.45 + sub_size * 1.3 * subtitle_lines + 16 + extra_pt
    if legend:
        needed_pt += plt.rcParams["legend.fontsize"] * 1.9
    return 1 - needed_pt / 72 / fig.get_size_inches()[1]


def note(ax, text: str, x: float = 0.0, y: float | None = None, **kwargs) -> None:
    """A small secondary-ink note. y=None puts it under the x-axis label (offset in points,
    so it clears the label at every figure size); otherwise y is in axes coordinates."""
    style_kwargs = dict(ha=kwargs.pop("ha", "left"), va=kwargs.pop("va", "top"),
                        color=style.ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.8)
    if y is None:
        size = plt.rcParams["font.size"]
        below_pt = 17 + 2.5 * size  # tick marks + tick labels + axis label + a gap
        ax.annotate(text, (x, 0), xycoords="axes fraction", xytext=(0, -below_pt),
                    textcoords="offset points", **style_kwargs, **kwargs)
    else:
        ax.text(x, y, text, transform=ax.transAxes, **style_kwargs, **kwargs)


def percent_axis(ax, axis: str = "y") -> None:
    """Tick labels like 5% or 2.5% (never rounded to a different number)."""
    formatter = FuncFormatter(lambda value, _: f"{value:g}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def log_length_axis(ax, ticks) -> None:
    """x = playlist length on a log scale, with plain-number ticks."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def tall_figure_height(repo_factor: float, slide_factor: float) -> float:
    """Height for a stacked multi-panel figure: shorter at slide size, so the figure is not
    shrunk (and its text with it) to fit a 16:9 slide."""
    height = plt.rcParams["figure.figsize"][1]
    return height * (slide_factor if plt.rcParams["font.size"] >= 15 else repo_factor)


def _line(ax, xs, ys, color, marker="o", **kwargs):
    return ax.plot(xs, ys, color=color, marker=marker, markerfacecolor=color,
                   markeredgecolor=style.ink("surface"), **kwargs)[0]


# --- the numbers ----------------------------------------------------------------------
@lru_cache(maxsize=1)
def _data():
    runs = scaling_runs()
    optimum = optimum_costs(runs)
    best_known = best_known_costs()
    return runs, optimum, best_known


def _reference(instance: str, optimum: dict, best_known: dict) -> float:
    """The optimum where an exact method finished, else the best cost known."""
    return optimum.get(instance, best_known[instance])


def _stopped_by(run: dict) -> str:
    return json.loads(run["stats"])["stopped_by"]


def _percentile(values, fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)  # linear interpolation between ranks
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@lru_cache(maxsize=1)
def quality_table() -> list[dict]:
    """One row per playlist length with every quality number the graphs use."""
    runs, optimum, best_known = _data()
    table = []
    for n in sorted({run["n"] for run in runs if run["algorithm"] == "genetic"}):
        ga = [run for run in runs if run["algorithm"] == "genetic" and run["n"] == n]
        greedy = {run["instance"]: run for run in runs if run["algorithm"] == "greedy" and run["n"] == n}
        shuffle = [run for run in runs if run["algorithm"] == "shuffle" and run["n"] == n]
        instances = sorted({run["instance"] for run in ga})
        ref = {instance: _reference(instance, optimum, best_known) for instance in instances}
        exact = all(instance in optimum for instance in instances)

        gaps = [gap_percent(run["cost"], ref[run["instance"]]) for run in ga]
        mean_gap, sd_gap = mean_sd(gaps)
        per_instance = {i: [run["cost"] for run in ga if run["instance"] == i] for i in instances}
        best_of_10 = [gap_percent(min(costs), ref[i]) for i, costs in per_instance.items()]
        greedy_gaps = [gap_percent(greedy[i]["cost"], ref[i]) for i in instances]
        table.append({
            "n": n,
            "reference": "optimum" if exact else "best known",
            "instances": len(instances),
            "ga_runs": len(ga),
            "ga_mean_gap": mean_gap,
            "ga_sd_gap": sd_gap,
            "ga_p10_gap": _percentile(gaps, 0.10),
            "ga_p90_gap": _percentile(gaps, 0.90),
            "ga_hit_pct": 100 * sum(is_hit(run["cost"], ref[run["instance"]]) for run in ga) / len(ga),
            "ga_best_of_10_mean_gap": statistics.fmean(best_of_10),
            "ga_best_of_10_hit_instances": sum(is_hit(min(c), ref[i]) for i, c in per_instance.items()),
            "ga_median_time_s": median(run["time_s"] for run in ga),
            "ga_mean_generations": statistics.fmean(run["generations"] for run in ga),
            "ga_cap_pct": 100 * sum(_stopped_by(run) == "max_generations" for run in ga) / len(ga),
            "greedy_mean_gap": statistics.fmean(greedy_gaps),
            "greedy_median_time_s": median(run["time_s"] for run in greedy.values()),
            "greedy_hit_instances": sum(is_hit(greedy[i]["cost"], ref[i]) for i in instances),
            # strictly better, not a floating-point tie (both at the optimum)
            "greedy_beats_ga_mean_instances": sum(
                not is_hit(statistics.fmean(per_instance[i]), greedy[i]["cost"]) for i in instances),
            "shuffle_mean_gap": statistics.fmean(gap_percent(run["cost"], ref[run["instance"]])
                                                 for run in shuffle),
        })
    return table


def _best_known_sources(n: int) -> dict:
    """For lengths without an optimum: which method found each instance's best known cost."""
    from analysis import ga_parameter_runs  # only needed here

    runs, _, best_known = _data()
    rq3 = ga_parameter_runs()
    counts: dict[str, int] = {}
    for instance in sorted({run["instance"] for run in runs if run["n"] == n}):
        target = best_known[instance]
        found = {run["algorithm"] for run in runs if run["instance"] == instance and is_hit(run["cost"], target)}
        if any(run["instance"] == instance and is_hit(run["cost"], target) for run in rq3):
            found.add("genetic (RQ3 runs)")
        for source in sorted(found):  # sorted, so summary.json is identical on every run
            counts[source] = counts.get(source, 0) + 1
    return counts


def _convergence_runs() -> dict:
    data = json.loads((RAW_DIR / "ga_convergence.json").read_text(encoding="utf-8"))
    return data["runs"]


def convergence_examples() -> list[dict]:
    """The one-run histories at CONVERGENCE_LENGTHS, as % above the reference cost."""
    runs, optimum, best_known = _data()
    histories = _convergence_runs()
    examples = []
    for n in CONVERGENCE_LENGTHS:
        instance = f"n{n:03d}_1"
        entry = histories[instance]
        ref = _reference(instance, optimum, best_known)
        gaps = [gap_percent(cost, ref) for cost in entry["history"]]
        final = entry["history"][-1]
        first_best = next(g for g, cost in enumerate(entry["history"]) if cost <= final * (1 + 1e-9))
        generations = len(entry["history"]) - 1
        same_instance = [gap_percent(run["cost"], ref) for run in runs
                         if run["algorithm"] == "genetic" and run["instance"] == instance]
        examples.append({
            "n": n, "instance": instance, "replicate": entry["replicate"],
            "reference": "optimum" if instance in optimum else "best known",
            "gaps": gaps, "start_gap": gaps[0], "final_gap": gaps[-1],
            "best_found_generation": first_best, "generations": generations,
            "stopped_by": "max_generations" if generations >= 3000 else "patience",
            "instance_mean_gap_10_runs": statistics.fmean(same_instance),
        })
    return examples


def key_numbers() -> dict:
    """The quality numbers quoted in the docs, README and slides (JSON-serializable)."""
    table = quality_table()
    exact = [row for row in table if row["reference"] == "optimum"]
    beyond = [row for row in table if row["reference"] == "best known"]
    r = lambda value, digits=2: round(value, digits)  # noqa: E731
    per_length = [{
        "n": row["n"], "reference": row["reference"],
        "ga_mean_gap_pct": r(row["ga_mean_gap"]), "ga_sd_gap_pct": r(row["ga_sd_gap"]),
        "ga_hit_pct": r(row["ga_hit_pct"], 1),
        "ga_best_of_10_mean_gap_pct": r(row["ga_best_of_10_mean_gap"]),
        "ga_best_of_10_hit_instances": row["ga_best_of_10_hit_instances"],
        "ga_median_time_s": r(row["ga_median_time_s"], 3),
        "ga_mean_generations": r(row["ga_mean_generations"], 0),
        "ga_cap_pct": r(row["ga_cap_pct"], 1),
        "greedy_mean_gap_pct": r(row["greedy_mean_gap"]),
        "greedy_median_time_s": r(row["greedy_median_time_s"], 4),
        "greedy_hit_instances": row["greedy_hit_instances"],
        "greedy_beats_ga_mean_instances": row["greedy_beats_ga_mean_instances"],
        "shuffle_mean_gap_pct": r(row["shuffle_mean_gap"], 1),
    } for row in table]
    shuffle_exact = [row["shuffle_mean_gap"] for row in exact]
    greedy_wins = sum(row["greedy_beats_ga_mean_instances"] for row in table)
    instances = sum(row["instances"] for row in table)
    exact_runs = sum(row["ga_runs"] for row in exact)
    exact_hits = sum(round(row["ga_hit_pct"] * row["ga_runs"] / 100) for row in exact)
    return {
        "definitions": {
            "gap_pct": "100 * (cost - reference) / reference",
            "reference": "the optimum (brute force / Held-Karp) for n <= "
                         f"{max(row['n'] for row in exact)}, else the best cost known from any run "
                         "of any experiment",
            "hit": "cost equals the reference within a relative 1e-9",
            "ga_runs_per_length": "5 instances x 10 seeds",
        },
        "per_length": per_length,
        "exact_range": {
            "max_n_with_optimum": max(row["n"] for row in exact),
            "ga_runs_reaching_optimum": f"{exact_hits} of {exact_runs}",
            "first_n_where_a_ga_run_misses": min(row["n"] for row in exact if row["ga_hit_pct"] < 100),
            "ga_mean_gap_max_pct": r(max(row["ga_mean_gap"] for row in exact)),
            "instances_where_best_of_10_misses_optimum": [
                row["n"] for row in exact if row["ga_best_of_10_hit_instances"] < row["instances"]],
        },
        "vs_best_known": {str(row["n"]): {
            "ga_mean_gap_pct": r(row["ga_mean_gap"]), "ga_sd_gap_pct": r(row["ga_sd_gap"]),
            "ga_best_of_10_mean_gap_pct": r(row["ga_best_of_10_mean_gap"]),
            "greedy_mean_gap_pct": r(row["greedy_mean_gap"]),
            "ga_cap_pct": r(row["ga_cap_pct"], 1),
            "ga_median_time_s": r(row["ga_median_time_s"], 3),
            "best_known_found_by": _best_known_sources(row["n"]),
        } for row in beyond},
        "greedy": {
            "beats_ga_mean_instances": f"{greedy_wins} of {instances}",
            "lengths_where_greedy_mean_gap_below_ga_mean_gap": [
                row["n"] for row in table if row["greedy_mean_gap"] < row["ga_mean_gap"] - 0.005],
        },
        "shuffle": {
            "mean_gap_pct_range_n_le_23": [r(min(shuffle_exact), 1), r(max(shuffle_exact), 1)],
            "median_of_length_means_n_le_23_pct": r(statistics.median(shuffle_exact), 1),
            "mean_gap_pct_n100": r(table[-1]["shuffle_mean_gap"], 1),
        },
        "convergence_examples": [{key: (r(value) if isinstance(value, float) else value)
                                  for key, value in example.items() if key != "gaps"}
                                 for example in convergence_examples()],
    }


# --- the graphs -----------------------------------------------------------------------
def _end_dot(ax, x, y, color, marker="o"):
    """The end-of-line dot (with its surface ring) on a line drawn without markers."""
    ax.plot([x], [y], linestyle="none", marker=marker, color=color, markerfacecolor=color,
            markeredgecolor=style.ink("surface"))


def graph_gap_vs_n(theme: str, out_dir) -> Path:
    exact = [row for row in quality_table() if row["reference"] == "optimum"]
    ns = [row["n"] for row in exact]
    ga, _ = ga_colors(theme)
    fig, ax = plt.subplots()
    fig.subplots_adjust(top=top_margin(fig, 2, legend=True), bottom=0.2, right=0.85)
    band = ax.fill_between(ns, [row["ga_p10_gap"] for row in exact], [row["ga_p90_gap"] for row in exact],
                           color=ga, alpha=0.12 if theme == "light" else 0.28, linewidth=0,
                           label="GA, middle 80% of runs")
    greedy = _line(ax, ns, [row["greedy_mean_gap"] for row in exact], style.color("greedy", theme),
                   marker="s", label=style.LABELS["greedy"])
    mean = _line(ax, ns, [row["ga_mean_gap"] for row in exact], ga, label="Genetic algorithm, mean")
    style.label_end(ax, ns[-1], exact[-1]["ga_mean_gap"], "GA mean")
    style.label_end(ax, ns[-1], exact[-1]["greedy_mean_gap"], "Greedy")
    ax.set_xlim(ns[0] - 0.5, ns[-1] + 0.5)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(FixedLocator([4, 8, 12, 16, 20, 23]))
    percent_axis(ax)
    ax.set_xlabel("Playlist length n (songs)")
    ax.set_ylabel("Above the optimal cost")
    shuffle = [row["shuffle_mean_gap"] for row in exact]
    note(ax, f"Random shuffle (not shown, off the scale): {min(shuffle):.0f}% to {max(shuffle):.0f}% "
             f"above the optimum (mean per length).")
    add_header(fig, "How far the GA lands from the optimal playlist (n ≤ 23)",
               "Mean % above the optimum (Held-Karp / brute force). GA: 50 runs per length "
               "(5 playlists × 10 seeds);\nband = middle 80% of those runs. Greedy: mean of the "
               "same 5 playlists.", subtitle_lines=2, legend_handles=[mean, band, greedy])
    return style.save(fig, "ga_gap_vs_n", out_dir)


def graph_success_vs_n(theme: str, out_dir) -> Path:
    exact = [row for row in quality_table() if row["reference"] == "optimum"]
    ns = [row["n"] for row in exact]
    ga, _ = ga_colors(theme)
    fig, ax = plt.subplots()
    fig.subplots_adjust(top=top_margin(fig, 2, legend=True), bottom=0.2, right=0.83)
    greedy_pct = [100 * row["greedy_hit_instances"] / row["instances"] for row in exact]
    greedy = _line(ax, ns, greedy_pct, style.color("greedy", theme), marker="s",
                   label="Greedy (% of the 5 playlists)")
    single = _line(ax, ns, [row["ga_hit_pct"] for row in exact], ga,
                   label="Genetic algorithm, single run (% of 50 runs)")
    style.label_end(ax, ns[-1], exact[-1]["ga_hit_pct"], "GA single run")
    style.label_end(ax, ns[-1], greedy_pct[-1], "Greedy")
    ax.set_xlim(ns[0] - 0.5, ns[-1] + 0.5)
    ax.set_ylim(-4, 104)
    ax.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.xaxis.set_major_locator(FixedLocator([4, 8, 12, 16, 20, 23]))
    percent_axis(ax)
    ax.set_xlabel("Playlist length n (songs)")
    ax.set_ylabel("Reached the optimal cost")
    misses = [(row["n"], row["instances"] - row["ga_best_of_10_hit_instances"]) for row in exact
              if row["ga_best_of_10_hit_instances"] < row["instances"]]
    missed = ", ".join(f"{count} at n = {n}" for n, count in misses) or "none"
    note(ax, f"Best of the 10 GA runs per playlist: reached the optimum on all 100 playlists except "
             f"{missed}.")
    add_header(fig, "How often the GA finds the optimal playlist (n ≤ 23)",
               "Share reaching the exact optimum (within 1e-9). GA: of 50 runs per length "
               "(5 playlists × 10 seeds).\nGreedy is deterministic: of the 5 playlists per length.",
               subtitle_lines=2, legend_handles=[single, greedy])
    return style.save(fig, "ga_success_vs_n", out_dir)


def graph_quality_all_n(theme: str, out_dir) -> Path:
    table = quality_table()
    ns = [row["n"] for row in table]
    last_exact = max(row["n"] for row in table if row["reference"] == "optimum")
    ga, ga_step = ga_colors(theme)
    width, height = plt.rcParams["figure.figsize"]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(width, tall_figure_height(1.3, 1.12)),
                                      gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.3})
    fig.subplots_adjust(top=top_margin(fig, 2, legend=True), right=0.83, bottom=0.1)
    # Lines without per-point markers (the lengths are dense on the log axis), an end-dot each.
    series = [
        (top, "ga_mean_gap", ga, "o", "GA, mean of 10 runs", "GA mean"),
        (top, "ga_best_of_10_mean_gap", ga_step, "D", "GA, best of 10 runs", "GA best of 10"),
        (top, "greedy_mean_gap", style.color("greedy", theme), "s", "Greedy (best next song)", "Greedy"),
        (bottom, "shuffle_mean_gap", style.color("shuffle", theme), "v", style.LABELS["shuffle"], "Shuffle"),
    ]
    handles = []
    for ax, key, color, marker, label, end_label in series:
        values = [row[key] for row in table]
        line = ax.plot(ns, values, color=color, label=label)[0]
        _end_dot(ax, ns[-1], values[-1], color, marker)
        style.label_end(ax, ns[-1], values[-1], end_label)
        if ax is top:
            handles.append(line)
    for ax in (top, bottom):
        ax.set_ylim(0, None)
        percent_axis(ax)
        ax.axvline(last_exact + 0.5, color=style.ink("muted"), linewidth=1.2, linestyle=(0, (4, 3)))
    top.set_ylim(0, max(max(row["ga_mean_gap"], row["greedy_mean_gap"]) for row in table) * 1.25)
    top.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    bottom.yaxis.set_major_locator(MultipleLocator(200 if plt.rcParams["font.size"] >= 15 else 100))
    log_length_axis(bottom, [4, 6, 10, 15, 23, 30, 40, 60, 100])
    bottom.set_xlim(3.7, 108)
    top.set_ylabel("Above the reference cost")
    bottom.set_ylabel("Above reference")
    bottom.set_xlabel("Playlist length n (songs, log scale)")
    bottom.text(0.0, 1.05, "Random shuffle, on its own scale (mean of 50 runs per length)",
                transform=bottom.transAxes, ha="left", va="bottom", color=style.ink("secondary"),
                fontsize=plt.rcParams["font.size"] * 0.85)
    # Say on the chart which reference applies on each side of the dashed line.
    for text, align in ((f"vs the proven optimum  ", "right"), ("  vs the best cost known", "left")):
        top.annotate(text, (last_exact + 0.5, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -4),
                     textcoords="offset points", ha=align, va="top", color=style.ink("secondary"),
                     fontsize=plt.rcParams["font.size"] * 0.8)
    add_header(fig, "Quality at every length: GA, greedy and random shuffle",
               f"Mean % above the reference cost (5 playlists per length; GA: 10 seeds each). For "
               f"n ≥ {last_exact + 1} the reference is the lowest\ncost any run found: up to n = 60 "
               f"mostly a GA run, so 'GA best of 10' is 0% there by construction; at n = 100 mostly greedy.",
               subtitle_lines=2, legend_handles=handles)
    return style.save(fig, "quality_all_n", out_dir)


def graph_convergence(theme: str, out_dir) -> Path:
    examples = convergence_examples()
    ga, _ = ga_colors(theme)
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(1, len(examples), sharey=True, figsize=(width * 1.15, height))
    fig.subplots_adjust(top=top_margin(fig, 2, extra_pt=plt.rcParams["font.size"] * 0.8), bottom=0.17,
                        wspace=0.12, left=0.08, right=0.98)
    for ax, example in zip(axes, examples):
        ax.plot(range(len(example["gaps"])), example["gaps"], color=ga)
        end = example["generations"]
        _end_dot(ax, end, example["final_gap"], ga)
        ax.axvline(3000, color=style.ink("muted"), linewidth=1.2, linestyle=(0, (4, 3)))
        ax.set_xlim(-60, 3150)
        ax.xaxis.set_major_locator(FixedLocator([0, 1000, 2000, 3000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.set_title(f"n = {example['n']}", loc="left", fontsize=plt.rcParams["font.size"],
                     fontweight="semibold", pad=6)
        reference = "optimum" if example["reference"] == "optimum" else "best known"
        stop = ("stopped: generation limit" if example["stopped_by"] == "max_generations"
                else f"stopped by patience: {end:,}")
        note(ax, f"ends {example['final_gap']:.1f}% above {reference}\n"
                 f"best found: generation {example['best_found_generation']:,}\n{stop}",
             x=0.9, y=0.72, ha="right", va="center", linespacing=1.35)
        ax.set_xlabel("Generation")
    axes[0].set_ylim(0, None)
    percent_axis(axes[0])
    axes[0].set_ylabel("Best cost, above the reference")
    axes[0].annotate("generation limit", (3000, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(-5, -4), textcoords="offset points", ha="right", va="top",
                     color=style.ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.8)
    typical = ", ".join(f"n = {ex['n']}: {ex['instance_mean_gap_10_runs']:.1f}%" for ex in examples)
    add_header(fig, "The GA improves fast, then stalls or runs out of generations",
               "Best cost in the population per generation, one run per length (playlist nNNN_1, first "
               "seed), % above the optimum (n = 20) or best known.\nMean of the 10 seeds on the same "
               f"playlists: {typical}. The n = 50 run shown is an unlucky one.", subtitle_lines=2)
    return style.save(fig, "ga_convergence", out_dir)


def make_graphs(theme: str = "light", size: str = "repo", out_dir=GRAPHS_DIR) -> list[Path]:
    """Draw every quality graph in the given theme and size; returns the PNG paths."""
    style.apply(theme, size)
    return [graph(theme, out_dir) for graph in
            (graph_gap_vs_n, graph_success_vs_n, graph_quality_all_n, graph_convergence)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GA solution-quality graphs (RQ2).")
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
