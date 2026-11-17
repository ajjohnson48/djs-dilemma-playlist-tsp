"""Shared look for every graph in the project, so all figures read as one set.

Every plotting script calls `apply(theme, size)` first, takes its colors from
`color(algorithm, theme)` and saves through `save(...)`.

* Each algorithm keeps the same color in every graph (color follows the
  algorithm, never its rank), so the audience learns it once.
* Colors come from a palette checked for color-blind separation; the lighter two
  (genetic, greedy) are below 3:1 contrast on the light background, so lines are
  always direct-labeled at their ends in addition to the legend.
* Gridlines are solid hairlines. Dashed lines are reserved for projections and
  thresholds (e.g. the 60-second limit), so "dashed" always means "not measured".
* theme "light" is used for results/graphs/ (README, GitHub); "dark" matches the
  slide deck. size "repo" is a normal figure; "slide" uses large text that reads
  from the back of a classroom.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files only; no display needed
import matplotlib.pyplot as plt

# Fixed order = the order algorithms appear in legends and tables.
ALGORITHMS = ["brute-force", "held-karp", "genetic", "greedy", "shuffle"]

LABELS = {
    "brute-force": "Brute force",
    "held-karp": "Held-Karp DP",
    "genetic": "Genetic algorithm",
    "greedy": "Greedy (best next song)",
    "shuffle": "Random shuffle",
}

_SERIES = {
    "light": {
        "brute-force": "#2a78d6",  # blue
        "held-karp": "#eb6834",  # orange
        "genetic": "#1baf7a",  # aqua
        "greedy": "#eda100",  # yellow
        "shuffle": "#898781",  # muted gray: a reference baseline, not a contender
    },
    "dark": {
        "brute-force": "#3987e5",
        "held-karp": "#d95926",
        "genetic": "#199e70",
        "greedy": "#c98500",
        "shuffle": "#6f6d68",  # darker than the light theme's gray: #898781 sat too close to greedy
    },
}

INK = {
    "light": {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e",
              "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"},
    "dark": {"surface": "#1a1a19", "primary": "#ffffff", "secondary": "#c3c2b7",
             "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835"},
}

# Single-hue ramp (blue, light -> dark) for magnitude, e.g. heatmaps.
SEQUENTIAL_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                   "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

_SIZES = {
    # figure inches, base font, title font, line width, marker size
    "repo": dict(figsize=(8.0, 5.0), font=11, title=13, line=2.0, marker=6),
    "slide": dict(figsize=(11.0, 6.2), font=17, title=20, line=3.0, marker=9),
}

_state = {"theme": "light", "size": "repo"}


def apply(theme: str = "light", size: str = "repo") -> None:
    """Set matplotlib defaults for the chosen theme and size."""
    ink, s = INK[theme], _SIZES[size]
    _state.update(theme=theme, size=size)
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.figsize": s["figsize"],
        "figure.facecolor": ink["surface"],
        "savefig.facecolor": ink["surface"],
        "axes.facecolor": ink["surface"],
        # Arial (or its metric twin Liberation Sans) matches the slides; DejaVu Sans ships with matplotlib.
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": s["font"],
        "axes.titlesize": s["title"],
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": s["font"],
        "axes.labelcolor": ink["secondary"],
        "axes.edgecolor": ink["axis"],
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": ink["grid"],
        "grid.linewidth": 1.0,
        "grid.linestyle": "-",
        "xtick.color": ink["muted"],
        "ytick.color": ink["muted"],
        "xtick.labelcolor": ink["secondary"],
        "ytick.labelcolor": ink["secondary"],
        "text.color": ink["primary"],
        "legend.frameon": False,
        "legend.fontsize": s["font"] * 0.9,
        "lines.linewidth": s["line"],
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": s["marker"],
        "lines.markeredgewidth": 1.0,   # thin ring: a thick one cuts lines into apparent dashes
        "lines.markeredgecolor": ink["surface"],  # surface ring around markers
    })


def color(algorithm: str, theme: str | None = None) -> str:
    return _SERIES[theme or _state["theme"]][algorithm]


def ink(role: str, theme: str | None = None) -> str:
    """Text/chrome colors: surface, primary, secondary, muted, grid, axis."""
    return INK[theme or _state["theme"]][role]


def label_end(ax, x: float, y: float, text: str, dx: int = 8, dy: int = 0) -> None:
    """Direct label at a line's end, in text ink (never the series color)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                va="center", ha="left", color=ink("secondary"),
                fontsize=plt.rcParams["font.size"] * 0.9)


def subtitle(ax, text: str) -> None:
    """Smaller line under the title, e.g. 'median of 5 playlists per length'."""
    ax.text(0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom",
            color=ink("secondary"), fontsize=plt.rcParams["font.size"] * 0.85)


def save(fig, name: str, out_dir: str | Path = "results/graphs") -> Path:
    """Save as PNG (200 dpi) and return the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
