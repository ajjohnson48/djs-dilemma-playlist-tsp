"""Draw every graph and collect the key numbers in one place (`make plots`).

    python3 experiments/make_plots.py                  # light graphs -> results/graphs/
    python3 experiments/make_plots.py --slides DIR     # also the dark, large-text set -> DIR

It reads only the committed results in results/raw_data/, so nothing is re-measured.
Three plotting modules each draw one group of graphs and report their key numbers:

    experiments/plots_scaling.py     run time, operations, memory, practical limits (RQ1)
    experiments/plots_quality.py     cost, gap from the optimum, success rate (RQ1, RQ2)
    experiments/plots_ga_params.py   population size and mutation rate sweeps (RQ3)

Each exposes  make_graphs(theme="light", size="repo", out_dir=GRAPHS_DIR) -> list[Path]
and  key_numbers() -> dict.  This script calls them and writes results/summary.json:

    {
      "generated_from": ["results/raw_data/ga_convergence.json", ...],
      "scaling": {...},          from plots_scaling.key_numbers()
      "quality": {...},          from plots_quality.key_numbers()
      "ga_parameters": {...},    from plots_ga_params.key_numbers()
      "errors": {...}            only present if something failed
    }

If a module is missing or one of its calls raises, the error is printed and recorded
under "errors", that section is left out, and the other modules still run; the script
then exits with status 1 so `make` shows the failure. The summary has no timestamp, so
running this again on the same data rewrites an identical file.
"""

import argparse
import importlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

# Make both `import experiments.x` and `import x` work inside the plotting modules,
# whichever style they use, when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for folder in (REPO_ROOT, EXPERIMENTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402

RAW_DIR = REPO_ROOT / "results" / "raw_data"
GRAPHS_DIR = REPO_ROOT / "results" / "graphs"
SUMMARY_PATH = REPO_ROOT / "results" / "summary.json"

# (section name in summary.json, module in experiments/)
PLOT_MODULES = (
    ("scaling", "plots_scaling"),
    ("quality", "plots_quality"),
    ("ga_parameters", "plots_ga_params"),
)


def relative(path) -> str:
    """A path relative to the repository root when possible, for printing and JSON."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def to_json(value):
    """Turn NumPy numbers/arrays, paths, tuples and sets into plain JSON values.

    Non-finite floats (NaN, infinity) become null, so the file is strict JSON.
    """
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [to_json(item) for item in sorted(value, key=str)]
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, np.generic):  # np.float64, np.int64, np.bool_, ...
        return to_json(value.item())
    if isinstance(value, Path):
        return relative(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def short_error(error: BaseException) -> str:
    """One line describing an exception, with the file and line it came from."""
    frames = traceback.extract_tb(error.__traceback__)
    where = f" ({relative(frames[-1].filename)}:{frames[-1].lineno})" if frames else ""
    return f"{type(error).__name__}: {error}{where}"


def raw_data_files() -> list[str]:
    """The raw result files the graphs are drawn from, as sorted repo-relative paths."""
    if not RAW_DIR.is_dir():
        return []
    return sorted(relative(p) for p in RAW_DIR.iterdir() if p.suffix in (".csv", ".json"))


def run_module(section, module_name, slides_dir, summary, errors) -> list[Path]:
    """Draw one module's graphs (light set, and the slide set if asked) and get its numbers."""
    if not (EXPERIMENTS_DIR / f"{module_name}.py").exists():
        errors[section] = f"experiments/{module_name}.py does not exist yet"
        print(f"  {module_name}: MISSING (experiments/{module_name}.py does not exist yet)")
        return []
    try:
        module = importlib.import_module(module_name)
    except Exception as error:  # e.g. a syntax error or a failing import inside it
        errors[section] = f"import {module_name}: {short_error(error)}"
        print(f"  {module_name}: FAILED to import: {short_error(error)}")
        return []

    graphs: list[Path] = []
    calls = [("light/repo", dict(theme="light", size="repo", out_dir=GRAPHS_DIR))]
    if slides_dir is not None:
        calls.append(("dark/slide", dict(theme="dark", size="slide", out_dir=slides_dir)))
    for label, arguments in calls:
        try:
            made = [Path(p) for p in module.make_graphs(**arguments)]
        except Exception as error:
            errors[f"{section}.make_graphs({label})"] = short_error(error)
            print(f"  {module_name}.make_graphs ({label}): FAILED: {short_error(error)}")
            continue
        graphs.extend(made)
        print(f"  {module_name} ({label}): {len(made)} graph(s)")
        for path in made:
            print(f"      {relative(path)}")

    try:
        summary[section] = to_json(module.key_numbers())
    except Exception as error:
        errors[f"{section}.key_numbers"] = short_error(error)
        print(f"  {module_name}.key_numbers: FAILED: {short_error(error)}")
    return graphs


def write_summary(summary: dict, path: Path = SUMMARY_PATH) -> None:
    """Write the summary as pretty JSON, replacing the old file only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Draw all graphs and write results/summary.json.")
    parser.add_argument("--slides", type=Path, metavar="DIR",
                        help="also draw the dark, large-text slide versions into DIR")
    args = parser.parse_args(argv)
    slides_dir = args.slides.resolve() if args.slides else None

    summary: dict = {"generated_from": raw_data_files()}
    errors: dict[str, str] = {}
    all_graphs: list[Path] = []
    for section, module_name in PLOT_MODULES:
        print(f"{section}:")
        all_graphs += run_module(section, module_name, slides_dir, summary, errors)

    if errors:
        summary["errors"] = errors
    write_summary(summary)

    print(f"\n{len(all_graphs)} graph(s) written; key numbers in {relative(SUMMARY_PATH)}.", flush=True)
    if errors:
        print(f"{len(errors)} problem(s), see above and \"errors\" in the summary:", file=sys.stderr)
        for where, message in errors.items():
            print(f"  {where}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
