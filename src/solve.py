"""Solve one instance with one algorithm and print the resulting playlist.

Run from the repository root:

    python3 -m src.solve --algorithm brute-force --instance tests/test_inputs/example4.json
    python3 -m src.solve --algorithm genetic --instance tests/test_inputs/instances/n030_1.json --seed 7
    python3 -m src.solve --algorithm held-karp --instance tests/test_inputs/instances/n015_2.json --quiet

Every solver takes the n x n cost matrix and returns a SolveResult. The result is
checked (each song played once, cost recomputed) before anything is printed.
"""

import argparse
import importlib
import sys
import time

from src.common.cost import cost_components
from src.common.instances import load_instance
from src.common.validate import check_result

# Command-line name -> (module, function, does it take a seed?). Each function has the
# signature  f(cost)  or  f(cost, seed=...)  and returns a SolveResult.
SOLVERS = {
    "brute-force": ("src.brute_force.brute_force", "brute_force", False),
    "held-karp": ("src.held_karp.held_karp", "held_karp", False),
    "genetic": ("src.genetic.genetic", "genetic_algorithm", True),
    "greedy": ("src.baselines.greedy", "greedy", False),
    "shuffle": ("src.baselines.shuffle", "random_shuffle", True),
}


def load_solver(algorithm: str):
    """Import a solver only when it is used, so one unfinished module can't break the rest.

    Returns (function, takes_seed). Raises NotImplementedError if the module is missing.
    """
    module_name, function_name, takes_seed = SOLVERS[algorithm]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # Only translate "this solver's own module is missing"; a missing dependency
        # inside the solver (e.g. numpy) should still raise normally.
        if error.name and module_name.startswith(error.name):
            raise NotImplementedError(f"{algorithm} is not implemented yet ({module_name})") from error
        raise
    return getattr(module, function_name), takes_seed


def shorten(text: str, width: int) -> str:
    """Cut text to at most `width` characters, marking the cut with "..."."""
    return text if len(text) <= width else text[: width - 3] + "..."


def print_playlist(songs, cost, order) -> None:
    """Print the songs in playing order, with each transition's cost and its parts."""
    print(f"  {'#':>3}  {'title — artist':<58} {'BPM':>6}  {'key':>3}  {'energy':>6}")
    for position, song_index in enumerate(order):
        song = songs[song_index]
        title = shorten(f"{song.track_name} — {song.track_artist}", 58)
        print(f"  {position + 1:>3}  {title:<58} {song.tempo:6.1f}  "
              f"{song.camelot:>3}  {song.energy:6.3f}")
        if position + 1 < len(order):
            next_index = order[position + 1]
            parts = cost_components(song, songs[next_index])
            print(f"  {'':>3}    -> transition {cost[song_index, next_index]:7.3f}"
                  f"  (tempo {parts.tempo:6.3f} + key {parts.key:6.3f} + energy {parts.energy:6.3f})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.solve",
        description="Order an instance's songs for the smoothest transitions.",
    )
    parser.add_argument("--algorithm", required=True, choices=list(SOLVERS))
    parser.add_argument("--instance", required=True, help="instance JSON file")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (genetic and shuffle only; ignored by the others)")
    parser.add_argument("--quiet", action="store_true", help="print a one-line summary only")
    args = parser.parse_args(argv)

    songs, cost, meta = load_instance(args.instance)
    try:
        solver, takes_seed = load_solver(args.algorithm)
    except NotImplementedError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    start = time.perf_counter()
    result = solver(cost, seed=args.seed) if takes_seed else solver(cost)
    wall_seconds = time.perf_counter() - start

    try:
        check_result(result, cost)
    except ValueError as error:
        print(f"error: {args.algorithm} returned an invalid result: {error}", file=sys.stderr)
        return 1

    order = [int(song_index) for song_index in result.order]
    if args.quiet:
        print(f"{args.algorithm:<12} {meta['name']}  n={len(songs)}  cost={result.cost:.4f}  "
              f"operations={result.operations:,}  time={wall_seconds:.6f} s")
        return 0

    print(f"Instance   {meta['name']} ({len(songs)} songs from \"{meta['playlist_name']}\", "
          f"{meta['playlist_genre']})")
    seed_note = ""
    if takes_seed:
        seed_note = f", seed {args.seed}" if args.seed is not None else ", unseeded (random each run)"
    print(f"Algorithm  {args.algorithm}{seed_note}\n")
    print_playlist(songs, cost, order)
    print(f"\nTotal cost   {result.cost:.4f}  (sum of {len(order) - 1} transitions, "
          f"each 0 = seamless to 100 = jarring)")
    print(f"Operations   {result.operations:,}")
    print(f"Wall time    {wall_seconds:.6f} s")
    if result.stats:
        # Long sequences (e.g. the GA's best-cost history) are summarized by their length.
        shown = [
            f"{name}=<{len(value)} values>" if isinstance(value, (list, tuple)) else f"{name}={value}"
            for name, value in result.stats.items()
        ]
        print("Stats        " + ", ".join(shown))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
