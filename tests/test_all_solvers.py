"""Every implemented solver on every small instance (n <= 9): valid output, consistent costs.

For each solver and each instance:
  * the result passes check_result (every song exactly once, cost recomputed);
  * an exact solver (brute force, Held-Karp) matches brute force's optimal cost;
  * any other solver costs at least the optimum. No valid order can be cheaper than
    the true optimum, so a solver "beating" brute force would mean brute force is wrong.

Solvers whose module does not exist yet are skipped, so this file can be committed
before every algorithm is written.
"""

import functools

import pytest

from src.brute_force.brute_force import brute_force
from src.common.instances import EXAMPLE_PATH, INSTANCES_DIR, load_instance, read_instance
from src.common.validate import check_result
from src.solve import SOLVERS, load_solver

MAX_N = 9
SMALL_INSTANCES = [EXAMPLE_PATH] + [
    path for path in sorted(INSTANCES_DIR.glob("*.json")) if read_instance(path)["n"] <= MAX_N
]
EXACT_SOLVERS = ("brute-force", "held-karp")


@functools.lru_cache(maxsize=None)
def optimum(path):
    """Brute force's optimal cost for an instance, computed once per file."""
    _, cost, _ = load_instance(path)
    return brute_force(cost).cost


def run_solver(name, cost):
    """Run one solver with fixed seeds; skip the test if it is not written yet."""
    try:
        solver, takes_seed = load_solver(name)
    except NotImplementedError:
        pytest.skip(f"{name} is not implemented yet")
    if name == "genetic":
        # Only validity is tested here, so a small generation budget keeps the suite fast.
        return solver(cost, seed=0, max_generations=200)
    return solver(cost, seed=0) if takes_seed else solver(cost)


def test_the_small_set_is_what_we_expect():
    assert len(SMALL_INSTANCES) == 1 + 6 * 5  # example4 plus n = 4..9, five each


@pytest.mark.parametrize("path", SMALL_INSTANCES, ids=lambda p: p.stem)
@pytest.mark.parametrize("name", list(SOLVERS))
def test_solver_output_is_valid_and_consistent(name, path):
    _, cost, _ = load_instance(path)
    result = run_solver(name, cost)
    check_result(result, cost)
    best = optimum(path)
    if name in EXACT_SOLVERS:
        assert result.cost == pytest.approx(best, rel=1e-9, abs=1e-6)
    else:
        # A tiny tolerance: the same playlist summed in reverse can differ in the last digit.
        assert result.cost >= best - 1e-6

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
