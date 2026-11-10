"""Brute force: optimal on the proposal's example, exhaustive (n!/2 orders), right on random inputs."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import solve
from src.brute_force.brute_force import brute_force, distinct_orders
from src.common.cost import path_cost
from src.common.instances import load_instance
from src.common.validate import check_result

TESTS = Path(__file__).resolve().parent
EXAMPLE = TESTS / "test_inputs" / "example4.json"
EXPECTED = json.loads((TESTS / "expected_outputs" / "example4.json").read_text(encoding="utf-8"))


def random_symmetric(n, seed):
    """A random symmetric n x n matrix with zero diagonal and entries in [0, 100)."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.uniform(0, 100, size=(n, n)), k=1)
    return upper + upper.T


def independent_optimum(cost):
    """Cheapest order found a different way: all n! orders (reverses included), summed by NumPy."""
    n = len(cost)
    return min(
        cost[list(order[:-1]), list(order[1:])].sum() for order in itertools.permutations(range(n))
    )


# --- the proposal's example ----------------------------------------------------------
def test_example_finds_c_a_b_d():
    _, cost, _ = load_instance(EXAMPLE)
    result = brute_force(cost)
    best = EXPECTED["best"]
    assert result.order in (best["order"], best["order"][::-1])  # C->A->B->D or D->B->A->C
    assert result.cost == pytest.approx(best["exact_cost_4dp"], abs=1e-4)
    assert result.cost == path_cost(cost, result.order)  # same additions, same order: bit-identical
    assert result.operations == EXPECTED["distinct_orders"] == 12
    assert result.stats == {"orders_checked": 12, "additions": 36, "permutations_generated": 24}
    check_result(result, cost)


def test_cli_prints_the_optimal_playlist(capsys):
    assert solve.main(["--algorithm", "brute-force", "--instance", str(EXAMPLE)]) == 0
    out = capsys.readouterr().out
    assert "Total cost   71.4561" in out and "Operations   12" in out
    positions = [out.index(title) for title in ("Spack Jarrow", "Caribbean Rave", "Tremor", "Louder")]
    assert positions == sorted(positions)


# --- correctness on random matrices --------------------------------------------------
@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
@pytest.mark.parametrize("seed", range(5))
def test_matches_an_independent_check(n, seed):
    cost = random_symmetric(n, seed)
    result = brute_force(cost)
    check_result(result, cost)
    assert result.cost == pytest.approx(independent_optimum(cost), rel=1e-12)


@pytest.mark.parametrize("n", range(2, 9))
def test_checks_exactly_n_factorial_over_2_orders(n):
    result = brute_force(random_symmetric(n, seed=n))
    assert result.operations == distinct_orders(n) == math.factorial(n) // 2
    assert result.stats["orders_checked"] == result.operations
    assert result.stats["additions"] == (n - 1) * math.factorial(n) // 2
    assert result.stats["permutations_generated"] == math.factorial(n)


def test_distinct_orders_matches_the_proposal():
    # Proposal Section 3: 60 for 5 songs, 1.8 million for 10, 6.5e11 for 15, 1.2e18 for 20.
    assert distinct_orders(4) == 12
    assert distinct_orders(5) == 60
    assert distinct_orders(10) == 1_814_400
    assert distinct_orders(15) == 653_837_184_000
    assert distinct_orders(20) == 1_216_451_004_088_320_000
    assert distinct_orders(0) == distinct_orders(1) == 1


# --- edge cases and input handling ---------------------------------------------------
def test_zero_one_and_two_songs():
    empty = brute_force(np.zeros((0, 0)))
    assert (empty.order, empty.cost, empty.operations) == ([], 0.0, 1)
    one = brute_force(np.zeros((1, 1)))
    assert (one.order, one.cost, one.operations) == ([0], 0.0, 1)
    two = brute_force(np.array([[0.0, 7.5], [7.5, 0.0]]))
    assert (two.order, two.cost, two.operations) == ([0, 1], 7.5, 1)


def test_ties_keep_the_first_order_generated():
    # Every order costs the same, so the first one generated (0, 1, 2, 3) is kept.
    result = brute_force(np.ones((4, 4)) - np.eye(4))
    assert result.order == [0, 1, 2, 3] and result.cost == 3.0


def test_accepts_nested_lists_and_leaves_the_input_alone():
    cost = random_symmetric(5, seed=1)
    original = cost.copy()
    assert brute_force(cost.tolist()).cost == brute_force(cost).cost
    assert np.array_equal(cost, original)


def test_rejects_asymmetric_or_non_square_matrices():
    asymmetric = random_symmetric(4, seed=2)
    asymmetric[0, 1] += 5.0
    with pytest.raises(ValueError, match="symmetric"):
        brute_force(asymmetric)
    with pytest.raises(ValueError, match="square"):
        brute_force(np.zeros((3, 4)))

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
