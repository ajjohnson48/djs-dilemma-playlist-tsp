"""The greedy and random-shuffle baselines: valid, as specified, and checked by hand."""

from pathlib import Path

import numpy as np
import pytest

from src.baselines.greedy import greedy, greedy_from
from src.baselines.shuffle import random_shuffle
from src.brute_force.brute_force import brute_force
from src.common.cost import path_cost
from src.common.instances import INSTANCES_DIR, load_instance
from src.common.validate import check_result

EXAMPLE = Path(__file__).resolve().parent / "test_inputs" / "example4.json"
ALL_INSTANCES = sorted(INSTANCES_DIR.glob("*.json"))
SOME_INSTANCES = [INSTANCES_DIR / f"n{n:03d}_{k}.json" for n in (5, 9, 15, 30, 100) for k in (1, 3)]

# A 5-song case worked by hand (see test_hub_trap_by_hand). Song 0 is a "hub": cheap to
# everyone. Greedy grabs the hub early, so a song that is expensive to everything else
# (1 or 2) is left to be played last, after a 8 or 9 transition.
HUB = np.array(
    [
        [0, 4, 3, 1, 2],
        [4, 0, 9, 5, 8],
        [3, 9, 0, 7, 5],
        [1, 5, 7, 0, 6],
        [2, 8, 5, 6, 0],
    ],
    dtype=float,
)


# --- greedy, by hand ------------------------------------------------------------------
@pytest.mark.parametrize(
    "start, order, cost",
    [
        (0, [0, 3, 1, 4, 2], 19.0),  # 0-3 (1), 3-1 (5), 1-4 (8), 4-2 (5)
        (1, [1, 0, 3, 4, 2], 16.0),  # 1-0 (4), 0-3 (1), 3-4 (6), 4-2 (5)
        (2, [2, 0, 3, 1, 4], 17.0),  # 2-0 (3), 0-3 (1), 3-1 (5), 1-4 (8)
        (3, [3, 0, 4, 2, 1], 17.0),  # 3-0 (1), 0-4 (2), 4-2 (5), 2-1 (9)
        (4, [4, 0, 3, 1, 2], 17.0),  # 4-0 (2), 0-3 (1), 3-1 (5), 1-2 (9)
    ],
)
def test_hub_trap_by_hand(start, order, cost):
    found_order, found_cost, examined = greedy_from(HUB.tolist(), start)
    assert (found_order, found_cost, examined) == (order, cost, 4 + 3 + 2 + 1)


def test_greedy_misses_the_optimum_on_the_hub_trap():
    result = greedy(HUB)
    assert result.order == [1, 0, 3, 4, 2] and result.cost == 16.0
    assert result.stats["best_start"] == 1
    # The optimum keeps the hub in the middle: 1-3 (5), 3-0 (1), 0-4 (2), 4-2 (5) = 13.
    assert brute_force(HUB).cost == 13.0 == path_cost(HUB, [1, 3, 0, 4, 2])


def test_greedy_on_the_proposal_example():
    _, cost, _ = load_instance(EXAMPLE)
    rows = cost.tolist()
    per_start = [greedy_from(rows, start) for start in range(4)]
    orders = [order for order, _, _ in per_start]
    totals = [total for _, total, _ in per_start]
    assert orders == [[0, 1, 3, 2], [1, 0, 3, 2], [2, 0, 1, 3], [3, 1, 0, 2]]  # ABDC, BADC, CABD, DBAC
    assert totals == pytest.approx([100.4228, 111.8183, 71.4561, 71.4561], abs=1e-4)
    # Starting at A (A->B->D->C) is 40% worse than the optimum; starting at C finds it.
    # C and D tie (the same playlist in reverse); the lower start index, C, is kept.
    result = greedy(cost)
    assert result.order == [2, 0, 1, 3] and result.stats["best_start"] == 2
    check_result(result, cost)


def test_ties_go_to_the_lowest_index():
    all_equal = np.ones((4, 4)) - np.eye(4)
    assert greedy(all_equal).order == [0, 1, 2, 3]
    # From song 0, songs 1 and 2 are equally close: the lower index (1) is played.
    cost = np.array([[0, 1, 1, 5], [1, 0, 9, 2], [1, 9, 0, 3], [5, 2, 3, 0]], dtype=float)
    assert greedy_from(cost.tolist(), 0)[0] == [0, 1, 3, 2]


# --- greedy, as specified ----------------------------------------------------------------
@pytest.mark.parametrize("path", SOME_INSTANCES, ids=lambda p: p.stem)
def test_greedy_is_the_best_of_its_own_starts(path):
    _, cost, _ = load_instance(path)
    rows = cost.tolist()
    per_start = [greedy_from(rows, start) for start in range(len(rows))]
    best_start = min(range(len(rows)), key=lambda start: per_start[start][1])  # first minimum
    result = greedy(cost)
    assert result.cost == per_start[best_start][1] == min(total for _, total, _ in per_start)
    assert result.order == per_start[best_start][0] and result.stats["best_start"] == best_start


@pytest.mark.parametrize("n", [1, 2, 5, 10, 30])
def test_greedy_counts_n_squared_times_n_minus_1_over_2_transitions(n):
    result = greedy(np.ones((n, n)) - np.eye(n))
    assert result.operations == result.stats["transitions_examined"] == n * n * (n - 1) // 2
    assert result.stats["starts_tried"] == n


def test_greedy_edge_cases():
    assert greedy(np.zeros((0, 0))).order == []
    one = greedy(np.zeros((1, 1)))
    assert (one.order, one.cost, one.operations) == ([0], 0.0, 0)
    two = greedy(np.array([[0.0, 3.0], [3.0, 0.0]]))
    assert (two.order, two.cost) == ([0, 1], 3.0)


@pytest.mark.parametrize("path", ALL_INSTANCES, ids=lambda p: p.stem)
def test_baselines_are_valid_on_every_instance(path):
    _, cost, _ = load_instance(path)
    check_result(greedy(cost), cost)
    check_result(random_shuffle(cost, seed=0), cost)


# --- random shuffle ---------------------------------------------------------------------
def test_shuffle_is_reproducible_with_a_seed():
    _, cost, _ = load_instance(INSTANCES_DIR / "n020_1.json")
    first, again = random_shuffle(cost, seed=42), random_shuffle(cost, seed=42)
    assert first.order == again.order and first.cost == again.cost
    assert first.order == [int(i) for i in np.random.default_rng(42).permutation(20)]
    assert random_shuffle(cost, seed=43).order != first.order
    assert first.operations == 1 and first.stats == {"seed": 42}
    assert first.cost == path_cost(cost, first.order)


def test_shuffle_without_a_seed_is_still_valid():
    _, cost, _ = load_instance(INSTANCES_DIR / "n030_1.json")
    result = random_shuffle(cost)
    check_result(result, cost)
    assert result.stats == {"seed": None}


def test_shuffle_edge_cases():
    assert random_shuffle(np.zeros((0, 0)), seed=1).order == []
    assert random_shuffle(np.zeros((1, 1)), seed=1).order == [0]

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
