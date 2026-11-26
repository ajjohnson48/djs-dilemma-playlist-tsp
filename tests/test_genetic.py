"""Tests for the genetic algorithm (src/genetic/genetic.py).

The operators are checked one by one (OX1 against a plain-Python version written
straight from the textbook description, simple inversion, tournament selection), then
the whole algorithm: elitism, reproducibility, both stopping rules, optimality on small
instances (checked against an exhaustive search written here), validity on larger
ones, and edge cases.
"""

import itertools
import math

import numpy as np
import pytest

from src import solve
from src.common.cost import path_cost
from src.common.instances import EXAMPLE_PATH, INSTANCES_DIR, load_instance
from src.common.validate import check_order, check_result
from src.genetic.genetic import (
    evaluate,
    genetic_algorithm,
    order_crossover,
    random_population,
    simple_inversion,
    tournament_select,
    two_distinct_points,
)


# --- helpers -------------------------------------------------------------------------
def reference_order_crossover(parent1, parent2, start, end):
    """OX1 on Python lists, one pair at a time, written straight from the description.

    Copy parent1[start:end] into the child; then fill the other positions, starting at
    `end` and wrapping around, with parent 2's songs read from position `end` (also
    wrapping), skipping the songs already copied.
    """
    n = len(parent1)
    child = [None] * n
    child[start:end] = parent1[start:end]
    copied = set(parent1[start:end])
    parent2_from_end = parent2[end:] + parent2[:end]
    songs_left = [song for song in parent2_from_end if song not in copied]
    empty_positions = list(range(end, n)) + list(range(0, start))
    for position, song in zip(empty_positions, songs_left):
        child[position] = song
    return child


def exhaustive_best_cost(cost):
    """The optimal cost, by trying every order (fine for n <= 8: at most 40,320 orders)."""
    n = len(cost)
    orders = np.array(list(itertools.permutations(range(n))))
    return float(evaluate(cost, orders).min())


def instance_cost(name):
    """The cost matrix of a main instance, e.g. instance_cost("n008_1")."""
    return load_instance(INSTANCES_DIR / f"{name}.json")[1]


def random_parents(rng, rows, n):
    return random_population(rng, rows, n), random_population(rng, rows, n)


# --- order crossover (OX1) -------------------------------------------------------------
def test_order_crossover_worked_example():
    """The example in order_crossover's docstring (and the team notes)."""
    child = order_crossover(np.array([[0, 1, 2, 3, 4, 5, 6, 7]]), np.array([[3, 7, 5, 1, 6, 0, 2, 4]]),
                            np.array([3]), np.array([6]))
    assert child.tolist() == [[1, 6, 0, 3, 4, 5, 2, 7]]


def test_order_crossover_gives_valid_children_that_keep_parent1_slice():
    """Property test over many random sizes, parents and cut points."""
    rng = np.random.default_rng(2400)
    for _ in range(300):
        n = int(rng.integers(2, 41))
        parents1, parents2 = random_parents(rng, 6, n)
        starts, ends = two_distinct_points(rng, 6, n + 1)
        children = order_crossover(parents1, parents2, starts, ends)
        for p1, p2, start, end, child in zip(parents1.tolist(), parents2.tolist(),
                                             starts.tolist(), ends.tolist(), children.tolist()):
            check_order(child, n)  # each song exactly once
            assert child[start:end] == p1[start:end]  # parent 1's slice, same positions
            assert child == reference_order_crossover(p1, p2, start, end)


def test_order_crossover_keeps_parent2_relative_order_outside_the_slice():
    rng = np.random.default_rng(7)
    for _ in range(100):
        n = int(rng.integers(3, 30))
        parents1, parents2 = random_parents(rng, 1, n)
        starts, ends = two_distinct_points(rng, 1, n + 1)
        start, end = int(starts[0]), int(ends[0])
        child = order_crossover(parents1, parents2, starts, ends)[0].tolist()
        # The songs outside the slice, read from `end` and wrapping around ...
        child_outside = child[end:] + child[:start]
        # ... are in the same order as parent 2 plays them (also read from `end`).
        p2 = parents2[0].tolist()
        p2_order = [song for song in p2[end:] + p2[:end] if song in set(child_outside)]
        assert child_outside == p2_order


def test_crossover_of_identical_parents_is_that_parent():
    """Why a converged population stops changing without mutation."""
    rng = np.random.default_rng(3)
    parents, _ = random_parents(rng, 20, 12)
    starts, ends = two_distinct_points(rng, 20, 13)
    assert np.array_equal(order_crossover(parents, parents, starts, ends), parents)


# --- simple inversion mutation ----------------------------------------------------------
def test_simple_inversion_example():
    result = simple_inversion(np.array([[0, 1, 2, 3, 4, 5]]), np.array([1]), np.array([4]))
    assert result.tolist() == [[0, 4, 3, 2, 1, 5]]


def test_simple_inversion_reverses_exactly_one_segment():
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(2, 41))
        orders = random_population(rng, 5, n)
        firsts, lasts = two_distinct_points(rng, 5, n)
        mutated = simple_inversion(orders, firsts, lasts)
        for before, after, first, last in zip(orders.tolist(), mutated.tolist(),
                                              firsts.tolist(), lasts.tolist()):
            assert first < last  # the segment has at least two songs, so the order changes
            assert after[:first] == before[:first]
            assert after[last + 1:] == before[last + 1:]
            assert after[first:last + 1] == before[first:last + 1][::-1]
            assert after != before


def test_simple_inversion_changes_at_most_two_transitions():
    """On a symmetric cost, reversing a segment only changes the transitions at its ends."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        n = int(rng.integers(4, 30))
        order = random_population(rng, 1, n)
        firsts, lasts = two_distinct_points(rng, 1, n)
        mutated = simple_inversion(order, firsts, lasts)[0].tolist()
        pairs_before = {frozenset(pair) for pair in zip(order[0].tolist(), order[0].tolist()[1:])}
        pairs_after = {frozenset(pair) for pair in zip(mutated, mutated[1:])}
        assert len(pairs_after - pairs_before) <= 2


def test_two_distinct_points_are_ordered_different_and_cover_every_pair():
    rng = np.random.default_rng(0)
    smaller, larger = two_distinct_points(rng, 3000, 4)
    assert np.all(smaller < larger) and smaller.min() >= 0 and larger.max() <= 3
    counts = {pair: 0 for pair in itertools.combinations(range(4), 2)}
    for pair in zip(smaller.tolist(), larger.tolist()):
        counts[pair] += 1
    assert all(400 < count < 600 for count in counts.values())  # 6 pairs, 500 each expected


# --- selection and evaluation ------------------------------------------------------------
def test_tournament_picks_the_cheapest_contestant():
    costs = np.array([50.0, 10.0, 10.0, 90.0, 30.0])
    contestants = np.array([[0, 3, 4],   # 50, 90, 30 -> index 4
                            [3, 3, 3],   # the same individual three times
                            [2, 0, 1],   # tie between 2 and 1 (both 10): drawn first wins
                            [0, 1, 2]])  # tie again: 1 was drawn before 2
    assert tournament_select(costs, contestants).tolist() == [4, 3, 2, 1]


def test_tournament_winner_is_the_minimum_of_its_sample():
    rng = np.random.default_rng(1)
    costs = rng.random(100)
    contestants = rng.integers(0, 100, size=(500, 3))
    winners = tournament_select(costs, contestants)
    assert np.array_equal(costs[winners], costs[contestants].min(axis=1))
    assert all(winner in row for winner, row in zip(winners.tolist(), contestants.tolist()))


def test_random_population_and_evaluate():
    cost = instance_cost("n012_1")
    population = random_population(np.random.default_rng(0), 50, 12)
    for order in population.tolist():
        check_order(order, 12)
    expected = [path_cost(cost, order) for order in population.tolist()]
    assert np.allclose(evaluate(cost, population), expected, rtol=1e-12)


# --- the whole algorithm -------------------------------------------------------------------
def test_elitism_never_lets_the_best_cost_get_worse():
    for name in ("n010_1", "n020_2", "n030_3"):
        cost = instance_cost(name)
        for seed in range(3):
            history = genetic_algorithm(cost, seed=seed, max_generations=200).stats["best_cost_history"]
            assert all(later <= earlier + 1e-9 for earlier, later in zip(history, history[1:]))


def test_without_elitism_the_best_cost_can_get_worse():
    """Shows the elitism test above can fail: with no elites the best can be lost."""
    cost = instance_cost("n010_1")
    got_worse = False
    for seed in range(10):
        history = genetic_algorithm(cost, seed=seed, elite_count=0, mutation_rate=1.0,
                                    max_generations=100, patience=None).stats["best_cost_history"]
        got_worse |= any(later > earlier + 1e-9 for earlier, later in zip(history, history[1:]))
    assert got_worse


def test_same_seed_gives_the_same_run_and_different_seeds_can_differ():
    cost = instance_cost("n030_1")
    first = genetic_algorithm(cost, seed=42, max_generations=300)
    again = genetic_algorithm(cost, seed=42, max_generations=300)
    assert first.order == again.order and first.cost == again.cost
    assert first.operations == again.operations and first.stats == again.stats
    others = [genetic_algorithm(cost, seed=seed, max_generations=300) for seed in range(4)]
    assert len({tuple(result.stats["best_cost_history"]) for result in others}) > 1


def test_stops_when_patience_runs_out():
    cost = instance_cost("n030_2")
    result = genetic_algorithm(cost, seed=0, patience=10, max_generations=3000)
    stats = result.stats
    assert stats["stopped_by"] == "patience"
    # The best was last improved exactly `patience` generations before the end ...
    assert stats["generations"] == stats["best_generation"] + 10
    # ... and nothing beat it in those last 10 generations.
    history = stats["best_cost_history"]
    assert all(value >= history[stats["best_generation"]] - 1e-9 for value in history[-10:])


def test_stops_at_max_generations_and_counts_evaluations():
    cost = instance_cost("n030_2")
    result = genetic_algorithm(cost, seed=0, patience=None, max_generations=25)
    assert result.stats["stopped_by"] == "max_generations"
    assert result.stats["generations"] == 25
    assert len(result.stats["best_cost_history"]) == 26  # generation 0 plus 25 more
    # 100 random orders in generation 0, then 98 new children per generation (2 elites).
    assert result.operations == result.stats["evaluations"] == 100 + 25 * 98


def test_zero_generations_returns_the_best_random_order():
    cost = instance_cost("n015_1")
    result = genetic_algorithm(cost, seed=3, max_generations=0)
    best_random = evaluate(cost, random_population(np.random.default_rng(3), 100, 15)).min()
    assert result.operations == 100 and result.stats["generations"] == 0
    assert math.isclose(result.cost, best_random, rel_tol=1e-12)


def test_without_crossover_or_mutation_nothing_new_is_ever_found():
    """Selection alone only copies existing orders, so the best stays generation 0's best."""
    cost = instance_cost("n020_1")
    result = genetic_algorithm(cost, seed=1, crossover_rate=0.0, mutation_rate=0.0,
                               max_generations=50, patience=None)
    assert result.stats["best_generation"] == 0
    assert len(set(result.stats["best_cost_history"])) == 1


@pytest.mark.parametrize("name", ["example4", "n005_1", "n006_2", "n007_3", "n008_4"])
def test_finds_the_optimum_on_small_instances(name):
    path = EXAMPLE_PATH if name == "example4" else INSTANCES_DIR / f"{name}.json"
    cost = load_instance(path)[1]
    optimum = exhaustive_best_cost(cost)
    successes = sum(
        math.isclose(genetic_algorithm(cost, seed=seed, record_history=False).cost, optimum,
                     rel_tol=1e-9, abs_tol=1e-9)
        for seed in range(10)
    )
    assert successes >= 9  # a heuristic, so "with high probability", not always


@pytest.mark.parametrize("name", ["n004_1", "n013_2", "n025_1", "n060_3", "n100_2"])
def test_results_pass_check_result(name):
    cost = instance_cost(name)
    result = genetic_algorithm(cost, seed=7, max_generations=150)
    check_result(result, cost)
    assert result.operations == result.stats["evaluations"] > 0


def test_history_is_optional():
    result = genetic_algorithm(instance_cost("n010_2"), seed=0, record_history=False)
    assert "best_cost_history" not in result.stats


# --- edge cases ------------------------------------------------------------------------------
def test_zero_and_one_song():
    empty = genetic_algorithm(np.zeros((0, 0)), seed=0)
    assert empty.order == [] and empty.cost == 0.0 and empty.operations == 0
    single = genetic_algorithm(np.zeros((1, 1)), seed=0)
    assert single.order == [0] and single.cost == 0.0 and single.stats["stopped_by"] == "trivial"


def test_two_and_three_songs_pick_the_cheapest_direction():
    # Not symmetric on purpose, so only one of the orders is optimal.
    two = np.array([[0.0, 5.0], [1.0, 0.0]])
    assert genetic_algorithm(two, seed=0).order == [1, 0]
    three = np.array([[0.0, 9.0, 2.0], [3.0, 0.0, 9.0], [9.0, 1.0, 0.0]])
    result = genetic_algorithm(three, seed=0)
    check_result(result, three)
    assert result.order == [0, 2, 1] and math.isclose(result.cost, 3.0)


@pytest.mark.parametrize("bad", [
    {"population_size": 0},
    {"elite_count": 100},  # no room for children
    {"elite_count": -1},
    {"tournament_size": 0},
    {"crossover_rate": 1.5},
    {"mutation_rate": -0.1},
    {"max_generations": -1},
    {"patience": 0},
])
def test_invalid_arguments_are_rejected(bad):
    with pytest.raises(ValueError):
        genetic_algorithm(instance_cost("n005_1"), **bad)


def test_non_square_matrix_is_rejected():
    with pytest.raises(ValueError):
        genetic_algorithm(np.zeros((3, 4)))


def test_command_line_runs_the_genetic_algorithm(capsys):
    assert solve.main(["--algorithm", "genetic", "--instance", str(EXAMPLE_PATH),
                       "--seed", "1", "--quiet"]) == 0
    assert "cost=71.4561" in capsys.readouterr().out

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
