"""Held-Karp: checked against an exhaustive search, brute force, the 4-song example and its formula.

The exhaustive checker below is written independently of every solver (it scores every
permutation with NumPy), so these tests do not depend on the brute-force module.
"""

import functools
import itertools
import math

import numpy as np
import pytest

from src.common.instances import EXAMPLE_PATH, INSTANCES_DIR, load_instance
from src.common.validate import check_order, check_result
from src.held_karp.held_karp import (
    BYTES_PER_ENTRY,
    estimate_table_bytes,
    fill_table,
    held_karp,
    held_karp_tour,
    operations_formula,
    subset_sizes,
)

EXACT_BEST = 71.45610915826052  # C -> A -> B -> D with the exact matrix (tests/test_solve.py)
SMALL_INSTANCES = sorted(
    path for path in INSTANCES_DIR.glob("*.json") if int(path.stem[1:4]) <= 9
)


# --- an independent exhaustive checker -------------------------------------------------
@functools.lru_cache(maxsize=None)
def all_orders(n: int) -> np.ndarray:
    """Every permutation of 0..n-1 as rows of an array (n! rows; n <= 9 keeps it small)."""
    return np.array(list(itertools.permutations(range(n))), dtype=np.intp).reshape(-1, n)


def cheapest_path_cost(cost: np.ndarray) -> float:
    """The minimum over all n! orders of the sum of their n - 1 transitions."""
    n = len(cost)
    if n <= 1:
        return 0.0
    orders = all_orders(n)
    return float(cost[orders[:, :-1], orders[:, 1:]].sum(axis=1).min())


def cheapest_tour_cost(dist: np.ndarray) -> float:
    """The minimum over all round trips starting at city 0 (closing edge included)."""
    n = len(dist)
    if n <= 1:
        return 0.0
    rest = all_orders(n - 1) + 1  # every order of cities 1..n-1
    tours = np.hstack([np.zeros((len(rest), 1), dtype=np.intp), rest, np.zeros((len(rest), 1), dtype=np.intp)])
    return float(dist[tours[:, :-1], tours[:, 1:]].sum(axis=1).min())


def random_matrix(rng, n: int, kind: str) -> np.ndarray:
    """A random n x n cost matrix with a zero diagonal.

    symmetric  real values 0-100, like our transition costs
    ties       small integers 0-3, so many different orders cost exactly the same
    asymmetric real values, cost(a, b) != cost(b, a) (Held-Karp does not need symmetry)
    """
    if kind == "symmetric":
        upper = np.triu(rng.random((n, n)) * 100, 1)
        matrix = upper + upper.T
    elif kind == "ties":
        upper = np.triu(rng.integers(0, 4, (n, n)), 1).astype(np.float64)
        matrix = upper + upper.T
    elif kind == "asymmetric":
        matrix = rng.random((n, n)) * 100
    else:
        raise ValueError(kind)
    np.fill_diagonal(matrix, 0.0)
    return matrix


# (kind, n, how many matrices): 101 symmetric + 101 tie-heavy (n = 1..9) + 28 asymmetric
# (n = 2..8) = 230 random matrices.
RANDOM_CASES = (
    [("symmetric", n, 12) for n in range(1, 9)] + [("symmetric", 9, 5)]
    + [("ties", n, 12) for n in range(1, 9)] + [("ties", 9, 5)]
    + [("asymmetric", n, 4) for n in range(2, 9)]
)
assert sum(count for _, _, count in RANDOM_CASES) >= 200


# --- correctness: the optimum ----------------------------------------------------------
@pytest.mark.parametrize("kind, n, count", RANDOM_CASES, ids=lambda v: str(v))
def test_matches_exhaustive_search_on_random_matrices(kind, n, count):
    rng = np.random.default_rng(1000 * n + len(kind))
    for _ in range(count):
        cost = random_matrix(rng, n, kind)
        result = held_karp(cost)
        check_result(result, cost)  # valid playlist, reported cost = recomputed cost
        assert result.cost == pytest.approx(cheapest_path_cost(cost), abs=1e-9)


@pytest.mark.parametrize("path", SMALL_INSTANCES, ids=lambda p: p.stem)
def test_matches_exhaustive_search_on_playlist_instances(path):
    _, cost, _ = load_instance(path)
    result = held_karp(cost)
    check_result(result, cost)
    assert result.cost == pytest.approx(cheapest_path_cost(cost), abs=1e-9)


@pytest.mark.parametrize("path", SMALL_INSTANCES, ids=lambda p: p.stem)
def test_agrees_with_brute_force_on_playlist_instances(path):
    brute = pytest.importorskip("src.brute_force.brute_force", reason="brute force not written yet")
    _, cost, _ = load_instance(path)
    exact = held_karp(cost)
    reference = brute.brute_force(cost)
    check_result(exact, cost)
    check_result(reference, cost)
    # Costs must agree; orders may differ when two playlists tie (e.g. an order and its reverse).
    assert exact.cost == pytest.approx(reference.cost, abs=1e-9)


def test_proposal_example_gives_c_a_b_d():
    _, cost, _ = load_instance(EXAMPLE_PATH)
    result = held_karp(cost)
    check_result(result, cost)
    assert result.cost == pytest.approx(EXACT_BEST, rel=1e-12)
    # C -> A -> B -> D or its reverse D -> B -> A -> C (same cost)
    assert result.order in ([2, 0, 1, 3], [3, 1, 0, 2])
    assert result.operations == 48  # 4 * 3 * 2^2


def test_every_table_entry_is_the_cheapest_path_through_its_set():
    """C(S, j) itself (not just the final answer) means what the recurrence says."""
    _, example, _ = load_instance(EXAMPLE_PATH)
    rng = np.random.default_rng(7)
    for cost in [example, random_matrix(rng, 5, "symmetric"), random_matrix(rng, 5, "asymmetric")]:
        n = len(cost)
        best, parent, _ = fill_table(cost, np.zeros(n))
        for subset in range(1, 1 << n):
            members = [song for song in range(n) if subset >> song & 1]
            for j in range(n):
                if j not in members:
                    assert best[subset, j] == np.inf  # never written: padding
                    continue
                expected = min(
                    sum(cost[a, b] for a, b in zip(order, order[1:]))
                    for order in itertools.permutations(members)
                    if order[-1] == j
                )
                assert best[subset, j] == pytest.approx(expected, abs=1e-9)
                if len(members) == 1:
                    assert parent[subset, j] == -1


def reference_held_karp_cost(cost: np.ndarray) -> float:
    """Textbook Held-Karp with Python dicts and loops (slow, but obviously the recurrence)."""
    n = len(cost)
    table = {(1 << j, j): 0.0 for j in range(n)}
    for size in range(2, n + 1):
        for members in itertools.combinations(range(n), size):
            subset = sum(1 << song for song in members)
            for j in members:
                before = subset ^ (1 << j)
                table[subset, j] = min(table[before, k] + cost[k, j] for k in members if k != j)
    full = (1 << n) - 1
    return min(table[full, j] for j in range(n))


@pytest.mark.parametrize("n", [10, 11, 12])
def test_matches_textbook_loops_beyond_exhaustive_sizes(n):
    cost = random_matrix(np.random.default_rng(n), n, "symmetric")
    result = held_karp(cost)
    check_result(result, cost)
    assert result.cost == pytest.approx(reference_held_karp_cost(cost), abs=1e-9)


# --- edge cases ------------------------------------------------------------------------
def test_zero_songs():
    result = held_karp(np.zeros((0, 0)))
    assert (result.order, result.cost, result.operations) == ([], 0.0, 0)
    check_result(result, np.zeros((0, 0)))


def test_one_song():
    result = held_karp(np.zeros((1, 1)))
    assert (result.order, result.cost, result.operations) == ([0], 0.0, 0)


def test_two_songs():
    cost = np.array([[0.0, 7.5], [7.5, 0.0]])
    result = held_karp(cost)
    check_result(result, cost)
    assert sorted(result.order) == [0, 1] and result.cost == 7.5 and result.operations == 2


def test_two_songs_asymmetric_picks_the_cheaper_direction():
    cost = np.array([[0.0, 9.0], [2.0, 0.0]])
    result = held_karp(cost)
    assert result.order == [1, 0] and result.cost == 2.0


def test_all_zero_matrix_any_order_is_optimal():
    cost = np.zeros((6, 6))
    result = held_karp(cost)
    check_result(result, cost)
    assert result.cost == 0.0


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), np.zeros(4), [[0, np.nan], [1, 0]],
                                 [[0, np.inf], [1, 0]]])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        held_karp(bad)


def test_too_many_songs_is_rejected_before_allocating():
    with pytest.raises(ValueError, match="memory"):
        held_karp(np.zeros((63, 63)))


def test_accepts_plain_lists():
    result = held_karp([[0, 6, 41, 36], [6, 0, 53, 25], [41, 53, 0, 70], [36, 25, 70, 0]])
    assert result.cost == 72.0  # the proposal's rounded matrix: 41 + 6 + 25


# --- operations, memory and the batching ----------------------------------------------
@pytest.mark.parametrize("n", range(0, 13))
def test_operation_count_matches_the_closed_form(n):
    cost = random_matrix(np.random.default_rng(n), n, "symmetric") if n else np.zeros((0, 0))
    result = held_karp(cost)
    by_layers = sum(math.comb(n, s) * s * (s - 1) for s in range(2, n + 1))
    assert result.operations == operations_formula(n) == by_layers
    if n >= 2:
        assert result.operations == n * (n - 1) * 2 ** (n - 2)
    # stats: 2^n x n entries, 9 bytes each (float64 cost + int8 parent)
    assert result.stats["n"] == n
    if n:
        assert result.stats["table_entries"] == n * 2 ** n
        assert result.stats["table_bytes"] == estimate_table_bytes(n) == BYTES_PER_ENTRY * n * 2 ** n


def test_tour_counts_use_n_minus_one_nodes():
    dist = random_matrix(np.random.default_rng(3), 9, "symmetric")
    result = held_karp_tour(dist)
    assert result.operations == operations_formula(9, tour=True) == 8 * 7 * 2 ** 6
    assert result.stats["table_bytes"] == estimate_table_bytes(9, tour=True) == 9 * 8 * 2 ** 8


def test_memory_estimate_grows_as_n_times_2_to_the_n():
    assert estimate_table_bytes(20) == 9 * 20 * 2 ** 20  # about 189 MB
    assert estimate_table_bytes(25) > 7 * 10 ** 9  # beyond half of an 8 GB laptop
    assert estimate_table_bytes(0) == 0 and estimate_table_bytes(1, tour=True) == 0


def test_subset_sizes_is_popcount():
    sizes = subset_sizes(10)
    assert [int(sizes[mask]) for mask in range(1 << 10)] == [bin(mask).count("1") for mask in range(1 << 10)]


@pytest.mark.parametrize("chunk_entries", [1, 7, 64])
def test_small_batches_give_the_same_table(chunk_entries):
    cost = random_matrix(np.random.default_rng(11), 9, "ties")
    best, parent, operations = fill_table(cost, np.zeros(9))
    best_small, parent_small, operations_small = fill_table(cost, np.zeros(9), chunk_entries=chunk_entries)
    np.testing.assert_array_equal(best, best_small)
    np.testing.assert_array_equal(parent, parent_small)
    assert operations == operations_small


# --- the round-trip version used for TSPLIB -------------------------------------------
@pytest.mark.parametrize("n", range(0, 9))
def test_tour_matches_exhaustive_round_trips(n):
    rng = np.random.default_rng(500 + n)
    for kind in ("symmetric", "ties", "asymmetric"):
        dist = random_matrix(rng, n, kind) if n else np.zeros((0, 0))
        result = held_karp_tour(dist)
        check_order(result.order, n)
        if n:
            assert result.order[0] == 0
        closed = sum(dist[a, b] for a, b in zip(result.order, result.order[1:] + result.order[:1]))
        assert result.cost == pytest.approx(closed, abs=1e-9)
        assert result.cost == pytest.approx(cheapest_tour_cost(dist), abs=1e-9)


def test_tour_of_two_cities_goes_there_and_back():
    result = held_karp_tour(np.array([[0.0, 4.0], [4.0, 0.0]]))
    assert result.order == [0, 1] and result.cost == 8.0


def test_path_through_silence_equals_tour_with_a_free_extra_city():
    """The silence-node argument, checked: add a city 0 that costs nothing to enter or
    leave, solve the round trip, and it costs exactly as much as the best playlist."""
    rng = np.random.default_rng(42)
    for n in range(1, 9):
        cost = random_matrix(rng, n, "symmetric")
        with_silence = np.zeros((n + 1, n + 1))
        with_silence[1:, 1:] = cost
        tour = held_karp_tour(with_silence)
        path = held_karp(cost)
        assert tour.cost == pytest.approx(path.cost, abs=1e-9)
        songs_in_tour_order = [city - 1 for city in tour.order[1:]]  # drop silence, renumber
        check_order(songs_in_tour_order, n)
        assert sum(cost[a, b] for a, b in zip(songs_in_tour_order, songs_in_tour_order[1:])) \
            == pytest.approx(path.cost, abs=1e-9)


def test_command_line_runner_finds_held_karp():
    from src import solve

    solver, takes_seed = solve.load_solver("held-karp")
    assert solver is held_karp and takes_seed is False

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
