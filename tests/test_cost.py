"""The transition cost, checked against the proposal's 4-song example and hand-made cases."""

import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.common.cost import (
    ENERGY_WEIGHT,
    KEY_WEIGHT,
    TEMPO_WEIGHT,
    cost_components,
    cost_matrix,
    energy_penalty,
    key_penalty,
    path_cost,
    tempo_gap,
    tempo_penalty,
    transition_cost,
)
from src.common.dataset import Song

TESTS = Path(__file__).resolve().parent
EXPECTED = json.loads((TESTS / "expected_outputs" / "example4.json").read_text(encoding="utf-8"))
A, B, C, D = range(4)


def make_song(name, tempo, key, mode, energy):
    """A Song with only the fields the cost uses filled in meaningfully."""
    return Song(name, name, "test", tempo, key, mode, energy, "test", "test", "test")


# The proposal's four songs, typed in from their rows in spotify_songs.csv (so this file
# does not depend on the instance loader; test_instances.py checks example4.json).
EXAMPLE_SONGS = [
    make_song("A Caribbean Rave", 127.990, 4, 0, 0.950),  # E minor, 9A
    make_song("B Tremor", 127.992, 6, 0, 0.939),  # F# minor, 11A
    make_song("C Spack Jarrow", 191.903, 7, 1, 0.975),  # G major, 9B
    make_song("D Louder", 128.023, 1, 1, 0.992),  # C# major, 3B
]


@pytest.fixture(scope="module")
def example():
    return EXAMPLE_SONGS, cost_matrix(EXAMPLE_SONGS)


# --- the proposal's example ----------------------------------------------------------
def test_example_matrix_rounds_to_the_proposal(example):
    _, cost = example
    np.testing.assert_array_equal(np.round(cost), np.array(EXPECTED["rounded_cost_matrix"]))


def test_example_matrix_exact_values(example):
    _, cost = example
    np.testing.assert_allclose(cost, np.array(EXPECTED["exact_cost_matrix_4dp"]), atol=1e-4)


def test_example_components_match_hand_calculation(example):
    songs, _ = example
    # A-C: 191.9 vs 128.0 BPM is a 25% gap even at half/double time -> full 40;
    # 9A vs 9B is the relative major/minor -> free; energy 25 x |0.95 - 0.975|.
    assert cost_components(songs[A], songs[C]) == pytest.approx((40.0, 0.0, 0.625))
    # B-D: tempo gap 0.031/128.023 -> 0.06; 11A -> 3B is 5 steps -> 35 x 4/6;
    # energy 25 x |0.939 - 0.992|.
    assert cost_components(songs[B], songs[D]) == pytest.approx((0.0605, 70 / 3, 1.325), abs=1e-4)
    # C-D: full tempo penalty; 9B -> 3B is 6 steps -> 35 x 5/6; energy 25 x 0.017.
    assert cost_components(songs[C], songs[D]) == pytest.approx((40.0, 175 / 6, 0.425))


def test_example_best_and_worst_orders_cost_what_the_proposal_says(example):
    _, cost = example
    rounded = np.round(cost)
    best, worst = EXPECTED["best"], EXPECTED["worst"]
    assert best["order"] == [C, A, B, D] and worst["order"] == [A, D, C, B]
    # The proposal adds rounded transition costs: 41 + 6 + 25 = 72 and 36 + 70 + 53 = 159.
    assert path_cost(rounded, best["order"]) == 72
    assert path_cost(rounded, worst["order"]) == 159
    # With the exact matrix the same orders cost 71.46 and 158.27.
    assert path_cost(cost, best["order"]) == pytest.approx(best["exact_cost_4dp"], abs=1e-4)
    assert path_cost(cost, worst["order"]) == pytest.approx(worst["exact_cost_4dp"], abs=1e-4)


def test_example_has_12_distinct_orders_and_the_right_best_and_worst(example):
    _, cost = example
    # Keep one of each order/reverse pair: 4!/2 = 12 distinct playlists.
    orders = [list(p) for p in itertools.permutations(range(4)) if p[0] < p[-1]]
    assert len(orders) == EXPECTED["distinct_orders"] == 12
    for matrix in (cost, np.round(cost)):
        by_cost = sorted(orders, key=lambda order: path_cost(matrix, order))
        assert by_cost[0] == [C, A, B, D]
        assert by_cost[-1] == [A, D, C, B]
        assert path_cost(matrix, by_cost[0]) < path_cost(matrix, by_cost[1])  # unique best


# --- matrix properties ---------------------------------------------------------------
@pytest.fixture(scope="module")
def big_matrix():
    # 100 random songs over the dataset's ranges (tempo 35-240 BPM, any key, energy 0-1).
    rng = random.Random(2400)
    songs = [
        make_song(f"song {i}", rng.uniform(35, 240), rng.randrange(12), rng.randrange(2), rng.random())
        for i in range(100)
    ]
    return songs, cost_matrix(songs)


def test_matrix_shape_type_diagonal_and_symmetry(example, big_matrix):
    for songs, cost in (example, big_matrix):
        n = len(songs)
        assert cost.shape == (n, n) and cost.dtype == np.float64
        assert np.all(np.diag(cost) == 0)
        assert np.array_equal(cost, cost.T)  # exactly symmetric, not just close
        assert cost.min() >= 0 and cost.max() <= 100


def test_transition_cost_is_exactly_symmetric(big_matrix):
    songs, cost = big_matrix
    for i, j in itertools.combinations(range(0, 100, 7), 2):
        assert transition_cost(songs[i], songs[j]) == transition_cost(songs[j], songs[i])
        assert cost[i, j] == transition_cost(songs[i], songs[j])


# --- the three parts -----------------------------------------------------------------
@pytest.mark.parametrize("slow, fast", [(64.0, 128.0), (128.0, 64.0), (60.0, 120.0), (85.0, 170.0)])
def test_half_and_double_tempo_is_a_match(slow, fast):
    assert tempo_gap(slow, fast) == 0.0
    assert tempo_penalty(slow, fast) == 0.0


def test_tempo_penalty_grows_linearly_to_16_percent():
    assert tempo_penalty(100.0, 100.0) == 0.0
    assert tempo_penalty(92.0, 100.0) == pytest.approx(TEMPO_WEIGHT / 2)  # 8% gap
    assert tempo_penalty(84.0, 100.0) == pytest.approx(TEMPO_WEIGHT)      # 16% gap
    assert tempo_penalty(70.0, 100.0) == TEMPO_WEIGHT                     # capped at 40


def test_one_and_a_half_tempo_is_not_a_match():
    # 100 vs 150: the closest is 150/2 = 75, still 25% away -> full penalty.
    assert tempo_gap(100.0, 150.0) == pytest.approx(0.25)
    assert tempo_penalty(100.0, 150.0) == TEMPO_WEIGHT


def test_zero_tempo_is_rejected():
    with pytest.raises(ValueError):
        tempo_gap(0.0, 120.0)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("8B", "8B", 0.0),                 # same key
        ("8B", "9B", 0.0),                 # neighbor
        ("8B", "8A", 0.0),                 # relative minor
        ("8B", "10B", KEY_WEIGHT / 6),     # 2 steps: one paid step
        ("8B", "9A", KEY_WEIGHT / 6),      # neighbor + letter = 2 steps
        ("8B", "2B", KEY_WEIGHT * 5 / 6),  # 6 steps
        ("8B", "2A", KEY_WEIGHT),          # 7 steps, the farthest: full penalty
    ],
)
def test_key_penalty(a, b, expected):
    assert key_penalty(a, b) == pytest.approx(expected)


def test_energy_penalty():
    assert energy_penalty(0.2, 0.7) == pytest.approx(ENERGY_WEIGHT * 0.5)
    assert energy_penalty(0.0, 1.0) == ENERGY_WEIGHT
    assert energy_penalty(0.5, 0.5) == 0.0


def test_total_is_the_sum_of_the_parts(example):
    songs, _ = example
    parts = cost_components(songs[B], songs[C])
    assert transition_cost(songs[B], songs[C]) == parts.tempo + parts.key + parts.energy == parts.total


# --- path_cost ------------------------------------------------------------------------
def test_path_cost_is_the_same_reversed_and_zero_for_one_song(example):
    _, cost = example
    assert path_cost(cost, [C, A, B, D]) == pytest.approx(path_cost(cost, [D, B, A, C]))
    assert path_cost(cost, [B]) == 0.0
    assert path_cost(cost, []) == 0.0


def test_path_cost_accepts_numpy_orders(example):
    _, cost = example
    assert path_cost(cost, np.array([C, A, B, D])) == path_cost(cost, [C, A, B, D])


def test_cost_matrix_matches_transition_cost(example):
    songs, cost = example
    np.testing.assert_array_equal(cost_matrix(songs), cost)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
