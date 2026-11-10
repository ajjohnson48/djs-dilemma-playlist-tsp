"""The correctness checks every solver's output goes through."""

import numpy as np
import pytest

from src.common.result import SolveResult
from src.common.validate import check_order, check_result

COST = np.array(
    [
        [0.0, 6.0, 41.0, 36.0],
        [6.0, 0.0, 53.0, 25.0],
        [41.0, 53.0, 0.0, 70.0],
        [36.0, 25.0, 70.0, 0.0],
    ]
)


@pytest.mark.parametrize(
    "order", [[2, 0, 1, 3], (3, 1, 0, 2), np.array([0, 1, 2, 3]), [np.int64(1), 0, 3, 2]]
)
def test_valid_orders_pass(order):
    check_order(order, 4)


@pytest.mark.parametrize(
    "order, problem",
    [
        ([2, 0, 1], "3 songs"),           # a song is missing
        ([2, 0, 1, 3, 0], "5 songs"),     # too long
        ([2, 0, 0, 3], "played twice"),   # right length, one song twice, one missing
        ([2, 0, 1, 4], "outside"),        # index out of range
        ([2, 0, 1, -1], "outside"),       # negative index
        ([2.0, 0, 1, 3], "not an integer"),
        ([True, 0, 2, 3], "not an integer"),
    ],
)
def test_invalid_orders_raise(order, problem):
    with pytest.raises(ValueError, match=problem):
        check_order(order, 4)


def test_correct_result_passes_and_returns_the_cost():
    result = SolveResult(order=[2, 0, 1, 3], cost=72.0, operations=12)
    assert check_result(result, COST) == 72.0
    assert result.stats == {}


def test_wrong_cost_is_caught():
    result = SolveResult(order=[2, 0, 1, 3], cost=70.0, operations=12)
    with pytest.raises(ValueError, match="does not match"):
        check_result(result, COST)


def test_skipping_a_song_is_caught_even_if_cost_matches():
    # Dropping song D makes the playlist cheaper (41 + 6 = 47): exactly the bug to catch.
    result = SolveResult(order=[2, 0, 1], cost=47.0, operations=1)
    with pytest.raises(ValueError, match="3 songs"):
        check_result(result, COST)


def test_negative_operation_count_is_caught():
    with pytest.raises(ValueError, match="operations"):
        check_result(SolveResult([2, 0, 1, 3], 72.0, -1), COST)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
