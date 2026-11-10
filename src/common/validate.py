"""Correctness checks applied to every solver's output.

A bug could make an algorithm look better than it is, for example by skipping a song
or playing one twice (which can lower the cost). So every result is checked before it
is printed or recorded: the order must play each song exactly once, and the reported
cost must equal the cost recomputed from the matrix.
"""

import math
from collections.abc import Sequence
from numbers import Integral

import numpy as np

from src.common.cost import path_cost
from src.common.result import SolveResult


def check_order(order: Sequence[int], n: int) -> None:
    """Raise ValueError unless `order` plays each song 0..n-1 exactly once.

    Accepts lists, tuples and NumPy integer arrays.
    """
    if len(order) != n:
        raise ValueError(f"order has {len(order)} songs, expected {n}")
    played = [False] * n
    for position, song in enumerate(order):
        # numbers.Integral covers Python ints and NumPy integers; bool is excluded
        # because True/False would silently mean songs 1/0.
        if not isinstance(song, Integral) or isinstance(song, bool):
            raise ValueError(f"order[{position}] = {song!r} is not an integer song index")
        if not 0 <= song < n:
            raise ValueError(f"order[{position}] = {song} is outside 0..{n - 1}")
        if played[song]:
            raise ValueError(f"song {song} is played twice (again at position {position})")
        played[song] = True
    # n entries, all in range, none repeated: every song is played exactly once.


def check_result(
    result: SolveResult, cost: np.ndarray, rel_tol: float = 1e-9, abs_tol: float = 1e-6
) -> float:
    """Check a solver's result against the cost matrix it was given.

    Raises ValueError if the order is not a valid playlist, if the reported cost does
    not match path_cost(cost, result.order), or if the operation count is negative.
    Returns the recomputed cost.
    """
    rows, columns = cost.shape
    if rows != columns:
        raise ValueError(f"cost matrix must be square, got {rows} x {columns}")
    check_order(result.order, rows)
    recomputed = path_cost(cost, result.order)
    if not math.isclose(result.cost, recomputed, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(
            f"reported cost {result.cost!r} does not match the order's actual cost {recomputed!r}"
        )
    if not isinstance(result.operations, Integral) or result.operations < 0:
        raise ValueError(f"operations must be a non-negative integer, got {result.operations!r}")
    return recomputed

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
