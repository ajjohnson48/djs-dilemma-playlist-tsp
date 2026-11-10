"""Random-shuffle baseline: one uniformly random playing order.

This is what a music player's shuffle button does, and it is the floor every real
method should beat: it puts no thought into transitions at all. Over many seeds its
average cost is (n - 1) x the average transition cost of the instance.

The order comes from numpy.random.default_rng(seed).permutation(n), so the same seed
always gives the same order; seed=None gives a different order each run.
"""

import numpy as np

from src.common.cost import path_cost
from src.common.result import SolveResult


def random_shuffle(cost, seed=None) -> SolveResult:
    """Return one random order and its cost. `operations` = 1 (one order evaluated)."""
    matrix = np.asarray(cost, dtype=np.float64)
    n = matrix.shape[0]
    rng = np.random.default_rng(seed)
    order = [int(song) for song in rng.permutation(n)]
    return SolveResult(order=order, cost=path_cost(matrix, order), operations=1, stats={"seed": seed})

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
