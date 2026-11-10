"""Brute force: try every playing order and keep the cheapest one.

This is the exhaustive textbook method from the proposal (Section 3):

  1. Generate every order of the n songs with itertools.permutations.
  2. Skip an order if its first song index is larger than its last. Every playlist
     and its reverse cost the same (the cost is symmetric), and exactly one of the
     two starts with the smaller index, so this checks each distinct playlist once:
     n!/2 orders instead of n!.
  3. Total each order's n - 1 transition costs and keep the cheapest.

Because every distinct playlist is checked, the answer is guaranteed optimal. There
is deliberately no pruning or other shortcut: this is the baseline the other
algorithms are measured against.

Cost: n! permutations are generated (each an n-tuple) and n!/2 of them are totaled
with n - 1 additions, so the time is O(n * n!). Apart from the input matrix (and a
list copy of it, for speed) it stores only the current and the best order: O(n).

Ties: an order replaces the best so far only if it is strictly cheaper, so among
orders with exactly equal totals the first one generated wins. itertools.permutations
yields orders in lexicographic (dictionary) order of song indices, so that is the
lexicographically smallest of them.
"""

import itertools
import math

import numpy as np

from src.common.result import SolveResult


def distinct_orders(n: int) -> int:
    """Number of different playlists of n songs (an order and its reverse count once).

    n!/2 for n >= 2; for 0 or 1 song there is exactly one playlist.
    """
    return math.factorial(n) // 2 if n >= 2 else 1


def brute_force(cost) -> SolveResult:
    """Return an optimal playing order for a symmetric n x n cost matrix.

    `operations` is the number of orders checked (= distinct_orders(n), i.e. n!/2).
    `stats` holds:
      orders_checked          same as operations
      additions               transition costs added up: (n - 1) per order checked
      permutations_generated  n!, including the reversed orders that were skipped
    """
    matrix = np.asarray(cost, dtype=np.float64)
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError(f"cost matrix must be square, got shape {matrix.shape}")
    # Skipping reversed orders is only correct if cost[a][b] == cost[b][a].
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-9):
        raise ValueError("brute_force needs a symmetric cost matrix (it skips reversed orders)")

    if n <= 1:  # zero or one song: the only order is optimal, nothing to add up
        order = list(range(n))
        stats = {"orders_checked": 1, "additions": 0, "permutations_generated": 1}
        return SolveResult(order=order, cost=0.0, operations=1, stats=stats)

    # Plain Python lists: indexing them is several times faster than indexing a NumPy
    # array one element at a time, which is all the inner loop does.
    rows = matrix.tolist()

    best_cost = math.inf
    best_order = None
    orders_checked = 0
    for order in itertools.permutations(range(n)):
        if order[0] > order[-1]:
            continue  # the reverse of this order is (or was) checked instead
        orders_checked += 1

        total = 0.0  # n - 1 additions, left to right, exactly like path_cost
        previous = order[0]
        for song in order[1:]:
            total += rows[previous][song]
            previous = song

        if total < best_cost:  # strictly cheaper: on a tie the earlier order stays
            best_cost = total
            best_order = order

    stats = {
        "orders_checked": orders_checked,
        "additions": orders_checked * (n - 1),
        "permutations_generated": math.factorial(n),
    }
    return SolveResult(order=list(best_order), cost=best_cost, operations=orders_checked, stats=stats)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
