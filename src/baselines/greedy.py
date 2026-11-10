"""Greedy baseline: always play the most compatible song next.

From a starting song, repeatedly move to the unplayed song with the cheapest
transition from the current one (the "nearest neighbor" rule; Spotify's HAM-1
sequencer in Bittner et al. [2] works this way). Each choice looks only one step
ahead, so the rule is fast but short-sighted: it can use up the good transitions
early and be left with bad ones at the end.

greedy() runs the rule from every starting song and keeps the cheapest playlist.

Ties are broken by the lowest index: among equally cheap next songs the one with the
smallest index is played, and among starting songs with exactly equal totals the
smallest start wins (a candidate only replaces the best so far if strictly cheaper).

Work: from one start, choosing the k-th next song examines the n - k unplayed songs,
so one start examines n(n - 1)/2 transitions and all n starts examine n²(n - 1)/2:
O(n³) time, O(n) memory beyond the matrix.
"""

import math

import numpy as np

from src.common.result import SolveResult


def greedy_from(rows: list[list[float]], start: int):
    """Run the nearest-neighbor rule from one starting song.

    `rows` is the cost matrix as a list of lists. Returns (order, cost, examined),
    where `examined` counts the candidate transitions looked at.
    """
    n = len(rows)
    played = [False] * n
    played[start] = True
    order = [start]
    total = 0.0
    examined = 0
    current = start
    for _ in range(n - 1):
        next_song, next_cost = -1, math.inf
        for candidate in range(n):
            if played[candidate]:
                continue
            examined += 1
            if rows[current][candidate] < next_cost:  # strict: lowest index wins ties
                next_song, next_cost = candidate, rows[current][candidate]
        played[next_song] = True
        order.append(next_song)
        total += next_cost  # added left to right, exactly like path_cost
        current = next_song
    return order, total, examined


def greedy(cost) -> SolveResult:
    """Best nearest-neighbor playlist over all starting songs.

    `operations` is the number of candidate transitions examined (n²(n - 1)/2).
    `stats` holds best_start (the starting song of the returned order),
    starts_tried (n) and transitions_examined (same as operations).
    """
    rows = np.asarray(cost, dtype=np.float64).tolist()
    n = len(rows)
    if n == 0:
        return SolveResult(order=[], cost=0.0, operations=0,
                           stats={"best_start": None, "starts_tried": 0, "transitions_examined": 0})

    best_order, best_cost, best_start = None, math.inf, None
    examined_total = 0
    for start in range(n):
        order, total, examined = greedy_from(rows, start)
        examined_total += examined
        if total < best_cost:  # strict: on an exact tie the lower start index stays
            best_order, best_cost, best_start = order, total, start

    stats = {"best_start": best_start, "starts_tried": n, "transitions_examined": examined_total}
    return SolveResult(order=best_order, cost=best_cost, operations=examined_total, stats=stats)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
