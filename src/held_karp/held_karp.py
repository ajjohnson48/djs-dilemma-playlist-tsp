"""Held-Karp dynamic programming: the exact cheapest playlist in O(n^2 * 2^n) time.

Idea in plain words
-------------------
Brute force builds every whole playlist. Held-Karp never does. It answers smaller
questions first and reuses the answers:

    "What is the cheapest way to play exactly this set of songs, ending on this song?"

Once that is known for every set of size s, the answers for size s + 1 follow by
trying each possible second-to-last song. The answer for the set of all songs is the
best playlist. Held & Karp (1962) [proposal reference 4].

The silence node (path -> tour)
-------------------------------
A playlist starts somewhere and ends somewhere; it never returns to its first song. The
classic Held-Karp algorithm solves the round-trip version (start and end at city 0).
We add a "silence" node 0 that costs nothing to leave or enter. A round trip
silence -> songs -> silence then costs exactly the n - 1 song-to-song transitions, so
the cheapest round trip through silence is the cheapest playlist. In code, silence
never needs a row or column of its own: "leaving silence costs 0" is the start value
C({j}, j) = 0, and "returning to silence costs 0" means the answer is simply the
smallest C(all songs, j).

The recurrence (the proposal's Section 5)
-----------------------------------------
C(S, j) = cost of the cheapest path that starts at silence, plays exactly the songs
in set S once each, and ends on song j (j in S).

    C({j}, j) = 0                                              (start: one song)
    C(S, j)   = min over k in S - {j} of  C(S - {j}, k) + cost(k, j)
    answer    = min over j of C(all songs, j)

Keeping the k that gave each minimum (the "parent") lets us walk back from the answer
and recover the order, the same reconstruction step as in the course's DP lesson.

Sets as bitmasks
----------------
A set of songs is stored as an integer whose bit i is 1 when song i is in the set.
With 4 songs A, B, C, D = bits 0..3, {A, C} = 0b0101 = 5 and {A, B, C, D} = 0b1111 = 15.
"S - {j}" is `S ^ (1 << j)` and "j in S" is `S & (1 << j) != 0`. So the table is a plain
2-D array: row = subset (0 .. 2^n - 1), column = last song (0 .. n - 1).

Layer-by-layer, vectorized with NumPy
-------------------------------------
C(S, j) only depends on sets with one song fewer, so we fill the table one layer
(subset size) at a time: all sets of size 1, then size 2, ..., then size n. Inside a
layer the entries do not depend on each other, so instead of a Python loop over every
(S, j, k) we hand NumPy a whole batch at once: for a fixed end song j and a batch of
sets S that contain j, gather the rows C(S - {j}, .), add the column cost(., j) and take
the minimum of each row. This is exactly the same recurrence, evaluated in the same
order of layers, with the same O(n^2 * 2^n) work; NumPy just runs the inner loops in
compiled code instead of the Python interpreter.

One detail: a gathered row has n entries, but only the s - 1 entries with k in S - {j}
are real candidates. Every other entry is still +infinity (the table starts filled with
infinity and C(T, k) for k not in T is never written), and infinity + cost is infinity,
so those padding entries can never be the minimum. They cost extra arithmetic (about 2x
on average) but do not change the answer, and they are not counted as operations.

Operations and memory
---------------------
`operations` counts table updates: candidate values C(S - {j}, k) + cost(k, j) with k a
real member of S - {j}. A set S of size s contributes s end songs x (s - 1) candidates,
so the total is

    sum over s of C(n, s) * s * (s - 1)  =  n * (n - 1) * 2^(n - 2)        (n >= 2)

(which is about n^2 * 2^n / 4: half of the (S, j) pairs have j not in S, and an average
set has n / 2 songs). `operations_formula(n)` returns it; the tests check the count.

The table has 2^n * n entries: a float64 cost (8 bytes) and an int8 parent (1 byte), so
9 * n * 2^n bytes; it doubles (and a bit) with every added song. Half of the entries
(j not in S) are never used; a packed layout could halve the memory but would make the
indexing much harder to follow, so we keep the simple square table.

Ties
----
`argmin` keeps the first (lowest-numbered) k on a tie, and the final step the lowest j.
When two playlists cost exactly the same, Held-Karp may therefore return a different
(but equally cheap) order than brute force; e.g. a playlist and its reverse cost the
same. Tests compare costs, not orders.
"""

from __future__ import annotations

import numpy as np

from src.common.result import SolveResult

# Subsets are NumPy int64 bitmasks, so at most 62 nodes can be indexed at all. Memory
# runs out far earlier (30 songs would need about 290 GB); see estimate_table_bytes.
MAX_NODES = 62

DP_DTYPE = np.float64  # C(S, j): the cheapest cost
PARENT_DTYPE = np.int8  # the k behind each minimum; int8 holds song numbers up to 127
BYTES_PER_ENTRY = np.dtype(DP_DTYPE).itemsize + np.dtype(PARENT_DTYPE).itemsize  # 9
NO_PARENT = -1  # marks a one-song path, where the walk back stops

# How many float64 values one batch may gather at a time (2^21 = about 2 million values,
# 16 MB). Big layers are split into batches of this size, so the temporary arrays stay
# small compared with the table itself (hundreds of MB at n = 20+).
DEFAULT_CHUNK_ENTRIES = 1 << 21


# --- sizes, counts and memory ----------------------------------------------------------
def operations_formula(n: int, tour: bool = False) -> int:
    """Closed form of the operation count: m * (m - 1) * 2^(m - 2) table updates.

    m is the number of nodes in the subsets: n songs for the playlist (path) version,
    n - 1 cities for the round trip (city 0 is the depot and is never in a subset).
    """
    m = n - 1 if tour else n
    if m < 2:
        return 0
    return m * (m - 1) * (1 << (m - 2))


def estimate_table_bytes(n: int, tour: bool = False) -> int:
    """Bytes of the DP table (float64 costs + int8 parents) for n songs (or n cities).

    9 * m * 2^m with m as in operations_formula. The working arrays on top of this are
    small (a 2^m-byte subset-size array plus one batch of about 20 MB), so the experiment
    uses this number to refuse a run that would not fit in the memory available.
    """
    m = n - 1 if tour else n
    if m < 1:
        return 0
    return (1 << m) * m * BYTES_PER_ENTRY


def subset_sizes(m: int) -> np.ndarray:
    """popcount of every bitmask 0 .. 2^m - 1 (how many songs each subset holds).

    Built by doubling: the masks 2^b .. 2^(b+1) - 1 are the masks 0 .. 2^b - 1 with bit
    b switched on, so their sizes are one larger.
    """
    sizes = np.zeros(1 << m, dtype=np.uint8)
    for bit in range(m):
        sizes[1 << bit: 2 << bit] = sizes[: 1 << bit] + 1
    return sizes


# --- the shared core -------------------------------------------------------------------
def fill_table(step_cost, start_cost, *, chunk_entries: int = DEFAULT_CHUNK_ENTRIES):
    """Fill the Held-Karp table for m nodes and return (best, parent, operations).

    step_cost   m x m matrix, step_cost[k, j] = cost of going from node k to node j
    start_cost  length m, start_cost[j] = cost of the first step, from the start to j
                (0 for every song with the silence node; dist(depot, j) for a tour)

    best[S, j]    = C(S, j), the cheapest path from the start through exactly the nodes
                    in bitmask S, ending at j (+inf where j is not in S)
    parent[S, j]  = the node k just before j on that path (NO_PARENT if S = {j})
    operations    = table updates performed, m * (m - 1) * 2^(m - 2)
    """
    step_cost = np.asarray(step_cost, dtype=DP_DTYPE)
    start_cost = np.asarray(start_cost, dtype=DP_DTYPE)
    m = len(start_cost)
    best = np.full((1 << m, m), np.inf, dtype=DP_DTYPE)
    parent = np.full((1 << m, m), NO_PARENT, dtype=PARENT_DTYPE)
    if m == 0:
        return best, parent, 0

    # Layer 1 (start): a path through one node j just takes the first step.
    for j in range(m):
        best[1 << j, j] = start_cost[j]

    sizes = subset_sizes(m)
    # incoming[j] is the column cost(., j) as a contiguous row, so it can be added to a
    # whole batch of gathered rows C(S - {j}, .) at once.
    incoming = np.ascontiguousarray(step_cost.T)
    rows_per_batch = max(1, chunk_entries // m)
    operations = 0

    # Layers 2 .. m in order: every set of size s only reads sets of size s - 1,
    # which are complete by then (the same "smaller subproblems first" rule as the
    # bottom-up DP in the course lesson).
    for size in range(2, m + 1):
        layer = np.flatnonzero(sizes == size)  # every bitmask with `size` songs
        for first in range(0, len(layer), rows_per_batch):
            batch = layer[first: first + rows_per_batch]
            for j in range(m):
                sets = batch[(batch & (1 << j)) != 0]  # the sets S in this batch with j in S
                if sets.size == 0:
                    continue
                before = sets ^ (1 << j)  # S - {j}
                # candidates[r, k] = C(S_r - {j}, k) + cost(k, j) for every k at once.
                # k outside S_r - {j} reads +inf there, so it can never be the minimum.
                candidates = best[before]
                candidates += incoming[j]
                choice = candidates.argmin(axis=1)  # the best k (lowest k on a tie)
                best[sets, j] = candidates[np.arange(sets.size), choice]
                parent[sets, j] = choice
                operations += sets.size * (size - 1)  # the real candidates only
    return best, parent, operations


def trace_back(parent: np.ndarray, full_set: int, last: int) -> list[int]:
    """Walk the parent pointers back from (full_set, last); return the order, first to last."""
    order = []
    subset, node = full_set, last
    while node != NO_PARENT:
        order.append(node)
        previous = int(parent[subset, node])
        subset ^= 1 << node  # remove `node`: we are now at C(S - {node}, previous)
        node = previous
    order.reverse()
    return order


def _as_square_matrix(matrix, what: str) -> np.ndarray:
    """Check and convert the input to an n x n float64 array of finite numbers."""
    matrix = np.asarray(matrix, dtype=DP_DTYPE)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{what} must be a square n x n matrix, got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{what} must contain only finite numbers")
    if matrix.shape[0] > MAX_NODES:
        raise ValueError(f"Held-Karp needs a 2^n-row table; n = {matrix.shape[0]} is far "
                         f"beyond any computer's memory (see estimate_table_bytes)")
    return matrix


def _stats(n: int, m: int, best: np.ndarray, parent: np.ndarray) -> dict:
    return {
        "n": n,
        "subset_nodes": m,  # n for a playlist, n - 1 for a tour (the depot is not in sets)
        "table_entries": int(best.size),
        "table_bytes": int(best.nbytes + parent.nbytes),
        "dp_bytes": int(best.nbytes),
        "parent_bytes": int(parent.nbytes),
    }


# --- the two solvers ------------------------------------------------------------------
def held_karp(cost, *, chunk_entries: int = DEFAULT_CHUNK_ENTRIES) -> SolveResult:
    """Cheapest playlist (shortest Hamiltonian path) via Held-Karp with a silence node.

    cost is the n x n transition-cost matrix. Returns a SolveResult whose order plays
    every song once and whose cost is the minimum possible sum of n - 1 transitions.
    `operations` = n * (n - 1) * 2^(n - 2) table updates (0 for n < 2).
    """
    cost = _as_square_matrix(cost, "cost")
    n = cost.shape[0]
    if n == 0:
        return SolveResult(order=[], cost=0.0, operations=0,
                           stats={"n": 0, "subset_nodes": 0, "table_entries": 0,
                                  "table_bytes": 0, "dp_bytes": 0, "parent_bytes": 0})

    # Silence -> j is free, so every one-song path costs 0.
    best, parent, operations = fill_table(cost, np.zeros(n), chunk_entries=chunk_entries)

    full_set = (1 << n) - 1
    # j -> silence is free too, so the answer is just the cheapest full path.
    last = int(np.argmin(best[full_set]))
    order = trace_back(parent, full_set, last)
    return SolveResult(order=order, cost=float(best[full_set, last]),
                       operations=operations, stats=_stats(n, n, best, parent))


def held_karp_tour(dist, *, chunk_entries: int = DEFAULT_CHUNK_ENTRIES) -> SolveResult:
    """Cheapest round trip (classic TSP) via Held-Karp, with city 0 as the depot.

    Used for the TSPLIB checks, whose published optima are round-trip lengths. Same core
    as held_karp: the subsets range over cities 1 .. n-1, the first step costs
    dist(0, j), and the trip closes with dist(j, 0).

    Returns order = [0, ...] (each city once, the return to 0 implied) and cost = the
    length of the closed tour. `operations` = (n-1)(n-2) * 2^(n-3) table updates; the
    final n - 1 closing additions are not counted.
    """
    dist = _as_square_matrix(dist, "dist")
    n = dist.shape[0]
    if n <= 1:
        return SolveResult(order=list(range(n)), cost=0.0, operations=0,
                           stats={"n": n, "subset_nodes": 0, "table_entries": 0,
                                  "table_bytes": 0, "dp_bytes": 0, "parent_bytes": 0})

    m = n - 1  # cities 1 .. n-1 are table nodes 0 .. m-1
    best, parent, operations = fill_table(dist[1:, 1:], dist[0, 1:], chunk_entries=chunk_entries)

    full_set = (1 << m) - 1
    closed = best[full_set] + dist[1:, 0]  # C(all, j) + dist(j, depot)
    last = int(np.argmin(closed))
    order = [0] + [node + 1 for node in trace_back(parent, full_set, last)]
    return SolveResult(order=order, cost=float(closed[last]),
                       operations=operations, stats=_stats(n, m, best, parent))

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
