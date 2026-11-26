"""Genetic algorithm (GA) for the playlist problem: evolve a population of playing orders.

The GA never builds an answer step by step. It keeps a population of complete
playlists and improves them over many generations, the way the course's
binary-string example does, with the pieces swapped for ones that work on orders:

  chromosome   a permutation of the song indices 0..n-1: one playing order.
               (The class example used a string of bits.)
  fitness      the order's total transition cost (src/common/cost.py, the sum of its
               n - 1 transitions). LOWER IS BETTER: we minimize it. The class example
               maximized the number of 1s, so every "higher fitness wins" there is
               "lower cost wins" here.
  selection    tournament selection: pick `tournament_size` individuals at random
               (with replacement) and keep the cheapest [Miller & Goldberg 1995].
  crossover    order crossover, OX1 [Davis 1985, as described by Larrañaga et al.
               1999, section 4.3.3]: copy a slice of parent 1, then fill the other
               positions with the missing songs in the order parent 2 plays them.
               Happens with probability `crossover_rate`; otherwise the child is a
               copy of parent 1.
  mutation     simple inversion [Holland 1975, as described by Larrañaga et al. 1999, p. 150]:
               reverse a random segment of the order in place. Each child gets one
               inversion with probability `mutation_rate` ("the chance that a child
               gets one inversion", proposal section 7).
  elitism      the `elite_count` cheapest orders are copied unchanged into the next
               generation, so the best cost can never get worse.
  stopping     after `max_generations` generations, or earlier once `patience`
               generations in a row have not improved the best cost.

Why not the class example's operators? Single-point crossover and bit-flip mutation
would break a permutation. Gluing the head of one order to the tail of another can
play a song twice and drop another (e.g. [2,0,1,3] + [1,3,2,0] cut after 2 gives
[2,0,2,0]), and "flipping" one song into another does the same. OX1 and inversion
always return a valid order.

Randomness: every random choice comes from one numpy.random.Generator made from
`seed`, drawn in a fixed order each generation, so the same seed (on the same NumPy
version) always gives exactly the same run. seed=None gives a different run each time.

Operation count: `operations` = fitness evaluations = population_size for the random
first generation + (population_size - elite_count) new children per generation. The
elites' costs are already known, so they are not evaluated again.

Speed: the operators work on the whole batch of children at once with NumPy arrays
(one row per individual) instead of one child at a time in Python. They give exactly
the same children as the plain one-at-a-time versions (tests/test_genetic.py checks
this against a straightforward Python OX1), about 3x faster overall.
"""

from __future__ import annotations

import numpy as np

from src.common.cost import path_cost
from src.common.result import SolveResult

# --- parameters (proposal section 7) ------------------------------------------------
DEFAULT_POPULATION_SIZE = 100
DEFAULT_TOURNAMENT_SIZE = 3
DEFAULT_CROSSOVER_RATE = 0.9
DEFAULT_ELITE_COUNT = 2
DEFAULT_MAX_GENERATIONS = 3000
# Chosen by the pilot study (experiments/ga_pilot.py, results in
# experiments/ga_settings.json and results/raw_data/ga_pilot.csv) by its pre-registered
# rule. Patience 400 was the largest value in the pilot grid.
DEFAULT_MUTATION_RATE = 0.5
DEFAULT_PATIENCE = 400

# A new best must beat the old one by more than this to count as an improvement.
# Costs are sums of up to ~100 transitions, so floating-point rounding differences are
# around 1e-12; without a tolerance, an order and its reverse (same cost on paper) could
# look like an "improvement" and reset the patience counter.
IMPROVEMENT_TOLERANCE = 1e-9


# --- the pieces of one generation ----------------------------------------------------
def random_population(rng: np.random.Generator, population_size: int, n: int) -> np.ndarray:
    """`population_size` random playing orders of songs 0..n-1, one per row."""
    identity = np.tile(np.arange(n), (population_size, 1))
    return rng.permuted(identity, axis=1)  # shuffles each row independently


def evaluate(cost: np.ndarray, population: np.ndarray) -> np.ndarray:
    """Fitness of every order in the population: its total transition cost (lower is better).

    Row r's cost is cost[o0, o1] + cost[o1, o2] + ... for that row's order o. The fancy
    index cost[population[:, :-1], population[:, 1:]] looks up all n - 1 transitions of
    every row at once.
    """
    return cost[population[:, :-1], population[:, 1:]].sum(axis=1)


def tournament_select(costs: np.ndarray, contestants: np.ndarray) -> np.ndarray:
    """Winner of each tournament: the contestant with the lowest cost.

    contestants  (tournaments x tournament_size) indices into the population, drawn
                 at random with replacement (so one individual can be drawn twice)
    Returns one population index per tournament. On a tie, the contestant drawn first
    wins (np.argmin returns the first minimum), as in the class example's strict `>`.
    """
    winner_column = np.argmin(costs[contestants], axis=1)
    return contestants[np.arange(len(contestants)), winner_column]


def order_crossover(
    parents1: np.ndarray, parents2: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    """Order crossover (OX1), one child per row: child r from parents1[r] and parents2[r].

    For one pair, with the slice = positions starts[r] .. ends[r] - 1:
      1. The child gets parent 1's slice, at the same positions.
      2. Read parent 2 starting just after the slice (position `end`), wrapping around
         to the front, and skip the songs already in the slice.
      3. Write those songs, in that order, into the child's empty positions, also
         starting just after the slice and wrapping around.

    Example (songs 0-7, slice = positions 3..5):
        parent 1  0 1 2 [3 4 5] 6 7
        parent 2  3 7 5  1 6 0  2 4
        step 1    . . .  3 4 5  . .
        step 2    parent 2 read from position 6: 2 4 3 7 5 1 6 0 -> drop 3, 4, 5 -> 2 7 1 6 0
        step 3    positions 6, 7, 0, 1, 2 get 2, 7, 1, 6, 0
        child     1 6 0  3 4 5  2 7
    The child keeps a run of parent 1's transitions and parent 2's relative order of
    everything else, and is always a valid order (each song exactly once).

    All rows are done at once with NumPy; the comments name the step each line does.
    """
    rows, n = parents1.shape
    row = np.arange(rows)[:, None]  # column vector, broadcasts against positions
    position = np.arange(n)[None, :]  # row vector 0..n-1

    # Step 1: copy the slice. in_slice[r, p] says whether position p is in row r's slice.
    in_slice = (position >= starts[:, None]) & (position < ends[:, None])
    children = np.where(in_slice, parents1, -1)  # -1 = still empty

    # Mark, by song, which songs the slice already placed: song parents1[r, p] is
    # taken exactly when position p is in the slice.
    song_taken = np.zeros((rows, n), dtype=bool)
    song_taken[row, parents1] = in_slice

    # Step 2: the positions end, end+1, ..., n-1, 0, 1, ..., end-1 (wrapping around),
    # parent 2's songs in that order, and the ones that are not taken yet.
    wrapped_positions = (position + ends[:, None]) % n
    parent2_from_end = parents2[row, wrapped_positions]
    songs_to_place = parent2_from_end[~song_taken[row, parent2_from_end]]

    # Step 3: the empty positions in the same wrapped order. Boolean indexing flattens
    # row by row, and each row has exactly n - slice_length songs to place and the
    # same number of empty positions, so the k-th song of a row lands in its k-th spot.
    empty_positions = wrapped_positions[~in_slice[row, wrapped_positions]]
    row_of_each = np.repeat(np.arange(rows), n - (ends - starts))
    children[row_of_each, empty_positions] = songs_to_place
    return children


def simple_inversion(orders: np.ndarray, firsts: np.ndarray, lasts: np.ndarray) -> np.ndarray:
    """Simple inversion mutation: reverse positions firsts[r]..lasts[r] (inclusive) of row r.

    Example: [0 1 2 3 4 5] with first = 1, last = 4 -> [0 4 3 2 1 5].
    On a playlist this changes at most two transitions (the ones into and out of the
    segment); every transition inside the segment is the same pair of songs, just
    played in the other direction, which costs the same because the cost is symmetric.
    That is the "2-opt" move of TSP local search.

    Position p inside the segment takes its song from position first + last - p (its
    mirror image); positions outside the segment keep their song.
    """
    position = np.arange(orders.shape[1])[None, :]
    inside = (position >= firsts[:, None]) & (position <= lasts[:, None])
    source = np.where(inside, firsts[:, None] + lasts[:, None] - position, position)
    return np.take_along_axis(orders, source, axis=1)


def two_distinct_points(rng: np.random.Generator, count: int, choices: int):
    """`count` random pairs of different numbers from 0..choices-1, as (smaller, larger) arrays.

    Every unordered pair is equally likely: the first number is uniform, and the second
    is uniform over the other choices - 1 numbers (draw from one fewer and skip the first).
    """
    first = rng.integers(0, choices, size=count)
    second = rng.integers(0, choices - 1, size=count)
    second += second >= first  # skip over `first`, so the two always differ
    return np.minimum(first, second), np.maximum(first, second)


# --- the algorithm -------------------------------------------------------------------
def _check_arguments(cost, population_size, tournament_size, crossover_rate, mutation_rate,
                     elite_count, max_generations, patience) -> None:
    """Raise ValueError for a non-square matrix or a parameter outside its valid range."""
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"cost must be a square matrix, got shape {cost.shape}")
    if population_size < 1:
        raise ValueError(f"population_size must be at least 1, got {population_size}")
    if not 0 <= elite_count < population_size:
        raise ValueError(f"elite_count must be 0..population_size-1 (at least one child per "
                         f"generation), got {elite_count} with population {population_size}")
    if tournament_size < 1:
        raise ValueError(f"tournament_size must be at least 1, got {tournament_size}")
    for name, rate in (("crossover_rate", crossover_rate), ("mutation_rate", mutation_rate)):
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {rate}")
    if max_generations < 0:
        raise ValueError(f"max_generations must be at least 0, got {max_generations}")
    if patience is not None and patience < 1:
        raise ValueError(f"patience must be at least 1 (or None for no early stop), got {patience}")


def genetic_algorithm(
    cost,
    *,
    population_size: int = DEFAULT_POPULATION_SIZE,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    elite_count: int = DEFAULT_ELITE_COUNT,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    patience: int | None = DEFAULT_PATIENCE,
    seed: int | None = None,
    record_history: bool = True,
) -> SolveResult:
    """Search for a cheap playing order with a genetic algorithm (see the module docstring).

    cost             n x n transition-cost matrix (NumPy array)
    population_size  playing orders per generation
    tournament_size  contestants per tournament (more = stronger pull toward the best)
    crossover_rate   chance that a child comes from OX1 rather than copying parent 1
    mutation_rate    chance that a child gets one simple inversion
    elite_count      cheapest orders copied unchanged into the next generation
    max_generations  hard limit on generations after the random first one
    patience         stop once this many generations in a row have not improved the
                     best cost (None = never stop early)
    seed             seed for numpy.random.default_rng; same seed -> same run
    record_history   keep the best cost of every generation in stats

    Returns a SolveResult whose `operations` is the number of fitness evaluations and
    whose `stats` holds:
      generations         generations run after the random first one (generation 0)
      evaluations         fitness evaluations (= operations)
      stopped_by          "patience", "max_generations", or "trivial" (n <= 1)
      best_generation     the generation in which the returned order was first found
      best_cost_history   (if record_history) the lowest cost in the population at
                          generations 0, 1, ..., generations
      seed, parameters    what the run was given, for the record

    Not guaranteed to be optimal: it is a heuristic (it samples a tiny fraction of the
    n!/2 orders). For n <= 1 the only order is returned at once; for n = 2 and 3 the
    random first generation almost surely already contains the best order.
    """
    cost = np.asarray(cost, dtype=np.float64)
    _check_arguments(cost, population_size, tournament_size, crossover_rate, mutation_rate,
                     elite_count, max_generations, patience)
    n = cost.shape[0]
    parameters = {
        "population_size": population_size, "tournament_size": tournament_size,
        "crossover_rate": crossover_rate, "mutation_rate": mutation_rate,
        "elite_count": elite_count, "max_generations": max_generations, "patience": patience,
    }

    if n <= 1:  # zero songs or one song: the only order, nothing to search or evaluate
        stats = {"generations": 0, "evaluations": 0, "stopped_by": "trivial",
                 "best_generation": 0, "seed": seed, "parameters": parameters}
        if record_history:
            stats["best_cost_history"] = [0.0]
        return SolveResult(order=list(range(n)), cost=0.0, operations=0, stats=stats)

    rng = np.random.default_rng(seed)
    children_per_generation = population_size - elite_count

    # Generation 0: random playing orders, all evaluated.
    population = random_population(rng, population_size, n)
    costs = evaluate(cost, population)
    evaluations = population_size

    best_index = int(np.argmin(costs))
    best_cost = float(costs[best_index])
    best_order = population[best_index].copy()
    best_generation = 0
    history = [best_cost] if record_history else None

    generation = 0
    generations_without_improvement = 0
    stopped_by = "max_generations"  # unless patience runs out first
    while generation < max_generations:
        generation += 1

        # 1. Elitism: remember the cheapest orders (ties: lower index) to carry over.
        elite = np.argsort(costs, kind="stable")[:elite_count]

        # 2. Selection: two tournaments per child, one for each parent.
        contestants = rng.integers(0, population_size,
                                   size=(2, children_per_generation, tournament_size))
        parents1 = population[tournament_select(costs, contestants[0])]
        parents2 = population[tournament_select(costs, contestants[1])]

        # 3. Crossover: OX1 for a random `crossover_rate` share of the children; the
        #    rest start as copies of parent 1. Slice cut points: two different
        #    boundaries out of 0..n, so the slice holds 1 to n songs.
        crosses = rng.random(children_per_generation) < crossover_rate
        starts, ends = two_distinct_points(rng, children_per_generation, n + 1)
        children = parents1.copy()
        children[crosses] = order_crossover(parents1[crosses], parents2[crosses],
                                            starts[crosses], ends[crosses])

        # 4. Mutation: one simple inversion for a random `mutation_rate` share of the
        #    children. Two different positions, so the segment has at least 2 songs and
        #    the order really changes.
        mutates = rng.random(children_per_generation) < mutation_rate
        firsts, lasts = two_distinct_points(rng, children_per_generation, n)
        children[mutates] = simple_inversion(children[mutates], firsts[mutates], lasts[mutates])

        # 5. Replacement: the next generation is the elites plus the new children. Only
        #    the children need evaluating; the elites' costs are already known.
        child_costs = evaluate(cost, children)
        evaluations += children_per_generation
        population = np.concatenate([population[elite], children])
        costs = np.concatenate([costs[elite], child_costs])

        # 6. Did the best cost improve? Then reset the patience counter.
        generation_best = int(np.argmin(costs))
        if costs[generation_best] < best_cost - IMPROVEMENT_TOLERANCE:
            best_cost = float(costs[generation_best])
            best_order = population[generation_best].copy()
            best_generation = generation
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1
        if record_history:
            history.append(float(costs[generation_best]))

        # 7. Stop early once `patience` generations in a row brought no improvement.
        if patience is not None and generations_without_improvement >= patience:
            stopped_by = "patience"
            break

    order = [int(song) for song in best_order]
    stats = {
        "generations": generation,
        "evaluations": evaluations,
        "stopped_by": stopped_by,
        "best_generation": best_generation,
        "seed": seed,
        "parameters": parameters,
    }
    if record_history:
        stats["best_cost_history"] = history
    # Recompute the cost left to right with path_cost so it matches the other solvers
    # bit for bit (NumPy's row sums can differ in the last digit).
    return SolveResult(order=order, cost=path_cost(cost, order), operations=evaluations, stats=stats)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
