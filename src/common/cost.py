"""The transition cost between two songs, the cost matrix, and the cost of a playing order.

Every pair of songs gets a score from 0 (seamless) to 100 (jarring), made of three parts:

  tempo   up to 40  relative BPM gap; half or double tempo counts as a match, and a
                    gap of 16% or more gets the full 40
  key     up to 35  steps apart on the Camelot wheel; 0 or 1 step (same key, a
                    neighbor, or the relative major/minor) is free, and each further
                    step adds a sixth of the 35
  energy  up to 25  25 x the difference in Spotify energy (each energy is 0 to 1)

The cost of a playing order is the sum of its n - 1 transition costs. That is the
quantity every algorithm minimizes. The algorithms never see songs, only the
n x n cost matrix, so they would work unchanged on any symmetric distance matrix
(for example the TSPLIB benchmark files).
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from src.common.camelot import camelot_steps

# --- weights and thresholds (the proposal's Section 1) -------------------------------
TEMPO_WEIGHT = 40.0
KEY_WEIGHT = 35.0
ENERGY_WEIGHT = 25.0
MAX_TRANSITION_COST = TEMPO_WEIGHT + KEY_WEIGHT + ENERGY_WEIGHT  # = 100

# A relative tempo gap of 16% or more gets the full tempo penalty; smaller gaps get a
# proportional share (8% -> half of 40 = 20).
TEMPO_FULL_PENALTY_GAP = 0.16
# Playing the other song at half, normal or double speed: 64 BPM and 128 BPM match,
# because a DJ can count one beat of the slower song against two of the faster one.
TEMPO_MULTIPLIERS = (0.5, 1.0, 2.0)

# Camelot steps that cost nothing (0 = same key; 1 = neighbor or relative major/minor).
KEY_FREE_STEPS = 1
# Each step beyond the free one adds 1/6 of KEY_WEIGHT. The farthest key on the wheel is
# 7 steps away (6 around the clock + 1 letter change), i.e. 6 paid steps = the full 35.
KEY_STEPS_TO_FULL_PENALTY = 6


class CostComponents(NamedTuple):
    """The three parts of one transition cost; `total` is what the algorithms use."""

    tempo: float
    key: float
    energy: float

    @property
    def total(self) -> float:
        return self.tempo + self.key + self.energy


def tempo_gap(tempo_a: float, tempo_b: float) -> float:
    """Relative gap between two tempos, allowing half and double time.

    For each multiplier m in (0.5, 1, 2) compare tempo_a with m x tempo_b, measure the
    difference relative to the larger of the two, and keep the smallest result.
    0.0 means a perfect match; 0.25 means the closer tempo is 25% away.

    >>> tempo_gap(128.0, 64.0)    # double time: a match
    0.0
    """
    if tempo_a <= 0 or tempo_b <= 0:
        raise ValueError("tempos must be positive (zero-tempo tracks are dropped when loading)")
    # The multipliers are closed under 1/m (1/2 <-> 2), so the formula is symmetric in
    # the two songs. Putting the tempos in a fixed order also makes it symmetric in
    # floating point, so cost(a, b) == cost(b, a) exactly, not just to 15 digits.
    slower, faster = sorted((tempo_a, tempo_b))
    return min(
        abs(slower - multiplier * faster) / max(slower, multiplier * faster)
        for multiplier in TEMPO_MULTIPLIERS
    )


def tempo_penalty(tempo_a: float, tempo_b: float) -> float:
    """Tempo part of the cost: 0 to TEMPO_WEIGHT, growing linearly up to a 16% gap."""
    gap = tempo_gap(tempo_a, tempo_b)
    return TEMPO_WEIGHT * min(gap / TEMPO_FULL_PENALTY_GAP, 1.0)


def key_penalty(camelot_a: str, camelot_b: str) -> float:
    """Key part of the cost: 0 for 0-1 Camelot steps, then KEY_WEIGHT/6 per extra step."""
    steps = camelot_steps(camelot_a, camelot_b)
    paid_steps = max(steps - KEY_FREE_STEPS, 0)
    return KEY_WEIGHT * min(paid_steps / KEY_STEPS_TO_FULL_PENALTY, 1.0)


def energy_penalty(energy_a: float, energy_b: float) -> float:
    """Energy part of the cost: ENERGY_WEIGHT x the energy difference (0 to 25)."""
    return ENERGY_WEIGHT * abs(energy_a - energy_b)


def cost_components(song_a, song_b) -> CostComponents:
    """Return the tempo, key and energy parts of the transition between two songs.

    A song is anything with `tempo`, `camelot` and `energy` attributes (normally a
    `src.common.dataset.Song`).
    """
    return CostComponents(
        tempo=tempo_penalty(song_a.tempo, song_b.tempo),
        key=key_penalty(song_a.camelot, song_b.camelot),
        energy=energy_penalty(song_a.energy, song_b.energy),
    )


def transition_cost(song_a, song_b) -> float:
    """Cost of playing song_b right after song_a: 0 (seamless) to 100 (jarring).

    Symmetric: transition_cost(a, b) == transition_cost(b, a).
    """
    return cost_components(song_a, song_b).total


def cost_matrix(songs: Sequence) -> np.ndarray:
    """Build the n x n matrix of transition costs between every pair of songs.

    Entry [i, j] is transition_cost(songs[i], songs[j]). The matrix is float64,
    symmetric, and has zeros on the diagonal. Only the upper triangle is computed
    (n(n-1)/2 pairs) and then mirrored.
    """
    n = len(songs)
    matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i, j] = matrix[j, i] = transition_cost(songs[i], songs[j])
    return matrix


def path_cost(cost: np.ndarray, order: Sequence[int]) -> float:
    """Total cost of playing the songs in `order`: the sum of its n - 1 transitions.

    `order` lists song indices (rows of `cost`), e.g. [2, 0, 1, 3]. The playlist does
    not loop back to the first song, so there is no closing transition. Transitions
    are added left to right, so every caller gets bit-for-bit the same total.
    """
    total = 0.0
    for current_song, next_song in zip(order, order[1:]):
        total += float(cost[current_song, next_song])
    return total

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
