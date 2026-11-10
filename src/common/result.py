"""The result every solver returns, so all algorithms can be compared the same way."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SolveResult:
    """A playing order found by one algorithm, with its cost and how much work it took.

    order       song indices in playing order, e.g. [2, 0, 1, 3]; each of 0..n-1 once
    cost        total transition cost of `order` (sum of its n - 1 transitions)
    operations  the algorithm's own unit of work, counted by the solver. From the
                proposal: orders checked (brute force), table updates (Held-Karp),
                fitness evaluations (genetic algorithm)
    stats       algorithm-specific extras, e.g. {"generations": 412} for the GA or
                {"peak_table_entries": 1310720} for Held-Karp; must be JSON-friendly
    """

    order: list[int]
    cost: float
    operations: int
    stats: dict[str, Any] = field(default_factory=dict)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
