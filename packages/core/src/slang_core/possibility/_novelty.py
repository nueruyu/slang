"""Allocate existing/new mass before distributing it among interpretations."""

from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class Novelty:
    floor: float = 0.05

    def __post_init__(self):
        if not isfinite(self.floor) or not 0 < self.floor < 1:
            raise ValueError("Novelty must be strictly between zero and one")

    def weights(self, scores: tuple[float, ...]) -> tuple[float, tuple[float, ...]]:
        """Return new mass and individual existing masses, summing to one.

        The maximum sets the existing/new odds. Candidate count affects only
        the allocation *within* existing mass. Scores describe requirements
        before inferred attributes are added.
        """
        if any(not isfinite(s) or not 0 <= s <= 1 for s in scores):
            raise ValueError("Operand fitness must be in [0, 1]")
        if not scores:
            return 1.0, ()
        scale = 1 - self.floor
        best = max(scores)
        old = self.floor + scale * best
        new = self.floor + scale * (1 - best)
        total = old + new
        relative = tuple(self.floor + scale * s for s in scores)
        subtotal = fsum(relative)
        return new / total, tuple(old / total * r / subtotal for r in relative)
