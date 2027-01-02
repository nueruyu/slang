"""Concept-recognition factors, independent of the number of alternatives."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Novelty:
    floor: float = 0.05

    def __post_init__(self):
        if not isfinite(self.floor) or not 0 < self.floor < 1:
            raise ValueError("Novelty must be strictly between zero and one")

    def existing(self, fitness: float) -> float:
        if not isfinite(fitness) or not 0 <= fitness <= 1:
            raise ValueError("Operand fitness must be in [0, 1]")
        return self.floor + (1 - self.floor) * fitness

    def new(self, best: float) -> float:
        return self.existing(1 - best)

    def weights(self, scores: tuple[float, ...]) -> tuple[float, tuple[float, ...]]:
        """Return raw new and existing factors; normalize only completed worlds."""
        existing = tuple(self.existing(score) for score in scores)
        return self.new(max(scores, default=0)), existing
