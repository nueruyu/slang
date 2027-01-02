"""Raw existing/new concept factors from semantic comparison."""

from dataclasses import dataclass
from math import isfinite, log


@dataclass(frozen=True)
class ConceptSelectionWeights:
    uncertainty: float = 0.05

    def __post_init__(self):
        if not 0 < self.uncertainty <= 0.5:
            raise ValueError("Concept-selection uncertainty must be in (0, 0.5]")

    def _contribution(self, score: float) -> float:
        if not isfinite(score) or not -1 <= score <= 1:
            raise ValueError("Semantic contributions must be in [-1, 1]")
        return max(0.0, score)

    def log_existing(self, contribution: float) -> float:
        return log(
            self.uncertainty
            + (1 - 2 * self.uncertainty) * self._contribution(contribution)
        )

    def log_new(self, strongest: float) -> float:
        return self.log_existing(1 - self._contribution(strongest))

    def log_weights(self, contributions: tuple[float, ...]) -> tuple[float, ...]:
        """Return raw new and per-candidate factors, without a local softmax."""
        if not contributions:
            return (0.0,)
        existing = tuple(self.log_existing(score) for score in contributions)
        return (self.log_new(max(contributions)), *existing)
