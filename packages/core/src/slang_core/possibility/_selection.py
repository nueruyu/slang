"""Allocate existing/new concept weights using the strongest semantic match."""

from dataclasses import dataclass
from math import log

from slang_core.common import log_sum_exp


@dataclass(frozen=True)
class ConceptSelectionWeights:
    uncertainty: float = 0.05

    def __post_init__(self):
        if not 0 < self.uncertainty <= 0.5:
            raise ValueError("Concept-selection uncertainty must be in (0, 0.5]")

    def log_weights(self, contributions: tuple[float, ...]) -> tuple[float, ...]:
        """Return the fresh path first, followed by the existing paths in order."""
        if not contributions:
            return (0.0,)
        best = max(0.0, max(contributions))
        if best > 1:
            raise ValueError("Semantic contributions must be at most one")
        scale = 1 - 2 * self.uncertainty
        existing = self.uncertainty + scale * best
        fresh = self.uncertainty + scale * (1 - best)
        # Preserve the existing/new odds, then distribute the existing mass.
        # Adding another possible referent must not increase that group's mass.
        total = log(fresh + existing)
        offset = log(existing) - total - log_sum_exp(contributions)
        return (log(fresh) - total, *(offset + score for score in contributions))
