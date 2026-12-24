"""Score reference choices relative to the strongest option."""

from dataclasses import dataclass
from math import log


@dataclass(frozen=True)
class ReferencePrior:
    uncertainty: float = 0.05

    def __post_init__(self):
        if not 0 < self.uncertainty <= 0.5:
            raise ValueError("Reference uncertainty must be in (0, 0.5]")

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
        # Keep the old fresh/best odds and the relative ordering of known
        # subjects. A tie inherits the parent's full weight on both paths.
        peak = log(max(fresh, existing))
        offset = log(existing) - peak - max(contributions)
        return (log(fresh) - peak, *(offset + score for score in contributions))
