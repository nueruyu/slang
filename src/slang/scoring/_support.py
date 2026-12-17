from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum

from slang.semantic import SemanticFit


@dataclass(frozen=True)
class PatternEvidence:
    """Retain the winning alignment, with link fit separate from semantic cues."""

    pattern: str
    cues: SemanticFit
    target: SemanticFit
    structural_fit: SemanticFit
    strength: float
    prior: float

    @property
    def score(self) -> float:
        support = sequence_support(self.strength, self.structural_fit, self.prior)
        return support * self.target.support


def sequence_support(strength: float, fit: SemanticFit, prior: float) -> float:
    # Structural links supply no semantic specificity.
    return strength * fit.score * prior


def continuation_score(pattern: float, grounding: float) -> float:
    return pattern * (1 + grounding) / 2


def refine(
    estimate: float, detail: float, weight: float,
    coarse_information: float = 1.0, fine_information: float = 1.0,
) -> float:
    """Normalize the policy prior by the information at each resolution."""
    coarse = (1 - weight) * coarse_information
    fine = weight * fine_information
    if coarse + fine == 0:
        return (1 - weight) * estimate + weight * detail
    return (coarse * estimate + fine * detail) / (coarse + fine)


def weighted_mean(values: Sequence[tuple[float, float]]) -> float:
    """Pool measured values, including zero. Fall back to equal votes without information."""
    if not values:
        return 0.0
    mass = fsum(weight for _, weight in values)
    if not mass:
        return fsum(value for value, _ in values) / len(values)
    return fsum(value * weight for value, weight in values) / mass
