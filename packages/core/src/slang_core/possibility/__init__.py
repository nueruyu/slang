"""Weighted choices. Equality of projections does not imply equality of evidence."""

from dataclasses import dataclass
from math import exp

from ._alternatives import Alternatives, combinations, ranked_combinations
from ._budget import EvaluationBudget, Work
from ._novelty import Novelty
from ._selection import ConceptSelectionWeights

__all__ = [
    "ranked_combinations",
    "Alternatives",
    "combinations",
    "EvaluationBudget",
    "Work",
    "ConceptSelectionWeights",
    "Novelty",
    "Evidence",
    "Support",
]


@dataclass(frozen=True)
class Evidence:
    affinities: tuple[float, ...]
    confidence: float = 1.0
    gains: frozenset[tuple[str | int, float]] = frozenset()
    log_prior: float = 0.0

    @property
    def references(self) -> frozenset[int]:
        """Addresses retained by replayable evidence, if any."""
        return frozenset()


@dataclass(frozen=True)
class Support:
    """Weight and evidence for one interpretation path."""

    log_weight: float = 0.0
    evidence: frozenset[Evidence] = frozenset()

    @property
    def weight(self) -> float:
        return exp(self.log_weight)

    def combine(self, other: "Support") -> "Support":
        """Extend a single path with evidence from its next observation."""
        return Support(
            self.log_weight + other.log_weight, self.evidence | other.evidence
        )
