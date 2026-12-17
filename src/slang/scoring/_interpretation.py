from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum

from slang.semantic import SemanticFit

from ._support import weighted_mean


@dataclass(frozen=True)
class ResolutionEvidence:
    depth: int
    fit: SemanticFit
    score: float

    @classmethod
    def combine(
        cls, depth: int, parts: Sequence[tuple[SemanticFit, float, float]],
    ) -> "ResolutionEvidence":
        """Pool observed fits by surrounding support, preserving its absolute scale."""
        fit = SemanticFit.combine((fit, support * importance) for fit, support, importance in parts)
        # Each pattern contributes its surrounding support exactly once.
        mass = fsum(importance for _, _, importance in parts)
        score = fsum(fit.support * support * importance for fit, support, importance in parts)
        return cls(depth, fit, score / mass)


def interpretation_score(levels: Sequence[ResolutionEvidence]) -> float:
    """Weight each resolution by its information, independent of pattern count."""
    return weighted_mean([(level.score, level.fit.specificity) for level in levels])


def assignment_support(scores: Sequence[float], positions: int, continuation: float) -> float:
    """Compare complete paths at the decision boundary, preserving individual scores."""
    return continuation * fsum(scores) / positions if positions else continuation
