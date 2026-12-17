from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum

from slang.semantic import SemanticFit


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
    mass = fsum(level.fit.specificity for level in levels)
    if not mass:
        return fsum(level.score for level in levels) / len(levels)
    return fsum(level.score * level.fit.specificity for level in levels) / mass
