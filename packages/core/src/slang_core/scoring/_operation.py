from dataclasses import dataclass
from math import fsum

from slang_core.common import log_sum_exp
from slang_core.semantic import Composition, TurnProjections, branch_affinity


@dataclass(frozen=True)
class Comparison:
    left: str | Composition
    right: str | Composition
    axis: str
    affinity: float

    @classmethod
    def compare(
        cls,
        projections: TurnProjections,
        left: str | Composition,
        right: str | Composition,
        axis: str,
    ) -> "Comparison | None":
        """Measure context without deciding which readings can execute."""
        if isinstance(left, str) and isinstance(right, str):
            score = branch_affinity(projections.space, left, right, axis)
        else:
            score = branch_affinity(
                projections.space,
                projections.vector(left),
                projections.vector(right),
                axis,
            )
        return None if score is None else cls(left, right, axis, score)


def log_score(
    log_prior: float, comparisons: tuple[Comparison, ...], confidence: float
) -> float:
    """Combine each distinct observation once, independent of its derivations."""
    return log_prior + confidence * fsum(c.affinity for c in dict.fromkeys(comparisons))


def context_gain(paths: list[tuple[float, float]]) -> float:
    """Log evidence conditional on one subject, marginalizing alternative readings.

    Each path supplies its log prior and this turn's log evidence. Dividing
    out the prior mass prevents repeating a lexical bias on future turns.
    """
    if not any(gain for _, gain in paths):
        return 0.0
    return log_sum_exp(prior + gain for prior, gain in paths) - log_sum_exp(
        prior for prior, _ in paths
    )
