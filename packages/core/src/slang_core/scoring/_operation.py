from dataclasses import dataclass
from math import fsum

from slang_core.common import log_sum_exp
from slang_core.semantic import Composition, TurnProjections, match_terms


@dataclass(frozen=True)
class Comparison:
    left: str | Composition
    right: str | Composition
    axis: str | None
    affinity: float
    importance: float = 1.0
    specificity: float = 1.0

    @property
    def contribution(self) -> float:
        return self.affinity * self.specificity * self.importance

    @classmethod
    def connection(cls, projections, left, right, weights=()):
        """Use declared slots, then source properties, then the whole concept."""
        source = left
        if isinstance(left, Composition) and not left.changes and len(left.labels) == 1:
            (source,) = left.labels
        if not weights and isinstance(source, str):
            properties = projections.space.properties(source)
            if properties:
                return tuple(
                    c
                    for axis in sorted({k for k, _ in properties})
                    if (c := cls.compare(projections, left, right, axis)) is not None
                )
        return tuple(
            cls(left, right, axis, fit.score, weight, fit.specificity)
            for axis, weight in weights or ((None, 1.0),)
            if (fit := match_terms(projections, left, right, axis)) is not None
        )

    @classmethod
    def compare(
        cls,
        projections: TurnProjections,
        left: str | Composition,
        right: str | Composition,
        axis: str,
    ) -> "Comparison | None":
        """Compare the declared features of an operation's context axis."""
        fit = match_terms(projections, left, right, axis, direct=True)
        if fit is None:
            return None
        return cls(left, right, axis, fit.score, specificity=fit.specificity)


def log_score(
    log_prior: float, comparisons: tuple[Comparison, ...], confidence: float
) -> float:
    """Combine each distinct observation once, independent of its derivations."""
    return log_prior + confidence * fsum(
        c.contribution for c in dict.fromkeys(comparisons)
    )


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


def agreement(matches: list[bool]) -> float | None:
    """Symmetric log evidence. Unknown references contribute no evidence."""
    return sum(1.0 if match else -1.0 for match in matches) if matches else None
