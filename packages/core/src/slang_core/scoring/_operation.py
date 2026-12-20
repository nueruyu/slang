from dataclasses import dataclass
from math import fsum

from slang_core.common import log_sum_exp
from slang_core.semantic import (
    Composition,
    Meaning,
    TurnProjections,
    branch_affinity,
)

from ._meaning import meaning_affinity


def _attribute_affinity(projections, left, right, axis):
    a = projections.attribute(left, axis)
    if not a.coordinates:
        return None
    b = projections.attribute(right, axis)
    if not b.coordinates:
        return None
    space = projections.space
    return space.comparison.affinity(a, b, space.weights)


@dataclass(frozen=True)
class Comparison:
    left: str | Composition
    right: str | Composition
    axis: str | None
    affinity: float
    importance: float = 1.0

    @classmethod
    def connection(cls, projections, left, right, weights=(), operand=None):
        """Measure a connection at corresponding resolutions, or along selected axes."""
        # Attribute-bearing sources constrain their declared dimensions. A
        # common ancestor outside those dimensions says nothing about the edit.
        if weights:
            return tuple(
                cls(left, right, axis, score, weight)
                for axis, weight in weights
                if (score := cls._axis_score(projections, left, right, axis, operand))
                is not None
            )
        if isinstance(left, str) and (properties := projections.space.properties(left)):
            return tuple(
                c
                for axis in sorted({k for k, _ in properties})
                if (c := cls.compare(projections, left, right, axis)) is not None
            )
        space = projections.space
        a = Meaning.from_term(space, left)
        b = operand if operand is not None else Meaning.from_term(space, right)
        if not a.levels or not b.levels:
            return ()
        return (cls(left, right, None, meaning_affinity(space, a, b)),)

    @staticmethod
    def _axis_score(projections, left, right, axis, operand):
        space = projections.space
        if (score := _attribute_affinity(projections, left, right, axis)) is not None:
            return score
        a = Meaning.from_term(space, left).branch(space, axis)
        b = (
            operand if operand is not None else Meaning.from_term(space, right)
        ).branch(space, axis)
        if not a.levels or not b.levels:
            return None
        return meaning_affinity(space, a, b)

    @classmethod
    def compare(
        cls,
        projections: TurnProjections,
        left: str | Composition,
        right: str | Composition,
        axis: str,
    ) -> "Comparison | None":
        """Measure context without deciding which readings can execute."""
        if (score := _attribute_affinity(projections, left, right, axis)) is not None:
            return cls(left, right, axis, score)
        if isinstance(left, str) and isinstance(right, str):
            score = branch_affinity(projections.space, left, right, axis)
        else:
            score = branch_affinity(
                projections.space,
                projections.comparison_vector(left),
                projections.comparison_vector(right),
                axis,
            )
        return None if score is None else cls(left, right, axis, score)


def log_score(
    log_prior: float, comparisons: tuple[Comparison, ...], confidence: float
) -> float:
    """Combine each distinct observation once, independent of its derivations."""
    return log_prior + confidence * fsum(
        c.affinity * c.importance for c in dict.fromkeys(comparisons)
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
