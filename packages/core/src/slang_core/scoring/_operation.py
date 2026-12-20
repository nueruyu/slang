from dataclasses import dataclass
from math import fsum

from slang_core.common import log_sum_exp
from slang_core.semantic import (
    Composition,
    TurnProjections,
    branch_affinity,
    comparison_specificity,
    shared_levels,
)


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
    def connection(cls, projections, left, right, weights=()):
        """Measure a connection at corresponding resolutions, or along selected axes."""
        # Attribute-bearing sources constrain their declared dimensions. A
        # common ancestor outside those dimensions says nothing about the edit.
        if weights:
            return tuple(
                cls(left, right, axis, score, weight)
                for axis, weight in weights
                if (score := cls._axis_score(projections, left, right, axis))
                is not None
            )
        if isinstance(left, str) and (properties := projections.space.properties(left)):
            return tuple(
                c
                for axis in sorted({k for k, _ in properties})
                if (c := cls.compare(projections, left, right, axis)) is not None
            )
        a, b = projections.comparison_vector(left), projections.comparison_vector(right)
        if not a.coordinates or not b.coordinates:
            return ()
        space = projections.space
        levels = zip(space.abstraction_levels(a), space.abstraction_levels(b))
        scores = [
            space.comparison.affinity(x, y, space.weights)
            * comparison_specificity(x, y, space.weights)
            for x, y in levels
            if x.coordinates and y.coordinates
        ]
        return (cls(left, right, None, fsum(scores) / len(scores)),) if scores else ()

    @staticmethod
    def _axis_score(projections, left, right, axis):
        space = projections.space
        if (score := _attribute_affinity(projections, left, right, axis)) is not None:
            return score
        levels = shared_levels(
            space,
            projections.comparison_vector(left),
            projections.comparison_vector(right),
            axis,
        )
        fits = [
            (
                space.comparison.affinity(x, y, space.weights),
                comparison_specificity(x, y, space.weights),
            )
            for x, y in levels
        ]
        mass = fsum(weight for _, weight in fits)
        if not mass:
            return 0.0 if fits else None
        return fsum(score * weight for score, weight in fits) / mass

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
