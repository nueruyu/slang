from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

from ._hierarchy import redundant_axes
from ._vector import SemanticVector


@dataclass(frozen=True)
class SemanticFit:
    """Agreement conditional on known evidence, and its coverage."""

    agreement: float | None
    coverage: float
    specificity: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
        if not 0 <= self.coverage <= 1 or (self.agreement is None) != (
            self.coverage == 0
        ):
            raise ValueError("Agreement requires nonzero coverage in (0, 1]")
        if self.agreement is not None and not 0 <= self.agreement <= 1:
            raise ValueError("Semantic agreement must be in [0, 1]")

    @property
    def score(self) -> float:
        return (self.agreement or 0.0) * self.coverage

    @classmethod
    def compare(
        cls,
        actual: SemanticVector,
        expected: SemanticVector,
        weights: Mapping[str, float] | None = None,
    ) -> "SemanticFit":
        known = actual.coordinates.keys() & expected.coordinates.keys()
        redundant = redundant_axes(actual.coordinates, expected.coordinates, weights)
        known -= redundant
        if not known:
            return cls(None, 0.0)
        axes = sorted(known)
        mass = sum(weights[a] for a in axes) if weights is not None else 0.0
        # A zero-mass overlap still has observable agreement, but no specificity.
        errors = sum(
            (weights[a] if mass else 1.0)
            * (actual.coordinates[a] - expected.coordinates[a]) ** 2
            for a in axes
        )
        # A disagreement with an explicit zero still carries information.
        specificity = comparison_specificity(actual, expected, weights)
        return cls(
            max(0.0, 1 - errors / (mass or len(axes))),
            len(axes) / (len(expected.coordinates) - len(redundant)),
            specificity,
        )

    @property
    def support(self) -> float:
        """Keep compatibility independent of the amount of information."""
        return self.score

    @classmethod
    def combine(cls, parts: Iterable[tuple["SemanticFit", float]]) -> "SemanticFit":
        """Pool the defined mass once, including partially observed subgroups."""
        total = known = matched = specific = 0.0
        for fit, weight in parts:
            if not isfinite(weight) or weight <= 0:
                raise ValueError("Expected positive finite importance")
            total += weight
            known += weight * fit.coverage
            matched += weight * fit.score
            specific += weight * fit.coverage * fit.specificity
        if not known:
            return cls(None, 0.0)
        return cls(min(1.0, matched / known), known / total, min(1.0, specific / known))


def comparison_specificity(
    actual: SemanticVector,
    expected: SemanticVector,
    weights: Mapping[str, float] | None,
) -> float:
    """Use symmetric mean activation over known pairs. Missing axes have no vote."""
    if weights is None:
        return 0.0
    a, b = actual.coordinates, expected.coordinates
    redundant = redundant_axes(a, b, weights)
    total = mass = 0.0
    for axis in sorted((a.keys() & b.keys()) - redundant):
        strength = abs(a[axis]) + abs(b[axis])
        total += weights[axis] * strength
        mass += strength
    return total / mass if mass else 0.0
