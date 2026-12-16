from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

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
        if not 0 <= self.coverage <= 1 or (self.agreement is None) != (self.coverage == 0):
            raise ValueError("Agreement requires nonzero coverage in (0, 1]")
        if self.agreement is not None and not 0 <= self.agreement <= 1:
            raise ValueError("Semantic agreement must be in [0, 1]")

    @property
    def score(self) -> float:
        return (self.agreement or 0.0) * self.coverage

    @classmethod
    def compare(
        cls, actual: SemanticVector, expected: SemanticVector,
        weights: Mapping[str, float] | None = None,
    ) -> "SemanticFit":
        known = actual.coordinates.keys() & expected.coordinates.keys()
        if not known:
            return cls(None, 0.0)
        axes = sorted(known)
        mass = sum(weights[a] for a in axes) if weights is not None else 0.0
        # A zero-mass overlap still has observable agreement, but no specificity.
        errors = sum(
            (weights[a] if mass else 1.0) * (actual.coordinates[a] - expected.coordinates[a]) ** 2
            for a in axes
        )
        return cls(
            1 - errors / (mass or len(axes)),
            len(axes) / len(expected.coordinates),
            mass / len(axes),
        )

    @property
    def support(self) -> float:
        """Weight compatibility by the informativeness of the observed overlap."""
        return self.score * specificity_factor(self.specificity)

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


# Provisional bound for temporal matching. See docs/multiscale-inference.md.
_SPECIFICITY_DISCOUNT = 0.1


def specificity_factor(specificity: float) -> float:
    """Bound the effect of specificity when comparing independent patterns."""
    return 1 - _SPECIFICITY_DISCOUNT * (1 - specificity)
