from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from ._vector import SemanticVector


@dataclass(frozen=True)
class TemporalFit:
    """Signed agreement conditional on known evidence, and its coverage."""

    agreement: float | None
    coverage: float

    def __post_init__(self) -> None:
        if not 0 <= self.coverage <= 1 or (self.agreement is None) != (self.coverage == 0):
            raise ValueError("Agreement requires nonzero coverage in (0, 1]")
        if self.agreement is not None and not -1 <= self.agreement <= 1:
            raise ValueError("Temporal agreement must be in [-1, 1]")

    @property
    def score(self) -> float:
        return (self.agreement or 0.0) * self.coverage

    @property
    def membership(self) -> float:
        return (self.coverage + self.score) / 2

    @classmethod
    def compare(cls, actual: SemanticVector, expected: SemanticVector) -> "TemporalFit":
        # Unknown axes reduce coverage, never the observed agreement.
        errors = [
            (actual.coordinates[axis] - value) ** 2
            for axis, value in expected.coordinates.items() if axis in actual.coordinates
        ]
        if not errors:
            return cls(None, 0.0)
        return cls(1 - 2 * sum(errors) / len(errors), len(errors) / len(expected.coordinates))

    @classmethod
    def combine(cls, parts: Iterable[tuple["TemporalFit", float]]) -> "TemporalFit":
        """Pool the defined mass once, including partially observed subgroups."""
        total = known = signed = 0.0
        for fit, weight in parts:
            if not isfinite(weight) or weight <= 0:
                raise ValueError("Expected positive finite importance")
            total += weight
            known += weight * fit.coverage
            signed += weight * fit.score
        return cls(signed / known, known / total) if known else cls(None, 0.0)
