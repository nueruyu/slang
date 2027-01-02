from dataclasses import dataclass

from slang_core.models.semantic._composition import Composition
from slang_core.models.semantic._match import match_terms
from slang_core.models.semantic._space import TurnProjections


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
        """Retain requested axes, including those not yet supplied by a parent."""
        return tuple(
            cls.compare(projections, left, right, axis, weight)
            or cls(left, right, axis, 0.0, weight, 0.0)
            for axis, weight in weights or ((None, 1.0),)
        )

    @classmethod
    def compare(
        cls,
        projections: TurnProjections,
        left: str | Composition,
        right: str | Composition,
        axis: str | None = None,
        importance: float = 1.0,
    ) -> "Comparison | None":
        fit = match_terms(projections, left, right, axis)
        if fit is None:
            return None
        return cls(left, right, axis, fit.score, importance, fit.specificity)
