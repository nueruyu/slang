"""Cooperative work limits, independent of meanings and numeric weights."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EvaluationBudget:
    relation_seconds: float | None = None
    meaning_seconds: float | None = None
    total_seconds: float | None = None

    def __post_init__(self):
        for value in (
            self.relation_seconds,
            self.meaning_seconds,
            self.total_seconds,
        ):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError("Evaluation time must be finite and nonnegative")
