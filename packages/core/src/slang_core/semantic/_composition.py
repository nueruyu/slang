"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._concept import Concept
from ._vector import SemanticVector


@dataclass(frozen=True)
class Property:
    axis: str
    value: str
    action: str = "include"


@dataclass(frozen=True)
class Composition:
    labels: frozenset[str]
    changes: frozenset[Property] = frozenset()

    def __post_init__(self):
        if isinstance(self.labels, str):
            raise ValueError("Expected a label set")
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "changes", frozenset(self.changes))

    @property
    def properties(self) -> frozenset[tuple[str, str]]:
        return frozenset(
            (p.axis, p.value) for p in self.changes if p.action == "include"
        )

    def modified(self, axis: str, value: str, action: str = "include") -> "Composition":
        # Independent member updates commute. For the same member, the
        # outer expression observes the result of the inner expression.
        change = Property(axis, value, action)
        if change in self.changes:
            return self
        remaining = frozenset(
            p for p in self.changes if (p.axis, p.value) != (axis, value)
        )
        return Composition(self.labels, remaining | {change})

    def vector(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
