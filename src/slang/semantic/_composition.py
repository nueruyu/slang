"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._concept import Concept
from ._vector import SemanticVector


@dataclass(frozen=True)
class Exclusion:
    role: str
    value: str | Composition | Exclusion


@dataclass(frozen=True)
class Property:
    axis: str
    value: str | Exclusion


@dataclass(frozen=True)
class Composition:
    labels: frozenset[str]
    properties: frozenset[tuple[str, str | Exclusion]] = frozenset()

    def __post_init__(self):
        if isinstance(self.labels, str) or not self.labels:
            raise ValueError("Expected a nonempty label set")
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "properties", frozenset(self.properties))

    def modified(self, axis: str, value: str | Exclusion) -> "Composition":
        return Composition(self.labels, self.properties | {(axis, value)})

    def vector(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
