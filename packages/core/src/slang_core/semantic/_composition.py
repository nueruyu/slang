"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._concept import Concept
from ._vector import SemanticVector


@dataclass(frozen=True)
class Effect:
    kind: str
    target: str | int | Composition | None
    attribute: str
    value: str | int | Composition | None = None

    @property
    def key(self):
        return self.target, self.attribute


@dataclass(frozen=True)
class Composition:
    labels: frozenset[str]
    changes: frozenset[Effect] = frozenset()

    def __post_init__(self):
        if isinstance(self.labels, str):
            raise ValueError("Expected a label set")
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "changes", frozenset(self.changes))

    @property
    def properties(self) -> frozenset[tuple[str, str]]:
        return frozenset(
            (p.attribute, p.value) for p in self.changes if p.kind == "include"
        )

    def modified(self, axis: str, value: str, action: str = "include") -> "Composition":
        # Independent member updates commute. For the same member, the
        # outer expression observes the result of the inner expression.
        change = Effect(action, None, axis, value)
        if change in self.changes:
            return self
        remaining = frozenset(
            p for p in self.changes if (p.attribute, p.value) != (axis, value)
        )
        return Composition(self.labels, remaining | {change})

    def materialize(self, id: str | int) -> Concept:
        attributes = {}
        for axis, value in self.properties:
            attributes.setdefault(axis, set()).add(value)
        exclusions = frozenset(
            (edit.attribute, edit.value) for edit in self.changes if edit.kind == "remove"
        )
        return Concept(id, self.labels, attributes=attributes, exclusions=exclusions)

    def parent_links(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
