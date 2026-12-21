"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace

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
    key: Hashable = None
    sources: frozenset[str] = frozenset({"memory"})

    def __post_init__(self):
        if isinstance(self.labels, str):
            raise ValueError("Expected a label set")
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "changes", frozenset(self.changes))
        object.__setattr__(self, "sources", frozenset(self.sources))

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
        return replace(self, changes=remaining | {change})

    def vector(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        """Direct label coordinates only. Meaning.from_term also projects attributes."""
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
