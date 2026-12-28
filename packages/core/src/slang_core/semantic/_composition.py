"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from slang_core.common import NEGATED, UNION, Formula, formula, variables

from ._arithmetic import evaluate_field
from ._concept import Concept
from ._vector import SemanticVector


@dataclass(frozen=True)
class Effect:
    kind: Formula
    target: str | int | Composition | None
    attribute: str
    value: str | int | Composition | None = None

    def __post_init__(self):
        if self.kind != "read":
            object.__setattr__(self, "kind", formula(self.kind))

    @property
    def modifies_field(self):
        return "input" in variables(self.kind) and self.kind != "input"

    @property
    def is_union(self):
        return (
            isinstance(self.kind, tuple)
            and self.kind[:2] == ("union", "current")
            and "current" not in variables(self.kind[2])
        )

    @property
    def calculated(self):
        return bool(variables(self.kind) & {"left", "right"})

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
            (p.attribute, p.value) for p in self.changes if p.kind == UNION
        )

    def modifications(self, axis, value, action=UNION, *, concepts=None):
        previous = {
            p.value: (1 if p.kind == UNION else -1)
            for p in self.changes
            if p.attribute == axis
        }
        if concepts is not None and value not in previous:
            inherited = {
                concepts[label].signed_properties(concepts).get((axis, value))
                for label in self.labels
            } - {None}
            if inherited:
                (previous[value],) = inherited
        other = frozenset(p for p in self.changes if p.attribute != axis)
        for row in evaluate_field(
            action, current=SemanticVector(previous), input=SemanticVector({value: 1})
        ):
            changes = frozenset(
                Effect(UNION if sign > 0 else NEGATED, None, axis, key)
                for key, sign in row.coordinates.items()
            )
            yield Composition(self.labels, other | changes)

    def modified(self, axis: str, value: str, action: Formula = UNION) -> "Composition":
        """Single-result convenience for unambiguous constructions."""
        (result,) = self.modifications(axis, value, action)
        return result

    def materialize(self, id: str | int) -> Concept:
        attributes = {}
        for axis, value in self.properties:
            attributes.setdefault(axis, set()).add(value)
        exclusions = frozenset(
            (edit.attribute, edit.value)
            for edit in self.changes
            if edit.kind == NEGATED
        )
        return Concept(id, self.labels, attributes=attributes, exclusions=exclusions)

    def parent_links(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
