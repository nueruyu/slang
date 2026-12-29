"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from slang_core.common import UNION, Formula, formula, variables

from ._arithmetic import evaluate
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
    def coordinates(self):
        result = {}
        for change in self.changes:
            if change.value is None:
                result.setdefault(change.attribute, {})
                continue
            rows = tuple(
                evaluate(
                    change.kind,
                    current=SemanticVector({}),
                    input=SemanticVector({change.value: 1}),
                )
            )
            if len(rows) != 1:
                raise ValueError("A construction stores one selected result")
            result.setdefault(change.attribute, {})[change.value] = rows[
                0
            ].coordinates.get(change.value, 0)
        return result

    @property
    def properties(self) -> frozenset[tuple[str, str]]:
        return frozenset(
            (axis, key)
            for axis, values in self.coordinates.items()
            for key, v in values.items()
            if v > 0
        )

    def modifications(self, axis, value, action=UNION, *, concepts=None):
        own = self.coordinates
        inherited = {}
        if concepts is not None:
            inherited = self.materialize(-1).signed_properties(concepts)
        previous = {key: v for (a, key), v in inherited.items() if a == axis}
        previous.update(own.get(axis, {}))
        other = frozenset(p for p in self.changes if p.attribute != axis)
        operand = (
            SemanticVector({value: 1}) if value is not None else SemanticVector({})
        )
        for row in evaluate(action, current=SemanticVector(previous), input=operand):
            changes = frozenset(
                Effect(
                    UNION
                    if strength == 1
                    else ("union", "current", ("multiply", "input", strength)),
                    None,
                    axis,
                    key,
                )
                for key, strength in (
                    dict.fromkeys(previous, 0) | dict(row.coordinates)
                ).items()
            )
            if not changes:
                changes = frozenset({Effect(("multiply", "current", 0), None, axis)})
            yield Composition(self.labels, other | changes)

    def modified(self, axis: str, value: str, action: Formula = UNION) -> "Composition":
        """Single-result convenience for unambiguous constructions."""
        (result,) = self.modifications(axis, value, action)
        return result

    def materialize(self, id: str | int) -> Concept:
        return Concept(id, self.labels, attributes=self.coordinates)

    def parent_links(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
