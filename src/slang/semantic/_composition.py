"""Immutable construction identity, independent of a dialogue's mutable facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._arithmetic import combine_values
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
    base: str
    properties: tuple[tuple[str, str | Exclusion], ...] = ()

    def __post_init__(self):
        if self.properties != tuple(sorted(dict(self.properties).items())):
            raise ValueError("Expected sorted, distinct construction axes")

    def modified(self, axis: str, value: str | Exclusion) -> "Composition":
        properties = dict(self.properties)
        if properties.get(axis) == value:
            return self
        if axis in properties:
            raise ValueError(f"Conflicting construction values for {axis}")
        properties[axis] = value
        return Composition(self.base, tuple(sorted(properties.items())))

    def vector(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        vector = concepts[self.base].vector
        for axis, value in self.properties:
            if axis not in concepts:
                raise KeyError(axis)
            if isinstance(value, Exclusion):
                continue
            vector = combine_values(vector, concepts[value].vector, "add")
        return vector
