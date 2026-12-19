"""Immutable construction identity, independent of a dialogue's mutable facts."""

from collections.abc import Mapping
from dataclasses import dataclass

from ._arithmetic import combine_values
from ._concept import Concept
from ._vector import SemanticVector


@dataclass(frozen=True)
class Composition:
    base: str
    properties: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.properties != tuple(sorted(dict(self.properties).items())):
            raise ValueError("Expected sorted, distinct construction axes")

    def modified(self, axis: str, value: str) -> "Composition":
        properties = dict(self.properties)
        if axis in properties and properties[axis] != value:
            raise ValueError(f"Conflicting construction values for {axis}")
        properties[axis] = value
        return Composition(self.base, tuple(sorted(properties.items())))

    def vector(self, concepts: Mapping[str, Concept]) -> SemanticVector:
        vector = concepts[self.base].vector
        for axis, value in self.properties:
            if axis not in concepts:
                raise KeyError(axis)
            vector = combine_values(vector, concepts[value].vector, "add")
        return vector
