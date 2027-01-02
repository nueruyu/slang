"""Immutable attribute values and one inheritance/override rule."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from types import MappingProxyType

from slang_core.models.semantic._vector import SemanticVector


@dataclass(frozen=True, eq=False)
class Attributes(Mapping):
    _fields: Mapping

    def __post_init__(self):
        if any(isinstance(value, str) for value in self._fields.values()):
            raise ValueError("Expected a set of attribute values")
        object.__setattr__(
            self,
            "_fields",
            MappingProxyType(
                {
                    axis: value
                    if isinstance(value, SemanticVector)
                    else SemanticVector(
                        value if isinstance(value, Mapping) else dict.fromkeys(value, 1)
                    )
                    for axis, value in self._fields.items()
                }
            ),
        )

    def __getitem__(self, axis):
        return self._fields[axis].coordinates

    def __iter__(self) -> Iterator:
        return iter(self._fields)

    def __len__(self):
        return len(self._fields)

    def __hash__(self):
        return hash(frozenset(self._fields.items()))

    def field(self, axis):
        return self._fields.get(axis, SemanticVector({}))


def _resolve_attributes(concept, concepts, overrides=None):
    """Definitions override coordinates; observations replace a whole field.

    An absent field, an empty declaration and an explicit zero remain distinct
    until inheritance is resolved. Only then are zero coordinates omitted.
    """
    nodes = {
        key: concept if key == concept.id else concepts[key]
        for key in concept.identities(concepts)
    }
    resolved = {}
    for key in TopologicalSorter(
        {k: c.labels for k, c in nodes.items()}
    ).static_order():
        node = nodes[key]
        fields = {}
        for parent in sorted(node.labels):
            for axis, values in resolved[parent].items():
                target = fields.setdefault(axis, {})
                for name, value in values.items():
                    target[name] = max(
                        target.get(name, 0), value, key=lambda v: (abs(v), v)
                    )
        for axis, values in node.attributes.items():
            fields.setdefault(axis, {}).update(values)
        for axis, values in (overrides or {}).get(key, {}).items():
            fields[axis] = dict(values)
        resolved[key] = {
            axis: dict(SemanticVector(values).sparse().coordinates)
            for axis, values in fields.items()
        }
    return Attributes(resolved[concept.id])
