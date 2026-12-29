from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from graphlib import TopologicalSorter
from types import MappingProxyType

from ._vector import SemanticVector, pooled


@dataclass(frozen=True)
class Concept:
    """An implicit identity attribute, inheritance links and scoped values."""

    id: str | int
    labels: frozenset[str] = frozenset()
    description: str = ""
    attributes: Mapping[str, Mapping[str, float]] = field(
        default_factory=dict, hash=False
    )
    scale: float | None = None
    partition: frozenset[str] = frozenset()
    _weights: tuple[tuple[str, float], ...] = field(init=False, default=(), repr=False)

    def __post_init__(self) -> None:
        labels = self.labels
        # Keep activation separate from the set of inherited IDs.
        if isinstance(labels, SemanticVector):
            coordinates = labels.sparse().coordinates
            if any(not 0 <= v <= 1 for v in coordinates.values()):
                raise ValueError(
                    "Parent activations must be nonnegative and at most one"
                )
            object.__setattr__(
                self,
                "_weights",
                tuple(sorted((k, v) for k, v in coordinates.items() if v != 1)),
            )
            labels = coordinates.keys()
        if isinstance(labels, str):
            raise ValueError("Expected a set of labels")
        object.__setattr__(self, "labels", frozenset(labels))
        if any(isinstance(v, str) for v in self.attributes.values()):
            raise ValueError("Expected a set of attribute values")
        object.__setattr__(
            self,
            "attributes",
            MappingProxyType(
                {
                    k: SemanticVector(
                        v if isinstance(v, Mapping) else dict.fromkeys(v, 1)
                    ).coordinates
                    for k, v in self.attributes.items()
                }
            ),
        )
        if self.scale is not None:
            if type(self.scale) not in (int, float) or not 0 < self.scale <= 1:
                raise ValueError("Expected a child scale in (0, 1]")
            if self.partition:
                raise ValueError("Partition and scale cannot both set child ranges")
        object.__setattr__(self, "partition", frozenset(self.partition))

    @cached_property
    def parent_links(self) -> SemanticVector:
        return SemanticVector(
            dict.fromkeys(sorted(self.labels), 1.0) | dict(self._weights)
        )

    def identities(self, concepts: Mapping[str, "Concept"]) -> dict[str | int, float]:
        """Inherit each ancestor's own ID once, retaining the strongest path."""
        result = {self.id: 1.0}
        pending = list(self.parent_links.coordinates.items())
        while pending:
            key, strength = pending.pop()
            if strength <= result.get(key, 0):
                continue
            result[key] = strength
            pending.extend(
                (parent, strength * weight)
                for parent, weight in concepts[key].parent_links.coordinates.items()
            )
        return result

    def signed_properties(self, concepts: Mapping[str, "Concept"]):
        """Resolve edits before projecting the value into its field."""
        nodes = {
            key: self if key == self.id else concepts[key]
            for key in self.identities(concepts)
        }
        resolved = {}
        for key in TopologicalSorter(
            {k: c.labels for k, c in nodes.items()}
        ).static_order():
            node = nodes[key]
            pairs = {}
            for parent in node.labels:
                for pair, direction in resolved[parent].items():
                    pairs[pair] = max(
                        pairs.get(pair, 0), direction, key=lambda v: (abs(v), v)
                    )
            for axis, values in node.attributes.items():
                # Explicit coordinates override their inherited values.
                for value, weight in values.items():
                    if weight:
                        pairs[axis, value] = weight
                    else:
                        pairs.pop((axis, value), None)
            resolved[key] = pairs
        return resolved[self.id]

    def properties(self, concepts: Mapping[str, "Concept"]) -> set[tuple[str, str]]:
        return {
            pair for pair, sign in self.signed_properties(concepts).items() if sign > 0
        }

    def scoped_identities(self, concepts, axis=None, *, value=False):
        for key, strength in self.identities(concepts).items():
            if axis is None or key == axis:
                yield key, strength
            elif key == self.id:
                if value:
                    yield key, strength
            elif axis in concepts[key].identities(concepts):
                yield key, strength

    def meaning(self, concepts: Mapping[str, "Concept"]) -> SemanticVector:
        """Qualify value coordinates by their axis. A value can refer to itself."""
        coordinates = self.identities(concepts)
        values = []
        for (axis, value), sign in self.signed_properties(concepts).items():
            for key, strength in concepts[value].scoped_identities(
                concepts, axis, value=True
            ):
                pair = (axis, key)
                component = strength if key == axis else sign * strength
                values.append((pair, component))
        coordinates.update(pooled(values))
        return SemanticVector(coordinates)
