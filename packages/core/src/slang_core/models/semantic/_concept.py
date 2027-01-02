from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

from slang_core.models.semantic._attributes import Attributes, _resolve_attributes
from slang_core.models.semantic._vector import SemanticVector, pooled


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
        object.__setattr__(self, "attributes", Attributes(self.attributes))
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

    def attribute_axes(self, concepts):
        """Inherited ownership declarations, independent of coordinate values."""
        pending = [self]
        seen = set()
        axes = set()
        while pending:
            concept = pending.pop()
            if concept.id in seen:
                continue
            seen.add(concept.id)
            axes.update(concept.attributes)
            pending.extend(concepts[name] for name in concept.labels)
        return frozenset(axes)

    def resolved_attributes(self, concepts, overrides=None):
        return _resolve_attributes(self, concepts, overrides)

    def signed_properties(self, concepts):
        return {
            (axis, name): value
            for axis, values in self.resolved_attributes(concepts).items()
            for name, value in values.items()
        }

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
