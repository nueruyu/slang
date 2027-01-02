"""A formed concept's values, independent of the operation that produced them."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from slang_core.models.common import UNION, Formula
from slang_core.models.semantic._arithmetic import evaluate
from slang_core.models.semantic._attributes import Attributes
from slang_core.models.semantic._concept import Concept
from slang_core.models.semantic._vector import SemanticVector


@dataclass(frozen=True)
class Composition:
    labels: frozenset[str]
    attributes: Attributes = field(default_factory=lambda: Attributes({}))

    def __post_init__(self):
        if isinstance(self.labels, str):
            raise ValueError("Expected a label set")
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "attributes", Attributes(self.attributes))

    @property
    def properties(self):
        return frozenset(
            (axis, name)
            for axis, values in self.attributes.items()
            for name, value in values.items()
            if value > 0
        )

    def modifications(self, axis, value, action=UNION, *, concepts=None):
        inherited = (
            self.materialize(-1).resolved_attributes(concepts)
            if concepts is not None
            else Attributes({})
        )
        previous = dict(inherited.field(axis).coordinates) | dict(
            self.attributes.get(axis, {})
        )
        operand = (
            SemanticVector({value: 1}) if value is not None else SemanticVector({})
        )
        for result in evaluate(action, current=SemanticVector(previous), input=operand):
            values = dict.fromkeys(previous, 0) | dict(result.coordinates)
            # Retain explicit zero overrides; re-resolving must not revive a parent value.
            yield Composition(self.labels, dict(self.attributes) | {axis: values})

    def modified(self, axis, value, action: Formula = UNION):
        (result,) = self.modifications(axis, value, action)
        return result

    def materialize(self, id) -> Concept:
        return Concept(id, self.labels, attributes=self.attributes)

    def parent_links(self, concepts: Mapping[str, Concept]):
        for label in self.labels:
            if label not in concepts:
                raise KeyError(label)
        return SemanticVector(dict.fromkeys(sorted(self.labels), 1.0))
