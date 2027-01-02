"""Normalize definitions and evaluated coordinates before comparison.

This is a view of one meaning, not another kind of concept. Hierarchy metadata
never recreates coordinates removed by arithmetic.
"""

from dataclasses import dataclass

from slang_core.models.semantic._attributes import Attributes
from slang_core.models.semantic._composition import Composition
from slang_core.models.semantic._concept import Concept
from slang_core.models.semantic._vector import SemanticVector


@dataclass(frozen=True)
class _Meaning:
    id: str | int | None
    nodes: dict
    ancestry: dict
    identities: dict
    attributes: Attributes
    references: dict
    explicit: SemanticVector | None = None
    overridden: frozenset = frozenset()

    def restrict_field(self, axis, values):
        if self.explicit is None or axis in self.overridden:
            return values
        return {
            key: value
            for key, value in values.items()
            if (axis, key) in self.explicit.coordinates
        }


def meaning(projections, term, overrides=None):
    space = projections.space
    if isinstance(term, SemanticVector):
        identities = {
            key: value
            for key, value in term.coordinates.items()
            if isinstance(key, str)
        }
        ancestry = {}
        for key in identities:
            for parent, weight in (
                space.concepts[key].identities(space.concepts).items()
            ):
                ancestry[parent] = max(ancestry.get(parent, 0), weight)
        nodes = {key: space.concepts[key] for key in ancestry}
        fields = {axis: {} for node in nodes.values() for axis in node.attributes}
        for coordinate, value in term.coordinates.items():
            if isinstance(coordinate, tuple):
                axis, name = coordinate
                fields.setdefault(axis, {})[name] = value
        fields.update(overrides or {})
        return _Meaning(
            None,
            nodes,
            ancestry,
            identities,
            Attributes(fields),
            identities,
            term,
            frozenset(overrides or {}),
        )
    concept = term if isinstance(term, Concept) else projections.concept(term)
    identities = concept.identities(space.concepts)
    nodes = {
        key: concept if key == concept.id else space.concepts[key] for key in identities
    }
    fields = concept.resolved_attributes(space.concepts, {concept.id: overrides or {}})
    references = dict.fromkeys(
        term.labels if isinstance(term, Composition) else (concept.id,), 1
    )
    return _Meaning(concept.id, nodes, identities, identities, fields, references)
