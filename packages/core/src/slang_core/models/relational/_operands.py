"""Evaluate operand requirements without choosing concept interpretations."""

from dataclasses import dataclass

from slang_core.models.semantic import Composition


@dataclass(frozen=True)
class OperandRequirement:
    operation: object
    target: object
    meaning: str | int | Composition
    attributes: frozenset[str]

    def fitness(self, space, *, heap=None, local=None):
        meaning = self.meaning
        if heap is not None:
            space = heap.space_for(local or {})
        if isinstance(meaning, Composition):
            concept = meaning.materialize(-1)
        elif heap is not None and isinstance(meaning, int):
            concept = heap.origin(meaning).materialize(meaning)
        else:
            concept = space.concepts[meaning]
        fields = concept.attribute_axes(space.concepts)
        if heap is not None:
            if isinstance(meaning, Composition):
                for name in concept.identities(space.concepts):
                    if name != concept.id:
                        fields |= frozenset(heap.observed_axes(name, local or {}))
            else:
                fields |= frozenset(heap.observed_axes(meaning, local or {}))
        return float(self.attributes <= fields)

    @property
    def group(self):
        return self.operation, self.target, self.attributes
