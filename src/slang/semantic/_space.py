from collections.abc import Sequence
from graphlib import TopologicalSorter
from types import MappingProxyType

from ._concept import Concept
from ._vector import SemanticVector


class SemanticSpace:
    def __init__(self, concepts: Sequence[Concept]) -> None:
        by_id = {concept.id: concept for concept in concepts}
        if len(by_id) != len(concepts) or any(not key for key in by_id):
            raise ValueError("Concept identifiers must be nonempty and unique")
        self.concepts = MappingProxyType(by_id)
        for concept in concepts:
            self.validate(concept.vector)
        self._validate_abstraction_graph()
        self.slot_counts = MappingProxyType(self._resolve_slots())

    def _resolve_slots(self) -> dict[str, int]:
        """Only the structural parent supplies defaults. Zero is an explicit override."""
        hierarchy = TopologicalSorter()
        for key, concept in self.concepts.items():
            if concept.parent is None:
                hierarchy.add(key)
            elif concept.parent in self.concepts:
                hierarchy.add(key, concept.parent)
            else:
                raise ValueError(f"Unknown parent {concept.parent} for {key}")

        counts: dict[str, int] = {}
        for key in hierarchy.static_order():
            concept = self.concepts[key]
            if concept.slot_count is not None:
                counts[key] = concept.slot_count
            else:
                counts[key] = counts[concept.parent] if concept.parent else 0
        return counts

    def validate(self, vector: SemanticVector) -> None:
        unknown = {axis for axis in vector.coordinates if axis not in self.concepts}
        if unknown:
            raise ValueError(f"Unknown concept references: {sorted(unknown)}")

    def without_branches(
        self, vector: SemanticVector, roots: frozenset[str]
    ) -> SemanticVector:
        """Exclude axes descended from a root through positive links."""
        self.validate(vector)
        self.validate(SemanticVector(dict.fromkeys(roots, 1.0)))

        def excluded(axis: str) -> bool:
            return any(
                level.coordinates.keys() & roots
                for level in self.abstraction_levels(SemanticVector({axis: 1.0}))
            )

        return SemanticVector({
            axis: value for axis, value in vector.coordinates.items()
            if not excluded(axis)
        })

    def abstract(self, vector: SemanticVector) -> SemanticVector:
        """Average defined coordinates using positive parent associations."""
        self.validate(vector)
        return self._project_once(vector, retain_terminal=False)

    def _project_once(self, vector: SemanticVector, *, retain_terminal: bool) -> SemanticVector:
        totals: dict[str, float] = {}
        masses: dict[str, float] = {}
        for axis, value in vector.coordinates.items():
            links = self.concepts[axis].vector.coordinates
            if retain_terminal and not any(links.values()):
                links = {axis: 1.0}
            for parent, weight in links.items():
                if weight > 0:
                    totals[parent] = totals.get(parent, 0.0) + value * weight
                    masses[parent] = masses.get(parent, 0.0) + weight
        return SemanticVector({k: total / masses[k] for k, total in totals.items()})

    def project_concept(self, concept_id: str, depth: int = 0) -> SemanticVector:
        """Start at the concept itself and follow its properties one hop per level."""
        return self.project(SemanticVector({concept_id: 1.0}), depth)

    def project(self, vector: SemanticVector, depth: int) -> SemanticVector:
        """Project repeatedly, retaining terminal axes at every resolution."""
        if depth < 0:
            raise ValueError("Projection depth must be nonnegative")
        self.validate(vector)
        for _ in range(depth):
            projected = self._project_once(vector, retain_terminal=True)
            if projected == vector:
                break
            vector = projected
        return vector

    def abstraction_levels(
        self, vector: SemanticVector
    ) -> tuple[SemanticVector, ...]:
        self.validate(vector)
        levels = [vector]
        while levels[-1].coordinates:
            next_level = self.abstract(levels[-1])
            if not next_level.coordinates:
                break
            levels.append(next_level)
        return tuple(levels)

    def _validate_abstraction_graph(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(axis_id: str) -> None:
            if axis_id in visiting:
                raise ValueError(f"Cyclic semantic abstraction at {axis_id}")
            if axis_id in visited:
                return
            visiting.add(axis_id)
            for parent, strength in self.concepts[axis_id].vector.coordinates.items():
                if strength > 0.0:
                    visit(parent)
            visiting.remove(axis_id)
            visited.add(axis_id)

        for axis_id in self.concepts:
            visit(axis_id)
