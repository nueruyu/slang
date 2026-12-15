from collections.abc import Sequence
from types import MappingProxyType

import numpy as np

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

    def validate(self, vector: SemanticVector) -> None:
        unknown = {axis for axis in vector.coordinates if axis not in self.concepts}
        if unknown:
            raise ValueError(f"Unknown concept references: {sorted(unknown)}")

    def abstract(self, vector: SemanticVector) -> SemanticVector:
        """Project one hop through positive axis associations using max-product."""
        self.validate(vector)
        source = tuple(vector.coordinates)
        parents = sorted({
            parent
            for axis in source
            for parent, strength in self.concepts[axis].vector.coordinates.items()
            if strength > 0.0
        })
        if not parents:
            return SemanticVector({})
        weights = np.array([
            [self.concepts[axis].vector.coordinates.get(parent, 0.0) for axis in source]
            for parent in parents
        ])
        values = np.array([vector.coordinates[axis] for axis in source])
        projected = np.max(weights * values, axis=1)
        return SemanticVector(dict(zip(parents, projected.tolist(), strict=True)))

    def project_concept(self, concept_id: str, depth: int = 0) -> SemanticVector:
        """Start at the concept itself and follow its properties one hop per level."""
        return self.project(SemanticVector({concept_id: 1.0}), depth)

    def project(self, vector: SemanticVector, depth: int) -> SemanticVector:
        """Project repeatedly, retaining terminal axes at every resolution."""
        if depth < 0:
            raise ValueError("Projection depth must be nonnegative")
        self.validate(vector)
        for _ in range(depth):
            coordinates = dict(self.abstract(vector).coordinates)
            for axis, value in vector.coordinates.items():
                if not any(self.concepts[axis].vector.coordinates.values()):
                    coordinates[axis] = max(coordinates.get(axis, 0.0), value)
            projected = SemanticVector(coordinates)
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
