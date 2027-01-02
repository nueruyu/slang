from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from slang_core.models.semantic._space import SemanticSpace
from slang_core.models.semantic._vector import (
    Coordinate,
    SemanticVector,
    coordinate_order,
)

_FloatMatrix = NDArray[np.float64]


class LocalSemanticSpace:
    """Compact coordinate system for the vectors participating in an operation."""

    def __init__(self, axes: Sequence[Coordinate]) -> None:
        self.axes = tuple(sorted(set(axes), key=coordinate_order))
        self._indices = {axis: i for i, axis in enumerate(self.axes)}

    @classmethod
    def from_vectors(
        cls,
        vectors: Sequence[SemanticVector],
    ) -> "LocalSemanticSpace":
        axes = {axis for vector in vectors for axis in vector.coordinates}
        return cls(tuple(axes))

    def encode(self, vectors: Sequence[SemanticVector]) -> _FloatMatrix:
        rows = np.full((len(vectors), len(self.axes)), np.nan)
        for i, vector in enumerate(vectors):
            for axis, value in vector.coordinates.items():
                rows[i, self._indices[axis]] = value
        return rows

    def decode(self, row: _FloatMatrix) -> SemanticVector:
        return SemanticVector(
            {
                axis: float(value)
                for axis, value in zip(self.axes, row, strict=True)
                if not np.isnan(value)
            }
        )

    def _transform(
        self,
        rows: _FloatMatrix,
        target: "LocalSemanticSpace",
        mapping: Mapping[str, SemanticVector],
    ) -> _FloatMatrix:
        source_indices: list[int] = []
        target_indices: list[int] = []
        weights: list[float] = []
        for index, axis in enumerate(self.axes):
            output = mapping.get(axis)
            coordinates = {axis: 1.0} if output is None else output.coordinates
            for destination, weight in coordinates.items():
                if weight > 0.0:
                    source_indices.append(index)
                    target_indices.append(target._indices[destination])
                    weights.append(weight)
        result = np.full((len(rows), len(target.axes)), np.nan)
        if weights:
            values = rows[:, source_indices]
            known = ~np.isnan(values)
            totals = np.zeros_like(result)
            masses = np.zeros_like(result)
            np.add.at(
                totals.T, target_indices, (np.where(known, values, 0.0) * weights).T
            )
            np.add.at(masses.T, target_indices, (known * weights).T)
            np.divide(totals, masses, out=result, where=masses > 0)
        return result


def project_vectors(
    space: SemanticSpace, vectors: Sequence[SemanticVector], depth: int
) -> tuple[SemanticVector, ...]:
    """Batched sparse weighted projection, retaining terminal coordinates."""
    if depth < 0:
        raise ValueError("Projection depth must be nonnegative")
    for vector in vectors:
        space.validate(vector)
    if depth == 0:
        return tuple(vectors)
    local = LocalSemanticSpace.from_vectors(vectors)
    rows = local.encode(vectors)
    for _ in range(depth):
        mapping = {
            axis: (
                space.concepts[axis].parent_links
                if any(space.concepts[axis].parent_links.coordinates.values())
                else SemanticVector({axis: 1.0})
            )
            for axis in local.axes
        }
        target = LocalSemanticSpace(
            tuple(
                parent
                for vector in mapping.values()
                for parent, value in vector.coordinates.items()
                if value > 0.0
            )
        )
        rows = local._transform(rows, target, mapping)
        local = target
    return tuple(local.decode(row) for row in rows)
