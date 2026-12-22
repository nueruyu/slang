from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .._hierarchy import _HierarchyWeights
from .._space import SemanticSpace
from .._vector import Coordinate, SemanticVector, coordinate_order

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

    def ancestor_pairs(
        self,
        weights: Mapping[Coordinate, float] | None,
    ) -> tuple[tuple[int, int], ...]:
        """Index only relationships inside the current comparison block."""
        if not isinstance(weights, _HierarchyWeights):
            return ()
        return tuple(
            (child, self._indices[parent])
            for child, axis in enumerate(self.axes)
            for parent in weights.ancestors({axis})
            if parent in self._indices
        )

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

    def columns(self, axes: Sequence[Coordinate]) -> tuple[int, ...]:
        return tuple(self._indices[axis] for axis in axes)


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


def matching_errors(left: _FloatMatrix, right: _FloatMatrix) -> _FloatMatrix:
    """Mean squared error on the known axes of each right-hand target."""
    left_known = (~np.isnan(left)).astype(np.float64)
    right_known = (~np.isnan(right)).astype(np.float64)
    a = np.nan_to_num(left, nan=0.0)
    b = np.nan_to_num(right, nan=0.0)
    overlap = left_known @ right_known.T
    squared = (
        np.square(a) @ right_known.T + left_known @ np.square(b).T - 2.0 * (a @ b.T)
    )
    squared = np.maximum(squared, 0.0)
    requested = right_known.sum(axis=1)
    errors = (squared + requested[None, :] - overlap) / np.maximum(requested, 1.0)
    return np.where(requested[None, :] > 0, np.clip(errors, 0.0, 1.0), 1.0)


def _redundant_mask(
    a: _FloatMatrix,
    b: _FloatMatrix,
    ancestors: Sequence[tuple[int, int]],
) -> NDArray[np.bool_]:
    # Vectorized equivalent of redundant_axes. Preserve explicit conflicts.
    child, parent = np.asarray(ancestors).T
    matched = (a[..., child] > 0) & (b[..., child] > 0)
    redundant = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=bool)
    np.logical_or.at(redundant, (..., parent), matched)
    redundant &= (a == b) & (a > 0)
    return redundant


def _agreement(
    delta: _FloatMatrix, known: _FloatMatrix, weights: _FloatMatrix
) -> _FloatMatrix:
    mass = (known * weights).sum(axis=-1)
    errors = np.where(known, np.square(delta), 0.0)
    uniform = errors.sum(axis=-1) / np.maximum(known.sum(axis=-1), 1)
    error = np.divide(
        (errors * weights).sum(axis=-1), mass, out=uniform, where=mass > 0
    )
    return np.clip(1 - error, 0, 1)


def match_rows(
    rows: _FloatMatrix,
    local: LocalSemanticSpace,
    endpoint: SemanticVector,
    weights: Mapping[Coordinate, float] | None = None,
) -> _FloatMatrix:
    """Batched SemanticFit.support for a directional semantic comparison."""
    axes = tuple(sorted(endpoint.coordinates, key=coordinate_order))
    columns = local.columns(axes)
    # Most temporal endpoints are unary. The known fraction is either zero or one.
    if len(axes) == 1:
        axis = axes[0]
        actual = rows[:, columns[0]]
        agreement = 1 - np.square(actual - endpoint.coordinates[axis])
        return np.where(np.isnan(actual), 0.0, agreement)
    actual = rows[:, columns]
    known = ~np.isnan(actual)
    target = np.array([endpoint.coordinates[a] for a in axes])
    relevance = np.array([weights[a] if weights is not None else 1.0 for a in axes])
    ancestors = LocalSemanticSpace(axes).ancestor_pairs(weights)
    requested = np.full(len(rows), len(axes))
    if ancestors:
        redundant = _redundant_mask(actual, target, ancestors)
        known &= ~redundant
        requested -= redundant.sum(axis=1)
    agreement = _agreement(actual - target, known, relevance)
    return agreement * known.sum(axis=1) / np.maximum(1, requested)
