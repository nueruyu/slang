from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ._composition import CompositionProjection
from ._hierarchy import _HierarchyWeights
from ._space import SemanticSpace
from ._vector import SemanticVector

_FloatMatrix = NDArray[np.float64]


class LocalSemanticSpace:
    """Compact coordinate system for the vectors participating in an operation."""

    def __init__(self, axes: Sequence[str]) -> None:
        self.axes = tuple(sorted(set(axes)))
        self._indices = {axis: i for i, axis in enumerate(self.axes)}

    @classmethod
    def from_vectors(
        cls,
        vectors: Sequence[SemanticVector],
        projection: CompositionProjection = CompositionProjection(),
    ) -> "LocalSemanticSpace":
        axes = {axis for vector in vectors for axis in vector.coordinates}
        return cls(tuple(projection.expand_axes(axes)))

    def relevance(self, weights: Mapping[str, float] | None) -> _FloatMatrix | None:
        return None if weights is None else np.array([weights[a] for a in self.axes], dtype=np.float64)

    def ancestor_pairs(
        self, weights: Mapping[str, float] | None,
    ) -> tuple[tuple[int, int], ...]:
        """Index only relationships inside the current comparison block."""
        if not isinstance(weights, _HierarchyWeights):
            return ()
        return tuple(
            (child, self._indices[parent])
            for child, axis in enumerate(self.axes)
            for parent in weights.ancestors({axis}) if parent in self._indices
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
            np.add.at(totals.T, target_indices, (np.where(known, values, 0.0) * weights).T)
            np.add.at(masses.T, target_indices, (known * weights).T)
            np.divide(totals, masses, out=result, where=masses > 0)
        return result

    def transform(
        self, vectors: Sequence[SemanticVector], mapping: Mapping[str, SemanticVector],
    ) -> tuple[SemanticVector, ...]:
        if not mapping:
            return tuple(vectors)
        return tuple(self.decode(row) for row in self._transform(self.encode(vectors), self, mapping))

    def columns(self, axes: Sequence[str]) -> tuple[int, ...]:
        return tuple(self._indices[axis] for axis in axes)

    def quantized_key(self, row: _FloatMatrix, bins: int) -> tuple[int, ...]:
        # Missing and known zero occupy distinct cells.
        return tuple(
            -1 if np.isnan(value) else min(int(value * bins), bins - 1)
            for value in row
        )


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
                space.concepts[axis].vector
                if any(space.concepts[axis].vector.coordinates.values())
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


def _distance_terms(
    left: _FloatMatrix, right: _FloatMatrix
) -> tuple[_FloatMatrix, _FloatMatrix, _FloatMatrix]:
    left_known = (~np.isnan(left)).astype(np.float64)
    right_known = (~np.isnan(right)).astype(np.float64)
    a = np.nan_to_num(left, nan=0.0)
    b = np.nan_to_num(right, nan=0.0)
    overlap = left_known @ right_known.T
    squared = (
        np.square(a) @ right_known.T
        + left_known @ np.square(b).T
        - 2.0 * (a @ b.T)
    )
    return np.maximum(squared, 0.0), overlap, right_known.sum(axis=1)


def matching_errors(left: _FloatMatrix, right: _FloatMatrix) -> _FloatMatrix:
    """Mean squared error on the known axes of each right-hand target."""
    squared, overlap, requested = _distance_terms(left, right)
    errors = (squared + requested[None, :] - overlap) / np.maximum(requested, 1.0)
    return np.where(requested[None, :] > 0, np.clip(errors, 0.0, 1.0), 1.0)


def symmetric_errors(left: _FloatMatrix, right: _FloatMatrix) -> _FloatMatrix:
    """Mean squared error on the union of known axes; missing is not zero."""
    squared, overlap, requested = _distance_terms(left, right)
    union = (~np.isnan(left)).sum(axis=1)[:, None] + requested[None, :] - overlap
    errors = (squared + union - overlap) / np.maximum(union, 1.0)
    return np.clip(errors, 0.0, 1.0)


def fixed_axis_errors(left: _FloatMatrix, right: _FloatMatrix) -> _FloatMatrix:
    """Both values must be known on every explicitly requested relation axis."""
    if left.shape[1] == 0:
        raise ValueError("A relation requires at least one axis")
    squared, overlap, _ = _distance_terms(left, right)
    dimensions = left.shape[1]
    return np.clip((squared + dimensions - overlap) / dimensions, 0.0, 1.0)


def _redundant_mask(
    a: _FloatMatrix, b: _FloatMatrix, ancestors: Sequence[tuple[int, int]],
) -> NDArray[np.bool_]:
    # Vectorized equivalent of redundant_axes. Preserve explicit conflicts.
    child, parent = np.asarray(ancestors).T
    matched = (a[..., child] > 0) & (b[..., child] > 0)
    redundant = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=bool)
    np.logical_or.at(redundant, (..., parent), matched)
    redundant &= (a == b) & (a > 0)
    return redundant


def semantic_affinities(
    left: _FloatMatrix, right: _FloatMatrix,
    relevance: _FloatMatrix | None = None,
    ancestors: Sequence[tuple[int, int]] = (),
) -> _FloatMatrix:
    """Scale positive agreement on comparable axes by their coverage."""
    # Leading dimensions batch independent comparisons without crossing pairs.
    a, b = left[..., :, None, :], right[..., None, :, :]
    if ancestors:
        redundant = _redundant_mask(a, b, ancestors)
        a, b = np.where(redundant, np.nan, a), np.where(redundant, np.nan, b)
    shared = np.minimum(a, b)
    if relevance is None:
        relevance = np.ones(left.shape[-1])
    common = np.nansum(shared * relevance, axis=-1)
    mass = np.nansum(np.maximum(a, b) * relevance, axis=-1)
    positive = np.divide(common, mass, out=np.zeros_like(common), where=mass > 0)
    known = ~np.isnan(shared)
    # A property known on one side only reduces shared evidence in proportion
    # to its specificity. Never assign a zero coordinate to the other side.
    overlap = (known * relevance).sum(axis=-1)
    union = ((~np.isnan(a) | ~np.isnan(b)) * relevance).sum(axis=-1)
    coverage = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    agreement = _agreement(a - b, known, relevance)
    return positive * agreement * np.minimum(coverage, 1.0)


def _agreement(delta: _FloatMatrix, known: _FloatMatrix, weights: _FloatMatrix) -> _FloatMatrix:
    mass = (known * weights).sum(axis=-1)
    errors = np.where(known, np.square(delta), 0.0)
    uniform = errors.sum(axis=-1) / np.maximum(known.sum(axis=-1), 1)
    error = np.divide((errors * weights).sum(axis=-1), mass, out=uniform, where=mass > 0)
    return np.clip(1 - error, 0, 1)


def match_rows(
    rows: _FloatMatrix,
    local: LocalSemanticSpace,
    endpoint: SemanticVector,
    weights: Mapping[str, float] | None = None,
) -> _FloatMatrix:
    """Batched SemanticFit.support for a directional pattern endpoint."""
    axes = tuple(sorted(endpoint.coordinates))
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
