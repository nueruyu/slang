from ._comparisons import compare_vectors
from ._hierarchy import redundant_axes
from ._space import SemanticSpace
from ._vector import SemanticVector


def membership(space: SemanticSpace, concept: str, axis: str) -> tuple[float, ...]:
    """Only resolutions that actually express the requested axis contribute."""
    return tuple(value for _, value in membership_levels(space, concept, axis))


def membership_levels(
    space: SemanticSpace, concept: str, axis: str
) -> tuple[tuple[int, float], ...]:
    return space.observations(concept, axis)


def branch_affinity(
    space: SemanticSpace,
    left: str | SemanticVector,
    right: str | SemanticVector,
    root: str,
) -> float | None:
    """Compare only features under the requested branch, preserving weak values."""

    if isinstance(left, SemanticVector) or isinstance(right, SemanticVector):
        return _branch_score(space, left, right, root)
    if left > right:
        left, right = right, left
    return space._branch_score(left, right, root)


def _branch_score(
    space: SemanticSpace,
    left: str | SemanticVector,
    right: str | SemanticVector,
    root: str,
) -> float | None:
    def project(key: str | SemanticVector) -> SemanticVector:
        vector = space.concepts[key].vector if isinstance(key, str) else key
        return SemanticVector(
            {
                axis: weight
                for axis, weight in vector.coordinates.items()
                if axis == root or space.has_axis(axis, root)
            }
        )

    a, b = project(left), project(right)
    if not a.coordinates or not b.coordinates:
        return None
    # NumPy sums short contiguous rows sequentially. Keep its sorted axis
    # order and arithmetic for the scalar kernel as well.
    x, y = a.coordinates, b.coordinates
    axes = x.keys() | y.keys()
    if len(axes) < 8:
        weights = space.weights
        shared = mass = 0.0
        for axis in sorted(axes - redundant_axes(x, y, weights)):
            u, v = x.get(axis, 0.0), y.get(axis, 0.0)
            shared += min(u, v) * weights[axis]
            mass += (u + v) * weights[axis]
        return 2 * shared / mass if mass else 0.0
    scores, _ = compare_vectors([a], [b], space.weights)
    return float(scores[0, 0])
