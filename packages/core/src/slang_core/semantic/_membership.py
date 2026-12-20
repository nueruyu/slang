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
    return _branch_score(space, left, right, root)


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
    return space.comparison.affinity(a, b, space.weights)
