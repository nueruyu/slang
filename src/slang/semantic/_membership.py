from ._comparisons import compare_vectors
from ._space import SemanticSpace
from ._vector import SemanticVector


def membership(space: SemanticSpace, concept: str, axis: str) -> tuple[float, ...]:
    """Only resolutions that actually express the requested axis contribute."""
    levels = space.concept_levels(concept)
    return tuple(
        level.coordinates[axis] for level in levels if axis in level.coordinates
    )


def branch_affinity(
    space: SemanticSpace, left: str, right: str, root: str
) -> float | None:
    """Compare only features under the requested branch, preserving weak values."""

    def project(key: str) -> SemanticVector:
        return SemanticVector(
            {
                axis: weight
                for axis, weight in space.concepts[key].vector.coordinates.items()
                if axis == root or membership(space, axis, root)
            }
        )

    a, b = project(left), project(right)
    if not a.coordinates or not b.coordinates:
        return None
    scores, _ = compare_vectors([a], [b], None)
    return float(scores[0, 0])
