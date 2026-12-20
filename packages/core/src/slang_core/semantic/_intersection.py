"""Expose the same aligned intersection for flat vector callers."""

from ._meaning import Meaning
from ._space import SemanticSpace
from ._vector import SemanticVector


def intersection(
    space: SemanticSpace, left: SemanticVector, right: SemanticVector
) -> SemanticVector:
    a = Meaning.project(space, {(): left})
    b = Meaning.project(space, {(): right})
    return SemanticVector(
        {
            axis: value
            for (_, axis), (_, value) in a.combine(b, "and").coordinates.items()
        }
    )
