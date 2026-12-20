"""Pure projections over bound inputs. The source tree remains available."""

from __future__ import annotations

from collections import defaultdict
from math import fsum

from ._space import SemanticSpace
from ._vector import SemanticVector


def intersection(
    space: SemanticSpace, left: SemanticVector, right: SemanticVector
) -> SemanticVector:
    """Intersect matching levels, aligning unequal depths by axis when needed."""

    def levels(vector):
        result = defaultdict(dict)
        for depth, level in enumerate(space.abstraction_levels(vector)):
            for axis, strength in level.coordinates.items():
                result[axis][depth] = strength
        return result

    a, b = levels(left), levels(right)
    shared = {}
    for axis in sorted(a.keys() & b.keys()):
        x, y = a[axis], b[axis]
        common = x.keys() & y.keys()
        if common:
            strength = fsum(min(x[i], y[i]) for i in common) / len(common)
        else:
            strength = min(fsum(x.values()) / len(x), fsum(y.values()) / len(y))
        shared[axis] = strength * space.weights[axis]
    return SemanticVector(shared).sparse()
