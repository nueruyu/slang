"""Signed agreement and unsigned relatedness over the same observations."""

from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def _compare(space, left, right, *, signed):
    a, b = left.coordinates, right.coordinates
    contributions, masses = [], []
    opposed = {
        (path, parent)
        for (path, key) in a.keys() & b.keys()
        if a[path, key][0][1] * b[path, key][0][1] < 0
        for parent in space.weights.ancestors({key})
    }
    for key in sorted(a.keys() | b.keys()):
        path, axis = key
        if key in opposed and a.get(key) == b.get(key):
            continue
        x, y = a.get(key, ()), b.get(key, ())
        # Opposing descriptions of one value still name the same category.
        # Its shared ancestors must not dilute that opposition.
        weight = space.weights[axis] / max(len(x), len(y))
        masses.extend(abs(v) * weight for _, v in (*x, *y))
        for (_, u), (_, v) in zip(x, y):
            direction = -1 if signed and u * v < 0 else 1
            contributions.append(direction * min(abs(u), abs(v)) * weight)
    mass = fsum(masses)
    return 2 * fsum(contributions) / mass if mass else 0.0


def meaning_affinity(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return _compare(space, left, right, signed=True)


def meaning_relatedness(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return _compare(space, left, right, signed=False)
