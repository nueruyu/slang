"""Signed agreement and unsigned relatedness over the same observations."""

from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def _aligned(space, meaning, other):
    """Project finer branches onto an explicitly named coarser operand."""
    direct = (
        {path: vector.coordinates for path, vector in other.levels[0].items()}
        if other.levels
        else {}
    )
    result = {}
    for key, values in meaning.coordinates.items():
        path, axis = key
        if path[-2:-1] == ("attribute",) and path not in direct:
            continue
        roots = direct.get(path, {})
        if axis not in roots and any(
            (path, root) in meaning.coordinates and space.has_axis(axis, root)
            for root in roots
        ):
            continue
        result[key] = values
    return result


def meaning_scores(space, left, right):
    """Signed agreement and unsigned overlap from exactly the same axes."""
    a, b = _aligned(space, left, right), _aligned(space, right, left)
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
            direction = -1 if u * v < 0 else 1
            contributions.append(direction * min(abs(u), abs(v)) * weight)
    mass = fsum(masses)
    if not mass:
        return 0.0, 0.0
    return 2 * fsum(contributions) / mass, 2 * fsum(map(abs, contributions)) / mass


def meaning_affinity(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return meaning_scores(space, left, right)[0]


def meaning_relatedness(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return meaning_scores(space, left, right)[1]
