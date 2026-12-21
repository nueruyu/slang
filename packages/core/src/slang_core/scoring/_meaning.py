"""Signed agreement and unsigned relatedness over the same observations."""

from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def _aligned(space, meaning, other):
    """Resolve each direct axis independently, keeping unrelated labels intact."""
    retained = {}
    for path, vector in meaning.levels[0].items() if meaning.levels else ():
        roots = other.at(0, *path).coordinates
        if path[-2:-1] == ("attribute",) and not roots:
            retained[path] = set()
            continue
        resolved = set()
        for axis in vector.coordinates:
            matches = {r for r in roots if space.has_axis(axis, r)}
            resolved.update(matches if axis not in roots and matches else {axis})
        if resolved != vector.coordinates.keys():
            retained[path] = resolved | space.weights.ancestors(resolved)
    return {
        (path, axis): tuple(dict.fromkeys(v for _, v in values))
        for (path, axis), values in meaning.coordinates.items()
        if path not in retained or axis in retained[path]
    }


def _redundant(space, a, b):
    """A shared descendant already accounts for equal inherited evidence."""
    shared = {}
    for path, axis in a.keys() & b.keys():
        shared.setdefault(path, set()).add(axis)
    return {
        (path, axis)
        for path, axes in shared.items()
        for axis in axes & space.weights.ancestors(axes)
        if a[path, axis] == b[path, axis]
    }


def meaning_scores(space, left, right):
    """Signed agreement and unsigned overlap from exactly the same axes."""
    a, b = _aligned(space, left, right), _aligned(space, right, left)
    contributions, masses = [], []
    redundant = _redundant(space, a, b)
    for key in sorted((a.keys() | b.keys()) - redundant):
        path, axis = key
        x, y = a.get(key, ()), b.get(key, ())
        weight = space.weights[axis] / max(len(x), len(y))
        masses.extend(abs(v) * weight for v in (*x, *y))
        for u, v in zip(x, y):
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
