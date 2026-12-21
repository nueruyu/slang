"""Signed agreement and unsigned relatedness over the same observations."""

from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def _aligned(space, meaning, other):
    """Resolve each direct axis independently, keeping unrelated labels intact."""
    retained = {}
    for path, vector in meaning.levels[0].items() if meaning.levels else ():
        roots = other.at(0, *path).coordinates
        attribute = path[-2:-1] == ("attribute",)
        if attribute and not roots:
            # An unspecified attribute sets the coarser resolution.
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


def _opposed_ancestors(space, a, b):
    """A positive category must not cancel explicit opposition on its value."""
    return {
        (path, parent)
        for path, axis in a.keys() & b.keys()
        if a[path, axis][0] * b[path, axis][0] < 0
        for parent in space.weights.ancestors({axis})
        if a.get((path, parent)) == b.get((path, parent))
    }


def meaning_scores(space, left, right):
    """Measure how much of the left operand the right operand covers."""
    a, b = _aligned(space, left, right), _aligned(space, right, left)
    contributions, masses = [], []
    opposed = _opposed_ancestors(space, a, b)
    for key in sorted(a.keys() - opposed):
        _, axis = key
        x, y = a[key], b.get(key, ())
        weight = space.weights[axis] / len(x)
        masses.extend(abs(v) * weight for v in x)
        for u, v in zip(x, y):
            direction = -1 if u * v < 0 else 1
            contributions.append(direction * min(abs(u), abs(v)) * weight)
    mass = fsum(masses)
    if not mass:
        return 0.0, 0.0
    return fsum(contributions) / mass, fsum(map(abs, contributions)) / mass


def meaning_affinity(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return meaning_scores(space, left, right)[0]


def meaning_relatedness(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    return meaning_scores(space, left, right)[1]
