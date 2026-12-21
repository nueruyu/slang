"""Relative resolution of inheritance edges, independent of activation."""

from math import prod


def relative_scale(space, term, path):
    result = 1.0
    for parent in path:
        if parent not in term.labels:
            raise ValueError(f"{parent} is not a direct parent of {term.id}")
        factor = _edge(space, term, parent, set())
        if factor is None:
            return None
        result *= factor
        term = space.concepts[parent]
    return result


def _edge(space, term, parent, active):
    if parent in term.scales:
        return term.scales[parent]
    partition = space.concepts[parent].partition
    if term.id in partition:
        return 1 / len(partition)
    edge = term.id, parent
    if edge in active or term.exclusions:
        return None
    active = active | {edge}
    # Already inherited constraints and the subject's implicit ID add no factor.
    covered = set(space.properties(parent))
    factors = []
    others = {k for k in term.labels if k != parent and not space.has_axis(parent, k)}
    for key in sorted(others):
        if any(space.has_axis(other, key) for other in others if other != key):
            continue
        factor = _range(space, key, parent, active)
        if factor is None:
            return None
        factors.append(factor)
        covered.update(space.properties(key))

    used = {axis for axis, _ in covered}
    for axis, value in sorted(term.properties(space.concepts) - covered):
        # Multiple values on the same axis have no assumed joint distribution.
        if axis in used or value == term.id:
            return None
        factor = _range(space, value, axis, active)
        if factor is None:
            return None
        factors.append(factor)
        used.add(axis)
    return prod(factors) if factors else None


def _range(space, value, axis, active):
    """An unqualified constraint needs an unambiguous calibrated path."""
    if value == axis:
        return 1.0
    term = space.concepts[value]
    paths = [p for p in term.labels if p == axis or space.has_axis(p, axis)]
    if len(paths) != 1:
        return None
    parent = paths[0]
    factor = _edge(space, term, parent, active)
    if factor is None:
        return None
    rest = _range(space, parent, axis, active)
    return None if rest is None else factor * rest
