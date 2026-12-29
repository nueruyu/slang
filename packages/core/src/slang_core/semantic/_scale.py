"""Relative resolution of inheritance edges, independent of activation."""

from collections import defaultdict
from math import log2, prod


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


def _declared(space, term, parent):
    source = space.concepts[parent]
    if source.scale is not None:
        return source.scale
    partition = source.partition
    if term.id in partition:
        return 1 / len(partition)
    return None


def _edge(space, term, parent, active):
    declared = _declared(space, term, parent)
    if declared is not None:
        return declared
    return _derived(space, term, parent, active)


def additional_bits(space, term, parent):
    """Only charge information that the term's constraints do not supply."""
    declared = _declared(space, term, parent)
    if declared is None or declared == 1:
        return 0.0
    explained = _derived(space, term, parent, set()) if term.attributes else None
    return max(0.0, log2(explained or 1.0) - log2(declared))


def _derived(space, term, parent, active):
    edge = term.id, parent
    if edge in active or any(
        v < 0 for values in term.attributes.values() for v in values.values()
    ):
        return None
    active = active | {edge}
    # Already inherited constraints and the subject's implicit ID add no factor.
    covered = set(space.properties(parent))
    factors = []
    others = {k for k in term.labels if k != parent and not space.has_axis(parent, k)}
    for key in sorted(direct_refinements(space, others)):
        factor = value_range(space, key, parent, active)
        if factor is None:
            return None
        factors.append(factor)
        covered.update(space.properties(key))

    used = {axis for axis, _ in covered}
    properties = term.properties(space.concepts)
    # A reference outside the vocabulary has no independent static range.
    if any(value not in space.concepts for _, value in properties):
        return None
    constraints = direct_bindings(space, properties) - covered
    for axis, value in sorted(constraints):
        # Multiple values on the same axis have no assumed joint distribution.
        if axis in used or value == term.id:
            return None
        factor = value_range(space, value, axis, active)
        if factor is None:
            return None
        factors.append(factor)
        used.add(axis)
    return prod(factors) if factors else None


def direct_refinements(space, links):
    """Keep the closest parents, dropping shortcuts to their ancestors."""
    return {
        parent
        for parent in links
        if not any(other != parent and space.has_axis(other, parent) for other in links)
    }


def direct_bindings(space, properties):
    """A more specific value implies its ancestors only within the same axis."""
    groups = defaultdict(set)
    for axis, value in properties:
        groups[axis].add(value)
    return {
        (axis, value)
        for axis, values in groups.items()
        for value in direct_refinements(space, values)
    }


def value_range(space, value, axis, active=frozenset()):
    """An unqualified constraint needs an unambiguous calibrated path."""
    if value == axis:
        return 1.0
    term = space.concepts[value]
    paths = direct_refinements(
        space, {p for p in term.labels if p == axis or space.has_axis(p, axis)}
    )
    if len(paths) != 1:
        return None
    (parent,) = paths
    factor = _edge(space, term, parent, active)
    if factor is None:
        return None
    rest = value_range(space, parent, axis, active)
    return None if rest is None else factor * rest
