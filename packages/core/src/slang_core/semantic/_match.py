"""Directional matching of concepts and explicitly selected semantic axes."""

from graphlib import TopologicalSorter
from itertools import zip_longest
from math import fsum

from ._composition import Composition
from ._fit import SemanticFit
from ._space import TurnProjections
from ._vector import SemanticVector


def _labels(term):
    return frozenset({term}) if isinstance(term, str) else term.labels


def _align(space, labels, other):
    """Use an explicitly supplied ancestor in place of its finer label."""
    aligned = set()
    for label in labels:
        if label in other:
            aligned.add(label)
        else:
            parents = {k for k in other if space.has_axis(label, k)}
            aligned.update(parents or {label})
    return aligned


def _features(space, labels, axis=None, *, direct=False):
    """Retain each coordinate at its first resolution, even in a diamond."""
    seen = set(labels) if axis is None else set()
    if not direct and axis in labels:
        seen.add(axis)
    if seen:
        yield SemanticVector(dict.fromkeys(sorted(seen), 1.0))
    profiles = [
        (space.concepts[name].vector,) if direct else space.concept_levels(name)
        for name in sorted(labels)
    ]
    for level in zip_longest(*profiles):
        values = {}
        for vector in level:
            if vector is None:
                continue
            for key, strength in vector.coordinates.items():
                if key in seen:
                    continue
                if axis is None or key == axis or space.has_axis(key, axis):
                    values.setdefault(key, []).append(strength)
        if values:
            yield SemanticVector({k: fsum(v) / len(v) for k, v in values.items()})
            seen.update(values)


def _path_scores(space, expected, actual, parents, root):
    """Select path winners relative to one requested feature."""
    reference = space.weights[root]
    if not reference:
        return {}
    # An ancestor can belong to requests with different reference weights.
    branch = {}
    pending = [root]
    while pending:
        key = pending.pop()
        if key not in branch:
            branch[key] = parents[key]
            pending.extend(parents[key])

    scores = {}
    winners = {}
    for key in TopologicalSorter(branch).static_order():
        relative = min(1.0, space.weights[key] / reference)
        overlap = min(expected[root], expected[key], actual.get(key, 0))
        scores[key] = reference * relative**2 * overlap
        # Extend distinct winners without enumerating every inheritance path.
        winners[key] = {
            key if scores[key] >= scores[winner] else winner
            for parent in branch[key]
            for winner in winners[parent]
        } or {key}
    return {key: scores[key] / len(winners[root]) for key in winners[root]}


def _match(space, requested, candidate, *, direct=False):
    actual = {k: v for level in candidate for k, v in level.coordinates.items()}
    expected = {k: v for level in requested for k, v in level.coordinates.items()}
    if not expected:
        return None

    parents = {
        k: set() if direct else space.concepts[k].labels.intersection(expected)
        for k in expected
    }
    roots = expected.keys() - set().union(*parents.values())
    # Each requested feature supplies one horizontal vote. If several
    # branches reach the same winner, keep just its largest share.
    shares = {}
    for root in roots:
        for winner, share in _path_scores(
            space, expected, actual, parents, root
        ).items():
            shares[winner] = max(shares.get(winner, 0), share)
    total = fsum(space.weights[k] * expected[k] for k in roots)
    strength = fsum(expected[k] for k in roots)
    specificity = min(1.0, total / strength)
    if not actual:
        return SemanticFit(None, 0.0, specificity), strength
    if not total:
        overlap = fsum(min(expected[k], actual.get(k, 0)) for k in roots)
        return SemanticFit(overlap / strength, 1.0, 0.0), strength
    agreement = min(1.0, fsum(shares.values()) / total)
    return SemanticFit(agreement, 1.0, specificity), strength


def _value_features(space, labels, axis):
    # The attribute itself describes the dimension, not a matching value.
    for level in _features(space, labels):
        yield SemanticVector(
            {
                k: v
                for k, v in level.coordinates.items()
                if k in labels or space.has_axis(k, axis)
            }
        )


def _attribute_match(projections, left, right, axis):
    a = projections.attribute(left, axis).coordinates.keys()
    b = projections.attribute(right, axis).coordinates.keys()
    if not a:
        return None
    space = projections.space
    return _match(
        space,
        _value_features(space, _align(space, a, b), axis),
        _value_features(space, _align(space, b, a), axis),
    )


def match_terms(
    projections: TurnProjections,
    left: str | Composition,
    right: str | Composition,
    axis: str | None = None,
    *,
    direct: bool = False,
) -> SemanticFit | None:
    """Compare labels and their common attribute paths at compatible resolutions."""
    space = projections.space
    a, b = _labels(left), _labels(right)
    if axis is not None:
        values = _attribute_match(projections, left, right, axis)
        if values:
            return values[0]
        if not direct:
            a, b = _align(space, a, b), _align(space, b, a)
        candidate = tuple(_features(space, b, axis, direct=direct))
        if not candidate:
            return None
        features = _match(
            space,
            _features(space, a, axis, direct=direct),
            candidate,
            direct=direct,
        )
        return features[0] if features else None

    labels = _match(
        space,
        _features(space, _align(space, a, b)),
        _features(space, _align(space, b, a)),
    )
    parts = [labels] if labels else []
    axes = {key for name in a for key, _ in space.properties(name)}
    if isinstance(left, Composition):
        axes.update(edit.attribute for edit in left.changes)
    for key in sorted(axes):
        values = _attribute_match(projections, left, right, key)
        if values:
            parts.append(values)
    if not parts:
        return None
    # Weight horizontal agreement by requested specificity once. Keep
    # missing values in the denominator and out of observed agreement.
    capacity = fsum(fit.specificity * strength for fit, strength in parts)
    if not capacity:
        return SemanticFit.combine(parts)
    pooled = SemanticFit.combine(
        (fit, fit.specificity * strength) for fit, strength in parts if fit.specificity
    )
    strength = fsum(strength for _, strength in parts)
    return SemanticFit(pooled.agreement, pooled.coverage, min(1.0, capacity / strength))
