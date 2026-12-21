"""Directional matching of concepts and explicitly selected semantic axes."""

from collections import Counter
from graphlib import TopologicalSorter
from math import fsum
from typing import NamedTuple

from ._composition import Composition
from ._fit import SemanticFit
from ._space import TurnProjections


def _labels(term):
    return frozenset({term}) if isinstance(term, str) else term.labels


def _most_specific(space, keys):
    """Drop a shortcut when another key already implies that ancestor."""
    return {a for a in keys if not any(space.has_axis(b, a) for b in keys if a != b)}


def _features(space, labels, axis=None, *, values=False):
    """Retain the strongest activation of each coordinate within the scope."""

    def selected(key):
        return axis is None or key == axis or space.has_axis(key, axis)

    features = {}
    for name in labels:
        if axis is None or name == axis or values:
            features[name] = 1.0
        for key, activation in space.concepts[name].vector.coordinates.items():
            if not selected(key):
                continue
            features[key] = max(features.get(key, 0.0), activation)
            # Project each direct coordinate independently. A weak sibling
            # cannot dilute evidence already supplied by a stronger path.
            for level in space.concept_levels(key):
                for ancestor in level.coordinates:
                    if selected(ancestor):
                        features[ancestor] = max(
                            features.get(ancestor, 0.0), activation
                        )
    return features


class _RequestGraph(NamedTuple):
    parents: dict[str, set[str]]
    order: tuple[str, ...]
    roots: set[str]
    incoming: Counter[str]


def _request_graph(space, expected) -> _RequestGraph:
    """Remove shortcuts so that an explicitly repeated ancestor adds no path."""
    parents = {}
    for key in expected:
        links = space.concepts[key].labels.intersection(expected)
        parents[key] = _most_specific(space, links)
    order = tuple(TopologicalSorter(parents).static_order())
    roots = expected.keys() - set().union(*parents.values())
    # A shared ancestor divides its evidence among all incoming request paths.
    incoming = Counter(roots)
    for key in reversed(order):
        for parent in parents[key]:
            incoming[parent] += incoming[key]
    return _RequestGraph(parents, order, roots, incoming)


def _path_score(space, expected, actual, graph, root):
    """Average the maxima of the fixed request paths without enumerating paths."""
    reference = space.weights[root]
    if not reference:
        return 0.0
    # A histogram retains multiplicity even when distinct paths have equal scores.
    maxima = {}
    for key in graph.order:
        relative = min(1.0, space.weights[key] / reference)
        overlap = min(expected[root], expected[key], actual.get(key, 0))
        score = reference * relative**2 * overlap / graph.incoming[key]
        counts = Counter()
        for parent in graph.parents[key]:
            for inherited, count in maxima[parent].items():
                counts[max(score, inherited)] += count
        maxima[key] = counts or {score: 1}
        if key == root:
            break
    return fsum(v * n for v, n in maxima[root].items()) / sum(maxima[root].values())


def _match(space, expected, actual):
    if not expected:
        return None
    graph = _request_graph(space, expected)
    roots = graph.roots
    total = fsum(space.weights[k] * expected[k] for k in roots)
    strength = fsum(expected[k] for k in roots)
    specificity = total / strength
    if not actual:
        return SemanticFit(None, 0.0, specificity), strength
    if not total:
        overlap = fsum(min(expected[k], actual.get(k, 0)) for k in roots)
        return SemanticFit(overlap / strength, 1.0, 0.0), strength
    overlap = fsum(_path_score(space, expected, actual, graph, root) for root in roots)
    return SemanticFit(min(1.0, overlap / total), 1.0, specificity), strength


def _attribute_match(projections, left, right, axis):
    space = projections.space
    a = _most_specific(space, projections.attribute(left, axis).coordinates)
    if not a:
        return None
    b = _most_specific(space, projections.attribute(right, axis).coordinates)
    expected = _features(space, a, axis, values=True)
    actual = _features(space, b, axis, values=True)
    # A dimension shared by two distinct values is not itself a value.
    if axis not in a and axis not in b:
        actual.pop(axis, None)
    return _match(space, expected, actual)


def match_terms(
    projections: TurnProjections,
    left: str | Composition,
    right: str | Composition,
    axis: str | None = None,
) -> SemanticFit | None:
    """Compare the requested concept or one selected semantic branch."""
    space = projections.space
    a, b = _labels(left), _labels(right)
    if axis is not None:
        values = _attribute_match(projections, left, right, axis)
        if values:
            return values[0]
    labels = _match(space, _features(space, a, axis), _features(space, b, axis))
    if axis is not None:
        return labels[0] if labels else None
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
