"""Directional matching of concepts and explicitly selected semantic axes."""

from collections import ChainMap, Counter
from graphlib import TopologicalSorter
from typing import NamedTuple

from ._composition import Composition
from ._fit import SemanticFit
from ._space import TurnProjections


def _most_specific(space, keys):
    """Drop a shortcut when another key already implies that ancestor."""
    return {a for a in keys if not any(space.has_axis(b, a) for b in keys if a != b)}


def _features(space, concepts, axis=None, *, values=False):
    """Retain the strongest activation of each coordinate within the scope."""

    features = {}
    for concept in concepts:
        for key, activation in concept.scoped_identities(
            space.concepts, axis, value=values
        ):
            features[key] = max(features.get(key, 0.0), activation)
    return features


class _RequestGraph(NamedTuple):
    parents: dict[str | int, set[str]]
    order: tuple[str | int, ...]
    roots: set[str | int]
    incoming: Counter[str | int]


def _request_graph(space, expected, concepts) -> _RequestGraph:
    """Remove shortcuts so that an explicitly repeated ancestor adds no path."""
    parents = {}
    for key in expected:
        links = concepts[key].labels.intersection(expected)
        parents[key] = _most_specific(space, links)
    order = tuple(TopologicalSorter(parents).static_order())
    roots = expected.keys() - set().union(*parents.values())
    # A shared ancestor divides its evidence among all incoming request paths.
    incoming = Counter(roots)
    for key in reversed(order):
        for parent in parents[key]:
            incoming[parent] += incoming[key]
    return _RequestGraph(parents, order, roots, incoming)


class _Path(NamedTuple):
    extent: float | None
    agreement: float
    specificity: float

    def extend(self, scale, overlap):
        extent = None if self.extent is None or scale is None else self.extent * scale
        specificity = 0.0 if extent is None else 1 - extent
        # Keep both factors from one level. Prefer stronger agreement on ties.
        if (overlap * specificity, overlap) > (
            self.agreement * self.specificity,
            self.agreement,
        ):
            return _Path(extent, overlap, specificity)
        return self._replace(extent=extent)


def _paths(space, concepts, expected, actual, graph, root):
    """Descend from each reference to the request, merging equal path states."""
    paths = {}
    for key in graph.order:
        overlap = (
            min(expected[root], expected[key], actual.get(key, 0)) / graph.incoming[key]
        )
        counts = Counter()
        for parent in graph.parents[key]:
            scale = space.relative_scale(concepts[key], parent)
            for path, count in paths[parent].items():
                counts[path.extend(scale, overlap)] += count
        # The reference itself spans its entire domain.
        paths[key] = counts or {_Path(1.0, overlap, 0.0): 1}
        if key == root:
            return paths[key]


def _match(space, requested, candidates, axis, *, values=False, global_reference=False):
    expected = _features(space, requested, axis, values=values)
    if not expected:
        return []
    actual = _features(space, candidates, axis, values=values)
    known = bool(actual)
    if values and axis not in {c.id for c in (*requested, *candidates)}:
        actual.pop(axis, None)
    if global_reference and axis in expected:
        # Extend the reference beyond the property scope without admitting
        # unqualified ancestor evidence from the candidate.
        for name in space.concepts[axis].identities(space.concepts):
            expected.setdefault(name, 0.0)
    concepts = ChainMap({c.id: c for c in requested}, space.concepts)
    graph = _request_graph(space, expected, concepts)
    parts = []
    for root in graph.roots:
        strength = expected[root]
        for path, count in _paths(
            space, concepts, expected, actual, graph, root
        ).items():
            if known:
                fit = SemanticFit(path.agreement / strength, 1.0, path.specificity)
            else:
                fit = SemanticFit(None, 0.0)
            parts.append((fit, strength * count))
    return parts


def match_terms(
    projections: TurnProjections,
    left: str | Composition,
    right: str | Composition,
    axis: str | None = None,
) -> SemanticFit | None:
    """Pool the paths of implicit IDs and scoped values in one denominator."""
    space = projections.space

    def values(term, key):
        ids = _most_specific(space, projections.attribute(term, key).coordinates)
        return [space.concepts[v] for v in sorted(ids)]

    axes = {key for key, _ in projections.properties(left)}
    parts = []
    for key in sorted(axes):
        if axis is None or key == axis:
            parts.extend(
                _match(
                    space,
                    values(left, key),
                    values(right, key),
                    key,
                    values=True,
                    global_reference=axis is None,
                )
            )
    if axis is None or not parts:
        parts.extend(
            _match(
                space, [projections.concept(left)], [projections.concept(right)], axis
            )
        )
    return SemanticFit.combine(parts) if parts else None
