"""Directional matching of concepts and explicitly selected semantic axes."""

from itertools import zip_longest
from math import fsum

from ._composition import Composition
from ._fit import SemanticFit, comparison_specificity
from ._space import TurnProjections
from ._specificity import vector_information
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


def _match(space, requested, candidate):
    """Compare each requested level with the same axes at any candidate depth."""
    actual = {k: v for level in candidate for k, v in level.coordinates.items()}
    if not actual:
        return None
    expected = {}
    levels = []
    weights = space.weights
    for level in requested:
        axes = level.coordinates
        expected.update(axes)
        mass = fsum(weights[k] * v for k, v in axes.items())
        if mass:
            overlap = fsum(
                weights[k] * min(v, actual.get(k, 0)) for k, v in axes.items()
            )
            levels.append((overlap / mass, vector_information(level, weights)))
    if not expected:
        return None
    total = fsum(weight for _, weight in levels)
    if total:
        agreement = fsum(score * weight for score, weight in levels) / total
    else:
        # Zero-specificity evidence has agreement but contributes no score.
        total = fsum(expected.values())
        agreement = fsum(min(v, actual.get(k, 0)) for k, v in expected.items()) / total
    specificity = comparison_specificity(
        SemanticVector(expected), SemanticVector(actual), weights
    )
    return SemanticFit(agreement, 1.0, specificity), total


def _attribute_match(projections, left, right, axis):
    a = projections.attribute(left, axis).coordinates.keys()
    b = projections.attribute(right, axis).coordinates.keys()
    if not a or not b:
        return None
    space = projections.space
    return _match(
        space,
        (SemanticVector(dict.fromkeys(sorted(_align(space, a, b)), 1.0)),),
        (SemanticVector(dict.fromkeys(sorted(_align(space, b, a)), 1.0)),),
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
        features = _match(
            space,
            _features(space, a, axis, direct=direct),
            _features(space, b, axis, direct=direct),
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
    return SemanticFit.combine(parts) if parts else None
