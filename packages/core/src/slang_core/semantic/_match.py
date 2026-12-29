"""Directional agreement and resolution on the requested axes."""

from collections import defaultdict
from dataclasses import dataclass
from math import copysign, fsum

from ._assignment import best_pairs
from ._composition import Composition
from ._fit import SemanticFit
from ._profile import _Profile, information, ownership
from ._space import TurnProjections


def match_terms(
    projections: TurnProjections,
    left: str | int | Composition,
    right: str | int | Composition,
    axis: str | None = None,
    *,
    candidate_attributes=None,
    resolve=None,
) -> SemanticFit | None:
    """Resolve explicit addresses in the caller's world, never in global state."""

    def profile(term, candidate):
        edits = candidate_attributes if candidate else None
        key = term
        if isinstance(term, int):
            if resolve is None:
                raise ValueError("Memory addresses require a world resolver")
            term, edits = resolve(term)
            if term is None:
                return _Profile()
        return information(projections, term, axis, edits, resolve, frozenset({key}))

    request = profile(left, False)
    if not request.scopes:
        return None
    return _compare(projections.space, request, profile(right, True)).fit()


@dataclass
class _Overlap:
    signed: float
    compared: float
    reached: float
    requested: float
    unset: bool = False

    def fit(self):
        score = self.signed / self.compared if self.compared else float(self.unset)
        resolution = self.reached / self.requested if self.requested else 0.0
        return SemanticFit(max(-1.0, min(1.0, score)), min(1.0, resolution))


def _compare(space, request, candidate):
    result = _flat_fit(space, request, candidate)
    for key, left in sorted(request.children.items()):
        right = candidate.children.get(key, ())
        comparisons = [[_compare(space, a, b) for b, _ in right] for a, _ in left]
        scores = [
            [
                pair.signed * _shared(left[i][1], right[j][1])
                for j, pair in enumerate(row)
            ]
            for i, row in enumerate(comparisons)
        ]
        pairs = dict(best_pairs(scores))
        for i, (child, weight) in enumerate(left):
            if i in pairs:
                j = pairs[i]
                part = comparisons[i][j]
                result.signed += scores[i][j]
            else:
                part = _compare(space, child, _Profile())
            result.requested += part.requested * abs(weight)
            if key in candidate.unset:
                result.unset = True
                continue
            result.unset |= part.unset
            result.compared += part.compared * abs(weight)
            result.reached += part.reached * (
                min(abs(weight), abs(right[pairs[i]][1])) if i in pairs else 0
            )
    return result


def _shared(a, b):
    """Signed inner product of activations expanded into unit thresholds."""
    return copysign(min(abs(a), abs(b)), a * b)


def _groups(values):
    result = defaultdict(dict)
    for (scope, key), value in values.items():
        result[scope][key] = value
    return result


def _mass(group, additive):
    values = map(abs, group.values())
    return fsum(values) if additive else max(values, default=0.0)


def _flat_fit(space, request, candidate):
    fields = {axis for axis, _ in request.bindings}
    requested = _groups(request.bits)
    supplied = _groups(candidate.bits)
    owned = fields | request.children.keys()
    available = (
        candidate.unset | candidate.children.keys() | {k for k, _ in candidate.bindings}
    )
    required = ownership(space, owned)
    provided = ownership(space, owned & available)
    result = _Overlap(0, 0, fsum(provided.values()), fsum(required.values()))

    # Keep structural matches on uncalibrated axes out of measured resolution.
    unscaled = request.unscaled_fields(space, fields)
    if not requested:
        unscaled.update(request.scopes)
    constraints = _groups(request.constraints(space)) if unscaled else {}
    evidence = _groups(candidate.coordinates) if unscaled else {}
    for axis in sorted(requested.keys() | unscaled, key=repr):
        a = requested.get(axis, {})
        b = supplied.get(axis, {})
        additive = axis in fields
        mass = _mass(a, additive)
        result.requested += mass
        if axis in fields and axis in candidate.unset:
            result.unset = True
            continue
        result.reached += min(mass, _mass(b, additive))
        if axis in unscaled:
            a = constraints.get(axis, {})
            b = evidence.get(axis, {})
            additive = True
        shared = [_shared(v, b.get(k, 0)) for k, v in a.items()]
        result.compared += _mass(a, additive)
        # Subject paths are alternative resolutions of one request. Values
        # on a field carry independent, prefix-deduplicated increments.
        result.signed += fsum(shared) if additive else max(shared, key=abs, default=0.0)
    return result
