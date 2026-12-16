from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from slang.memory import Context
from slang.semantics import LocalSemanticSpace, SemanticVector, TemporalPattern

_FloatArray = NDArray[np.float64]


def endpoint_strength(vector: SemanticVector, endpoint: SemanticVector) -> float:
    """Conjunction of graded coordinate matches; missing supplies no match."""
    return min(1.0 - error for error in vector.squared_errors(endpoint).values())


def _endpoint_rows(
    rows: _FloatArray, local: LocalSemanticSpace, endpoint: SemanticVector,
) -> _FloatArray:
    target = local.encode((endpoint,))[0]
    requested = ~np.isnan(target)
    actual = rows[:, requested]
    errors = np.where(np.isnan(actual), 1.0, np.square(actual - target[requested]))
    return 1.0 - errors.max(axis=1)


def pattern_affinities(
    pattern: TemporalPattern,
    local: LocalSemanticSpace,
    before: _FloatArray,
    after: _FloatArray,
) -> _FloatArray:
    """A directed association, used identically on either side of a hole."""
    scores = pattern.weight * np.outer(
        _endpoint_rows(before, local, pattern.before),
        _endpoint_rows(after, local, pattern.after),
    )
    if pattern.shared_axes:
        columns = local.columns(pattern.shared_axes)
        left = np.nan_to_num(before[:, columns], nan=0.0)
        right = np.nan_to_num(after[:, columns], nan=0.0)
        a, b = left[:, None, :], right[None, :, :]
        shared = np.where((a > 0) & (b > 0), 1 - (a - b) ** 2, 0.0).max(axis=2)
        scores *= shared
    return scores


def pattern_vectors(pattern: TemporalPattern) -> tuple[SemanticVector, ...]:
    return (
        pattern.before,
        pattern.after,
        SemanticVector(dict.fromkeys(pattern.shared_axes, 1.0)),
    )


class _PatternIndex:
    """Sparse lexical candidate postings at the actual pattern resolutions."""

    def __init__(
        self,
        patterns: Sequence[TemporalPattern],
        projections: Mapping[str, tuple[SemanticVector, ...]],
        candidate_ids: Sequence[str],
    ) -> None:
        self._patterns = tuple(patterns)
        self._projections = projections
        postings: dict[tuple[int, str], set[str]] = defaultdict(set)
        for concept in candidate_ids:
            for depth, vector in enumerate(projections[concept]):
                for axis, value in vector.coordinates.items():
                    if value > 0:
                        postings[depth, axis].add(concept)
        self._endpoints: dict[tuple[str, bool], tuple[str, ...]] = {}
        self._eligible: dict[tuple[str, bool], frozenset[str]] = {}
        for pattern in self._patterns:
            for is_before, endpoint in ((True, pattern.before), (False, pattern.after)):
                lists = [
                    postings[pattern.depth, axis]
                    for axis, value in endpoint.coordinates.items() if value > 0
                ]
                eligible = set.intersection(*lists)
                self._endpoints[pattern.id, is_before] = tuple(sorted(eligible))
                self._eligible[pattern.id, is_before] = frozenset(eligible)

    def retrieve(
        self, context: Context, position: int, limit: int,
        completions: Mapping[str, tuple[float, str]] | None = None,
    ) -> tuple[str, ...]:
        observed = {sense.concept_id for choices in context for sense in choices}
        scores = {key: score for key, (score, _) in (completions or {}).items()}
        for pattern in self._patterns:
            for before in (True, False):
                # If the evidence is before the hole, propose the after endpoint.
                endpoint = pattern.before if before else pattern.after
                strength = max(
                    (
                        endpoint_strength(self._projections[sense.concept_id][pattern.depth], endpoint)
                        for i, choices in enumerate(context)
                        if (i < position if before else i > position)
                        and pattern.min_distance <= abs(i - position) <= pattern.max_distance
                        for sense in choices
                    ),
                    default=0.0,
                )
                if strength <= 0:
                    continue
                ids = self._endpoints[pattern.id, not before]
                # Prefer observed concepts for bounded retrieval only, not scoring.
                # Other eligible concepts can still be proposed without ever occurring
                # in an observation or output sequence.
                retained = tuple(sorted(observed & self._eligible[pattern.id, not before])) + ids[:limit]
                for key in retained:
                    scores[key] = max(scores.get(key, 0.0), strength * pattern.weight)
        return tuple(sorted(
            scores, key=lambda key: (key not in observed, -scores[key], key)
        )[:limit])
