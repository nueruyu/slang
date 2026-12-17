from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from slang.scoring import refine, weighted_mean
from slang.semantic import SemanticSpace, comparison_specificity
from slang.temporal import TemporalSequence

from ._policy import InferencePolicy
from ._temporal import (
    _Hierarchy,
    _MergeKey,
    _PairAffinity,
    _Possibility,
    _TemporalFeedback,
)

_FloatMatrix = NDArray[np.float64]


_T = TypeVar("_T")


def _aligned(left: tuple[_T, ...], right: tuple[_T, ...]) -> Iterator[tuple[_T, _T]]:
    if len(left) == len(right):
        return zip(left, right, strict=True)
    return product(left, right)


class _Alignment:
    """Refine pair affinities using the actual children of each retained option."""

    def __init__(
        self, hierarchy: _Hierarchy, space: SemanticSpace,
        patterns: Sequence[TemporalSequence], weight: float,
        specificity: Mapping[str, float] | None = None,
        projections: tuple[int, ...] | None = None,
    ) -> None:
        self._projections = projections or tuple(range(len(hierarchy.levels)))
        self._levels = hierarchy.levels
        self._specificity = specificity
        self._space = space
        self._patterns = patterns
        self._affinities: dict[int, _PairAffinity] = {}
        self._raw: dict[tuple[int, int, int], _FloatMatrix] = {}
        self._indices = [
            {option.sources: (i, k) for i, node in enumerate(nodes)
             for k, option in enumerate(node.options)}
            for nodes in self._levels
        ]
        self._weight = weight
        self._cache: dict[tuple[int, int, int], _FloatMatrix] = {}

    def _affinity(self, depth: int) -> _PairAffinity:
        if depth not in self._affinities:
            self._affinities[depth] = _PairAffinity(
                self._levels[depth], self._space, self._patterns, self._projections[depth], self._specificity,
            )
        return self._affinities[depth]

    def prepare(self, hierarchy: _Hierarchy) -> None:
        """Collect dependencies top down before recursively refining the same pairs."""
        required: list[set[tuple[int, int]]] = [set() for _ in self._levels]
        for merge in hierarchy.merges:
            required[merge.key[0] - 1].add((merge.left, merge.right))
        for depth in reversed(range(len(required))):
            if not required[depth]:
                continue
            nodes = self._levels[depth]
            pairs = sorted(required[depth])
            scores = self._affinity(depth).pair_scores(pairs)
            for (i, j), matrix in zip(pairs, scores, strict=True):
                self._raw[depth, i, j] = matrix
                if depth and self._weight:
                    for a, b in _aligned(nodes[i].children, nodes[j].children):
                        required[depth - 1].add((a, b) if a < b else (b, a))

    def scores(self, depth: int, i: int, j: int) -> _FloatMatrix:
        if i > j:
            return self.scores(depth, j, i).T
        key = depth, i, j
        if key not in self._cache:
            scores = self._raw.pop(key, None)
            if scores is None:
                scores = self._affinity(depth).scores(i, j)
            if depth and self._weight:
                nodes = self._levels[depth]
                for a, left in enumerate(nodes[i].options):
                    for b, right in enumerate(nodes[j].options):
                        detail, information = self._children(depth - 1, left.children, right.children)
                        scores[a, b] = refine(
                            scores[a, b], detail, self._weight,
                            comparison_specificity(left.vector, right.vector, self._specificity) if self._specificity else 1.0,
                            information,
                        )
            self._cache[key] = scores
        return self._cache[key]

    def _children(
        self, depth: int, left: tuple[_Possibility, ...], right: tuple[_Possibility, ...],
    ) -> tuple[float, float]:
        # Align ordered children. A singleton has only one child slot to cover.
        pairs = _aligned(left, right)
        evidence = []
        for a, b in pairs:
            i, k = self._indices[depth][a.sources]
            j, m = self._indices[depth][b.sources]
            score = float(self.scores(depth, i, j)[k, m])
            information = (
                comparison_specificity(a.vector, b.vector, self._specificity)
                if self._specificity is not None else 1.0
            )
            evidence.append((score, information))
        coverage = min(len(left), len(right)) / max(len(left), len(right))
        return weighted_mean(evidence) * coverage, sum(w for _, w in evidence) / len(evidence)


def evaluate_temporal_feedback(
    hierarchy: _Hierarchy, space: SemanticSpace, patterns: Sequence[TemporalSequence],
    policy: InferencePolicy, specificity: Mapping[str, float] | None = None,
) -> _TemporalFeedback:
    """Evaluate constituent interpretations, not their lossy parent summaries."""
    feedback = _TemporalFeedback()
    alignment = _Alignment(hierarchy, space, patterns, policy.feedback_weight, specificity,
                           policy.projection_depths)
    alignment.prepare(hierarchy)
    for merge in hierarchy.merges:
        depth = merge.key[0] - 1
        detail = alignment.scores(depth, merge.left, merge.right)
        feedback.merges[merge.key] = float(detail.mean())
    return feedback


def alternative_merge(
    hierarchy: _Hierarchy, feedback: _TemporalFeedback, excluded: set[_MergeKey],
) -> _MergeKey | None:
    """Explore a competing composition (including no merge) at the weakest decision."""
    candidates = [p for p in hierarchy.merges if p.key not in excluded]
    if not candidates:
        return None
    # First revisit the strongest overestimates; prefer actual competitors on ties.
    return min(candidates, key=lambda p: (
        feedback.merges.get(p.key, p.estimate) - p.estimate,
        not any(
            q.key != p.key and q.key[0] == p.key[0]
            and {p.left, p.right} & {q.left, q.right}
            for q in hierarchy.proposals
        ),
        p.score,
        p.key,
    )).key
