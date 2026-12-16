from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from slang.scoring import option_support, refine, revised_strength
from slang.semantic import SemanticFit, SemanticSpace, vector_information
from slang.temporal import TemporalSequence

from ._policy import InferencePolicy
from ._temporal import (
    _Hierarchy,
    _MergeKey,
    _OptionKey,
    _PairAffinity,
    _Possibility,
    _TemporalFeedback,
)

_FloatMatrix = NDArray[np.float64]


class _Alignment:
    """Refine pair affinities using the actual children of each retained option."""

    def __init__(
        self, hierarchy: _Hierarchy, space: SemanticSpace,
        patterns: Sequence[TemporalSequence], weight: float,
        specificity: Mapping[str, float] | None = None,
    ) -> None:
        self._levels = hierarchy.levels
        self._specificity = specificity
        self._affinities = [
            _PairAffinity(nodes, space, patterns, depth, specificity)
            for depth, nodes in enumerate(self._levels)
        ]
        self._indices = [
            {option.sources: (i, k) for i, node in enumerate(nodes)
             for k, option in enumerate(node.options)}
            for nodes in self._levels
        ]
        self._weight = weight
        self._cache: dict[tuple[int, int, int], _FloatMatrix] = {}

    def scores(self, depth: int, i: int, j: int) -> _FloatMatrix:
        if i > j:
            return self.scores(depth, j, i).T
        key = depth, i, j
        if key not in self._cache:
            scores = self._affinities[depth].scores(i, j)
            if depth and self._weight:
                nodes = self._levels[depth]
                for a, left in enumerate(nodes[i].options):
                    for b, right in enumerate(nodes[j].options):
                        detail = self._children(depth - 1, left.children, right.children)
                        scores[a, b] = refine(
                            scores[a, b], detail, self._weight,
                            min(vector_information(o.vector, self._specificity) for o in (left, right)),
                            min(
                                max(vector_information(c.vector, self._specificity) for c in o.children)
                                for o in (left, right)
                            ),
                        )
            self._cache[key] = scores
        return self._cache[key]

    def _children(
        self, depth: int, left: tuple[_Possibility, ...], right: tuple[_Possibility, ...],
    ) -> float:
        # Binary merges or singleton projections. Preserve temporal order and
        # charge unmatched children instead of reusing the same matching child.
        def pair(a: _Possibility, b: _Possibility) -> float:
            i, k = self._indices[depth][a.sources]
            j, m = self._indices[depth][b.sources]
            return float(self.scores(depth, i, j)[k, m])

        if len(left) == len(right):
            return sum(pair(a, b) for a, b in zip(left, right, strict=True)) / len(left)
        return max(pair(a, b) for a in left for b in right) / max(len(left), len(right))


def evaluate_temporal_feedback(
    hierarchy: _Hierarchy, space: SemanticSpace, patterns: Sequence[TemporalSequence],
    policy: InferencePolicy, specificity: Mapping[str, float] | None = None,
) -> _TemporalFeedback:
    """Evaluate constituent interpretations, not their lossy parent summaries."""
    feedback = _TemporalFeedback()
    alignment = _Alignment(hierarchy, space, patterns, policy.feedback_weight, specificity)
    inherited: dict[_OptionKey, float] = {}
    for depth in reversed(range(len(hierarchy.levels))):
        clusters = hierarchy.levels[depth]
        if not clusters:
            continue
        for merge in hierarchy.merges:
            if merge.key[0] != depth + 1:
                continue
            i, j = merge.left, merge.right
            detail = float(alignment.scores(depth, i, j).max())
            feedback.merges[merge.key] = detail

        # The same evaluation applies to lexical senses and composed alternatives.
        for i, node in enumerate(clusters):
            if len(node.options) < 2:
                continue
            support = [inherited.get(option.key(depth), 0.0) for option in node.options]
            for j in range(max(0, i - policy.window_size), min(len(clusters), i + policy.window_size + 1)):
                if i == j:
                    continue
                # Compare against disjoint regions at this resolution. Do not
                # feed a child's own score or previous strength back into it.
                for k, option in enumerate(node.options):
                    for other in clusters[j].options:
                        fit = SemanticFit.compare(other.vector, option.vector, specificity)
                        evidence = option_support(fit, other.prior, weighted=specificity is not None)
                        support[k] = max(support[k], evidence)
            best = max(support)
            if not best:
                continue
            for option, value in zip(node.options, support, strict=True):
                feedback.options[option.key(depth)] = revised_strength(option.prior, value, best, policy.feedback_weight)
                # A child can occur in several competing parent layouts.
                # Take the strongest path, never sum repeated observations.
                for child in option.children:
                    key = child.key(depth - 1)
                    inherited[key] = max(inherited.get(key, 0.0), value)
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
