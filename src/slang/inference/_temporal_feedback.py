from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from slang.semantics import SemanticSpace, TemporalPattern

from ._policy import InferencePolicy
from ._temporal import _Hierarchy, _MergeKey, _PairAffinity, _TemporalFeedback

_FloatMatrix = NDArray[np.float64]


def evaluate_temporal_feedback(
    hierarchy: _Hierarchy, space: SemanticSpace, patterns: Sequence[TemporalPattern],
    policy: InferencePolicy,
) -> _TemporalFeedback:
    """Evaluate constituent interpretations, not their lossy parent summaries."""
    feedback = _TemporalFeedback()
    for depth, clusters in enumerate(hierarchy.levels):
        if not clusters:
            continue
        affinity = _PairAffinity(clusters, space, patterns, depth)
        cache: dict[tuple[int, int], _FloatMatrix] = {}

        def scores(i: int, j: int) -> _FloatMatrix:
            a, b = min(i, j), max(i, j)
            if (a, b) not in cache:
                cache[a, b] = affinity.scores(a, b)
            return cache[a, b] if i == a else cache[a, b].T

        for merge in hierarchy.merges:
            if merge.key[0] != depth + 1:
                continue
            i, j = merge.left, merge.right
            detail = float(scores(i, j).max()) / (1 + (j - i - 1) / policy.window_size)
            feedback.merges[merge.key] = detail

        # The same evaluation applies to lexical senses and composed alternatives.
        for i, node in enumerate(clusters):
            if len(node.options) < 2:
                continue
            support = np.zeros(len(node.options))
            for j in range(max(0, i - policy.window_size), min(len(clusters), i + policy.window_size + 1)):
                if i == j:
                    continue
                strengths = np.asarray([option.strength for option in clusters[j].options])
                local = (scores(i, j) * strengths[None, :]).max(axis=1)
                support = np.maximum(support, local)
            maximum = float(support.max())
            if maximum <= 0:
                continue
            for option, value in zip(node.options, support, strict=True):
                strength = option.prior * (
                    1 - policy.feedback_weight + policy.feedback_weight * float(value) / maximum
                )
                feedback.options[option.key(depth)] = strength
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
