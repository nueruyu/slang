from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from slang.semantics import (
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    TemporalPattern,
    project_vectors,
)

from ._patterns import pattern_affinities, pattern_vectors
from ._temporal import _Cluster, nearest_clusters


def score_patterns(
    space: SemanticSpace,
    patterns: Sequence[TemporalPattern],
    clusters: Sequence[_Cluster],
    position: int,
    vectors: Sequence[SemanticVector],
    depth: int,
    window: int,
) -> tuple[NDArray[np.float64], tuple[str | None, ...]]:
    """Score the unobserved position from both sides using the same associations."""
    best = np.zeros(len(vectors))
    evidence: list[str | None] = [None] * len(vectors)
    neighbors = tuple(clusters[i] for i in nearest_clusters(clusters, position, window))

    for original in patterns:
        pattern = original.at_depth(space, max(depth, original.depth))
        for before in (True, False):
            options = tuple(
                option
                for node in neighbors
                if any(
                    (i < position if before else i > position)
                    and pattern.min_distance <= abs(i - position) <= pattern.max_distance
                    for i in node.positions
                )
                for option in node.options
            )
            if not options:
                continue
            hops = pattern.depth - depth
            observed = project_vectors(space, tuple(o.vector for o in options), hops)
            candidates = project_vectors(space, vectors, hops)
            local = LocalSemanticSpace.from_vectors((
                *observed, *candidates, *pattern_vectors(pattern),
            ))
            rows = local.encode(observed)
            outputs = local.encode(candidates)
            pair_scores = (
                pattern_affinities(pattern, local, rows, outputs)
                if before else pattern_affinities(pattern, local, outputs, rows).T
            )
            scores = (pair_scores * np.array([o.strength for o in options])[:, None]).max(axis=0)
            improved = scores > best
            for i in np.flatnonzero(improved):
                evidence[i] = pattern.id
            best = np.maximum(best, scores)
    return best, tuple(evidence)
