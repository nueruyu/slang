from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from slang.semantics import LocalSemanticSpace, SemanticVector, semantic_affinities

from ._policy import InferencePolicy
from ._temporal import _Cluster, nearest_clusters

_FloatArray = NDArray[np.float64]


def context_support(
    clusters: Sequence[_Cluster],
    active: set[int],
    position: int,
    lexical_positions: set[int],
    depth: int,
    policy: InferencePolicy,
) -> _FloatArray:
    """Reinforce observations whose local semantic neighborhood recurs near a hole."""
    support = np.zeros(len(clusters))
    anchors = tuple(
        i for i in nearest_clusters(clusters, position, policy.window_size)
        if lexical_positions.intersection(clusters[i].positions)
    )
    eligible = tuple(
        i for i in sorted(active | set(anchors))
        if lexical_positions.intersection(clusters[i].positions)
    )
    if not anchors or not eligible:
        return support

    local = LocalSemanticSpace.from_vectors(tuple(
        option.vector for i in (*anchors, *eligible) for option in clusters[i].options
    ))
    anchor_rows = local.encode(tuple(
        option.vector for i in anchors for option in clusters[i].options
    ))
    evidence_rows = local.encode(tuple(
        option.vector for i in eligible for option in clusters[i].options
    ))
    errors = semantic_affinities(anchor_rows, evidence_rows)
    anchor_strengths = np.array([o.strength for i in anchors for o in clusters[i].options])
    evidence_strengths = np.array([o.strength for i in eligible for o in clusters[i].options])
    errors *= np.minimum(anchor_strengths[:, None], evidence_strengths[None, :])
    a_starts = np.cumsum([0, *(len(clusters[i].options) for i in anchors[:-1])])
    b_starts = np.cumsum([0, *(len(clusters[i].options) for i in eligible[:-1])])
    affinity = np.maximum.reduceat(np.maximum.reduceat(errors, a_starts, axis=0), b_starts, axis=1)
    threshold = policy.cluster_threshold if depth else policy.grounding_threshold
    for a, anchor in enumerate(anchors):
        direction = position - clusters[anchor].center
        for b, reference in enumerate(eligible):
            match = float(affinity[a, b])
            if match < threshold:
                continue
            for j in range(
                max(0, reference - policy.window_size),
                min(len(clusters), reference + policy.window_size + 1),
            ):
                if not lexical_positions.intersection(clusters[j].positions):
                    continue
                # Match relative order, without preferring past over future.
                # Each end of the relation can lie on either side of the hole.
                displacement = clusters[j].center - clusters[reference].center
                if direction * displacement <= 0:
                    continue
                support[j] = max(
                    support[j], match * policy.distance_decay ** clusters[j].distance(position)
                )
    return support


def candidate_support(
    clusters: Sequence[_Cluster],
    support: _FloatArray,
    vectors: Sequence[SemanticVector],
    depth: int,
    policy: InferencePolicy,
) -> _FloatArray:
    indices = np.flatnonzero(support > 0)
    if not len(indices):
        return np.zeros(len(vectors))
    observations = tuple(option.vector for i in indices for option in clusters[i].options)
    weights = np.array([
        support[i] * option.strength for i in indices for option in clusters[i].options
    ])
    local = LocalSemanticSpace.from_vectors((*observations, *vectors))
    affinity = semantic_affinities(local.encode(observations), local.encode(vectors))
    threshold = policy.cluster_threshold if depth else policy.grounding_threshold
    affinity[affinity < threshold] = 0.0
    return (weights[:, None] * affinity).max(axis=0)


def refine_context(
    clusters: Sequence[_Cluster],
    support: _FloatArray,
    position: int,
    policy: InferencePolicy,
) -> set[int]:
    anchors = nearest_clusters(clusters, position, policy.window_size)
    ranked = sorted(
        range(len(clusters)),
        key=lambda i: (-support[i], clusters[i].distance(position), i),
    )
    frontier = set(anchors) | set(ranked[:policy.beam_width])
    # Retain the local neighborhoods of the selected regions.
    neighborhood = {
        j for i in frontier
        for j in range(max(0, i - policy.window_size), min(len(clusters), i + policy.window_size + 1))
    }
    return {child for i in neighborhood for child in clusters[i].children}
