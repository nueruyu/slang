from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantics import LocalSemanticSpace, SemanticVector, semantic_affinities

from ._policy import InferencePolicy
from ._temporal import _Cluster, _Possibility, _Source, nearest_clusters

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Ancestry:
    """Retained parent choices for each child interpretation at one resolution."""

    parents: dict[_Source, list[tuple[int, _Possibility]]]
    above: "_Ancestry | None"

    @classmethod
    def descend(cls, clusters: Sequence[_Cluster], above: "_Ancestry | None") -> "_Ancestry":
        parents: dict[_Source, list[tuple[int, _Possibility]]] = {}
        for region, cluster in enumerate(clusters):
            for option in cluster.options:
                for child in option.children:
                    parents.setdefault(child.sources, []).append((region, option))
        return cls(parents, above)

    def transfer(self, source: _Possibility, target: _Possibility, decay: float) -> float:
        """Maximize over joint paths, counting only additional strength loss."""
        strength = min(source.strength, target.strength)
        if not strength:
            return 0.0
        best = 0.0
        for i, left in self.parents.get(source.sources, ()):
            for j, right in self.parents.get(target.sources, ()):
                if i == j and left is not right:
                    continue
                weight = min(left.strength, right.strength) / strength
                if self.above is not None:
                    weight *= self.above.transfer(left, right, decay)
                best = max(best, weight * decay ** abs(i - j))
        return best


def _anchor_matches(
    clusters: Sequence[_Cluster],
    anchors: tuple[int, ...],
    eligible: tuple[int, ...],
    threshold: float,
    importance: Mapping[tuple[int, str], float],
) -> _FloatArray:
    """Gate raw similarity, retaining a separate column per reference interpretation."""
    local = LocalSemanticSpace.from_vectors(tuple(
        option.vector for i in (*anchors, *eligible) for option in clusters[i].options
    ))
    anchor_rows = local.encode(tuple(
        option.vector for i in anchors for option in clusters[i].options
    ))
    evidence_rows = local.encode(tuple(
        option.vector for i in eligible for option in clusters[i].options
    ))
    affinity = semantic_affinities(anchor_rows, evidence_rows)
    affinity[affinity < threshold] = 0.0
    anchor_strengths = np.array([o.strength for i in anchors for o in clusters[i].options])
    evidence_strengths = np.array([o.strength for i in eligible for o in clusters[i].options])
    affinity *= np.minimum(anchor_strengths[:, None], evidence_strengths[None, :])
    if importance:
        affinity *= np.array([
            max(importance.get(source, 1.0) for source in option.sources)
            for i in anchors for option in clusters[i].options
        ])[:, None]
    starts = np.cumsum([0, *(len(clusters[i].options) for i in anchors[:-1])])
    return np.maximum.reduceat(affinity, starts, axis=0)


def context_support(
    clusters: Sequence[_Cluster],
    active: set[int],
    position: int,
    lexical_positions: set[int],
    depth: int,
    policy: InferencePolicy,
    ancestry: _Ancestry | None,
    boundaries: tuple[int, ...] = (),
    importance: Mapping[tuple[int, str], float] | None = None,
) -> tuple[_FloatArray, ...]:
    """Reinforce observations whose local semantic neighborhood recurs near a hole."""
    support = tuple(np.zeros(len(node.options)) for node in clusters)
    # Only explicit control observations delimit runs. Empty observations and
    # the prediction hole have no boundary semantics.
    runs = {p: bisect_left(boundaries, p) for p in lexical_positions}
    neighbors = (max((p for p in runs if p < position), default=None),
                 min((p for p in runs if p > position), default=None))
    adjacent = {runs[p] for p in neighbors if p is not None}
    regions = []
    for node in clusters:
        spans = {runs[p] for p in node.positions if p in runs}
        regions.append(spans.pop() if len(spans) == 1 else None)
    anchors = tuple(
        i for i in nearest_clusters(clusters, position, policy.window_size)
        if regions[i] in adjacent
    )
    eligible = tuple(i for i in sorted(active | set(anchors)) if regions[i] is not None)
    if not anchors or not eligible:
        return support

    threshold = policy.cluster_threshold if depth else policy.grounding_threshold
    matches = _anchor_matches(clusters, anchors, eligible, threshold, importance or {})
    directions = np.array([position - clusters[i].center for i in anchors])
    forward = matches[directions > 0].max(axis=0, initial=0.0)
    backward = matches[directions < 0].max(axis=0, initial=0.0)
    offset = 0
    for reference in eligible:
        for source in clusters[reference].options:
            ahead, behind = forward[offset], backward[offset]
            offset += 1
            if not (ahead or behind):
                continue
            for j in range(
                max(0, reference - policy.window_size),
                min(len(clusters), reference + policy.window_size + 1),
            ):
                if regions[j] != regions[reference]:
                    continue
                # Match relative order, without preferring past over future.
                # Each end of the relation can lie on either side of the hole.
                displacement = clusters[j].center - clusters[reference].center
                if not displacement:
                    continue
                match = ahead if displacement > 0 else behind
                if not match:
                    continue
                decay = policy.distance_decay ** clusters[j].distance(position)
                for k, target in enumerate(clusters[j].options):
                    weight = (
                        ancestry.transfer(source, target, policy.distance_decay)
                        if ancestry is not None else 1.0
                    )
                    support[j][k] = max(support[j][k], match * decay * weight)
    return support


def candidate_support(
    clusters: Sequence[_Cluster],
    support: tuple[_FloatArray, ...],
    vectors: Sequence[SemanticVector],
    depth: int,
    policy: InferencePolicy,
) -> _FloatArray:
    supported = [
        (option.vector, weight * option.strength)
        for node, weights in zip(clusters, support, strict=True)
        for option, weight in zip(node.options, weights, strict=True) if weight > 0
    ]
    if not supported:
        return np.zeros(len(vectors))
    observations, strengths = zip(*supported)
    weights = np.asarray(strengths)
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
