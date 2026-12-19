from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.scoring import (
    ContextEvidence,
    ContextFit,
    aggregate_context,
    candidate_evidence,
)
from slang.semantic import (
    SemanticVector,
    Specificity,
    compare_vectors,
)

from ._policy import InferencePolicy
from ._temporal import _Cluster, _Possibility, _Source, nearest_clusters

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Ancestry:
    """Retained parent choices for each child interpretation at one resolution."""

    parents: dict[_Source, tuple[int, _Possibility]]
    above: "_Ancestry | None"

    @classmethod
    def descend(cls, clusters: Sequence[_Cluster], above: "_Ancestry | None") -> "_Ancestry":
        parents: dict[_Source, tuple[int, _Possibility]] = {}
        for region, cluster in enumerate(clusters):
            for option in cluster.options:
                for child in option.children:
                    if child.sources in parents:
                        raise ValueError("Ancestry requires one consistent assignment")
                    parents[child.sources] = region, option
        return cls(parents, above)

    def transfer(self, source: _Possibility, target: _Possibility, decay: float) -> float:
        """Follow this assignment and count each separation penalty once."""
        if source.sources not in self.parents or target.sources not in self.parents:
            return 0.0
        i, left = self.parents[source.sources]
        j, right = self.parents[target.sources]
        if i == j and left is not right:
            return 0.0
        factor = decay if i != j else 1.0
        if self.above is not None:
            factor *= self.above.transfer(left, right, decay if i == j else 1.0)
        return factor


def _anchor_matches(
    clusters: Sequence[_Cluster],
    anchors: tuple[int, ...],
    eligible: tuple[int, ...],
    specificity: Specificity | None,
    importance: Mapping[tuple[int, str], float],
    depth: int,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]:
    """Within one assignment, retain agreement and information separately."""
    left = [(i, option) for i in anchors for option in clusters[i].options]
    right = [(i, option) for i in eligible for option in clusters[i].options]
    if depth == 0 and specificity is not None:
        affinity, information = specificity.compare_profiles(
            [option.sources[0][1] for _, option in left],
            [option.sources[0][1] for _, option in right],
        )
    else:
        affinity, information = compare_vectors(
            [option.vector for _, option in left], [option.vector for _, option in right],
            specificity.weights if specificity is not None else None,
        )
    same_position = np.equal.outer([i for i, _ in left], [i for i, _ in right])
    affinity[same_position] = 0.0

    weights = np.array([
        sum(importance.get(source, 1.0) for source in o.sources) / len(o.sources) for _, o in left
    ])
    return affinity, weights, information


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
    specificity: Specificity | None = None,
) -> tuple[ContextEvidence, ...]:
    """Reinforce observations whose local semantic neighborhood recurs near a hole."""
    # Only explicit control observations delimit runs. Empty observations and
    # the prediction hole have no boundary semantics.
    segments = {p: bisect_left(boundaries, p) for p in lexical_positions}
    order = {segment: i for i, segment in enumerate(sorted(set(segments.values())))}
    runs = {p: order[segment] for p, segment in segments.items()}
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
        return tuple(
            ContextEvidence(np.zeros(len(node.options)), (ContextFit(),) * len(node.options))
            for node in clusters
        )

    matches, weights, information = _anchor_matches(
        clusters, anchors, eligible,
        specificity, importance or {}, depth,
    )
    indices = np.asarray(anchors)
    directions = np.array([position - clusters[i].center for i in anchors])
    # Recency is shared by a whole observation run. Reordering its words
    # cannot make one of two constituents more recent than the other.
    run_decay = {
        region: policy.distance_decay ** min(abs(region - a) for a in adjacent)
        for region in set(regions) if region is not None
    }
    contributions = [np.zeros((len(node.options), len(anchors))) for node in clusters]
    measures = [np.zeros_like(values) for values in contributions]
    columns = iter(zip(matches.T, information.T, strict=True))
    for reference in eligible:
        for source in clusters[reference].options:
            scores, info = next(columns)
            if not scores.any():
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
                aligned = (directions * displacement > 0) & (indices != j)
                match = scores * aligned * run_decay[regions[j]]
                if not match.any():
                    continue
                for k, target in enumerate(clusters[j].options):
                    weight = (
                        ancestry.transfer(source, target, policy.distance_decay)
                        if ancestry is not None else 1.0
                    )
                    if weight:
                        value = match * weight
                        improved = value > contributions[j][k]
                        measures[j][k][improved] = info[improved]
                        contributions[j][k][improved] = value[improved]
    return aggregate_context(anchors, contributions, weights, measures)


def candidate_support(
    clusters: Sequence[_Cluster],
    support: tuple[ContextEvidence, ...],
    vectors: Sequence[SemanticVector],
    policy: InferencePolicy,
    specificity: Specificity,
    lexical_ids: Sequence[str] | None,
) -> tuple[tuple[float, ContextFit], ...]:
    supported = [
        (option, weight, fit)
        for node, evidence in zip(clusters, support, strict=True)
        for option, weight, fit in zip(node.options, evidence.support, evidence.fits, strict=True)
        if weight > 0
    ]
    if not supported:
        return ((0.0, ContextFit()),) * len(vectors)
    observations, strengths, fits = zip(*supported)
    if lexical_ids is not None:
        # Lexical support belongs to the observed concept, even for identical vectors.
        sources = [option.sources[0][1] for option in observations]
        affinity = np.equal.outer(sources, lexical_ids).astype(float)
        details = np.broadcast_to([specificity.weights[key] for key in lexical_ids], affinity.shape)
        threshold = 1.0
    else:
        affinity, details = compare_vectors(
            [option.vector for option in observations], vectors, specificity.weights,
        )
        threshold = policy.cluster_threshold
    return candidate_evidence(np.asarray(strengths), fits, affinity, threshold, details)


def refine_context(
    clusters: Sequence[_Cluster],
    support: _FloatArray,
    position: int,
    policy: InferencePolicy,
    lexical_positions: set[int],
) -> set[int]:
    anchors = nearest_clusters(clusters, position, policy.window_size)
    # Projection may erase identity. Break support ties using the rarest
    # matching lexical source, counting a region once across all its layouts.
    sources = [
        {key for option in node.options for pos, key in option.sources if pos in lexical_positions}
        for node in clusters
    ]
    cues = {key for i in anchors for key in sources[i]}
    counts = Counter(key for keys in sources for key in keys & cues)
    hits = [max((1 / counts[key] for key in keys & cues), default=0.0) for keys in sources]
    ranked = sorted(
        range(len(clusters)),
        key=lambda i: (-support[i], -hits[i], clusters[i].distance(position), i),
    )
    frontier = set(anchors) | set(ranked[:policy.beam_width])
    # Retain the local neighborhoods of the selected regions.
    neighborhood = {
        j for i in frontier
        for j in range(max(0, i - policy.window_size), min(len(clusters), i + policy.window_size + 1))
    }
    return {child for i in neighborhood for child in clusters[i].children}
