from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from slang.memory import Context
from slang.semantics import (
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    TemporalPattern,
    project_vectors,
    semantic_affinities,
)

from ._patterns import pattern_affinities, pattern_vectors
from ._policy import InferencePolicy


@dataclass(frozen=True)
class _Option:
    vector: SemanticVector
    prior: float


@dataclass(frozen=True)
class _Cluster:
    positions: tuple[int, ...]
    options: tuple[_Option, ...]
    children: tuple[int, ...] = ()

    @property
    def center(self) -> float:
        return sum(self.positions) / len(self.positions)

    def distance(self, position: int) -> int:
        return min(abs(i - position) for i in self.positions)


def nearest_clusters(
    clusters: Sequence[_Cluster], position: int, window: int,
) -> tuple[int, ...]:
    return tuple(sorted(
        range(len(clusters)), key=lambda i: (clusters[i].distance(position), i)
    )[:window])


def _group(
    options: Sequence[_Option], local: LocalSemanticSpace, policy: InferencePolicy,
) -> tuple[_Option, ...]:
    ordered = sorted(options, key=lambda option: -option.prior)
    groups: dict[tuple[int, ...], _Option] = {}
    for option, row in zip(
        ordered, local.encode(tuple(option.vector for option in ordered)), strict=True,
    ):
        groups.setdefault(local.quantized_key(row, policy.possibility_bins), option)
    return tuple(groups.values())[:policy.beam_width]


def _merge(
    left: _Cluster, right: _Cluster, local: LocalSemanticSpace,
    projection: CompositionProjection, policy: InferencePolicy,
    children: tuple[int, int],
) -> _Cluster:
    rows = local.compose(
        local.encode(tuple(option.vector for option in left.options)),
        local.encode(tuple(option.vector for option in right.options)),
        projection,
    )
    options = tuple(
        _Option(local.decode(row), min(a.prior, b.prior))
        for row, (a, b) in zip(rows, product(left.options, right.options), strict=True)
    )
    return _Cluster(
        tuple(sorted((*left.positions, *right.positions))),
        _group(options, local, policy), children,
    )


def _coarsen(
    clusters: tuple[_Cluster, ...],
    space: SemanticSpace,
    projection: CompositionProjection,
    patterns: Sequence[TemporalPattern],
    policy: InferencePolicy,
    depth: int,
) -> tuple[_Cluster, ...]:
    projected_patterns = tuple(
        pattern.at_depth(space, depth) for pattern in patterns if pattern.depth <= depth
    )
    vectors = project_vectors(
        space, tuple(option.vector for node in clusters for option in node.options), 1,
    )
    local = LocalSemanticSpace.from_vectors(
        (*vectors, *(v for p in projected_patterns for v in pattern_vectors(p))),
        projection,
    )
    nodes = []
    offset = 0
    for i, node in enumerate(clusters):
        options = tuple(
            _Option(vector, old.prior)
            for vector, old in zip(
                vectors[offset:offset + len(node.options)], node.options, strict=True,
            )
        )
        offset += len(node.options)
        nodes.append(_Cluster(node.positions, _group(options, local, policy), (i,)))

    rows = [local.encode(tuple(option.vector for option in node.options)) for node in nodes]
    pairs: list[tuple[float, int, int]] = []
    for i, left in enumerate(nodes):
        for j in range(i + 1, min(len(nodes), i + policy.window_size + 1)):
            right = nodes[j]
            distance = abs(right.center - left.center)
            affinity = float(semantic_affinities(rows[i], rows[j]).max())
            for pattern in projected_patterns:
                if pattern.min_distance <= distance <= pattern.max_distance:
                    affinity = max(
                        affinity, float(pattern_affinities(pattern, local, rows[i], rows[j]).max())
                    )
            # Bound the number of neighbors, not the original time extent.
            affinity /= 1.0 + (j - i - 1) / policy.window_size
            if affinity >= policy.cluster_threshold:
                pairs.append((affinity, i, j))

    used: set[int] = set()
    following: list[_Cluster] = []
    for _, i, j in sorted(pairs, key=lambda pair: (-pair[0], pair[2] - pair[1], pair[1])):
        if i not in used and j not in used:
            following.append(_merge(nodes[i], nodes[j], local, projection, policy, (i, j)))
            used.update((i, j))
    following.extend(node for i, node in enumerate(nodes) if i not in used)
    return tuple(sorted(following, key=lambda node: (node.center, node.positions)))


def build_temporal_hierarchy(
    context: Context,
    position: int,
    space: SemanticSpace,
    vectors: dict[str, SemanticVector],
    projection: CompositionProjection,
    patterns: Sequence[TemporalPattern],
    policy: InferencePolicy,
) -> tuple[tuple[_Cluster, ...], ...]:
    """Windowed semantic clustering with exact, potentially disjoint memberships."""
    leaves = tuple(
        _Cluster((i,), tuple(_Option(vectors[s.concept_id], s.prior) for s in senses))
        for i, senses in enumerate(context)
        if i != position and senses
    )
    levels = [leaves]
    if not leaves:
        return tuple(() for _ in range(policy.semantic_levels + 1))
    for depth in range(1, policy.semantic_levels + 1):
        levels.append(_coarsen(levels[-1], space, projection, patterns, policy, depth))
    return tuple(levels)
