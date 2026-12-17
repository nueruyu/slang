from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import accumulate, product

import numpy as np
from numpy.typing import NDArray

from slang.memory import Context
from slang.possibility import diverse_frontier
from slang.scoring import refine
from slang.semantic import (
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    comparison_specificity,
    project_vectors,
    semantic_affinities,
)
from slang.temporal import Merge as _Merge
from slang.temporal import MergeKey as _MergeKey
from slang.temporal import (
    TemporalSequence,
    Transition,
    combine_transitions,
    transitions,
)
from slang.temporal import select_layout as _layout

from ._policy import InferencePolicy

_FloatMatrix = NDArray[np.float64]
_Source = tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class _Possibility:
    """A lexical or composite interpretation with the same representation."""

    vector: SemanticVector
    prior: float
    sources: _Source
    children: tuple["_Possibility", ...] = ()

    # Keep leaf contributions separate across levels. A subgroup may define
    # only a subset of its parent's axes.
    parts: tuple[tuple[SemanticVector, float], ...] = ()


@dataclass(frozen=True)
class _Cluster:
    # A batch of possibilities with a common set of original positions.
    positions: tuple[int, ...]
    options: tuple[_Possibility, ...]
    children: tuple[int, ...] = ()

    @property
    def center(self) -> float:
        return sum(self.positions) / len(self.positions)

    def distance(self, position: int) -> int:
        return min(abs(i - position) for i in self.positions)


@dataclass(frozen=True)
class _Hierarchy:
    levels: tuple[tuple[_Cluster, ...], ...]
    proposals: tuple[_Merge, ...] = ()
    merges: tuple[_Merge, ...] = ()

    @property
    def signature(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return tuple(tuple(node.positions for node in level) for level in self.levels)


@dataclass
class _TemporalFeedback:
    merges: dict[_MergeKey, float] = field(default_factory=dict)


def nearest_clusters(
    clusters: Sequence[_Cluster], position: int, window: int,
) -> tuple[int, ...]:
    return tuple(sorted(
        range(len(clusters)), key=lambda i: (clusters[i].distance(position), i)
    )[:window])


def pair_information(left: _Cluster, right: _Cluster, weights: Mapping[str, float] | None) -> float:
    if weights is None:
        return 1.0
    pairs = list(product(left.options, right.options))
    return sum(comparison_specificity(a.vector, b.vector, weights) for a, b in pairs) / len(pairs)


class _PairAffinity:
    """One compatibility operator for proposals and their detailed evaluation."""

    def __init__(
        self, clusters: Sequence[_Cluster], space: SemanticSpace,
        patterns: Sequence[TemporalSequence], depth: int,
        specificity: Mapping[str, float] | None = None,
    ) -> None:
        self._clusters = clusters
        paths = tuple(p.at_depth(space, max(depth, p.depth)) for p in patterns)
        self._offsets = tuple(accumulate((len(c.options) for c in clusters), initial=0))
        self._transitions: list[Transition] = []
        flat = tuple(o.vector for node in clusters for o in node.options)
        for target in sorted({depth, *(p.depth for p in paths)}):
            projected = project_vectors(space, flat, target - depth) if target > depth else flat
            patterns_at_depth = [p for p in paths if p.depth == target]
            local = LocalSemanticSpace.from_vectors((
                *projected, *(e.vector for p in patterns_at_depth for e in p.elements),
            ))
            rows = local.encode(projected)
            if target == depth:
                self._rows = rows
                self._relevance = local.relevance(specificity)
                self._ancestors = local.ancestor_pairs(specificity)
            for pattern in patterns_at_depth:
                self._transitions.extend(transitions(pattern, local, rows, specificity))

    def pair_scores(self, pairs: Sequence[tuple[int, int]]) -> Iterator[_FloatMatrix]:
        """Score only requested edges, preserving option matrices for ambiguous nodes."""
        if any(len(node.options) != 1 for node in self._clusters):
            for i, j in pairs:
                yield self.scores(i, j)
            return
        centers = np.array([node.center for node in self._clusters])
        # Bound temporary edge-by-axis arrays even for unusually long contexts.
        batch_size = 1024
        for start in range(0, len(pairs), batch_size):
            left, right = np.asarray(pairs[start:start + batch_size], dtype=np.intp).T
            distances = np.abs(centers[left] - centers[right])
            scores = semantic_affinities(
                self._rows[left, None], self._rows[right, None], self._relevance, self._ancestors,
            )
            combine_transitions(scores[:, 0, 0], self._transitions, left, right, distances)
            yield from scores

    def scores(self, i: int, j: int) -> _FloatMatrix:
        return self.window_scores(i, j, j + 1)[0]

    def window_scores(self, i: int, start: int, stop: int) -> tuple[_FloatMatrix, ...]:
        """Batch only the right neighbors in this window, preserving option boundaries."""
        if start >= stop:
            return ()
        offsets = self._offsets
        left = slice(offsets[i], offsets[i + 1])
        right = slice(offsets[start], offsets[stop])
        sizes = [len(node.options) for node in self._clusters[start:stop]]
        result = semantic_affinities(
            self._rows[left], self._rows[right], self._relevance, self._ancestors,
        )
        distances = np.repeat(
            [abs(self._clusters[i].center - node.center) for node in self._clusters[start:stop]],
            sizes,
        )
        combine_transitions(result, self._transitions, left, right, distances)
        return tuple(np.split(result, np.cumsum(sizes[:-1], dtype=int), axis=1))


def _group(
    options: Sequence[_Possibility], local: LocalSemanticSpace, policy: InferencePolicy,
) -> tuple[_Possibility, ...]:
    # Preserve different underlying choices even when the projected vectors coincide.
    # Prefer distinct cells before filling the remaining bounded frontier.
    if len(options) == 1:
        return tuple(options)
    ordered = sorted(options, key=lambda option: -option.prior)
    rows = local.encode(tuple(option.vector for option in ordered))
    return diverse_frontier(
        ((local.quantized_key(row, policy.possibility_bins), option)
         for option, row in zip(ordered, rows, strict=True)),
        policy.beam_width,
    )


def _merge(
    left: _Cluster, right: _Cluster, local: LocalSemanticSpace,
    projection: CompositionProjection, policy: InferencePolicy,
    children: tuple[int, int],
) -> _Cluster:
    def mapped(option: _Possibility, mapping: Mapping[str, SemanticVector]):
        if not mapping:
            return option.parts
        vectors, weights = zip(*option.parts, strict=True)
        return tuple(zip(local.transform(vectors, mapping), weights, strict=True))

    def combine(a: _Possibility, b: _Possibility) -> _Possibility:
        parts = mapped(a, projection.left) + mapped(b, projection.right)
        return _Possibility(
            SemanticVector.weighted_mean(parts), a.prior * b.prior,
            tuple(sorted((*a.sources, *b.sources))), (*a.children, *b.children), parts,
        )

    options = tuple(combine(a, b) for a, b in product(left.options, right.options))
    return _Cluster(
        tuple(sorted((*left.positions, *right.positions))),
        _group(options, local, policy), children,
    )


@dataclass(frozen=True)
class _ProjectedLevel:
    nodes: tuple[_Cluster, ...]
    local: LocalSemanticSpace
    estimates: tuple[tuple[int, int, float], ...]


# Scoped to one fixed lexical assignment. Earlier layouts determine the complete
# composition tree, including projections of noncontiguous children.
_LayoutPath = tuple[tuple[tuple[int, int], ...], ...]
_LevelCache = dict[_LayoutPath, _ProjectedLevel]


def _neighbors(
    nodes: Sequence[_Cluster], window: int, barriers: frozenset[int],
) -> Iterator[tuple[int, int]]:
    cuts = sorted(barriers)
    for i, left in enumerate(nodes):
        cut = bisect_left(cuts, left.positions[0])
        for j in range(i + 1, min(len(nodes), i + window + 1)):
            # Centers are ordered, but the rightmost members need not be.
            if cut == len(cuts) or nodes[j].positions[-1] < cuts[cut]:
                yield i, j


def _project_level(
    clusters: tuple[_Cluster, ...], space: SemanticSpace, projection: CompositionProjection,
    patterns: Sequence[TemporalSequence], policy: InferencePolicy, depth: int,
    barriers: frozenset[int], specificity: Mapping[str, float] | None,
) -> _ProjectedLevel:
    depths = policy.projection_depths
    vectors = project_vectors(
        space, tuple(v for node in clusters for option in node.options for v, _ in option.parts),
        depths[depth] - depths[depth - 1],
    )
    local = LocalSemanticSpace.from_vectors(vectors, projection)
    projected = iter(vectors)
    nodes = []
    for i, node in enumerate(clusters):
        options = []
        for old in node.options:
            parts = tuple((next(projected), weight) for _, weight in old.parts)
            vector = parts[0][0] if len(parts) == 1 else SemanticVector.weighted_mean(parts)
            options.append(
                _Possibility(vector, old.prior, old.sources, (old,), parts),
            )
        nodes.append(_Cluster(node.positions, _group(tuple(options), local, policy), (i,)))

    pairs = tuple(_neighbors(nodes, policy.window_size, barriers))
    estimates = []
    if pairs:
        affinity = _PairAffinity(nodes, space, patterns, depths[depth], specificity)
        for (i, j), scores in zip(pairs, affinity.pair_scores(pairs), strict=True):
            if scores.size == 1 and nodes[i].options[0].prior == nodes[j].options[0].prior == 1:
                estimate = scores.item()
            else:
                available = np.multiply.outer(
                    [o.prior for o in nodes[i].options], [o.prior for o in nodes[j].options],
                )
                mass = available.sum()
                estimate = float((scores * available).sum() / mass) if mass else 0.0
            estimates.append((i, j, estimate))
    return _ProjectedLevel(tuple(nodes), local, tuple(estimates))


def _coarsen(
    clusters: tuple[_Cluster, ...], level: _ProjectedLevel,
    projection: CompositionProjection, policy: InferencePolicy, depth: int,
    feedback: _TemporalFeedback, excluded: set[_MergeKey],
    specificity: Mapping[str, float] | None,
) -> tuple[tuple[_Cluster, ...], tuple[_Merge, ...], tuple[_Merge, ...]]:
    nodes, local = level.nodes, level.local
    proposals = []
    for i, j, estimate in level.estimates:
        left, right = nodes[i], nodes[j]
        key = depth, left.positions, right.positions
        score = estimate
        if key in feedback.merges:
            score = refine(
                estimate, feedback.merges[key], policy.feedback_weight,
                pair_information(left, right, specificity),
                pair_information(clusters[i], clusters[j], specificity),
            )
        if estimate >= policy.cluster_threshold or score >= policy.cluster_threshold:
            proposals.append(_Merge(key, i, j, estimate, score))
    used: set[int] = set()
    following: list[_Cluster] = []
    selected = _layout(len(nodes), [
        p for p in proposals if p.key not in excluded and p.score >= policy.cluster_threshold
    ])
    for proposal in selected:
        i, j = proposal.left, proposal.right
        following.append(_merge(nodes[i], nodes[j], local, projection, policy, (i, j)))
        used.update((i, j))
    # Leaving an element unmerged is also a possible composition.
    following.extend(node for i, node in enumerate(nodes) if i not in used)
    return (
        tuple(sorted(following, key=lambda node: (node.center, node.positions))),
        tuple(proposals),
        tuple(selected),
    )


def build_temporal_hierarchy(
    context: Context,
    position: int,
    space: SemanticSpace,
    vectors: Mapping[str, SemanticVector],
    projection: CompositionProjection,
    patterns: Sequence[TemporalSequence],
    policy: InferencePolicy,
    feedback: _TemporalFeedback | None = None,
    excluded: set[_MergeKey] | None = None,
    importance: Mapping[tuple[int, str], float] | None = None,
    boundaries: tuple[int, ...] = (),
    specificity: Mapping[str, float] | None = None,
    *, cache: _LevelCache | None = None,
) -> _Hierarchy:
    feedback = feedback if feedback is not None else _TemporalFeedback()
    excluded = excluded if excluded is not None else set()
    importance = importance or {}
    leaves = tuple(
        _Cluster((i,), tuple(
            _Possibility(
                vectors[s.concept_id], s.prior, ((i, s.concept_id),),
                parts=((vectors[s.concept_id], importance.get((i, s.concept_id), 1.0)),),
            )
            for s in senses
        ))
        for i, senses in enumerate(context)
        if i != position and senses
    )
    levels = [leaves]
    proposals: list[_Merge] = []
    selected: list[_Merge] = []
    cache = {} if cache is None else cache
    path: _LayoutPath = ()
    barriers = frozenset((*boundaries, position))
    for depth in range(1, len(policy.projection_depths)):
        if path not in cache:
            cache[path] = _project_level(
                levels[-1], space, projection, patterns, policy, depth, barriers, specificity,
            )
        following, candidates, merges = _coarsen(
            levels[-1], cache[path], projection, policy, depth, feedback, excluded, specificity,
        )
        path += (tuple((merge.left, merge.right) for merge in merges),)
        levels.append(following)
        proposals.extend(candidates)
        selected.extend(merges)
    return _Hierarchy(tuple(levels), tuple(proposals), tuple(selected))
