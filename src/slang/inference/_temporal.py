from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
from numpy.typing import NDArray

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

_FloatMatrix = NDArray[np.float64]
_Source = tuple[tuple[int, str], ...]
_OptionKey = tuple[int, _Source, tuple[tuple[str, float], ...]]
_MergeKey = tuple[int, tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class _Possibility:
    """A lexical or composite interpretation with the same representation."""

    vector: SemanticVector
    prior: float
    strength: float
    sources: _Source
    children: tuple["_Possibility", ...] = ()

    def key(self, depth: int) -> _OptionKey:
        return depth, self.sources, tuple(sorted(self.vector.coordinates.items()))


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
class _Merge:
    key: _MergeKey
    left: int
    right: int
    estimate: float
    score: float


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
    options: dict[_OptionKey, float] = field(default_factory=dict)

    def update(self, other: "_TemporalFeedback") -> None:
        self.merges.update(other.merges)
        self.options.update(other.options)


def nearest_clusters(
    clusters: Sequence[_Cluster], position: int, window: int,
) -> tuple[int, ...]:
    return tuple(sorted(
        range(len(clusters)), key=lambda i: (clusters[i].distance(position), i)
    )[:window])


class _PairAffinity:
    """One compatibility operator for proposals and their detailed evaluation."""

    def __init__(
        self, clusters: Sequence[_Cluster], space: SemanticSpace,
        patterns: Sequence[TemporalPattern], depth: int,
    ) -> None:
        self._clusters = clusters
        self._patterns = tuple(p.at_depth(space, max(depth, p.depth)) for p in patterns)
        self._depth = depth
        self._matrices: dict[int, tuple[LocalSemanticSpace, tuple[_FloatMatrix, ...]]] = {}
        for target in sorted({depth, *(p.depth for p in self._patterns)}):
            vectors = tuple(
                project_vectors(space, tuple(o.vector for o in node.options), target - depth)
                for node in clusters
            )
            local = LocalSemanticSpace.from_vectors((
                *(v for group in vectors for v in group),
                *(v for p in self._patterns if p.depth == target for v in pattern_vectors(p)),
            ))
            self._matrices[target] = local, tuple(local.encode(group) for group in vectors)

    def scores(self, i: int, j: int) -> _FloatMatrix:
        _, rows = self._matrices[self._depth]
        result = semantic_affinities(rows[i], rows[j])
        distance = abs(self._clusters[i].center - self._clusters[j].center)
        for pattern in self._patterns:
            if pattern.min_distance <= distance <= pattern.max_distance:
                local, rows = self._matrices[pattern.depth]
                result = np.maximum(result, pattern_affinities(pattern, local, rows[i], rows[j]))
        return result


def _group(
    options: Sequence[_Possibility], local: LocalSemanticSpace, policy: InferencePolicy,
) -> tuple[_Possibility, ...]:
    # Preserve different underlying choices even when the projected vectors coincide.
    # Prefer distinct cells before filling the remaining bounded frontier.
    ordered = sorted(options, key=lambda option: -option.strength)
    groups: dict[tuple[int, ...], list[_Possibility]] = {}
    for option, row in zip(
        ordered, local.encode(tuple(option.vector for option in ordered)), strict=True,
    ):
        groups.setdefault(local.quantized_key(row, policy.possibility_bins), []).append(option)
    representatives = [members[0] for members in groups.values()]
    others = sorted(
        (option for members in groups.values() for option in members[1:]),
        key=lambda option: -option.strength,
    )
    return tuple((*representatives, *others)[:policy.beam_width])


def _apply_feedback(
    option: _Possibility, depth: int, scores: Mapping[_OptionKey, float],
) -> _Possibility:
    strength = min(option.strength, scores.get(option.key(depth), option.prior))
    return replace(option, strength=strength)


def _merge(
    left: _Cluster, right: _Cluster, local: LocalSemanticSpace,
    projection: CompositionProjection, policy: InferencePolicy,
    children: tuple[int, int], depth: int, feedback: _TemporalFeedback,
) -> _Cluster:
    rows = local.compose(
        local.encode(tuple(option.vector for option in left.options)),
        local.encode(tuple(option.vector for option in right.options)),
        projection,
    )
    options = tuple(
        _apply_feedback(_Possibility(
            local.decode(row), min(a.prior, b.prior), min(a.strength, b.strength),
            tuple(sorted((*a.sources, *b.sources))), (*a.children, *b.children),
        ), depth, feedback.options)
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
    feedback: _TemporalFeedback,
    excluded: set[_MergeKey],
) -> tuple[tuple[_Cluster, ...], tuple[_Merge, ...], tuple[_Merge, ...]]:
    if not clusters:
        return (), (), ()
    vectors = project_vectors(
        space, tuple(option.vector for node in clusters for option in node.options), 1,
    )
    local = LocalSemanticSpace.from_vectors(vectors, projection)
    nodes = []
    offset = 0
    for i, node in enumerate(clusters):
        options = tuple(
            _apply_feedback(
                _Possibility(vector, old.prior, old.strength, old.sources, (old,)),
                depth, feedback.options,
            )
            for vector, old in zip(
                vectors[offset:offset + len(node.options)], node.options, strict=True,
            )
        )
        offset += len(node.options)
        nodes.append(_Cluster(node.positions, _group(options, local, policy), (i,)))

    affinity = _PairAffinity(nodes, space, patterns, depth)
    proposals = []
    for i, left in enumerate(nodes):
        for j in range(i + 1, min(len(nodes), i + policy.window_size + 1)):
            right = nodes[j]
            estimate = float(affinity.scores(i, j).max())
            estimate /= 1.0 + (j - i - 1) / policy.window_size
            key = depth, left.positions, right.positions
            score = estimate
            if key in feedback.merges:
                score = (1 - policy.feedback_weight) * estimate + (
                    policy.feedback_weight * feedback.merges[key]
                )
            if estimate >= policy.cluster_threshold or score >= policy.cluster_threshold:
                proposals.append(_Merge(key, i, j, estimate, score))

    used: set[int] = set()
    following: list[_Cluster] = []
    selected = []
    for proposal in sorted(
        proposals, key=lambda p: (-p.score, p.right - p.left, p.left),
    ):
        i, j = proposal.left, proposal.right
        if (
            proposal.key in excluded or proposal.score < policy.cluster_threshold
            or i in used or j in used
        ):
            continue
        following.append(_merge(nodes[i], nodes[j], local, projection, policy, (i, j), depth, feedback))
        used.update((i, j))
        selected.append(proposal)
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
    patterns: Sequence[TemporalPattern],
    policy: InferencePolicy,
    feedback: _TemporalFeedback | None = None,
    excluded: set[_MergeKey] | None = None,
) -> _Hierarchy:
    feedback = feedback if feedback is not None else _TemporalFeedback()
    excluded = excluded if excluded is not None else set()
    leaves = tuple(
        _Cluster((i,), tuple(
            _apply_feedback(
                _Possibility(vectors[s.concept_id], s.prior, s.prior, ((i, s.concept_id),)),
                0, feedback.options,
            )
            for s in senses
        ))
        for i, senses in enumerate(context)
        if i != position and senses
    )
    levels = [leaves]
    proposals: list[_Merge] = []
    selected: list[_Merge] = []
    for depth in range(1, policy.semantic_levels + 1):
        following, candidates, merges = _coarsen(
            levels[-1], space, projection, patterns, policy, depth, feedback, excluded,
        )
        levels.append(following)
        proposals.extend(candidates)
        selected.extend(merges)
    return _Hierarchy(tuple(levels), tuple(proposals), tuple(selected))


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
