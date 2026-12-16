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
    TemporalSequence,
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

    # Keep leaf contributions separate across levels. A subgroup may define
    # only a subset of its parent's axes.
    parts: tuple[tuple[SemanticVector, float], ...] = ()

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
        patterns: Sequence[TemporalSequence], depth: int,
    ) -> None:
        self._clusters = clusters
        self._patterns = tuple(p.at_depth(space, max(depth, p.depth)) for p in patterns)
        self._depth = depth
        self._matrices: dict[int, tuple[LocalSemanticSpace, tuple[_FloatMatrix, ...]]] = {}
        for target in sorted({depth, *(p.depth for p in self._patterns)}):
            flat = tuple(o.vector for node in clusters for o in node.options)
            projected = project_vectors(space, flat, target - depth) if target > depth else flat
            vectors = []
            offset = 0
            for node in clusters:
                stop = offset + len(node.options)
                vectors.append(projected[offset:stop])
                offset = stop
            local = LocalSemanticSpace.from_vectors((
                *(v for group in vectors for v in group),
                *(v for p in self._patterns if p.depth == target for v in pattern_vectors(p)),
            ))
            self._matrices[target] = local, tuple(local.encode(group) for group in vectors)

    def scores(self, i: int, j: int) -> _FloatMatrix:
        return self.window_scores(i, j, j + 1)[0]

    def window_scores(self, i: int, start: int, stop: int) -> tuple[_FloatMatrix, ...]:
        """Batch only the right neighbors in this window, preserving option boundaries."""
        if start >= stop:
            return ()
        _, rows = self._matrices[self._depth]
        sizes = [len(row) for row in rows[start:stop]]
        result = semantic_affinities(rows[i], np.concatenate(rows[start:stop]))
        distances = np.repeat(
            [abs(self._clusters[i].center - node.center) for node in self._clusters[start:stop]],
            sizes,
        )
        for pattern in self._patterns:
            local, projected = self._matrices[pattern.depth]
            for index, link in enumerate(pattern.links):
                valid = (distances >= link.min_distance) & (distances <= link.max_distance)
                if valid.any():
                    right = np.concatenate(projected[start:stop])[valid]
                    scores = pattern_affinities(pattern, index, local, projected[i], right)
                    result[:, valid] = np.maximum(result[:, valid], scores)
        return tuple(np.split(result, np.cumsum(sizes[:-1], dtype=int), axis=1))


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
    def mapped(option: _Possibility, mapping: Mapping[str, SemanticVector]):
        if not mapping:
            return option.parts
        vectors, weights = zip(*option.parts, strict=True)
        return tuple(zip(local.transform(vectors, mapping), weights, strict=True))

    def combine(a: _Possibility, b: _Possibility) -> _Possibility:
        parts = mapped(a, projection.left) + mapped(b, projection.right)
        return _apply_feedback(_Possibility(
            SemanticVector.weighted_mean(parts), min(a.prior, b.prior), min(a.strength, b.strength),
            tuple(sorted((*a.sources, *b.sources))), (*a.children, *b.children), parts,
        ), depth, feedback.options)

    options = tuple(combine(a, b) for a, b in product(left.options, right.options))
    return _Cluster(
        tuple(sorted((*left.positions, *right.positions))),
        _group(options, local, policy), children,
    )


def _layout(
    size: int, candidates: Sequence[_Merge],
) -> list[_Merge]:
    """Optimize disjoint adjacent pairs over prefixes, then fill isolated gaps."""
    adjacent = {p.right: p for p in candidates if p.left + 1 == p.right}
    totals = [0.0] * (size + 1)
    chosen = set()
    for end in range(1, size + 1):
        totals[end] = totals[end - 1]
        pair = adjacent.get(end - 1)
        if pair and totals[pair.left] + pair.score > totals[end]:
            totals[end] = totals[pair.left] + pair.score
            chosen.add(end)
    selected = []
    end = size
    while end:
        if end in chosen:
            selected.append(adjacent[end - 1])
            end -= 2
        else:
            end -= 1
    # A nonlocal association may span unused observations. It must never
    # cross another accepted association or displace a contiguous layout.
    occupied = {i for p in selected for i in (p.left, p.right)}
    for p in sorted(candidates, key=lambda p: -p.score):
        span = range(p.left, p.right + 1)
        if occupied.isdisjoint(span):
            selected.append(p)
            occupied.update(span)
    return sorted(selected, key=lambda p: p.left)


def _coarsen(
    clusters: tuple[_Cluster, ...],
    space: SemanticSpace,
    projection: CompositionProjection,
    patterns: Sequence[TemporalSequence],
    policy: InferencePolicy,
    depth: int,
    feedback: _TemporalFeedback,
    excluded: set[_MergeKey],
    barriers: frozenset[int],
) -> tuple[tuple[_Cluster, ...], tuple[_Merge, ...], tuple[_Merge, ...]]:
    if not clusters:
        return (), (), ()
    vectors = project_vectors(
        space, tuple(v for node in clusters for option in node.options for v, _ in option.parts), 1,
    )
    local = LocalSemanticSpace.from_vectors(vectors, projection)
    projected = iter(vectors)
    nodes = []
    for i, node in enumerate(clusters):
        options = []
        for old in node.options:
            parts = tuple((next(projected), weight) for _, weight in old.parts)
            vector = parts[0][0] if len(parts) == 1 else SemanticVector.weighted_mean(parts)
            options.append(_apply_feedback(
                _Possibility(vector, old.prior, old.strength, old.sources, (old,), parts),
                depth, feedback.options,
            ))
        nodes.append(_Cluster(node.positions, _group(tuple(options), local, policy), (i,)))

    affinity = _PairAffinity(nodes, space, patterns, depth)
    proposals = []
    for i, left in enumerate(nodes):
        stop = min(len(nodes), i + policy.window_size + 1)
        for j, scores in enumerate(affinity.window_scores(i, i + 1, stop), i + 1):
            right = nodes[j]
            if any(left.positions[0] <= p <= right.positions[-1] for p in barriers):
                continue
            available = np.minimum.outer(
                [o.strength for o in left.options], [o.strength for o in right.options],
            )
            estimate = float((scores * available).max())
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
    selected = _layout(len(nodes), [
        p for p in proposals if p.key not in excluded and p.score >= policy.cluster_threshold
    ])
    for proposal in selected:
        i, j = proposal.left, proposal.right
        following.append(_merge(nodes[i], nodes[j], local, projection, policy, (i, j), depth, feedback))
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
    strengths: Mapping[tuple[int, str], float] | None = None,
) -> _Hierarchy:
    feedback = feedback if feedback is not None else _TemporalFeedback()
    excluded = excluded if excluded is not None else set()
    importance = importance or {}
    strengths = strengths or {}
    leaves = tuple(
        _Cluster((i,), tuple(
            _apply_feedback(
                _Possibility(
                    vectors[s.concept_id], s.prior, strengths.get((i, s.concept_id), s.prior),
                    ((i, s.concept_id),),
                    parts=((vectors[s.concept_id], importance.get((i, s.concept_id), 1.0)),),
                ),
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
            frozenset((*boundaries, position)),
        )
        levels.append(following)
        proposals.extend(candidates)
        selected.extend(merges)
    return _Hierarchy(tuple(levels), tuple(proposals), tuple(selected))
