from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from slang.memory import Context, DialogueSymbols
from slang.semantics import (
    CompositionProjection,
    Concept,
    LocalSemanticSpace,
    SemanticSpace,
    TemporalPattern,
)

from ._grounding import candidate_support, context_support, refine_context
from ._pattern_score import score_patterns
from ._patterns import _PatternIndex
from ._policy import InferencePolicy
from ._result import (
    ContinuationCandidate,
    PossibilityTrace,
    Prediction,
    ResolutionTrace,
)
from ._temporal import _Cluster, build_temporal_hierarchy


@dataclass(frozen=True)
class _RankedGroup:
    members: tuple[str, ...]
    score: float
    pattern_score: float
    support: float
    pattern: str | None


@dataclass(frozen=True)
class _Level:
    depth: int
    axes: tuple[str, ...]
    clusters: tuple[_Cluster, ...]
    active: tuple[int, ...]
    support: tuple[float, ...]
    evaluated: int
    retained: tuple[_RankedGroup, ...]


class Predictor:
    """Infer a concept at an arbitrary time position from multiscale context."""

    def __init__(
        self,
        space: SemanticSpace,
        concepts: Mapping[str, Concept],
        patterns: Sequence[TemporalPattern],
        candidate_ids: Sequence[str],
        symbols: DialogueSymbols,
        projection: CompositionProjection,
        policy: InferencePolicy,
    ) -> None:
        self._space = space
        self._policy = policy
        self._composition = projection
        self._patterns = tuple(patterns)
        self._symbols = symbols
        self._vectors = {key: concept.vector for key, concept in concepts.items()}
        max_depth = max(policy.semantic_levels, *(p.depth for p in patterns), 0)
        self._projections = {
            key: tuple(space.project(vector, depth) for depth in range(max_depth + 1))
            for key, vector in self._vectors.items()
        }
        self._index = _PatternIndex(patterns, self._projections, candidate_ids)

    def _rank(
        self,
        ids: tuple[str, ...],
        clusters: tuple[_Cluster, ...],
        active: set[int],
        position: int,
        lexical_positions: set[int],
        depth: int,
    ) -> _Level:
        vectors = tuple(self._projections[key][depth] for key in ids)
        local = LocalSemanticSpace.from_vectors((
            *vectors, *(o.vector for node in clusters for o in node.options),
        ))
        groups: dict[tuple[object, ...], list[str]] = {}
        for key, row in zip(ids, local.encode(vectors), strict=True):
            cell = local.quantized_key(row, self._policy.possibility_bins) if depth else (key,)
            groups.setdefault(cell, []).append(key)
        members = tuple(tuple(group) for group in groups.values())
        representatives = tuple(self._projections[group[0]][depth] for group in members)

        direct, evidence = score_patterns(
            self._space, self._patterns, clusters, position, representatives,
            depth, self._policy.window_size,
        )
        support = context_support(
            clusters, active, position, lexical_positions, depth, self._policy,
        )
        grounding = candidate_support(clusters, support, representatives, depth, self._policy)
        # Temporal compatibility is required; similar observations refine it.
        # Grounding modulates the association's own strength; a weak
        # temporal tendency must not become strong merely through repetition.
        scores = direct + (1 - direct) * direct * self._policy.grounding_weight * grounding
        ranked = sorted(
            (
                _RankedGroup(group, float(score), float(base), float(ground), pattern)
                for group, score, base, ground, pattern in zip(
                    members, scores, direct, grounding, evidence, strict=True,
                )
            ),
            key=lambda group: -group.score,
        )
        retained = ranked[:self._policy.beam_width] if depth else ranked
        return _Level(
            depth, local.axes, clusters, tuple(sorted(active)),
            tuple(float(value) for value in support), len(ranked), tuple(retained),
        )

    def _select(
        self, candidates: tuple[ContinuationCandidate, ...]
    ) -> ContinuationCandidate | None:
        if not candidates or candidates[0].score < self._policy.min_similarity:
            return None
        if (
            len(candidates) > 1
            and candidates[0].score - candidates[1].score <= self._policy.ambiguity_margin
        ):
            return None
        return candidates[0]

    def predict(self, context: Context, position: int | None = None) -> Prediction:
        if position is None:
            position = len(context)
        if not 0 <= position <= len(context):
            raise ValueError("Prediction position is outside the context")
        limit = self._policy.context_limit
        start = max(0, min(position - limit // 2, len(context) - limit))
        context = context[start:start + limit]
        position -= start
        # The requested location is unobserved, even when replacing an input token.
        if position < len(context):
            context = (*context[:position], (), *context[position + 1:])
        ids = self._index.retrieve(context, position, self._policy.retrieval_limit)
        if not ids:
            return Prediction((), None, 0, ())
        retrieved = len(ids)
        hierarchy = build_temporal_hierarchy(
            context, position, self._space, self._vectors, self._composition,
            self._patterns, self._policy,
        )
        lexical_positions = {
            i for i, choices in enumerate(context)
            if any(s.concept_id not in self._symbols.ids for s in choices)
        }

        levels: list[_Level] = []
        active = set(range(len(hierarchy[-1])))
        for depth in range(self._policy.semantic_levels, -1, -1):
            level = self._rank(ids, hierarchy[depth], active, position, lexical_positions, depth)
            levels.append(level)
            ids = tuple(key for group in level.retained for key in group.members)
            if depth:
                active = refine_context(
                    level.clusters, np.array(level.support), position, self._policy,
                )

        candidates = tuple(
            ContinuationCandidate(
                group.members[0], self._vectors[group.members[0]],
                group.score, group.pattern_score, group.support, group.pattern,
            )
            for group in levels[-1].retained if group.score > 0
        )
        fine_scores = {candidate.concept_id: candidate.score for candidate in candidates}
        traces = []
        for level in levels:
            groups = []
            for group in level.retained:
                scores = [fine_scores[key] for key in group.members if key in fine_scores]
                groups.append(PossibilityTrace(
                    group.members, group.members[0], group.score, max(scores) if scores else None,
                ))
            traces.append(ResolutionTrace(
                level.depth, level.axes,
                tuple(tuple(p + start for p in node.positions) for node in level.clusters),
                level.support, level.active,
                tuple(len(node.options) for node in level.clusters),
                level.evaluated, tuple(groups),
            ))
        return Prediction(candidates, self._select(candidates), retrieved, tuple(traces))
