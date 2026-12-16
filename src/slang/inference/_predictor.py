from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from slang.memory import Context, DialogueSymbols
from slang.semantics import (
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    Specificity,
    TemporalPattern,
    TemporalSequence,
)

from ._grounding import _Ancestry, candidate_support, context_support, refine_context
from ._input import _Interpretations
from ._pattern_score import score_patterns
from ._patterns import _PatternIndex
from ._policy import InferencePolicy
from ._result import (
    ContinuationCandidate,
    MergeTrace,
    PossibilityTrace,
    Prediction,
    RefinementTrace,
    ResolutionTrace,
)
from ._sequences import _SequenceEvidence, _SequenceIndex
from ._temporal import (
    _Cluster,
    _Hierarchy,
    _MergeKey,
    _TemporalFeedback,
    build_temporal_hierarchy,
)
from ._temporal_feedback import alternative_merge, evaluate_temporal_feedback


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


@dataclass(frozen=True)
class _Evaluation:
    levels: tuple[_Level, ...]
    hierarchy: _Hierarchy
    feedback: _TemporalFeedback

    @property
    def fine_scores(self) -> dict[str, float]:
        return {group.members[0]: group.score for group in self.levels[-1].retained}

    @property
    def quality(self) -> tuple[float, float]:
        scores = self.fine_scores
        detailed = self.feedback.merges
        # A tie on continuation support is decided by the detailed coherence
        # of the selected composition, not by its optimistic coarse estimate.
        structural = sum(detailed.values()) / len(detailed) if detailed else 0.0
        return max(scores.values(), default=0.0), structural


class Predictor:
    """Infer a concept at an arbitrary time position from multiscale context."""

    def __init__(
        self,
        space: SemanticSpace,
        patterns: Sequence[TemporalPattern | TemporalSequence],
        candidate_ids: Sequence[str],
        symbols: DialogueSymbols,
        projection: CompositionProjection,
        policy: InferencePolicy,
    ) -> None:
        self._space = space
        self._policy = policy
        self._composition = projection
        self._patterns = tuple(p for p in patterns if isinstance(p, TemporalPattern))
        self._symbols = symbols
        # Only observable concepts enter retrieval and the specificity population.
        # Other concepts remain reachable through their coordinate references.
        observable = set(candidate_ids) | symbols.ids
        self._vectors = {key: space.concepts[key].vector for key in sorted(observable)}
        max_depth = max(policy.semantic_levels, *(p.depth for p in patterns), 0)
        self._projections = {
            key: tuple(space.project(vector, depth) for depth in range(max_depth + 1))
            for key, vector in self._vectors.items()
        }
        self._specificity = Specificity(space, self._projections, policy.semantic_levels)
        self._index = _PatternIndex(self._patterns, self._projections, candidate_ids)
        self._sequences = _SequenceIndex(
            tuple(p for p in patterns if isinstance(p, TemporalSequence)),
            self._projections, candidate_ids,
        )

    def _requested_axes(self, context: Context) -> frozenset[str]:
        """Keep the input's unambiguous requirements throughout its response."""
        axes: set[str] = set()
        history = reversed(context)
        for choices in history:
            ids = {choice.concept_id for choice in choices}
            if self._symbols.output in ids:
                break
            if ids & self._symbols.ids:
                return frozenset()
        for choices in history:
            if any(c.concept_id in self._symbols.ids for c in choices):
                break
            if choices:
                axes.update(set.intersection(*[
                    {axis for axis, value in self._projections[c.concept_id][1].coordinates.items()
                     if value == 1}
                    for c in choices
                ]))
        return frozenset(axes)

    def _rank(
        self,
        ids: tuple[str, ...],
        clusters: tuple[_Cluster, ...],
        active: set[int],
        position: int,
        lexical_positions: set[int],
        depth: int,
        feedback: Mapping[str, float],
        ancestry: _Ancestry | None,
        sequences: _SequenceEvidence,
        boundaries: tuple[int, ...] = (),
        requested: frozenset[str] = frozenset(),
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
        completions = sequences.completions
        if completions:
            sources = list(evidence)
            for i, group in enumerate(members):
                for key in group:
                    if key in completions and completions[key][0] > direct[i]:
                        direct[i], sources[i] = completions[key]
            evidence = tuple(sources)
        support = context_support(
            clusters, active, position, lexical_positions, depth, self._policy, ancestry, boundaries,
            {key: item.importance for key, item in sequences.matches.items()},
            self._specificity if depth == 0 else None, requested if depth == 0 else frozenset(),
        )
        grounding = candidate_support(clusters, support, representatives, depth, self._policy)
        # Temporal compatibility is required; similar observations refine it.
        scores = direct + np.where(direct > 0, (1 - direct) * grounding, 0)
        ranked = []
        for group, score, base, ground, pattern in zip(
            members, scores, direct, grounding, evidence, strict=True,
        ):
            estimate = float(score)
            if depth and feedback:
                # Known descendants are assessed using fine evidence. Unvisited
                # descendants retain their estimates, so a poor detailed result
                # can reopen an alternative in the next pass.
                detailed = max(feedback.get(key, estimate) for key in group)
                estimate = (
                    (1 - self._policy.feedback_weight) * estimate
                    + self._policy.feedback_weight * detailed
                )
            ranked.append(_RankedGroup(group, estimate, float(base), float(ground), pattern))
        ranked.sort(key=lambda group: -group.score)
        retained = ranked[:self._policy.beam_width] if depth else ranked
        return _Level(
            depth, local.axes, clusters, tuple(sorted(active)),
            tuple(float(weights.max()) for weights in support), len(ranked), tuple(retained),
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

    def _evaluate(
        self, hierarchy: _Hierarchy, ids: tuple[str, ...], position: int,
        lexical_positions: set[int], feedback: Mapping[str, float],
        sequences: _SequenceEvidence,
        boundaries: tuple[int, ...] = (),
        requested: frozenset[str] = frozenset(),
    ) -> _Evaluation:
        levels: list[_Level] = []
        ancestry = None
        active = set(range(len(hierarchy.levels[-1])))
        for depth in range(self._policy.semantic_levels, -1, -1):
            level = self._rank(
                ids, hierarchy.levels[depth], active, position, lexical_positions,
                depth, feedback, ancestry, sequences, boundaries, requested,
            )
            levels.append(level)
            ids = tuple(key for group in level.retained for key in group.members)
            if depth:
                ancestry = _Ancestry.descend(level.clusters, ancestry)
                active = refine_context(level.clusters, np.array(level.support), position, self._policy)
        temporal = evaluate_temporal_feedback(
            hierarchy, self._space, self._patterns, self._policy,
        )
        return _Evaluation(tuple(levels), hierarchy, temporal)

    @staticmethod
    def _refinement_trace(
        iteration: int, evaluation: _Evaluation, start: int,
    ) -> RefinementTrace:
        def positions(values: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(p + start for p in values)

        best_score, structure = evaluation.quality
        return RefinementTrace(
            iteration,
            tuple(
                tuple(positions(cluster) for cluster in level)
                for level in evaluation.hierarchy.signature
            ),
            len(evaluation.hierarchy.proposals),
            tuple(
                MergeTrace(
                    p.key[0], positions(p.key[1]), positions(p.key[2]), p.estimate, p.score,
                    evaluation.feedback.merges[p.key],
                )
                for p in evaluation.hierarchy.merges
            ),
            best_score, structure,
            sum(level.evaluated for level in evaluation.levels),
            len(evaluation.feedback.options),
        )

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
        lexical_positions = {
            i for i, choices in enumerate(context)
            if any(s.concept_id not in self._symbols.ids for s in choices)
        }
        boundaries = tuple(i for i, choices in enumerate(context) if choices and i not in lexical_positions)
        sequences = self._sequences.match(context, position, boundaries)
        ids = self._index.retrieve(context, position, self._policy.retrieval_limit, sequences.completions)
        if not ids:
            return Prediction((), None, 0, ())
        retrieved = len(ids)
        interpretations = _Interpretations(context, sequences.interpretations)
        requested = self._requested_axes(context[:position])
        temporal_feedback = _TemporalFeedback()
        candidate_feedback: dict[str, float] = {}
        excluded: set[_MergeKey] = set()

        def build() -> _Hierarchy:
            return build_temporal_hierarchy(
                context, position, self._space, self._vectors, self._composition,
                self._patterns, self._policy, temporal_feedback, excluded,
                {key: item.importance for key, item in sequences.matches.items()}, boundaries,
                interpretations.strengths,
            )

        hierarchy = build()
        evaluations: list[_Evaluation] = []
        for iteration in range(self._policy.feedback_iterations + 1):
            evaluation = self._evaluate(
                hierarchy, ids, position, lexical_positions, candidate_feedback, sequences,
                boundaries, requested,
            )
            evaluations.append(evaluation)
            if iteration == self._policy.feedback_iterations:
                break

            temporal_feedback.update(evaluation.feedback)
            candidate_feedback.update(evaluation.fine_scores)
            following = build()
            seen = {item.hierarchy.signature for item in evaluations}
            if following.signature in seen:
                # Even if feedback has not changed the greedy layout, use the
                # next bounded pass to test a competing composition.
                alternative = alternative_merge(hierarchy, evaluation.feedback, excluded)
                if alternative is not None:
                    excluded.add(alternative)
                    following = build()
            hierarchy = following

        chosen = max(range(len(evaluations)), key=lambda i: evaluations[i].quality)
        levels = evaluations[chosen].levels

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
        refinements = tuple(
            self._refinement_trace(i, evaluation, start) for i, evaluation in enumerate(evaluations)
        )
        selected = self._select(candidates)
        issue = None
        # Only an empty response depends on accepting the current statement.
        # An answer shared by different senses can still be selected.
        if selected and selected.concept_id == self._symbols.end:
            issue = interpretations.issue(
                levels[-1].clusters, context, position, self._symbols, self._policy,
            )
            if issue:
                selected = None
        return Prediction(
            candidates, selected, retrieved, tuple(traces), refinements, chosen,
            tuple(replace(item, position=item.position + start) for item in sequences.matches.values()),
            tuple(replace(item, position=item.position + start) for item in sequences.interpretations),
            issue,
        )
