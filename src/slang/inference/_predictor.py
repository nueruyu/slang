from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from slang.memory import Context, DialogueSymbols
from slang.possibility import assignments, group_candidates
from slang.scoring import (
    PatternPool,
    assignment_support,
    context_score,
    continuation_score,
    refine,
)
from slang.semantic import (
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    Specificity,
)
from slang.temporal import TemporalSequence, distinct_patterns

from ._grounding import _Ancestry, candidate_support, context_support, refine_context
from ._input import _Interpretations
from ._policy import InferencePolicy
from ._result import (
    ContextFit,
    ContinuationCandidate,
    MergeTrace,
    OutputDecision,
    PossibilityTrace,
    Prediction,
    RefinementTrace,
    ResolutionTrace,
)
from ._sequences import _SequenceEvidence, _SequenceIndex
from ._temporal import (
    _Cluster,
    _Hierarchy,
    _LevelCache,
    _MergeKey,
    _TemporalFeedback,
    build_temporal_hierarchy,
)
from ._temporal_feedback import alternative_merge, evaluate_temporal_feedback


@dataclass(frozen=True)
class _RankedCandidate:
    key: str
    score: float
    support: float
    pattern: PatternPool
    context_fit: ContextFit
    raw_support: float


@dataclass(frozen=True)
class _Level:
    depth: int
    axes: tuple[str, ...]
    clusters: tuple[_Cluster, ...]
    active: tuple[int, ...]
    support: tuple[float, ...]
    evaluated: int
    retained: tuple[_RankedCandidate, ...]


@dataclass(frozen=True)
class _Evaluation:
    levels: tuple[_Level, ...]
    hierarchy: _Hierarchy
    feedback: _TemporalFeedback

    @property
    def fine_scores(self) -> dict[str, float]:
        return {group.key: group.score for group in self.levels[-1].retained}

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
        patterns: Sequence[TemporalSequence],
        candidate_ids: Sequence[str],
        symbols: DialogueSymbols,
        projection: CompositionProjection,
        policy: InferencePolicy,
    ) -> None:
        self._space = space
        self._policy = policy
        self._composition = projection
        self._patterns = distinct_patterns(tuple(patterns))
        self._symbols = symbols
        # Only observable concepts enter retrieval.
        # Other concepts remain reachable through their coordinate references.
        observable = set(candidate_ids) | symbols.ids
        self._vectors = {key: space.concepts[key].vector for key in sorted(observable)}
        max_depth = max(policy.semantic_levels, *(p.depth for p in patterns), 0)
        self._projections = {
            key: tuple(space.project(vector, depth) for depth in range(max_depth + 1))
            for key, vector in self._vectors.items()
        }
        self._specificity = Specificity(space, self._projections, policy.semantic_levels)
        self._sequences = _SequenceIndex(
            self._patterns, self._projections, candidate_ids, policy.minimum_agreement,
            self._specificity.weights,
        )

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
    ) -> _Level:
        semantic_depth = self._policy.projection_depths[depth]
        vectors = tuple(self._projections[key][semantic_depth] for key in ids)
        local = LocalSemanticSpace.from_vectors((
            *vectors, *(o.vector for node in clusters for o in node.options),
        ))
        # A search cell controls diversity only. Score each member against
        # its own vector and pattern even when their quantized keys coincide.
        cells = {
            key: local.quantized_key(row, self._policy.possibility_bins)
            for key, row in zip(ids, local.encode(vectors), strict=True)
        } if depth else {}
        support = context_support(
            clusters, active, position, lexical_positions, depth, self._policy, ancestry, boundaries,
            {key: item.importance for key, item in sequences.matches.items()},
            self._specificity,
        )
        grounding = candidate_support(
            clusters, support, vectors, semantic_depth, self._policy, self._specificity,
            ids if depth == 0 else None,
        )
        # Temporal compatibility is required; similar observations refine it.
        ranked = []
        for key, (ground, context_fit) in zip(ids, grounding, strict=True):
            pattern = sequences.completions[key]
            estimate = continuation_score(pattern.score, ground)
            if depth and key in feedback:
                estimate = refine(estimate, feedback[key], self._policy.feedback_weight)
            ranked.append(_RankedCandidate(key, estimate, ground, pattern, context_fit, ground))
        ranked.sort(key=lambda group: -group.score)
        if depth:
            groups = group_candidates((cells[item.key], item) for item in ranked)
            retained = [item for group in groups[:self._policy.beam_width] for item in group]
        else:
            retained = ranked
        return _Level(
            depth, local.axes, clusters, tuple(sorted(active)),
            tuple(float(item.support.item()) for item in support), len(ranked), tuple(retained),
        )

    def _evaluate(
        self, hierarchy: _Hierarchy, ids: tuple[str, ...], position: int,
        lexical_positions: set[int], feedback: Mapping[str, float],
        sequences: _SequenceEvidence,
        boundaries: tuple[int, ...] = (),
    ) -> _Evaluation:
        levels: list[_Level] = []
        ancestry = None
        active = set(range(len(hierarchy.levels[-1])))
        for depth in reversed(range(len(hierarchy.levels))):
            level = self._rank(
                ids, hierarchy.levels[depth], active, position, lexical_positions,
                depth, feedback, ancestry, sequences, boundaries,
            )
            levels.append(level)
            ids = tuple(group.key for group in level.retained)
            if depth:
                ancestry = _Ancestry.descend(level.clusters, ancestry)
                active = refine_context(
                    level.clusters, np.array(level.support), position, self._policy, lexical_positions,
                )
        temporal = evaluate_temporal_feedback(
            hierarchy, self._space, self._patterns, self._policy, self._specificity.weights,
        )
        # Each depth supplies its raw observation once, without feedback scores.
        observations: dict[str, list[_RankedCandidate]] = {}
        for level in levels:
            for item in level.retained:
                observations.setdefault(item.key, []).append(item)
        integrated = []
        for item in levels[-1].retained:
            evidence = observations.get(item.key, [])
            ground = context_score([(g.raw_support, g.context_fit) for g in evidence])
            integrated.append(replace(
                item, support=ground, score=continuation_score(item.pattern.score, ground),
            ))
        levels[-1] = replace(levels[-1], retained=tuple(sorted(integrated, key=lambda g: -g.score)))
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
            0,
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
        ambiguous = [i for i, row in enumerate(context) if len(row) > 1]
        if not ambiguous:
            return self._predict_assignment(context, position, start)
        paths = assignments(
            ([(sense, sense.prior) for sense in sorted(context[i], key=lambda s: s.concept_id)]
             for i in ambiguous), self._policy.beam_width,
        )
        results = []
        for path in paths:
            fixed = list(context)
            choices = []
            for i, sense in zip(ambiguous, path, strict=True):
                fixed[i] = (sense,)
                choices.append((start + i, sense.concept_id))
            result = self._predict_assignment(tuple(fixed), position, start, context)
            support = assignment_support([
                sense.score for sense in result.senses
                if (sense.position, sense.concept_id) in choices
            ], len(choices), result.candidates[0].score if result.candidates else 0.0)
            results.append(replace(result, choices=tuple(choices), interpretation_support=support))
        return self._policy.output.choose_assignment(tuple(results))

    def _predict_assignment(
        self, context: Context, position: int, start: int, alternatives: Context = (),
    ) -> Prediction:
        lexical_positions = {
            i for i, choices in enumerate(context)
            if any(s.concept_id not in self._symbols.ids for s in choices)
        }
        boundaries = tuple(i for i, choices in enumerate(context) if choices and i not in lexical_positions)
        sequences = self._sequences.match(context, position, boundaries, alternatives, offset=start)
        observed = {s.concept_id for choices in context for s in choices}
        ids = tuple(sorted(sequences.completions, key=lambda key: (
            key not in observed, -sequences.completions[key].score, key,
        ))[:self._policy.retrieval_limit])
        interpretations = _Interpretations(sequences.interpretations)
        observed_fits = tuple(
            replace(item, position=item.position + start,
                    cue_positions=tuple(p + start for p in item.cue_positions))
            for item in sequences.interpretations
        )
        senses = tuple(replace(item, position=item.position + start) for item in interpretations.senses)
        matches = tuple(
            replace(item, position=item.position + start) for item in sequences.matches.values()
        )
        if not ids:
            return Prediction(
                (), OutputDecision("empty"), 0, (),
                element_matches=matches, interpretations=observed_fits, senses=senses,
            )
        retrieved = len(ids)
        temporal_feedback = _TemporalFeedback()
        candidate_feedback: dict[str, float] = {}
        excluded: set[_MergeKey] = set()

        projected: _LevelCache = {}

        def build() -> _Hierarchy:
            return build_temporal_hierarchy(
                context, position, self._space, self._vectors, self._composition,
                self._patterns, self._policy, temporal_feedback, excluded,
                {key: item.importance for key, item in sequences.matches.items()}, boundaries,
                self._specificity.weights, cache=projected,
            )

        hierarchy = build()
        evaluations: list[_Evaluation] = []
        for iteration in range(self._policy.feedback_iterations + 1):
            evaluation = self._evaluate(
                hierarchy, ids, position, lexical_positions, candidate_feedback, sequences,
                boundaries,
            )
            evaluations.append(evaluation)
            if iteration == self._policy.feedback_iterations:
                break

            temporal_feedback = evaluation.feedback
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

        candidates = self._candidates(levels[-1])
        fine_scores = {candidate.concept_id: candidate.score for candidate in candidates}
        traces = []
        for level in levels:
            groups = []
            for group in level.retained:
                groups.append(PossibilityTrace(
                    (group.key,), group.key, group.score, fine_scores.get(group.key),
                    group.context_fit, group.raw_support,
                ))
            traces.append(ResolutionTrace(
                level.depth, level.axes,
                tuple(tuple(p + start for p in node.positions) for node in level.clusters),
                level.support, level.active,
                tuple(len(node.options) for node in level.clusters),
                level.evaluated, tuple(groups), self._policy.projection_depths[level.depth],
            ))
        refinements = tuple(
            self._refinement_trace(i, evaluation, start) for i, evaluation in enumerate(evaluations)
        )
        decision = self._policy.output.assess(
            candidates, self._projections, self._policy.semantic_levels,
        )
        return Prediction(
            candidates, decision, retrieved, tuple(traces), refinements, chosen,
            matches, observed_fits, senses,
        )

    def _candidates(self, level: _Level) -> tuple[ContinuationCandidate, ...]:
        return tuple(
            ContinuationCandidate(
                group.key, self._vectors[group.key],
                group.score, group.pattern.score, group.support, group.pattern.pattern, group.pattern,
                group.context_fit,
            )
            for group in level.retained if group.score > 0
        )
