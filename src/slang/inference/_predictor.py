from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from slang.memory import Context, DialogueSymbols, Observation, certain
from slang.semantics import (
    CompositionProjection,
    Concept,
    LocalSemanticSpace,
    SemanticSpace,
)

from ._alignment import context_similarity
from ._context import _ContextEncoder, _ReferenceLevel
from ._index import _ContinuationIndex, _Evidence
from ._policy import InferencePolicy
from ._result import (
    ContinuationCandidate,
    PossibilityTrace,
    Prediction,
    ResolutionTrace,
)
from ._temporal import _TemporalSpan


@dataclass(frozen=True)
class _EvidenceContext:
    evidence: _Evidence
    levels: tuple[_ReferenceLevel, ...]


@dataclass(frozen=True)
class _RankedGroup:
    members: tuple[_EvidenceContext, ...]
    score: float


@dataclass(frozen=True)
class _Level:
    depth: int
    axes: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    possibility_counts: tuple[int, ...]
    evaluated: int
    retained: tuple[_RankedGroup, ...]


class Predictor:
    """Predict one concept from observed continuations, without a parse schema."""

    def __init__(
        self,
        space: SemanticSpace,
        concepts: Mapping[str, Concept],
        observations: Sequence[Observation],
        symbols: DialogueSymbols,
        projection: CompositionProjection,
        policy: InferencePolicy,
    ) -> None:
        self._policy = policy
        self._composition = projection
        self._projections = {
            key: tuple(
                space.project(concept.vector, depth)
                for depth in range(policy.semantic_levels + 1)
            )
            for key, concept in concepts.items()
        }
        self._index = _ContinuationIndex(observations, symbols, self._projections, policy)
        self._references: dict[str, _EvidenceContext] = {}

    def _encoder(
        self, context: Context, evidence: Sequence[_Evidence], depth: int
    ) -> _ContextEncoder:
        ids = {
            sense.concept_id
            for choices in context
            for sense in choices
        } | {
            concept
            for entry in evidence
            for concept in (*entry.context, entry.continuation)
        }
        vectors = {key: self._projections[key][depth] for key in sorted(ids)}
        local = LocalSemanticSpace.from_vectors(tuple(vectors.values()), self._composition)
        return _ContextEncoder(vectors, local, self._composition, self._policy)

    def _reference(self, evidence: _Evidence) -> _EvidenceContext:
        cached = self._references.get(evidence.id)
        if cached is not None:
            return cached
        context = tuple(certain(concept) for concept in evidence.context)
        coarse = self._encoder(context, (evidence,), self._policy.semantic_levels)
        hierarchy = coarse.hierarchy(context)
        levels = tuple(
            self._encoder(context, (evidence,), depth).reference(
                context, hierarchy, depth
            )
            for depth in range(self._policy.semantic_levels + 1)
        )
        result = _EvidenceContext(evidence, levels)
        self._references[evidence.id] = result
        return result

    def _rank(
        self,
        context: Context,
        hierarchy: tuple[_TemporalSpan, ...],
        references: tuple[_EvidenceContext, ...],
        encoder: _ContextEncoder,
        depth: int,
    ) -> _Level:
        query = encoder.encode(context, hierarchy, depth)
        groups: dict[tuple[object, ...], list[_EvidenceContext]] = {}
        scores: dict[tuple[object, ...], float] = {}
        for ref in references:
            level = ref.levels[depth].encode(encoder.local)
            key = (
                encoder.key(level, ref.evidence.continuation)
                if depth else (ref.evidence.id,)
            )
            if key not in groups:
                groups[key] = []
                scores[key] = context_similarity(query, level, self._policy)
            groups[key].append(ref)

        ranked = sorted(
            (_RankedGroup(tuple(members), scores[key]) for key, members in groups.items()),
            key=lambda group: -group.score,
        )
        retained = ranked[:self._policy.beam_width] if depth else ranked
        return _Level(
            depth,
            encoder.local.axes,
            tuple((span.start, span.stop) for span in query.spans),
            tuple(len(option.rows) for option in query.options),
            len(ranked),
            tuple(retained),
        )

    def _candidates(self, level: _Level) -> tuple[ContinuationCandidate, ...]:
        best: dict[str, ContinuationCandidate] = {}
        for group in level.retained:
            entry = group.members[0].evidence
            best.setdefault(
                entry.continuation,
                ContinuationCandidate(
                    entry.continuation,
                    self._projections[entry.continuation][0],
                    group.score,
                    entry.id,
                ),
            )
        return tuple(best.values())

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

    def predict(self, context: Context) -> Prediction:
        context = context[-self._policy.context_limit:]
        evidence = self._index.related(context)
        if not context or not evidence:
            return Prediction((), None, len(evidence), ())

        depth = self._policy.semantic_levels
        encoder = self._encoder(context, evidence, depth)
        hierarchy = encoder.hierarchy(context)
        levels: list[_Level] = []
        frontier = tuple(self._reference(entry) for entry in evidence)
        for depth in range(self._policy.semantic_levels, -1, -1):
            if levels:
                encoder = self._encoder(context, tuple(ref.evidence for ref in frontier), depth)
            level = self._rank(context, hierarchy, frontier, encoder, depth)
            levels.append(level)
            # Retain references, not just representative vectors.
            frontier = tuple(ref for group in level.retained for ref in group.members)

        candidates = self._candidates(levels[-1])
        fine_scores = {
            group.members[0].evidence.id: group.score
            for group in levels[-1].retained
        }
        traces = []
        for level in levels:
            groups = []
            for group in level.retained:
                ids = tuple(ref.evidence.id for ref in group.members)
                scores = [fine_scores[key] for key in ids if key in fine_scores]
                groups.append(PossibilityTrace(
                    ids, ids[0], group.score, max(scores) if scores else None
                ))
            traces.append(ResolutionTrace(
                level.depth, level.axes, level.spans, level.possibility_counts,
                level.evaluated, tuple(groups),
            ))

        return Prediction(candidates, self._select(candidates), len(evidence), tuple(traces))
