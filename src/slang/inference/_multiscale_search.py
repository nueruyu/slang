from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod

from slang.language import LexicalSense, Lexicon
from slang.semantics import (
    BackgroundEntry,
    BackgroundIndex,
    CompositionProjection,
    Concept,
    LocalSemanticSpace,
    SemanticExpression,
    SemanticSpace,
    SemanticVector,
    project_vectors,
)

from ._composition_rule import CompositionRule
from ._multiscale_policy import MultiscaleSearchPolicy
from ._multiscale_trace import (
    MultiscaleLevelTrace,
    PossibilityTrace,
    TemporalSpanTrace,
)
from ._propagation import propagate_context, refine_choices, supported_groups
from ._result import Candidate, InferenceResult
from ._scoring import (
    ScoringPolicy,
    project_relations,
    score_candidate,
    score_relations,
    score_slot,
)
from ._search import _select
from ._span_search import _SpanResult, _SpanSearch
from ._temporal import _TemporalSpan, build_temporal_hierarchy


@dataclass(frozen=True)
class _LevelResult:
    depth: int
    local: LocalSemanticSpace
    background: tuple[BackgroundEntry, ...]
    spans: tuple[_TemporalSpan, ...]
    results: tuple[_SpanResult, ...]
    outside: tuple[tuple[float | None, ...], ...]

    def trace(
        self, rule: CompositionRule, candidates: Sequence[Candidate], attempt: int
    ) -> MultiscaleLevelTrace:
        feedback: list[list[float | None]] = [
            [None] * len(result.groups) for result in self.results
        ]
        for candidate in candidates:
            supported = supported_groups(self.spans, self.results, candidate.senses)
            for i, row in enumerate(supported):
                for j, matches in enumerate(row):
                    if matches:
                        previous = feedback[i][j]
                        if previous is None or candidate.score.total > previous:
                            feedback[i][j] = candidate.score.total

        return MultiscaleLevelTrace(
            rule_id=rule.id,
            depth=self.depth,
            axes=self.local.axes,
            background_ids=tuple(entry.id for entry in self.background),
            spans=tuple(
                TemporalSpanTrace(
                    start=span.start,
                    stop=span.stop,
                    children=span.children,
                    evaluated=result.evaluated,
                    discarded_groups=result.discarded_groups,
                    groups=tuple(
                        PossibilityTrace(
                            vector=self.local.decode(group.best.vector),
                            senses=tuple(sense.concept_id for sense in group.best.senses),
                            inside_score=group.best.inside,
                            outside_score=context,
                            member_count=len(group.members),
                            child_groups=tuple(member.children for member in group.members),
                            fine_score=fine_score,
                            local_score=group.best.local_score,
                            background_bonus=group.best.background_bonus,
                            background_id=group.best.background_id,
                            member_senses=tuple(
                                tuple(sense.concept_id for sense in member.senses)
                                for member in group.members
                            ),
                        )
                        for group, context, fine_score in zip(
                            result.groups, messages, support, strict=True
                        )
                    ),
                )
                for span, result, messages, support in zip(
                    self.spans, self.results, self.outside, feedback, strict=True
                )
            ),
            attempt=attempt,
        )


def _background_entries(
    projections: Sequence[Mapping[str, SemanticVector]],
    projection: CompositionProjection,
    indexes: Sequence[BackgroundIndex],
    policy: MultiscaleSearchPolicy,
) -> tuple[BackgroundEntry, ...]:
    if not policy.background_weight:
        return ()
    axes = projection.expand_axes({
        axis for level in projections for vector in level.values()
        for axis in vector.coordinates
    })
    return tuple(
        entry for index in indexes
        for entry in index.related(axes, policy.background_limit)
    )


def _temporal_hierarchy(
    choices: Sequence[Sequence[LexicalSense]],
    vectors: Mapping[str, SemanticVector],
    projection: CompositionProjection,
    policy: MultiscaleSearchPolicy,
) -> tuple[_TemporalSpan, ...]:
    local = LocalSemanticSpace.from_vectors(tuple(vectors.values()), projection)
    rows = []
    for senses in choices:
        selected: dict[tuple[int, ...], SemanticVector] = {}
        for sense in sorted(senses, key=lambda item: -item.prior):
            vector = vectors[sense.concept_id]
            key = local.quantized_key(local.encode((vector,))[0], policy.lod.bins)
            selected.setdefault(key, vector)
        rows.append(local.encode(tuple(selected.values())[:policy.lod.beam_width]))
    return build_temporal_hierarchy(rows, local, projection)


def _evaluate_rule(
    choices: tuple[tuple[LexicalSense, ...], ...],
    projections: Sequence[Mapping[str, SemanticVector]],
    background: Sequence[BackgroundEntry],
    space: SemanticSpace,
    projection: CompositionProjection,
    spans: tuple[_TemporalSpan, ...],
    rule: CompositionRule,
    scoring: ScoringPolicy,
    policy: MultiscaleSearchPolicy,
    attempt: int,
) -> tuple[tuple[Candidate, ...], tuple[MultiscaleLevelTrace, ...]]:
    levels = []
    for depth in range(policy.lod.levels, -1, -1):
        if any(not senses for senses in choices):
            break
        # Materialize only the axes and candidates still reachable at this level.
        ids = dict.fromkeys(sense.concept_id for senses in choices for sense in senses)
        vectors = {key: projections[depth][key] for key in ids}
        targets = project_vectors(space, tuple(slot.target for slot in rule.slots), depth)
        relations = project_relations(space, rule, depth)
        references = tuple(
            replace(entry, vector=vector)
            for entry, vector in zip(
                background,
                project_vectors(space, tuple(entry.vector for entry in background), depth),
                strict=True,
            )
        )
        local = LocalSemanticSpace.from_vectors(
            (
                *vectors.values(),
                *targets,
                *(entry.vector for entry in references),
                *(SemanticVector(dict.fromkeys(relation.axes, 1.0)) for relation in relations),
            ),
            projection,
        )
        search = _SpanSearch(
            space, local, projection, vectors, targets, references, spans,
            rule, relations, scoring, policy, depth,
        )
        results = search.evaluate(choices)
        outside = propagate_context(spans, results)
        levels.append(_LevelResult(depth, local, references, spans, results, outside))
        if depth:
            choices = refine_choices(choices, results, outside)

    candidates: list[Candidate] = []
    if levels and levels[-1].depth == 0:
        fine = levels[-1]
        for group in fine.results[-1].groups:
            hypothesis = group.best
            senses = hypothesis.senses
            vectors = tuple(projections[0][sense.concept_id] for sense in senses)
            expression = SemanticExpression(
                rule.predicate,
                {
                    slot.role: sense.concept_id
                    for slot, sense in zip(rule.slots, senses, strict=True)
                    if slot.role is not None
                },
            )
            score = score_candidate(
                tuple(sense.prior for sense in senses),
                tuple(
                    score_slot(space, vector, slot.target)
                    for vector, slot in zip(vectors, rule.slots, strict=True)
                ),
                scoring,
                score_relations(rule, vectors, rule.relations),
            )
            candidates.append(
                Candidate(
                    rule.id,
                    tuple(sense.concept_id for sense in senses),
                    expression,
                    replace(score, background_bonus=hypothesis.background_bonus),
                    fine.local.decode(hypothesis.vector),
                )
            )
    return tuple(candidates), tuple(
        level.trace(rule, candidates, attempt) for level in levels
    )


def infer_multiscale(
    words: Sequence[str],
    lexicon: Lexicon,
    concepts: Mapping[str, Concept],
    space: SemanticSpace,
    rules: Sequence[CompositionRule],
    scoring: ScoringPolicy,
    *,
    policy: MultiscaleSearchPolicy = MultiscaleSearchPolicy(),
    projection: CompositionProjection = CompositionProjection(),
    background: Sequence[BackgroundIndex] = (),
) -> InferenceResult:
    """Bounded temporal composition with semantic and possibility refinement."""
    choices = tuple(lexicon.lookup(word) for word in words)
    unknown = tuple(word for word, senses in zip(words, choices, strict=True) if not senses)
    if unknown or not choices:
        return InferenceResult((), None, unknown)
    applicable = tuple(rule for rule in rules if len(rule.slots) == len(words))
    if not applicable:
        return InferenceResult((), None)

    concept_ids = tuple(dict.fromkeys(
        sense.concept_id for senses in choices for sense in senses
    ))
    originals = tuple(concepts[key].vector for key in concept_ids)
    projections = tuple(
        dict(zip(concept_ids, project_vectors(space, originals, depth), strict=True))
        for depth in range(policy.lod.levels + 1)
    )
    references = _background_entries(projections, projection, background, policy)
    reference_count = len(applicable) * prod(len(senses) for senses in choices)
    traces: list[MultiscaleLevelTrace] = []
    candidates: list[Candidate] = []

    # If all fine paths fail, reopen discarded regions once with a wider beam.
    # A successful approximate result is not claimed to be globally optimal.
    for attempt in (1, 2):
        spans = _temporal_hierarchy(choices, projections[-1], projection, policy)
        current_traces = []
        for rule in applicable:
            found, levels = _evaluate_rule(
                choices, projections, references, space, projection, spans,
                rule, scoring, policy, attempt,
            )
            candidates.extend(found)
            current_traces.extend(levels)
        traces.extend(current_traces)
        if candidates or not any(level.pruned for level in current_traces):
            break
        policy = replace(
            policy, lod=replace(policy.lod, beam_width=policy.lod.beam_width * 2)
        )

    candidates.sort(key=lambda candidate: candidate.score.total, reverse=True)
    return InferenceResult(
        tuple(candidates),
        _select(candidates, scoring),
        reference_candidate_count=reference_count,
        multiscale_levels=tuple(traces),
    )
