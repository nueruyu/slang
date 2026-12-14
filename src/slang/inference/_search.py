from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from math import prod

from slang.language import Lexicon
from slang.semantics import Concept, SemanticExpression, SemanticSpace

from ._composition_rule import CompositionRule
from ._lod_policy import LodSearchPolicy
from ._lod_search import _SearchRegion, refine_regions
from ._result import Candidate, InferenceResult
from ._scoring import ScoringPolicy, score_candidate, score_relations, score_slot


def _evaluate_region(
    region: _SearchRegion,
    concepts: Mapping[str, Concept],
    space: SemanticSpace,
    policy: ScoringPolicy,
) -> Iterator[Candidate]:
    rule = region.rule
    # Both modes reuse independent slot scores while evaluating inter-role relations.
    slot_scores = tuple(
        {
            sense.concept_id: score_slot(
                space, concepts[sense.concept_id].vector, slot.target
            )
            for sense in choices
        }
        for choices, slot in zip(region.choices, rule.slots, strict=True)
    )
    for senses in product(*region.choices):
        bindings = {
            slot.role: sense.concept_id
            for slot, sense in zip(rule.slots, senses, strict=True)
            if slot.role is not None
        }
        slots = tuple(
            scores[sense.concept_id]
            for scores, sense in zip(slot_scores, senses, strict=True)
        )
        vectors = tuple(concepts[sense.concept_id].vector for sense in senses)
        yield Candidate(
            rule.id,
            tuple(sense.concept_id for sense in senses),
            SemanticExpression(rule.predicate, bindings),
            score_candidate(
                tuple(sense.prior for sense in senses),
                slots,
                policy,
                score_relations(rule, vectors, rule.relations),
            ),
        )


def _select(candidates: Sequence[Candidate], policy: ScoringPolicy) -> Candidate | None:
    selected = next(
        (candidate for candidate in candidates if candidate.score.compatible), None
    )
    if selected is None:
        return None
    for other in candidates:
        if selected.score.total - other.score.total > policy.ambiguity_margin:
            break
        if other.score.compatible and selected.expression != other.expression:
            return None
    return selected


def infer(
    words: Sequence[str],
    lexicon: Lexicon,
    concepts: Mapping[str, Concept],
    space: SemanticSpace,
    rules: Sequence[CompositionRule],
    policy: ScoringPolicy,
    *,
    lod: LodSearchPolicy | None = None,
) -> InferenceResult:
    choices = tuple(lexicon.lookup(word) for word in words)
    unrecognized = tuple(
        word for word, senses in zip(words, choices, strict=True) if not senses
    )
    if unrecognized:
        return InferenceResult((), None, unrecognized)

    applicable = tuple(rule for rule in rules if len(rule.slots) == len(words))
    reference_count = len(applicable) * prod(len(senses) for senses in choices)
    regions = tuple(_SearchRegion(rule, choices) for rule in applicable)
    levels = ()
    if lod is not None:
        regions, levels = refine_regions(regions, concepts, space, policy, lod)

    candidates = sorted(
        (
            candidate
            for region in regions
            for candidate in _evaluate_region(region, concepts, space, policy)
        ),
        key=lambda candidate: candidate.score.total,
        reverse=True,
    )
    return InferenceResult(
        tuple(candidates),
        _select(candidates, policy),
        reference_candidate_count=reference_count,
        lod_levels=levels,
    )
