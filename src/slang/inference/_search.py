from collections.abc import Mapping, Sequence
from itertools import product

from slang.language import Lexicon
from slang.semantics import Concept, SemanticExpression, SemanticSpace

from ._composition_rule import CompositionRule
from ._result import Candidate, InferenceResult
from ._scoring import ScoringPolicy, score_candidate, score_slot


def infer(
    words: Sequence[str],
    lexicon: Lexicon,
    concepts: Mapping[str, Concept],
    space: SemanticSpace,
    rules: Sequence[CompositionRule],
    policy: ScoringPolicy,
) -> InferenceResult:
    choices = tuple(lexicon.lookup(word) for word in words)
    unrecognized = tuple(word for word, senses in zip(words, choices) if not senses)
    if unrecognized:
        return InferenceResult((), None, unrecognized)

    applicable = tuple(rule for rule in rules if len(rule.slots) == len(words))
    candidates: list[Candidate] = []
    for senses in product(*choices):
        for rule in applicable:
            bindings = {
                slot.role: sense.concept_id
                for slot, sense in zip(rule.slots, senses, strict=True)
                if slot.role is not None
            }
            slots = tuple(
                score_slot(space, concepts[sense.concept_id].vector, slot.target)
                for slot, sense in zip(rule.slots, senses, strict=True)
            )
            candidates.append(Candidate(
                rule.id,
                tuple(sense.concept_id for sense in senses),
                SemanticExpression(rule.predicate, bindings),
                score_candidate(senses, slots, policy),
            ))

    candidates.sort(key=lambda candidate: candidate.score.total, reverse=True)
    compatible = [candidate for candidate in candidates if candidate.score.compatible]
    selected = compatible[0] if compatible else None
    if selected is not None:
        for other in compatible[1:]:
            if selected.score.total - other.score.total > policy.ambiguity_margin:
                break
            if selected.expression != other.expression:
                selected = None
                break
    return InferenceResult(tuple(candidates), selected)
