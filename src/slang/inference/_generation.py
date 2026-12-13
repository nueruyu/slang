from collections.abc import Sequence

from slang.language import Lexicon
from slang.semantics import SemanticExpression

from ._composition_rule import CompositionRule


def generate(
    expression: SemanticExpression,
    lexicon: Lexicon,
    rules: Sequence[CompositionRule],
) -> str:
    for rule in rules:
        if rule.predicate != expression.predicate or rule.roles != expression.arguments.keys():
            continue
        words = []
        for slot in rule.slots:
            concept_id = (
                expression.arguments[slot.role]
                if slot.role is not None
                else slot.canonical_concept
            )
            if concept_id is None:
                raise ValueError(f"Invalid realization slot in {rule.id}")
            words.append(lexicon.realize(concept_id))
        return " ".join(words)
    raise ValueError(f"No realization rule for {expression.predicate}")
