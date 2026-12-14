from dataclasses import dataclass

from slang.semantics import SemanticExpression, SemanticVector

from ._memory import Memory
from ._rule import EvaluationRule


@dataclass(frozen=True)
class EvaluationResult:
    rule: EvaluationRule
    subject: str
    previous_value: str | None
    value: str | None
    output: SemanticExpression | None


def evaluate(
    expression: SemanticExpression,
    rule: EvaluationRule,
    memory: Memory,
    unknown_predicate: str,
    *,
    vector: SemanticVector | None = None,
    span_length: int | None = None,
) -> EvaluationResult:
    if expression.predicate != rule.predicate:
        raise ValueError("Evaluation rule does not match expression")
    subject = expression.arguments[rule.subject_role]
    if rule.operation == "assign":
        value = expression.arguments[rule.value_role]
        previous = memory.assign(
            rule.relation, subject, value, expression,
            vector=vector, span_length=span_length,
        )
        return EvaluationResult(rule, subject, previous, value, None)

    value = memory.lookup(rule.relation, subject)
    output = (
        SemanticExpression(unknown_predicate, {})
        if value is None
        else SemanticExpression(
            rule.relation, {rule.subject_role: subject, rule.value_role: value}
        )
    )
    return EvaluationResult(rule, subject, value, value, output)
