from dataclasses import dataclass

from slang.semantics import SemanticExpression

from ._scoring import Score


@dataclass(frozen=True)
class Candidate:
    rule_id: str
    senses: tuple[str, ...]
    expression: SemanticExpression
    score: Score


@dataclass(frozen=True)
class InferenceResult:
    candidates: tuple[Candidate, ...]
    selected: Candidate | None
    unrecognized_words: tuple[str, ...] = ()
