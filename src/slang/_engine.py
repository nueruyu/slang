from dataclasses import dataclass

from ._knowledge import Knowledge
from .inference import InferenceResult, LodSearchPolicy, generate, infer
from .language import tokenize
from .memory import EvaluationResult, Memory, evaluate
from .semantics import SemanticExpression


@dataclass(frozen=True)
class TurnResult:
    inference: InferenceResult
    evaluation: EvaluationResult | None
    output: str | None


class Engine:
    def __init__(
        self,
        knowledge: Knowledge,
        memory: Memory | None = None,
        *,
        lod: LodSearchPolicy | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.lod = lod
        self.memory = memory if memory is not None else Memory()

    def interpret(self, text: str) -> InferenceResult:
        return infer(
            tokenize(text),
            self.knowledge.lexicon,
            self.knowledge.concepts,
            self.knowledge.space,
            self.knowledge.compositions,
            self.knowledge.scoring,
            lod=self.lod,
        )

    def generate(self, expression: SemanticExpression) -> str:
        return generate(expression, self.knowledge.lexicon, self.knowledge.compositions)

    def interact(self, text: str) -> TurnResult:
        inference = self.interpret(text)
        if inference.selected is None:
            output = self.generate(SemanticExpression(self.knowledge.unknown_predicate, {}))
            return TurnResult(inference, None, output)

        expression = inference.selected.expression
        rule = self.knowledge.evaluations.get(expression.predicate)
        if rule is None:
            return TurnResult(inference, None, None)
        evaluation = evaluate(
            expression, rule, self.memory, self.knowledge.unknown_predicate
        )
        output = self.generate(evaluation.output) if evaluation.output is not None else None
        return TurnResult(inference, evaluation, output)
