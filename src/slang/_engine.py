from dataclasses import dataclass

from ._knowledge import Knowledge
from .inference import (
    InferenceResult,
    LodSearchPolicy,
    MultiscaleSearchPolicy,
    generate,
    infer,
    infer_multiscale,
)
from .language import tokenize
from .memory import EvaluationResult, Memory, evaluate
from .semantics import BackgroundIndex, SemanticExpression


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
        multiscale: MultiscaleSearchPolicy | None = None,
    ) -> None:
        if lod is not None and multiscale is not None:
            raise ValueError("Select only one search strategy")
        self.knowledge = knowledge
        self.multiscale = multiscale
        self._background = BackgroundIndex(knowledge.background)
        self.lod = lod
        self.memory = memory if memory is not None else Memory()

    def interpret(self, text: str) -> InferenceResult:
        words = tokenize(text)
        if self.multiscale is not None:
            return infer_multiscale(
                words,
                self.knowledge.lexicon,
                self.knowledge.concepts,
                self.knowledge.space,
                self.knowledge.compositions,
                self.knowledge.scoring,
                policy=self.multiscale,
                projection=self.knowledge.composition_projection,
                background=(self._background, self.memory.background),
            )
        return infer(
            words,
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
            expression, rule, self.memory, self.knowledge.unknown_predicate,
            vector=inference.selected.vector,
            span_length=len(inference.selected.senses),
        )
        output = self.generate(evaluation.output) if evaluation.output is not None else None
        return TurnResult(inference, evaluation, output)
