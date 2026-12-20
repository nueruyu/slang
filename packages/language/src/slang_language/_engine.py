from dataclasses import dataclass, replace
from typing import Literal

from slang_core.inference import Execution, Interpretation, interpret_all
from slang_core.inference.slots import Formation
from slang_core.memory import ConceptHeap, Memory, members, new_memory

from ._knowledge import Knowledge
from ._optimization._index import ShapeIndex
from ._optimization._packing import execute_turn
from .language import is_question, tokenize
from .slots import SlotChart


@dataclass(frozen=True)
class TurnResult:
    output: str | None
    concepts: tuple[str, ...]
    termination: Literal["end", "abstained", "unknown_input"]
    unrecognized_words: tuple[str, ...] = ()
    execution: Execution | None = None


class Engine:
    def __init__(
        self,
        knowledge: Knowledge,
        memory: Memory | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.memory = (
            memory
            if memory is not None
            else new_memory(ConceptHeap(knowledge.concepts))
        )
        if not self.memory.heap.uses(knowledge.concepts):
            raise ValueError("Cannot mix vocabularies within a dialogue")

    def compose(self, text: str) -> frozenset[Formation]:
        chart = SlotChart(self.knowledge, ShapeIndex)
        results = frozenset()
        for word in tokenize(text, self.knowledge.question_marks):
            results = chart.add(word)
        return results

    def interpret(self, text: str) -> tuple[Interpretation, ...]:
        return interpret_all(self.compose(text), self.knowledge.space)

    def answer_label(self, value) -> str | None:
        """A single directly named concept, independent of its session address."""
        if isinstance(value, str):
            return value
        if isinstance(value, int):
            labels = self.memory.heap.labels(value)
            if len(labels) == 1:
                return next(iter(labels))
        return None

    def render(self, result: TurnResult, *, fallback: str | None = None) -> str | None:
        """Realize the chosen concepts or supply presentation text for abstention."""
        if result.termination != "end":
            if fallback is not None:
                return fallback
            return self.knowledge.lexicon.realize(self.knowledge.unknown_response)
        return (
            " ".join(self.knowledge.lexicon.realize(key) for key in result.concepts)
            or None
        )

    def interact(
        self, text: str, *, confidence: float = 1.0, observation_id: str | None = None
    ) -> TurnResult:
        result = self.infer(text, confidence=confidence, observation_id=observation_id)
        return replace(result, output=self.render(result))

    def infer(
        self, text: str, *, confidence: float = 1.0, observation_id: str | None = None
    ) -> TurnResult:
        words = tokenize(text, self.knowledge.question_marks)
        unknown = tuple(
            word for word in words if not self.knowledge.lexicon.lookup(word)
        )
        if unknown:
            return TurnResult(None, (), "unknown_input", unknown)
        result = execute_turn(
            self.memory,
            self.knowledge,
            words,
            question=is_question(text, self.knowledge.question_marks),
            confidence=confidence,
            observation_id=observation_id,
        )
        output = ()
        if result.query:
            values = {self.answer_label(v) for v in members(result.answer)}
            output = (
                tuple(sorted(values))
                if values and values <= self.knowledge.lexicon.concept_ids
                else (self.knowledge.unknown_response,)
            )
        return TurnResult(
            None,
            output,
            "abstained" if result.unresolved and not result.published else "end",
            execution=result,
        )
