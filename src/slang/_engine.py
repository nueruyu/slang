from dataclasses import dataclass, replace
from typing import Literal

from .inference import Execution, Interpretation, execute_turn, interpret
from .inference.slots import Formation, SlotChart
from .language import is_question, tokenize
from .memory import Knowledge, Memory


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
        self.memory = memory if memory is not None else Memory()

    def compose(self, text: str) -> frozenset[Formation]:
        chart = SlotChart(self.knowledge)
        results = frozenset()
        for word in tokenize(text):
            results = chart.add(word)
        return results

    def interpret(self, text: str) -> tuple[Interpretation, ...]:
        return tuple(
            interpret(item, self.knowledge.space)
            for item in self.compose(text)
            if item.complete
        )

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

    def interact(self, text: str) -> TurnResult:
        result = self.infer(text)
        return replace(result, output=self.render(result))

    def infer(self, text: str) -> TurnResult:
        words = tokenize(text)
        unknown = tuple(
            word for word in words if not self.knowledge.lexicon.lookup(word)
        )
        if unknown:
            return TurnResult(None, (), "unknown_input", unknown)
        result = execute_turn(
            self.memory.state(self.knowledge),
            self.knowledge,
            words,
            question=is_question(text),
        )
        output = ()
        if result.query:
            value = result.answer
            output = (
                value
                if value in self.knowledge.lexicon.concept_ids
                else self.knowledge.unknown_response,
            )
        return TurnResult(
            None, output, "abstained" if result.unresolved else "end", execution=result
        )
