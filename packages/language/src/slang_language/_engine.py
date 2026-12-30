from dataclasses import dataclass, replace
from typing import Literal

from slang_core.inference import Execution, Interpretation, interpret_all
from slang_core.inference.slots import Formation
from slang_core.memory import ConceptHeap, Memory, members, new_memory

from ._knowledge import Knowledge
from ._optimization._index import ShapeIndex
from ._optimization._packing import execute_turn
from .language import LexicalSense, Lexicon, is_question, tokenize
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

    def _recognize(self, words: tuple[str, ...]) -> None:
        unknown = tuple(
            dict.fromkeys(
                word for word in words if not self.knowledge.lexicon.lookup(word)
            )
        )
        if not unknown:
            return
        # Offer the atomic roles requested by this grammar, without inventing
        # an operation or assigning a category in the core.
        requested = {
            slot.shape
            for shape in self.knowledge.bindings.values()
            for slot in shape.slots
        }
        shapes = {shape.id: shape for shape in self.knowledge.bindings.values()}
        shapes.update(self.knowledge.shapes)
        roles = tuple(
            shape
            for name, shape in shapes.items()
            if name in requested and not shape.slots
        )
        if not roles:
            return
        entries = dict(self.knowledge.lexicon.entries)
        identifiers = []
        for word in unknown:
            key = f"unknown:{word}"
            while key in self.memory.heap.space.concepts or key in identifiers:
                key = f"unknown:{key}"
            identifiers.append(key)
            entries[word] = tuple(LexicalSense(key, 1.0, role) for role in roles)
        self.memory.heap.introduce(identifiers)
        self.knowledge = replace(
            self.knowledge, space=self.memory.heap.space, lexicon=Lexicon(entries)
        )

    def compose(self, text: str) -> frozenset[Formation]:
        words = tokenize(text, self.knowledge.question_marks)
        self._recognize(words)
        chart = SlotChart(self.knowledge, ShapeIndex)
        results = frozenset()
        for word in words:
            results = chart.add(word)
        return results

    def interpret(self, text: str) -> tuple[Interpretation, ...]:
        return interpret_all(self.compose(text), self.knowledge.space)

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
        self._recognize(words)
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
            values = members(result.answer)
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
