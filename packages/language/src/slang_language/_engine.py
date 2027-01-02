from dataclasses import dataclass, replace
from typing import Literal

from slang_core import new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import Execution, SearchBudget
from slang_core.models.memory import Memory, members
from slang_core.models.possibility import Interpretation
from slang_core.models.relational._formation import Formation

from slang_language._rendering import render
from slang_language._understanding import Understanding
from slang_language.implementations.parsing._chart import SlotChart
from slang_language.implementations.parsing._index import ShapeIndex
from slang_language.implementations.parsing._tokenization import is_question, tokenize
from slang_language.models import LexicalSense, Lexicon
from slang_language.models._grammar import Knowledge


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
        *,
        search=ShapeIndex,
    ) -> None:
        self.knowledge = knowledge
        self.memory = (
            memory
            if memory is not None
            else new_memory(ConceptHeap(knowledge.concepts))
        )
        if not self.memory.heap.uses(knowledge.concepts):
            raise ValueError("Cannot mix vocabularies within a dialogue")
        self._introduced = {}
        self._search = search

    def create_chart(self, *, concepts=None):
        return SlotChart(self.knowledge, self._search, concepts=concepts)

    def create_source(self, words=(), *, question=False, confidence=1.0):
        from slang_language._incremental_source import IncrementalSource
        from slang_language._input import TextSource

        return IncrementalSource(
            TextSource(self, words, question=question), confidence=confidence
        )

    def introduce(self, words):
        words = tuple(words)
        if words in self._introduced:
            return self._introduced[words]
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
        spelling = " ".join(words)
        old = self.knowledge.lexicon.lookup(spelling)
        introduced = tuple(
            s for s in old if s.concept_id in self.memory.heap.introduced
        )
        if introduced:
            self._introduced[words] = introduced
            return introduced
        key = f"unknown:{spelling}"
        while key in self.memory.heap.space.concepts:
            key = f"unknown:{key}"
        self.memory.heap.introduce((key,))
        senses = tuple(LexicalSense(key, 1.0, role, novel=True) for role in roles)
        entries = dict(self.knowledge.lexicon.entries)
        # Retain lexical readings and the newly named interpretation together.
        # Realization may contain several words.
        if senses:
            entries[spelling] = (*old, *senses)
        self.knowledge = replace(
            self.knowledge, space=self.memory.heap.space, lexicon=Lexicon(entries)
        )
        self._introduced[words] = senses
        return senses

    def evaluate(self, text, *, confidence=1.0, observation_id=None):
        from slang_core import Inference

        from slang_language._input import text_sources

        return Inference(
            self.memory,
            text_sources(self, text, confidence=confidence),
            confidence=confidence,
            observation_id=observation_id,
        )

    def begin(self, *, confidence=1.0, observation_id=None):
        return Understanding(self, confidence=confidence, observation_id=observation_id)

    def recognize(self, words: tuple[str, ...]) -> None:
        for word in words:
            self.introduce((word,))

    def compose(self, text: str) -> frozenset[Formation]:
        words = tokenize(text, self.knowledge.question_marks)
        understanding = self.begin()
        for word in words:
            understanding.add(word)
        from slang_core.models.possibility import expand_choices

        return frozenset(
            item
            for packed in understanding.formations
            for item in expand_choices(packed)
        )

    def interpret(self, text: str) -> tuple[Interpretation, ...]:
        understanding = self.begin()
        for word in tokenize(text, self.knowledge.question_marks):
            understanding.add(word)
        return understanding.interpretations

    def render(self, result: TurnResult, *, fallback: str | None = None) -> str | None:
        return render(self.knowledge, result, fallback=fallback)

    def interact(
        self,
        text: str,
        *,
        confidence: float = 1.0,
        observation_id: str | None = None,
        budget: SearchBudget = SearchBudget(),
    ) -> TurnResult:
        result = self.infer(
            text, confidence=confidence, observation_id=observation_id, budget=budget
        )
        return replace(result, output=self.render(result))

    def infer(
        self,
        text: str,
        *,
        confidence: float = 1.0,
        observation_id: str | None = None,
        budget: SearchBudget = SearchBudget(),
    ) -> TurnResult:
        result = self.evaluate(
            text, confidence=confidence, observation_id=observation_id
        ).finish(budget)
        output = ()
        if result.query:
            values = members(result.answer)
            output = (
                tuple(sorted(values))
                if values and values <= self.knowledge.lexicon.concept_ids
                else (self.knowledge.unknown_response,)
            )
        unanswered = not result.query and is_question(
            text, self.knowledge.question_marks
        )
        return TurnResult(
            None,
            output,
            "abstained"
            if (result.unresolved or unanswered) and not result.published
            else "end",
            execution=result,
        )
