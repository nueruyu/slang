"""Retain meanings and unfinished connections while observations arrive."""

from slang_core.inference import (
    compile_formation,
    compile_shared,
    execute,
    interpret_all,
)
from slang_core.inference.slots import Occurrence
from slang_core.relational import ResultKind
from slang_core.scoring import Comparison
from slang_core.semantic import Composition, TurnProjections

from ._optimization._index import ShapeIndex
from .language._tokenization import _TERMINATORS, scan
from .slots import SlotChart, _TextFormation


class Understanding:
    """One open relational sequence; adding tokens never publishes partial facts.

    Evaluated expressions remain available alongside unfinished interpretations.
    A boundary publishes their independent operations, not a chosen best reading.
    Token boundaries belong to the language adapter, not to the core.
    """

    def __init__(self, engine, *, confidence=1.0, observation_id=None):
        self.engine = engine
        self.confidence = confidence
        self.observation_id = observation_id
        self.chart = SlotChart(engine.knowledge, ShapeIndex, concepts=self._concepts)
        self.words = []
        self.formations = frozenset()
        self._meanings = {}
        self._folded = {}
        self._projections = TurnProjections(engine.knowledge.space)
        self._closed = False
        self._execution = None
        self.executions = []
        self._segment = 0

    def _concepts(self, words, start, end):
        if len(words) == 1:
            return
        self.engine._introduce(words)
        senses = self.engine.knowledge.lexicon.lookup(" ".join(words))
        self.chart._knowledge = self.engine.knowledge
        for sense in senses:
            yield _TextFormation(
                Occurrence(
                    (start, end),
                    self.engine.knowledge.concepts[sense.concept_id],
                    sense.shape,
                    extent=frozenset(range(start, end)),
                    novel=sense.novel,
                ),
                (),
                sense.shape,
            )

    def add(self, word):
        if self._closed:
            raise ValueError("Cannot append to a closed understanding")
        if not word or word.split() != [word]:
            raise ValueError("add expects one complete lexical token")
        if word in _TERMINATORS + self.engine.knowledge.question_marks:
            if self.words:
                self._publish(question=word in self.engine.knowledge.question_marks)
                self._reset()
            return self.interpretations
        self.engine._recognize((word,))
        self.chart._knowledge = self.engine.knowledge
        self.formations = self.chart.add(word)
        self.words.append(word)
        # New descriptions extend the vocabulary without replacing definitions.
        self._projections = TurnProjections(self.engine.knowledge.space)
        for span, items in self.chart.spans.items():
            if span[1] != len(self.words):
                continue
            for item in items:
                if item in self._meanings or not item.complete:
                    continue
                reading = compile_shared(
                    item, self._projections, self._folded, Comparison.connection
                )
                readings = (
                    compile_formation(item, self._projections)
                    if reading is None
                    else (reading,)
                )
                self._meanings[item] = readings
                if (
                    len(readings) == 1
                    and isinstance(readings[0].expression, Composition)
                    and not readings[0].operations
                    and not readings[0].expectations
                    and not readings[0].conflicts
                    and self._can_fold(item)
                ):
                    self._folded[item] = readings[0]
        return self.interpretations

    def feed(self, text):
        """Append text with complete token boundaries; a chunk is not a sentence."""
        for word in scan(text, self.engine.knowledge.question_marks):
            self.add(word)
        return self.interpretations

    def _reset(self):
        self._segment += 1
        self.chart = SlotChart(
            self.engine.knowledge, ShapeIndex, concepts=self._concepts
        )
        self.words = []
        self.formations = frozenset()
        self._meanings.clear()
        self._folded.clear()

    def _publish(self, *, question=False):
        readings = self.engine.knowledge.apply_mood(self.interpretations, question)
        identity = self.observation_id
        if identity is not None and self._segment:
            identity = f"{identity}:{self._segment}"
        self._execution = execute(
            self.engine.memory,
            readings,
            confidence=self.confidence,
            observation_id=identity,
        )
        self.executions.append(self._execution)
        return self._execution

    @staticmethod
    def _can_fold(item):
        return (
            all(op.result_kind is ResultKind.EXPRESSION for op in item.shape.operations)
            and not any(slot.share_target for slot in item.shape.slots)
            and all(Understanding._can_fold(c) for c in item.arguments if c is not None)
        )

    @property
    def interpretations(self):
        # Use the same public compiler for incomplete property expressions.
        from slang_core.inference import weigh_interpretations

        readings = []
        for item in self.formations:
            readings.extend(
                self._meanings[item]
                if item.complete
                else interpret_all((item,), self.engine.knowledge.space)
            )
        return weigh_interpretations(readings, self.engine.knowledge.space)

    @property
    def meanings(self):
        return dict(self._meanings)

    def finish(self, *, question=False):
        if self._closed:
            return self._execution
        if self.words or self._execution is None:
            self._publish(question=question)
        self._closed = True
        return self._execution
