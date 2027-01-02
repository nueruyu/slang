"""Text and grammar adapter for the core observation-source boundary."""

from copy import copy

from slang_core import FormationSource
from slang_core.implementations.execution._work import Work
from slang_core.inference import InferencePhase, ObservationSource
from slang_core.models.relational._formation import Occurrence

from slang_language.implementations.parsing._chart import _TextFormation
from slang_language.implementations.parsing._tokenization import _TERMINATORS, scan


class TextSource(ObservationSource):
    def __init__(self, engine, words=(), *, question=False):
        self.engine = engine
        self.memory = engine.memory
        self.question = question
        self.chart = engine.create_chart(concepts=self._concepts)
        self.words = []
        self._pending = tuple(words)
        self._source = None
        self._preparation = None

    def _concepts(self, words, start, end):
        if len(words) == 1:
            return
        self.engine.introduce(words)
        self.chart.update_knowledge(self.engine.knowledge)
        for sense in self.engine.knowledge.lexicon.lookup(" ".join(words)):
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

    def add_steps(self, word):
        self.engine.recognize((word,))
        self.chart.update_knowledge(self.engine.knowledge)
        yield from self.chart.add_steps(word)
        self.words.append(word)
        self._source = None

    def add(self, word):
        for _ in self.add_steps(word):
            pass
        return self.chart.formations

    def prepare_input(self):
        if self._preparation is None or (self._preparation.complete and self._pending):
            self._preparation = Work(self._prepare_input())
        while not self._preparation.complete:
            self._preparation.run(max_steps=1)
            yield

    def _prepare_input(self):
        for word in self._pending:
            yield from self.add_steps(word)
        self._pending = ()
        yield from self.formation_source.prepare_input()

    def requirements(self, evaluator, group):
        yield from self.prepare_input()
        yield from self.formation_source.store.requirements(evaluator, group)

    def recognition_candidates(self, extent):
        yield from self.prepare_input()
        yield from self.formation_source.store.recognition_candidates(extent)

    def prepare(self):
        yield from self.prepare_input()
        yield from self.formation_source.prepare()

    def in_memory(self, memory):
        source = copy(self)
        source.memory = memory
        source._source = self.formation_source.in_memory(memory)
        return source

    def context_key(self, memory):
        return self.formation_source.context_key(memory)

    @property
    def formation_source(self):
        if self._source is None:
            self._source = FormationSource(self.memory, self.chart.formations)
        return self._source

    def interpretations(self):
        return (
            row
            for row in self.interpretation_steps()
            if not isinstance(row, InferencePhase)
        )

    def interpretation_steps(self):
        for row in self.formation_source.interpretation_steps():
            if isinstance(row, InferencePhase):
                yield row
            else:
                yield from self.engine.knowledge.apply_mood((row,), self.question)


def text_sources(engine, text, *, confidence=1.0):
    words = []
    emitted = False
    for token in scan(text, engine.knowledge.question_marks):
        if token in _TERMINATORS + engine.knowledge.question_marks:
            if words:
                yield engine.create_source(
                    words,
                    question=token in engine.knowledge.question_marks,
                    confidence=confidence,
                )
                emitted = True
                words = []
        else:
            words.append(token)
    if words or not emitted:
        yield engine.create_source(words, confidence=confidence)
