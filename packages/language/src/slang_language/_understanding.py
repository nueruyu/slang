"""Incremental text input using the shared core evaluation lifecycle."""

from time import monotonic

from slang_core import Inference
from slang_core.inference import SearchBudget

from slang_language.implementations.parsing._tokenization import _TERMINATORS, scan


class Understanding:
    def __init__(self, engine, *, confidence=1.0, observation_id=None):
        self.engine = engine
        self.confidence = confidence
        self.observation_id = observation_id
        self._source = engine.create_source(confidence=confidence)
        self._closed = False
        self._task = None
        self._execution = None
        self._sources = []

    @property
    def chart(self):
        baseline = self._source.baseline
        for _ in baseline.prepare_input():
            pass
        return baseline.chart

    @property
    def words(self):
        return self._source.words

    @property
    def formations(self):
        return self.chart.formations

    def add(self, word):
        if self._closed:
            raise ValueError("Cannot append to a closed understanding")
        if not word or word.split() != [word]:
            raise ValueError("add expects one complete lexical token")
        if word in _TERMINATORS + self.engine.knowledge.question_marks:
            if self.words:
                self._source.question = word in self.engine.knowledge.question_marks
                self._sources.append(self._source)
                self._source = self.engine.create_source(confidence=self.confidence)
            return tuple(self._source.session.formations)
        return self._source.add(word)

    def feed(self, text):
        for word in scan(text, self.engine.knowledge.question_marks):
            self.add(word)
        return tuple(self._source.session.formations)

    @property
    def relations(self):
        for _ in self._source.baseline.prepare():
            pass
        return self._source.baseline.formation_source.relations

    @property
    def interpretations(self):
        for _ in self._source.prepare():
            pass
        return tuple(self._source.interpretations())

    @property
    def meanings(self):
        return self._source.session.meanings.results

    def advance(self, *, max_steps=8, seconds=None):
        """Explore the observed prefix without closing or publishing it."""
        if self._closed:
            raise ValueError("Cannot explore a closed understanding")
        SearchBudget(max_steps=max_steps, total_seconds=seconds)
        deadline = None if seconds is None else monotonic() + seconds
        steps = 0
        session = self._source.session
        while not session.complete and (max_steps is None or steps < max_steps):
            if deadline is not None and monotonic() >= deadline:
                break
            session.step()
            steps += 1
        return self.snapshot()

    def snapshot(self):
        return self._source.session.snapshot()

    @property
    def executions(self):
        return self._task.executions if self._task is not None else []

    def evaluate(self, *, question=False):
        """Freeze the supplied input and expose the shared resumable evaluator."""
        if self._task is None:
            if self.words or not self._sources:
                self._source.question = question
                self._sources.append(self._source)
            self._closed = True
            self._task = Inference(
                self.engine.memory,
                self._sources,
                confidence=self.confidence,
                observation_id=self.observation_id,
            )
        return self._task

    def finish(self, *, question=False, budget=SearchBudget()):
        task = self.evaluate(question=question)
        if self._execution is None:
            self._execution = task.finish(budget)
        return self._execution
