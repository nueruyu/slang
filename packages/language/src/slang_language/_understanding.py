"""Incremental text input using the shared core evaluation lifecycle."""

from slang_core.inference import Evaluation

from ._text_source import TextSource
from .language._tokenization import _TERMINATORS, scan


class Understanding:
    def __init__(self, engine, *, confidence=1.0, observation_id=None):
        self.engine = engine
        self.confidence = confidence
        self.observation_id = observation_id
        self._source = TextSource(engine)
        self._closed = False
        self._task = None
        self._execution = None
        self._sources = []

    @property
    def chart(self):
        return self._source.chart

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
                self._source = TextSource(self.engine)
            return self.formations
        return self._source.add(word)

    def feed(self, text):
        for word in scan(text, self.engine.knowledge.question_marks):
            self.add(word)
        return self.formations

    @property
    def relations(self):
        return self._source.formation_source.relations

    @property
    def interpretations(self):
        for _ in self._source.prepare():
            pass
        return tuple(self._source.formation_source.interpretations())

    @property
    def meanings(self):
        return self._source.formation_source.meanings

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
            self._task = Evaluation(
                self.engine.memory,
                self._sources,
                confidence=self.confidence,
                observation_id=self.observation_id,
            )
        return self._task

    def finish(self, *, question=False):
        task = self.evaluate(question=question)
        if self._execution is None:
            try:
                self._execution = task.run(limit=0).execution
            finally:
                task.close()
        return self._execution
