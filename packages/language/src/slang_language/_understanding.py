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
        self._execution = None
        self.executions = []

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
                self._publish(question=word in self.engine.knowledge.question_marks)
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

    def _publish(self, *, question=False):
        identity = self.observation_id
        if identity is not None and self.executions:
            identity = f"{identity}:{len(self.executions)}"
        self._source.question = question
        task = Evaluation(
            self.engine.memory,
            (self._source,),
            confidence=self.confidence,
            observation_id=identity,
        )
        try:
            self._execution = task.run(limit=0).execution
        finally:
            task.close()
        self.executions.append(self._execution)
        return self._execution

    def finish(self, *, question=False):
        if not self._closed:
            if self.words or self._execution is None:
                self._publish(question=question)
            self._closed = True
        return self._execution
