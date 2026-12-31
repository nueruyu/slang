"""Budgeted relation exploration followed by resumable meaning evaluation."""

from dataclasses import dataclass
from time import monotonic

from slang_core.inference import Execution, Interpretation, Observation, observe_steps
from slang_core.possibility import EvaluationBudget, Work

from ._understanding import Understanding
from .language._tokenization import _TERMINATORS, scan


@dataclass(frozen=True)
class EvaluationResult:
    relation_complete: bool
    meaning_complete: bool
    readings: tuple[Interpretation, ...]
    execution: Execution | None


class Evaluation:
    """One pending observation. A paused evaluation retains all unfinished work."""

    def __init__(self, engine, text, *, confidence=1.0, observation_id=None):
        # Validate before allocating vocabulary or preparing any work.
        Observation((), confidence, observation_id)
        self.engine = engine
        self._confidence = confidence
        self._observation_id = observation_id
        segments = []
        words = []
        for token in scan(text, engine.knowledge.question_marks):
            if token in _TERMINATORS + engine.knowledge.question_marks:
                if words:
                    segments.append(
                        (tuple(words), token in engine.knowledge.question_marks)
                    )
                    words = []
            else:
                words.append(token)
        if words or not segments:
            segments.append((tuple(words), False))
        self._segments = iter(segments)
        self.executions = []
        self._closed = False
        self._finished = False
        self._start_segment(next(self._segments))

    def _start_segment(self, segment):
        identity = self._observation_id
        if identity is not None and self.executions:
            identity = f"{identity}:{len(self.executions)}"
        self.understanding = Understanding(
            self.engine,
            confidence=self._confidence,
            observation_id=identity,
        )
        self._tokens, self._question = segment
        self._relations = Work(self._relation_steps())
        self._meanings = Work(self._meaning_steps())
        self._memory_revision = self.engine.memory.revision
        self._memory_facts = self.engine.memory.heap.facts()

    def _relation_steps(self):
        stream = self.understanding
        for word in self._tokens:
            self.engine._recognize((word,))
            stream.chart._knowledge = self.engine.knowledge
            yield from stream.chart.add_steps(word)
            stream.words.append(word)
            stream.formations = stream.chart.formations
        # Construct ownership and fitness without evaluating semantic values.
        # Choice combinations remain lazy; their factors are fixed here.
        yield from stream.prepare_relation_steps()

    def _meaning_steps(self):
        stream = self.understanding
        yield from stream._evaluate_meanings()
        readings = self.engine.knowledge.apply_mood(
            tuple(stream._readings), self._question
        )
        return (
            yield from observe_steps(
                self.engine.memory,
                Observation(readings, stream.confidence, stream.observation_id),
            )
        )

    def run(self, budget=EvaluationBudget(), *, clock=monotonic):
        if self._closed:
            raise ValueError("Evaluation is closed")
        if not self._finished and (
            self.engine.memory.revision != self._memory_revision
            or self.engine.memory.heap.facts() != self._memory_facts
        ):
            raise ValueError("Memory changed while this observation was pending")
        remaining = [budget.relation_seconds, budget.meaning_seconds]
        while not self._finished:
            for index, work in enumerate((self._relations, self._meanings)):
                if work.complete:
                    continue
                started = clock() if remaining[index] is not None else None
                work.run(remaining[index], clock=clock)
                if started is not None:
                    remaining[index] = max(0, remaining[index] - (clock() - started))
                if not work.complete:
                    return self._result()
            self.executions.append(self._meanings.result)
            following = next(self._segments, None)
            if following is None:
                self._finished = True
            else:
                self._start_segment(following)
        return self._result()

    def _result(self):
        return EvaluationResult(
            self._relations.complete,
            self._finished,
            tuple(self.understanding._readings),
            self.executions[-1] if self._finished else None,
        )

    def close(self):
        self._relations.close()
        self._meanings.close()
        self._closed = True
