"""Budgeted relation exploration followed by resumable meaning evaluation."""

from dataclasses import dataclass
from heapq import nlargest
from time import monotonic

from slang_core.common import Work
from slang_core.memory import ConceptHeap, Patch, Support

from ._budget import EvaluationBudget
from ._execution import (
    AnswerCandidate,
    Execution,
    Observation,
    evaluate_steps,
)
from ._interpretation import Interpretation
from ._progress import EvaluationPhase, EvaluationWork
from ._source import ObservationSource


@dataclass(frozen=True)
class WorldCandidate:
    before: Patch
    changes: Patch
    support: Support

    @property
    def log_weight(self):
        return self.support.log_weight

    @property
    def facts(self):
        return frozenset((dict(self.before) | dict(self.changes)).items())


@dataclass(frozen=True)
class EvaluationResult:
    relation_complete: bool
    meaning_complete: bool
    readings: tuple[Interpretation, ...]
    execution: Execution | None
    worlds: tuple[WorldCandidate, ...] = ()
    heap: ConceptHeap | None = None
    answers: tuple[AnswerCandidate, ...] = ()


class Evaluation:
    """One pending observation. A paused evaluation retains all unfinished work."""

    def __init__(self, memory, sources, *, confidence=1.0, observation_id=None):
        Observation((), confidence, observation_id)
        self.memory = memory
        self._confidence = confidence
        self._observation_id = observation_id
        self._sources = iter(sources)
        self.executions = []
        self._closed = False
        self._finished = False
        self._start_segment(next(self._sources))

    def _start_segment(self, source: ObservationSource):
        self.source = source
        self._completed_worlds = []
        self._completed_answers = []
        self._readings = []
        self._relations = Work(source.prepare())
        self._meanings = EvaluationWork(self._meaning_steps())
        self._memory_revision = self.memory.revision
        self._memory_facts = self.memory.heap.facts()

    def _meaning_steps(self):
        def readings():
            for reading in self.source.interpretation_steps():
                if not isinstance(reading, EvaluationPhase):
                    self._readings.append(reading)
                yield reading

        identity = self._observation_id
        if identity is not None and self.executions:
            identity = f"{identity}:{len(self.executions)}"
        return (
            yield from evaluate_steps(
                self.memory,
                readings(),
                confidence=self._confidence,
                observation_id=identity,
                completed=self._completed_worlds,
                answers=self._completed_answers,
            )
        )

    def run(self, budget=EvaluationBudget(), *, limit=None, clock=monotonic):
        deadline = (
            None if budget.total_seconds is None else clock() + budget.total_seconds
        )
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("Result limit must be a nonnegative integer")
        if self._closed:
            raise ValueError("Evaluation is closed")
        if not self._finished and (
            self.memory.revision != self._memory_revision
            or self.memory.heap.facts() != self._memory_facts
        ):
            raise ValueError("Memory changed while this observation was pending")
        remaining = [budget.relation_seconds, budget.meaning_seconds]
        while not self._finished:
            if not self._relations.complete:
                started = clock() if remaining[0] is not None else None
                seconds = remaining[0]
                if deadline is not None:
                    available = max(0, deadline - clock())
                    seconds = available if seconds is None else min(seconds, available)
                self._relations.run(seconds, clock=clock)
                if started is not None:
                    remaining[0] = max(0, remaining[0] - (clock() - started))
                if not self._relations.complete:
                    return self._result(limit)
            self._meanings.run(remaining, clock=clock, deadline=deadline)
            if not self._meanings.complete:
                return self._result(limit)
            self.executions.append(self._meanings.result)
            following = next(self._sources, None)
            if following is None:
                self._finished = True
            else:
                self._start_segment(following)
        return self._result(limit)

    def _result(self, limit=None):
        # Limit affects returned results only, never retained alternatives or work.
        def ranked(items, weight):
            if limit is None:
                return sorted(items, key=weight, reverse=True)
            return nlargest(limit, items, key=weight)

        rows = ranked(self._completed_worlds, lambda row: row[2].log_weight)
        answers = ranked(self._completed_answers, lambda answer: answer.log_weight)
        return EvaluationResult(
            self._relations.complete,
            self._finished,
            tuple(self._readings),
            self.executions[-1] if self._finished else None,
            tuple(WorldCandidate(*row) for row in rows),
            self.memory.heap.snapshot() if rows or answers else None,
            tuple(answers),
        )

    def close(self):
        self._relations.close()
        self._meanings.close()
        self._closed = True
