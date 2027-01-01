"""Interleave inputs while preferring their strongest evaluated worldlines."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

from .._progress import EvaluationPhase, EvaluationSchedule


@dataclass
class _Work:
    steps: object
    phase: EvaluationPhase
    priority: object

    @property
    def weight(self):
        return self.priority() if self.priority is not None else 0.0


class Schedule(EvaluationSchedule):
    def __init__(self):
        self._groups = {}
        self._order = deque()
        self._serial = count()
        self._closed = False
        self._current = None

    def add(self, steps, phase=EvaluationPhase.SEMANTIC, *, group=0, priority=None):
        if self._closed:
            steps.close()
        else:
            self._queue(group, _Work(iter(steps), phase, priority))

    def _queue(self, group, work):
        if group not in self._groups:
            self._groups[group] = []
            self._order.append(group)
        heappush(self._groups[group], (-work.weight, next(self._serial), work))

    def _take(self, group):
        pending = self._groups[group]
        while True:
            _, serial, work = heappop(pending)
            weight = -work.weight
            # Conditional denominators only grow. Refresh their priorities on
            # demand; this changes work order, never the result's own weight.
            if pending and weight > pending[0][0]:
                heappush(pending, (weight, serial, work))
                continue
            return work

    def steps(self):
        while self._order:
            group = self._order.popleft()
            work = self._take(group)
            if self._groups[group]:
                self._order.append(group)
            else:
                del self._groups[group]
            self._current = work
            yield work.phase
            try:
                event = next(work.steps)
            except StopIteration:
                self._current = None
                continue
            if isinstance(event, EvaluationPhase):
                work.phase = event
            self._queue(group, work)
            self._current = None
            yield

    def close(self):
        self._closed = True
        if self._current is not None:
            self._current.steps.close()
            self._current = None
        for pending in self._groups.values():
            for _, _, work in pending:
                work.steps.close()
        self._groups.clear()
        self._order.clear()
