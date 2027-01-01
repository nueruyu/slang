"""Execution boundaries; these markers carry no domain meaning or weight."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from enum import IntEnum


class EvaluationPhase(IntEnum):
    RELATION = 0
    SEMANTIC = 1


class EvaluationWork:
    """Charge each cooperative work unit to its declared evaluation phase."""

    def __init__(self, steps):
        self._steps = iter(steps)
        self.phase = EvaluationPhase.SEMANTIC
        self.complete = False
        self.result = None

    def run(self, remaining, *, clock, deadline=None):
        while not self.complete:
            if deadline is not None and clock() >= deadline:
                return
            phase = self.phase
            if remaining[phase] is not None and remaining[phase] <= 0:
                return
            started = clock() if remaining[phase] is not None else None
            try:
                event = next(self._steps)
                if isinstance(event, EvaluationPhase):
                    self.phase = event
            except StopIteration as done:
                self.complete = True
                self.result = done.value
            finally:
                if started is not None:
                    remaining[phase] = max(0, remaining[phase] - (clock() - started))

    def close(self):
        self._steps.close()


class EvaluationSchedule(ABC):
    """Schedule resumable work without changing meanings or their weights."""

    @abstractmethod
    def add(
        self,
        steps: Iterator[EvaluationPhase | None],
        phase: EvaluationPhase = EvaluationPhase.SEMANTIC,
        *,
        group: int = 0,
        priority: Callable[[], float] | None = None,
    ) -> None: ...

    @abstractmethod
    def steps(self) -> Iterator[EvaluationPhase | None]: ...

    @abstractmethod
    def close(self) -> None: ...
