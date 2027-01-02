"""Execution boundaries; these markers carry no domain meaning or weight."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from enum import IntEnum
from typing import Protocol


class InferencePhase(IntEnum):
    RELATION = 0
    SEMANTIC = 1


class SearchPriority(Protocol):
    @property
    def log_weight(self) -> float: ...


class SearchSchedule(ABC):
    """Schedule resumable work without changing meanings or their weights."""

    @abstractmethod
    def add(
        self,
        steps: Iterator[InferencePhase | None],
        phase: InferencePhase = InferencePhase.SEMANTIC,
        *,
        group: int = 0,
        priority: SearchPriority | None = None,
    ) -> None: ...

    @abstractmethod
    def steps(self) -> Iterator[InferencePhase | None]: ...

    @abstractmethod
    def close(self) -> None: ...


class PreparationWork(Protocol):
    complete: bool
    steps: int
    result: object

    def run(self, seconds=None, *, clock, max_steps=None) -> bool: ...
    def close(self) -> None: ...


class PhaseWork(Protocol):
    complete: bool
    steps: int
    result: object

    def run(self, remaining, *, clock, deadline=None, max_steps=None) -> None: ...
    def close(self) -> None: ...
