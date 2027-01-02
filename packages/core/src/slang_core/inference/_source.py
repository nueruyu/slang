"""Input boundary for relation preparation and deferred meaning production."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Protocol

from slang_core.models.possibility._interpretation import EvaluatedInterpretation


class ObservationSource(ABC):
    """Prepare relations without meaning arithmetic, then yield prepared readings."""

    @property
    def log_weight(self) -> float | None:
        """Latest evaluated priority, or None before semantic feedback exists."""
        return None

    def prepare_input(self):
        """Prepare immutable input before binding it to a possible memory."""
        yield from ()

    def in_memory(self, memory):
        """Fixed prepared sources are memory independent; adapters may rebind."""
        return self

    def context_key(self, memory):
        """Inputs that determine relation calculations, not world identity."""
        return None

    @abstractmethod
    def prepare(self) -> Iterator[None]:
        """Yield at work boundaries while preparing relation factors."""
        raise NotImplementedError

    @abstractmethod
    def interpretations(self) -> Iterator[EvaluatedInterpretation]:
        """Compute selected meanings on demand, after relation preparation."""
        raise NotImplementedError

    def interpretation_steps(self):
        """Yield prepared interpretations and optional execution phase boundaries."""
        yield from self.interpretations()


class InterpretationStream(Protocol):
    """A replayable source of evaluated interpretations, independent of storage."""

    items: list[EvaluatedInterpretation]

    @property
    @abstractmethod
    def log_weight(self) -> float | None: ...

    @abstractmethod
    def prepare_steps(self): ...

    @property
    @abstractmethod
    def readings(self): ...
