"""Input boundary for relation preparation and deferred meaning production."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from ._interpretation import PreparedInterpretation


class ObservationSource(ABC):
    """Prepare relations without meaning arithmetic, then yield prepared readings."""

    @abstractmethod
    def prepare(self) -> Iterator[None]:
        """Yield at work boundaries while preparing relation factors."""
        raise NotImplementedError

    @abstractmethod
    def interpretations(self) -> Iterator[PreparedInterpretation]:
        """Compute selected meanings on demand, after relation preparation."""
        raise NotImplementedError

    def interpretation_steps(self):
        """Yield prepared interpretations and optional execution phase boundaries."""
        yield from self.interpretations()
