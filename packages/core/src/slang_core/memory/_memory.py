from typing import Protocol

from ._heap import ConceptHeap
from ._state import State


class Knowledge(Protocol):
    @property
    def concepts(self): ...



class Memory:
    """Dialogue-local knowledge state."""

    def __init__(self) -> None:
        self._state: State | None = None
        self._knowledge: Knowledge | None = None

    def state(self, knowledge: Knowledge) -> State:
        if self._state is None:
            self._knowledge = knowledge
            self._state = State(ConceptHeap(knowledge.concepts))
        if self._knowledge is not knowledge:
            raise ValueError("Cannot mix vocabularies within a dialogue")
        return self._state
