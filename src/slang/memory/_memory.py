from collections.abc import Sequence

from slang.language import LexicalSense

from ._heap import ConceptHeap
from ._knowledge import Knowledge
from ._observation import DialogueSymbols
from ._state import State

Context = tuple[tuple[LexicalSense, ...], ...]


def certain(concept_id: str) -> tuple[LexicalSense, ...]:
    return (LexicalSense(concept_id, 1.0),)


class Memory:
    """Dialogue-local observations and knowledge state."""

    def __init__(self) -> None:
        self._positions: list[tuple[LexicalSense, ...]] = []
        self._state: State | None = None
        self._knowledge: Knowledge | None = None

    def state(self, knowledge: Knowledge) -> State:
        if self._state is None:
            self._knowledge = knowledge
            self._state = State(ConceptHeap(knowledge.concepts))
        if self._knowledge is not knowledge:
            raise ValueError("Cannot mix vocabularies within a dialogue")
        return self._state

    def context(self, limit: int) -> Context:
        if limit < 1:
            raise ValueError("Context limit must be positive")
        return tuple(self._positions[-limit:])

    def append_input(
        self,
        choices: Sequence[tuple[LexicalSense, ...]],
        symbols: DialogueSymbols,
    ) -> None:
        self._positions.extend(
            (certain(symbols.input), *choices, certain(symbols.output))
        )

    def append_output(
        self,
        concepts: Sequence[str],
        symbols: DialogueSymbols,
    ) -> None:
        self._positions.extend(certain(concept) for concept in (*concepts, symbols.end))

