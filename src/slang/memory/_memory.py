from collections.abc import Sequence

from slang.language import LexicalSense

from ._observation import DialogueSymbols

Context = tuple[tuple[LexicalSense, ...], ...]


def certain(concept_id: str) -> tuple[LexicalSense, ...]:
    return (LexicalSense(concept_id, 1.0),)


class Memory:
    """Ordered observations, not a store of inferred or asserted facts."""

    def __init__(self) -> None:
        self._positions: list[tuple[LexicalSense, ...]] = []
        self._uncertain: dict[int, tuple[str, ...]] = {}

    def remember_alternatives(
        self, length: int, offset: int, alternatives: tuple[str, ...]
    ) -> None:
        self._uncertain[len(self._positions) - 1 - length + offset] = alternatives

    def alternatives(
        self, context_length: int, generated: int
    ) -> dict[int, tuple[str, ...]]:
        start = len(self._positions) + generated - context_length
        return {
            i - start: self._uncertain[i]
            for i in range(start, len(self._positions))
            if i in self._uncertain
        }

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
