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
        self._excluded: set[int] = set()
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

    def inference_context(self, limit: int) -> Context:
        """Mask rejected input without shifting observations or erasing history."""
        if limit < 1:
            raise ValueError("Context limit must be positive")
        start = max(0, len(self._positions) - limit)
        return tuple(
            () if i in self._excluded else choices
            for i, choices in enumerate(self._positions[start:], start)
        )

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

    def exclude_input(self, length: int) -> None:
        """Exclude the input immediately before the pending output boundary."""
        end = len(self._positions) - 1
        self._excluded.update(range(end - length, end))

    def append_output(
        self,
        concepts: Sequence[str],
        symbols: DialogueSymbols,
    ) -> None:
        self._positions.extend(certain(concept) for concept in (*concepts, symbols.end))
