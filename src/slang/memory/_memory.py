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
        self, choices: Sequence[tuple[LexicalSense, ...]], symbols: DialogueSymbols,
        *, eligible: bool = True,
    ) -> None:
        if not eligible:
            start = len(self._positions) + 1
            self._excluded.update(range(start, start + len(choices)))
        self._positions.extend((certain(symbols.input), *choices, certain(symbols.output)))

    def append_output(
        self, concepts: Sequence[str], symbols: DialogueSymbols,
    ) -> None:
        self._positions.extend(certain(concept) for concept in (*concepts, symbols.end))
