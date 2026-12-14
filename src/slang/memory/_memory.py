from collections.abc import Mapping
from types import MappingProxyType

from slang.semantics import (
    BackgroundEntry,
    BackgroundIndex,
    SemanticExpression,
    SemanticVector,
)


class Memory:
    """Current single-valued relations and the observations that established them."""

    def __init__(self) -> None:
        self._facts: dict[tuple[str, str], str] = {}
        self._observations: list[SemanticExpression] = []
        self.background = BackgroundIndex()

    @property
    def facts(self) -> Mapping[tuple[str, str], str]:
        return MappingProxyType(dict(self._facts))

    @property
    def observations(self) -> tuple[SemanticExpression, ...]:
        return tuple(self._observations)

    def lookup(self, relation: str, subject: str) -> str | None:
        return self._facts.get((relation, subject))

    def assign(
        self, relation: str, subject: str, value: str, observation: SemanticExpression,
        *, vector: SemanticVector | None = None, span_length: int | None = None,
    ) -> str | None:
        previous = self.lookup(relation, subject)
        if vector is not None and vector.coordinates:
            self.background.add(
                BackgroundEntry(f"observation:{len(self._observations)}", vector, span_length)
            )
        self._facts[(relation, subject)] = value
        self._observations.append(observation)
        return previous
