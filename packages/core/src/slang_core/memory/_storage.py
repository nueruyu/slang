from collections.abc import Mapping
from typing import Protocol, TypeAlias

from slang_core.possibility import Evidence, Support

from ._heap import Address, Attribute, ConceptHeap, Values

Patch: TypeAlias = frozenset[tuple[Attribute, Values]]
Alternatives: TypeAlias = Mapping[Patch, Support]


class BranchStorage(Protocol):
    """Store correlated alternatives in publication order."""

    @property
    def groups(self) -> tuple[Alternatives, ...]: ...
    def __bool__(self) -> bool: ...
    def relevant(self, keys: set[Attribute]) -> list[Alternatives]: ...
    def observations(self, subjects: set[Address]) -> set[Evidence]: ...
    def connected(self, keys: set[Attribute]) -> set[Attribute]: ...
    def commit(
        self,
        heap: ConceptHeap,
        changes: dict[Attribute, Values],
        overwritten: set[Attribute],
        new: Alternatives | None,
        subjects: set[Address] | None,
    ) -> None: ...
