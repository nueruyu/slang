"""Knowledge access required by branch-local memory."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol

from slang_core.models.memory._values import (
    Address,
    Attribute,
    Axis,
    Expected,
    Values,
)


class MemoryStore(Protocol):
    @property
    def space(self): ...
    @property
    def introduced(self): ...
    @property
    def conditional(self): ...
    def labels(self, subject: Address) -> frozenset[str]: ...
    def local(self, subject: Address, attribute: Axis) -> Values: ...
    def facts(self): ...
    def read(self, subject, attribute, overrides=None) -> Values: ...
    def matches_all(
        self,
        conditions: Iterable[tuple[Attribute, Expected]],
        local: Mapping[Attribute, Values],
    ) -> bool: ...
    def commit(self, changes, roots=(), *, subjects=None): ...
