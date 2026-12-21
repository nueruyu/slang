from collections.abc import Mapping
from typing import Protocol, TypeAlias

from slang_core.possibility import Evidence, Support
from slang_core.possibility import group as _group

from ._heap import (
    Address,
    Attribute,
    ConceptHeap,
    Confidence,
    Expected,
    Presence,
    Removals,
    Values,
    members,
)

Conditions = frozenset[tuple[Attribute, Expected]]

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


def _keys(group: Alternatives) -> set[Attribute]:
    return {k for patch in group for k, _ in patch}


def _refs(group: Alternatives):
    for patch in group:
        for key, value in patch:
            yield key[0]
            if isinstance(key[1], Confidence):
                yield key[1].axis
                if value is not None:
                    yield from (
                        address
                        for address, _ in value.alternatives
                        if address is not None
                    )
                if key[1].member is not None:
                    yield key[1].member
                continue
            if not isinstance(key[1], Presence):
                yield key[1].axis if isinstance(key[1], Removals) else key[1]
            yield from members(value)


def _observed(group: Alternatives):
    return {
        a
        for support in group.values()
        for e in support.evidence
        if e.turn
        for a, _ in e.gains
    }


def _remaining(group: Alternatives, overwritten: set[Attribute]) -> Alternatives:
    remaining = _group(
        (frozenset((k, v) for k, v in patch if k not in overwritten), support)
        for patch, support in group.items()
    )
    return remaining if any(remaining) else {}


class BranchList:
    """Reference storage. Scan all groups without auxiliary indexes."""

    def __init__(self):
        self.groups: tuple[Alternatives, ...] = ()

    def __bool__(self):
        return bool(self.groups)

    def relevant(self, keys):
        return [group for group in self.groups if keys.intersection(_keys(group))]

    def observations(self, subjects):
        return {
            e
            for group in self.groups
            if subjects.intersection(_observed(group))
            for support in group.values()
            for e in support.evidence
            if e.turn
        }

    def connected(self, keys):
        connected = set(keys)
        while True:
            before = len(connected)
            for group in self.relevant(connected):
                connected.update(_keys(group))
            if len(connected) == before:
                return connected

    def commit(self, heap, changes, overwritten, new, subjects):
        groups = tuple(
            rest for group in self.groups if (rest := _remaining(group, overwritten))
        )
        if new:
            groups += (new,)
        roots = set()
        for group in groups:
            for ref in _refs(group):
                heap.meaning(ref)
                if isinstance(ref, int):
                    roots.add(ref)
        heap.commit(changes, roots, subjects=subjects)
        self.groups = groups
