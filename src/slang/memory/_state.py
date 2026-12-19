"""Publish common writes and retain correlated alternatives by turn."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias

from ._heap import Address, Attribute, ConceptHeap

Patch: TypeAlias = frozenset[tuple[Attribute, Address | None]]


@dataclass(frozen=True)
class Evidence:
    score: float
    affinities: tuple[float, ...]


Alternatives: TypeAlias = Mapping[Patch, frozenset[Evidence]]


def _group(options: Iterable[tuple[Patch, Iterable[Evidence]]]) -> Alternatives:
    grouped = defaultdict(set)
    for branch, support in options:
        grouped[branch].update(support)
    return MappingProxyType({p: frozenset(s) for p, s in grouped.items()})


class State:
    def __init__(self, heap: ConceptHeap):
        self.heap = heap
        self.pending: tuple[Alternatives, ...] = ()

    def publish(
        self,
        updates: Iterable[Mapping[Attribute, Address | None]],
        *,
        evidence: Iterable[Evidence] | None = None,
    ) -> Patch:
        patches = [frozenset(p.items()) for p in updates]
        support = (
            [() for _ in patches] if evidence is None else [(e,) for e in evidence]
        )
        return self.publish_branches(zip(patches, support, strict=True))

    def publish_branches(
        self, branches: Iterable[tuple[Patch, Iterable[Evidence]]]
    ) -> Patch:
        options = _group(branches)
        if not options:
            raise ValueError("Missing interpretations")
        common = frozenset.intersection(*options)
        overwritten = set.intersection(*(set(dict(option)) for option in options))
        changes = dict(common)
        for key in overwritten - changes.keys():
            if self.heap.read(*key) is not None:
                changes[key] = None

        groups = []
        for group in self.pending:
            if not overwritten:
                groups.append(group)
                continue
            remaining = _group(
                (frozenset((k, v) for k, v in branch if k not in overwritten), scores)
                for branch, scores in group.items()
            )
            if any(remaining):
                groups.append(remaining)
        if len(options) > 1:
            groups.append(_group((p - common, s) for p, s in options.items()))
        roots = (
            ref
            for group in groups
            for patch in group
            for key, value in patch
            for ref in (*key, value)
            if ref is not None
        )
        self.heap.commit(changes, roots)
        self.pending = tuple(groups)
        return frozenset(changes.items())

    def snapshots(
        self, keys: set[Attribute], *, correlated: bool = False
    ) -> Alternatives:
        """Project histories onto the requested attributes, merging equal states.

        Read-modify-write operations also need co-occurring attributes: writing
        back only the computed value would detach it from the original branch.
        """
        if not keys:
            return {frozenset(): frozenset()}
        if correlated:
            keys = _connected(keys, self.pending)
        initial = frozenset((k, self.heap.read(*k)) for k in keys)
        states: Alternatives = {initial: frozenset()}
        for group in self.pending:
            projected = _group(
                (frozenset((k, v) for k, v in branch if k in keys), support)
                for branch, support in group.items()
            )
            if not any(projected):
                continue
            states = _group(
                (frozenset((dict(before) | dict(update)).items()), prior | support)
                for before, prior in states.items()
                for update, support in projected.items()
            )
        return states

    def resolve(self, keys: set[Attribute]) -> Address | None:
        """Require one value and at least one witness in every possible history."""
        # Every surviving write is possible: later groups that always replace
        # its key have already removed it during publication.
        values = {self.heap.read(*key) for key in keys}
        values.update(
            v
            for group in self.pending
            for branch in group
            for k, v in branch
            if k in keys
        )
        values = {v for v in values if self.heap.positive(v) is not None}
        if len(values) != 1:
            return None

        # Search backwards for a history with no witness. A clear masks an
        # earlier value. Merge histories needing the same subset of keys.
        missing = {frozenset(keys)}
        for group in reversed(self.pending):
            missing = {
                needed.difference(patch)
                for patch in map(dict, group)
                for needed in missing
                if not any(self.heap.positive(patch.get(k)) is not None for k in needed)
            }
            if not missing:
                break
        if any(
            all(self.heap.positive(self.heap.read(*k)) is None for k in needed)
            for needed in missing
        ):
            return None
        return values.pop()


def _connected(
    keys: set[Attribute], groups: tuple[Alternatives, ...]
) -> set[Attribute]:
    neighbors = defaultdict(set)
    for group in groups:
        attributes = {k for patch in group for k, _ in patch}
        if attributes:
            first = next(iter(attributes))
            neighbors[first].update(attributes)
            for k in attributes:
                neighbors[k].add(first)
    result = set(keys)
    todo = list(keys)
    while todo:
        new = neighbors[todo.pop()] - result
        result.update(new)
        todo.extend(new)
    return result
