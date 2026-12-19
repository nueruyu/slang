"""Publish common writes and retain correlated alternatives by turn."""

from collections.abc import Iterable, Mapping
from typing import TypeAlias

from ._heap import Address, Attribute, ConceptHeap

Patch: TypeAlias = frozenset[tuple[Attribute, Address | None]]
Alternatives: TypeAlias = frozenset[Patch]


class State:
    def __init__(self, heap: ConceptHeap):
        self.heap = heap
        self.pending: tuple[Alternatives, ...] = ()

    def publish(self, updates: Iterable[Mapping[Attribute, Address | None]]) -> Patch:
        options = frozenset(frozenset(p.items()) for p in updates)
        if not options:
            raise ValueError("Missing interpretations")
        common = frozenset.intersection(*options)
        replaced = dict(common)
        # A later write present in every branch supersedes prior alternatives
        # even when the new value is still ambiguous.
        overwritten = set.intersection(*(set(dict(option)) for option in options))
        # A previous value cannot remain a root when all new readings replace it.
        changes = dict.fromkeys(overwritten)
        changes.update(replaced)
        groups = []
        for group in self.pending:
            remaining = frozenset(
                frozenset((k, v) for k, v in branch if k not in overwritten)
                for branch in group
            )
            if any(remaining):
                groups.append(remaining)
        if len(options) > 1:
            groups.append(frozenset(option - common for option in options))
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
        return common

    def resolve(self, keys: set[Attribute]) -> Address | None:
        """A partial reference is usable only if every branch entails the value."""
        # Check independent groups without constructing a Cartesian product.
        values = {self.heap.read(*key) for key in keys}
        values.discard(None)
        for group in self.pending:
            answers = [{v for k, v in branch if k in keys} for branch in group]
            if not any(answers):
                continue
            if not all(answers):
                return None
            values.update(set.union(*answers))
        return values.pop() if len(values) == 1 else None
