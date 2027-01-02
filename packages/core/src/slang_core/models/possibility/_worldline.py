"""Persistent branch-local changes; equal facts never identify worldlines."""

from dataclasses import dataclass
from functools import cached_property

from slang_core.models.possibility._support import Support


@dataclass(frozen=True, eq=False)
class Worldline:
    parent: "Worldline | None"
    changes: frozenset
    support: Support

    @cached_property
    def patch(self):
        result = {}
        pending = []
        node = self
        while node is not None:
            pending.append(node.changes)
            node = node.parent
        for changes in reversed(pending):
            result.update(changes)
        return frozenset(result.items())


def extend_worlds(parents, choices):
    """Retain independent changes; instantiate only requested combinations."""
    for parent in parents:
        for edit, support in choices:
            yield Worldline(parent, edit, parent.support.combine(support))
