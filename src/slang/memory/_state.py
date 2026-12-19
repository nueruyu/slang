"""Publish common writes and retain correlated alternatives by turn."""

from collections.abc import Iterable, Mapping

from ._conditions import Conditions, _resolve_filtered
from ._heap import Address, Attribute, ConceptHeap
from ._pending import Alternatives, Evidence, Patch, _group, _Pending


class State:
    def __init__(self, heap: ConceptHeap):
        self.heap = heap
        self._pending = _Pending()

    @property
    def pending(self) -> tuple[Alternatives, ...]:
        return self._pending.groups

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

        new = (
            _group((p - common, s) for p, s in options.items())
            if len(options) > 1
            else None
        )
        self._pending.commit(self.heap, changes, overwritten, new)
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
            keys = self._pending.connected(keys)
        initial = frozenset((k, self.heap.read(*k)) for k in keys)
        states: Alternatives = {initial: frozenset()}
        for group in self._pending.relevant(keys):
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

    def resolve_filtered(
        self, requests: list[tuple[Attribute, Conditions]]
    ) -> Address | None:
        keys = {k for k, _ in requests}
        keys.update(k for _, conditions in requests for k, _ in conditions)
        return _resolve_filtered(
            self.heap, requests, self._pending.relevant(keys), keys
        )

    def resolve(self, keys: set[Attribute]) -> Address | None:
        """Require one value and at least one witness in every possible history."""
        # Every surviving write is possible: later groups that always replace
        # its key have already removed it during publication.
        groups = self._pending.relevant(keys)
        values = {self.heap.read(*key) for key in keys}
        values.update(
            v for group in groups for branch in group for k, v in branch if k in keys
        )
        values = {v for v in values if self.heap.positive(v) is not None}
        if len(values) != 1:
            return None

        # Search backwards for a history with no witness. A clear masks an
        # earlier value. Merge histories needing the same subset of keys.
        missing = {frozenset(keys)}
        for group in reversed(groups):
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
