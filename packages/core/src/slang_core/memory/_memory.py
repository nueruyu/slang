"""Publish common writes and retain correlated alternatives by turn."""

from collections.abc import Iterable, Mapping

from slang_core.possibility import Evidence, Support
from slang_core.possibility import group as _group

from ._conditions import Conditions, _resolve_filtered
from ._heap import Address, Attribute, ConceptHeap, Presence, Values, members, pack
from ._storage import Alternatives, BranchStorage, Patch


class Memory:
    def __init__(self, heap: ConceptHeap, storage: BranchStorage):
        self.heap = heap
        self._branches = storage
        self.turn = 0
        self.observation_ids: set[str] = set()

    @property
    def branches(self) -> tuple[Alternatives, ...]:
        return self._branches.groups

    def publish(
        self,
        updates: Iterable[Mapping[Attribute, Values]],
        *,
        evidence: Iterable[Evidence] | None = None,
    ) -> Patch:
        patches = [
            frozenset(
                (key, pack(value) if isinstance(value, frozenset) else value)
                for key, value in p.items()
            )
            for p in updates
        ]
        support = (
            [Support() for _ in patches]
            if evidence is None
            else [Support(evidence=frozenset({e})) for e in evidence]
        )
        return self.publish_branches(zip(patches, support, strict=True))

    def publish_branches(
        self,
        branches: Iterable[tuple[Patch, Support]],
        *,
        subjects: set[Address] | None = None,
    ) -> Patch:
        options = _group(branches)
        if not options:
            raise ValueError("Missing interpretations")
        common = frozenset.intersection(*options)
        overwritten = set.intersection(*(set(dict(option)) for option in options))
        changes = dict(common)
        for key in overwritten - changes.keys():
            if self.heap.local(*key) is not None:
                changes[key] = None

        new = (
            (_group((p - common, s) for p, s in options.items()) if common else options)
            if len(options) > 1
            else None
        )
        promoted = {s for s, k in changes if isinstance(k, Presence)}
        for subject in promoted:
            del changes[subject, Presence()]
        self._branches.commit(self.heap, changes, overwritten, new, subjects)
        self.heap.conditional.difference_update(promoted)
        if new:
            self.heap.conditional.update(
                s
                for p in new
                for (s, k), v in p
                if isinstance(k, Presence) and v is not None
            )
        return frozenset(changes.items())

    def snapshots(
        self, keys: set[Attribute], *, correlated: bool = False
    ) -> Alternatives:
        """Project histories onto the requested attributes, merging equal states.

        Read-modify-write operations also need co-occurring attributes: writing
        back only the computed value would detach it from the original branch.
        """
        if not keys:
            return {frozenset(): Support()}
        if correlated:
            keys = self._branches.connected(keys)
        initial = frozenset((k, self.heap.local(*k)) for k in keys)
        states: Alternatives = {initial: Support()}
        for group in self._branches.relevant(keys):
            projected = _group(
                (frozenset((k, v) for k, v in branch if k in keys), support)
                for branch, support in group.items()
            )
            if not any(projected):
                continue
            states = _group(
                (
                    frozenset((dict(before) | dict(update)).items()),
                    prior.combine(support),
                )
                for before, prior in states.items()
                for update, support in projected.items()
            )
        return states

    def observations(self, subjects: set[Address]) -> set[Evidence]:
        return self._branches.observations(subjects)

    def branch_inputs(self, keys: set[Attribute]) -> set[Attribute]:
        return {
            key
            for group in self._branches.relevant(keys)
            for patch in group
            for key, _ in patch
            if key in keys
        }

    def inherited_inputs(self, keys: set[Attribute]) -> set[Attribute]:
        """Only pending ancestors need a branch-specific lookup."""
        if not self._branches:
            return set()
        ancestors = set()
        todo = list(keys)
        while todo:
            subject, axis = todo.pop()
            for label in self.heap.labels(subject):
                key = (label, axis)
                if key not in ancestors:
                    ancestors.add(key)
                    todo.append(key)
        return self.branch_inputs(ancestors)

    def _inherited_answer(self, requests, keys, parents):
        answers = set()
        for patch in self.snapshots(keys | parents):
            local = dict(patch)
            matches = set()
            for key, conditions in requests:
                if self.heap.matches_all(conditions, local):
                    value = self.heap.read(*key, local)
                    if value is not None:
                        matches.add(value)
            if len(matches) != 1:
                return None
            answers.update(matches)
        return answers.pop() if len(answers) == 1 else None

    def resolve_filtered(self, requests: list[tuple[Attribute, Conditions]]) -> Values:
        keys = {k for k, _ in requests}
        keys.update(k for _, conditions in requests for k, _ in conditions)
        if parents := self.inherited_inputs(keys):
            return self._inherited_answer(requests, keys, parents)
        return _resolve_filtered(
            self.heap, requests, self._branches.relevant(keys), keys
        )

    def resolve(self, keys: set[Attribute]) -> Values:
        """Require one agreed set and at least one witness in every history."""
        # Every surviving write is possible: later groups that always replace
        # its key have already removed it during publication.
        groups = self._branches.relevant(keys)
        values = set()
        for group in groups:
            for branch in group:
                for key, value in branch:
                    if key in keys and members(value):
                        values.add(value)
                        if len(values) > 1:
                            return None
        if parents := self.inherited_inputs(keys):
            return self._inherited_answer(
                [(key, frozenset()) for key in keys], keys, parents
            )
        values.update(self.heap.read(*key) for key in keys)
        values.discard(None)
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
                if not any(members(patch.get(k)) for k in needed)
            }
            if not missing:
                break
        if any(all(self.heap.read(*k) is None for k in needed) for needed in missing):
            return None
        return values.pop()
