"""Publish common writes and retain correlated alternatives by turn."""

from collections.abc import Iterable, Mapping
from itertools import product
from math import fsum

from slang_core.possibility import Evidence, ReferencePrior, Support, paths
from slang_core.possibility import group as _group

from ._heap import Address, Attribute, ConceptHeap, Presence, Values, pack
from ._storage import Alternatives, BranchStorage, Conditions, Patch


class Memory:
    def __init__(
        self,
        heap: ConceptHeap,
        storage: BranchStorage,
        *,
        reference_prior: ReferencePrior = ReferencePrior(),
    ):
        self.reference_prior = reference_prior
        self.heap = heap
        self._branches = storage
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
                (key, pack(value) if isinstance(value, frozenset) and value else value)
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

    def reference_comparison(self, dependencies, compare):
        """Bind a reference comparison to one immutable turn snapshot."""
        return compare

    def worlds(self):
        """Read each complete alternative once, including independent groups."""
        for choice in product(*(paths(group) for group in self.branches)):
            local = {key: value for branch in choice for key, value in branch.value}
            yield local, fsum(branch.support.log_weight for branch in choice)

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

    def resolve_filtered(self, requests: list[tuple[Attribute, Conditions]]) -> Values:
        keys = {k for k, _ in requests}
        keys.update(k for _, conditions in requests for k, _ in conditions)
        parents = self.inherited_inputs(keys)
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

    def resolve(self, keys: set[Attribute]) -> Values:
        return self.resolve_filtered([(key, frozenset()) for key in keys])
