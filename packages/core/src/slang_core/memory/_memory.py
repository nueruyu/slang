"""An immutable common prefix and independent post-fork memories."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import TypeAlias

from slang_core.common import log_sum_exp
from slang_core.possibility import Evidence, ReferencePrior, Support
from slang_core.semantic import parent_candidates

from ._heap import (
    Address,
    Attribute,
    ConceptHeap,
    Expected,
    Parents,
    Presence,
    Values,
    members,
    pack,
)

Conditions = frozenset[tuple[Attribute, Expected]]
Patch: TypeAlias = frozenset[tuple[Attribute, Values]]


def _references(patch: Patch):
    for (subject, axis), value in patch:
        yield subject
        if not isinstance(axis, (Presence, Parents)):
            yield axis
        yield from members(value)


class Memory:
    def __init__(
        self, heap: ConceptHeap, *, reference_prior: ReferencePrior = ReferencePrior()
    ):
        self.reference_prior = reference_prior
        self.heap = heap
        self._branches: tuple[tuple[Patch, Support], ...] = ()
        self._support = Support()
        self.observation_ids: set[str] = set()

    @property
    def branches(self) -> tuple[tuple[Patch, Support], ...]:
        return self._branches

    def parents(self):
        return self.branches or ((frozenset(), self._support),)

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

    def publish_branches(self, branches: Iterable[tuple[Patch, Support]]) -> Patch:
        """Apply independent alternatives to every current parent."""
        options = tuple(branches)
        return self.advance(
            (before, edit, prior.combine(support))
            for before, prior in self.parents()
            for edit, support in options
        )

    def advance(
        self,
        children: Iterable[tuple[Patch, Patch, Support]],
        *,
        subjects: set[Address] | None = None,
    ) -> Patch:
        """Publish parent, edit and resulting support atomically, once per child."""
        rows = tuple(children)
        if not rows:
            raise ValueError("Missing interpretations")
        if not self.branches and len(rows) == 1:
            _, edit, support = rows[0]
            changes = {k: v for k, v in edit if not isinstance(k[1], Presence)}
            roots = {ref for e in support.evidence for ref in e.references}
            self.heap.commit(changes, roots, subjects=subjects)
            self._support = replace(support, log_weight=0.0)
            return frozenset(changes.items())

        scale = log_sum_exp(s.log_weight for _, _, s in rows)
        branches = tuple(
            (
                frozenset((dict(parent) | dict(edit)).items()),
                replace(s, log_weight=s.log_weight - scale),
            )
            for parent, edit, s in rows
        )
        roots = {ref for patch, _ in branches for ref in _references(patch)}
        roots.update(
            ref
            for _, support in branches
            for e in support.evidence
            for ref in e.references
        )
        self.heap.commit({}, roots)
        self.heap.conditional.update(
            subject
            for patch, _ in branches
            for (subject, axis), value in patch
            if isinstance(axis, Presence) and value is not None
        )
        self._branches = branches
        # Report unanimous writes without putting them into the shared prefix.
        agreed = frozenset.intersection(*(edit for _, edit, _ in rows))
        return frozenset((k, v) for k, v in agreed if not isinstance(k[1], Presence))

    def parent_search(self):
        """Provide a parent lookup for the current immutable vocabulary."""
        return partial(
            parent_candidates, self.heap.space, exclude=frozenset(self.heap.introduced)
        )

    def reference_comparison(self, dependencies, compare):
        return compare

    def worlds(self):
        for patch, support in self.parents():
            yield dict(patch), support.log_weight

    def snapshots(self, keys: set[Attribute]) -> tuple[Patch, ...]:
        """One projection per path, even when the requested values coincide."""
        return tuple(patch for patch, _ in self.weighted_snapshots(keys))

    def weighted_snapshots(self, keys: set[Attribute]):
        for patch, support in self.parents():
            local = dict(patch)
            yield (
                frozenset(
                    (k, local[k] if k in local else self.heap.local(*k)) for k in keys
                ),
                support,
            )

    def resolve_filtered(self, requests: list[tuple[Attribute, Conditions]]) -> Values:
        answers = set()
        for local, _ in self.worlds():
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
