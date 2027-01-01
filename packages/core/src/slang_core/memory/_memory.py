"""An immutable common prefix and independent post-fork memories."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeAlias

from slang_core.common import log_sum_exp
from slang_core.possibility import ConceptSelectionWeights, Evidence, Support
from slang_core.semantic import parent_candidates

from ._heap import ConceptHeap
from ._values import (
    Address,
    Attribute,
    Expected,
    Parents,
    Presence,
    Values,
    members,
    pack,
)
from ._worldline import Worldline, extend_worlds

Conditions = frozenset[tuple[Attribute, Expected]]
Patch: TypeAlias = frozenset[tuple[Attribute, Values]]


def _references(patch: Patch):
    for (subject, axis), value in patch:
        yield subject
        if not isinstance(axis, (Presence, Parents)):
            yield axis
        yield from members(value)


def ownership_patch(patch, subjects=None):
    """Forget numeric values, retaining field existence and exact parent choices."""
    return frozenset(
        (key, value if value is None or isinstance(key[1], Parents) else frozenset())
        for key, value in patch
        if subjects is None or key[0] in subjects
    )


@dataclass(frozen=True)
class OwnershipContext:
    """A relation-calculation key, never a worldline or probability."""

    patch: frozenset
    subjects: frozenset | None = None

    def matches(self, local):
        return self.patch == ownership_patch(local.items(), self.subjects)


class Memory:
    def __init__(
        self,
        heap: ConceptHeap,
        *,
        selection_weights: ConceptSelectionWeights = ConceptSelectionWeights(),
    ):
        self.selection_weights = selection_weights
        self.heap = heap
        self._branches: tuple[tuple[Patch, Support], ...] | None = ()
        self._worldlines = ()
        self._layers = []
        self._support = Support()
        self.observation_ids: set[str] = set()
        self.revision = 0

    @property
    def branches(self) -> tuple[tuple[Patch, Support], ...]:
        if self._branches is None:
            self._branches = tuple(self.parents())
        return self._branches

    def _worlds(self):
        worlds = (
            iter(self._worldlines)
            if self._worldlines
            else iter((Worldline(None, frozenset(), self._support),))
        )
        for layer in self._layers:
            worlds = extend_worlds(worlds, layer)
        return worlds

    def parents(self):
        if self._branches is not None:
            yield from self._branches or ((frozenset(), self._support),)
            return
        for world in self._worlds():
            yield world.patch, world.support

    def in_world(self, world: Worldline):
        """Read one unpublished path using the shared address registry.

        Facts and support remain on this path. This view is never published.
        """
        self.heap.conditional.update(
            subject
            for (subject, axis), value in world.patch
            if isinstance(axis, Presence) and value is not None
        )
        view = type(self)(self.heap, selection_weights=self.selection_weights)
        view._branches = ((world.patch, world.support),)
        view._worldlines = (world,)
        view.observation_ids = self.observation_ids.copy()
        return view

    def ownership_subjects(self, names):
        """Declared/inferred ancestors that can affect these operands' fields."""
        parents = {}
        for patch in self.possible_changes():
            for (subject, axis), value in patch:
                if isinstance(axis, Parents):
                    parents.setdefault(subject, set()).update(members(value))
        pending = list(names)
        seen = set()
        while pending:
            subject = pending.pop()
            if subject in seen:
                continue
            seen.add(subject)
            concept = self.heap.space.concepts.get(subject)
            if concept is not None:
                pending.extend(concept.labels)
            pending.extend(members(self.heap.local(subject, Parents())))
            pending.extend(parents.get(subject, ()))
        return frozenset(seen)

    def ownership_contexts(self, subjects=None):
        """Distinct metadata contexts, without enumerating value combinations.

        This shares relation calculations only. No world or support is combined.
        Each layer still selects a complete, correlated patch.
        """
        contexts = {
            ownership_patch(node.patch, subjects) for node in self._worldlines
        } or {frozenset()}
        for layer in self._layers:
            choices = {ownership_patch(patch, subjects) for patch, _ in layer}
            contexts = {
                frozenset((dict(before) | dict(change)).items())
                for before in contexts
                for change in choices
            }
        yield from contexts

    def possible_changes(self):
        """Stored edits for conservative dependency discovery, without a product."""
        for node in self._worldlines:
            yield node.patch
        for layer in self._layers:
            for patch, _ in layer:
                yield patch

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
        if not options:
            raise ValueError("Missing interpretations")
        if not self._worldlines and not self._layers and len(options) == 1:
            edit, support = options[0]
            return self.advance(((frozenset(), edit, self._support.combine(support)),))
        scale = log_sum_exp(s.log_weight for _, s in options)
        layer = tuple(
            (edit, replace(s, log_weight=s.log_weight - scale)) for edit, s in options
        )
        layers = [*self._layers, layer]
        # A field overwritten in every option cannot retain an older value.
        # This liveness calculation works per layer, without a world product.
        shadowed = set()
        roots = set()
        supports = [self._support]
        for previous in reversed(layers):
            for edit, support in previous:
                roots.update(
                    _references(
                        frozenset(
                            (key, value) for key, value in edit if key not in shadowed
                        )
                    )
                )
                supports.append(support)
            shadowed.update(
                set.intersection(*(set(dict(edit)) for edit, _ in previous))
            )
        for node in self._worldlines:
            roots.update(
                _references(
                    frozenset(
                        (key, value) for key, value in node.patch if key not in shadowed
                    )
                )
            )
            supports.append(node.support)
        roots.update(
            ref
            for support in supports
            for e in support.evidence
            for ref in e.references
        )
        self.heap.commit({}, roots)
        self._layers = layers
        self._branches = None
        self.revision += 1
        self.heap.conditional.update(
            subject
            for edit, _ in options
            for (subject, axis), value in edit
            if isinstance(axis, Presence) and value is not None
        )
        agreed = frozenset.intersection(*(edit for edit, _ in options))
        return frozenset(
            (key, value) for key, value in agreed if not isinstance(key[1], Presence)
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
        if not self._worldlines and not self._layers and len(rows) == 1:
            _, edit, support = rows[0]
            changes = {k: v for k, v in edit if not isinstance(k[1], Presence)}
            roots = {ref for e in support.evidence for ref in e.references}
            self.heap.commit(changes, roots, subjects=subjects)
            self.heap.conditional.difference_update(
                subject
                for (subject, axis), value in edit
                if isinstance(axis, Presence) and value is not None
            )
            self._support = replace(support, log_weight=0.0)
            self.revision += 1
            return frozenset(changes.items())

        scale = log_sum_exp(s.log_weight for _, _, s in rows)
        parents = {}
        nodes = []
        roots = set()
        for before, edit, support in rows:
            parent = parents.setdefault(id(before), Worldline(None, before, Support()))
            normalized = replace(support, log_weight=support.log_weight - scale)
            nodes.append(Worldline(parent, edit, normalized))
            overwritten = set(dict(edit))
            roots.update(_references(edit))
            roots.update(
                _references(
                    frozenset(
                        (key, value) for key, value in before if key not in overwritten
                    )
                )
            )
            roots.update(ref for e in support.evidence for ref in e.references)
        self.heap.commit({}, roots)
        self.heap.conditional.update(
            subject
            for _, edit, _ in rows
            for (subject, axis), value in edit
            if isinstance(axis, Presence) and value is not None
        )
        self._branches = None
        self._worldlines = tuple(nodes)
        self._layers = []
        self.revision += 1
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
