"""Index immutable alternatives by attribute and keep publication order."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import exp
from types import MappingProxyType
from typing import TypeAlias

from slang_core.common import log_sum_exp

from ._heap import Address, Attribute, ConceptHeap, Removals, Values, members

Patch: TypeAlias = frozenset[tuple[Attribute, Values]]


@dataclass(frozen=True)
class Evidence:
    affinities: tuple[float, ...]
    confidence: float = 1.0
    turn: int = 0
    gains: frozenset[tuple[Address, float]] = frozenset()
    log_prior: float = 0.0


@dataclass(frozen=True)
class Support:
    """Relative mass and distinct evidence for paths sharing one patch."""

    log_weight: float = 0.0
    evidence: frozenset[Evidence] = frozenset()

    @property
    def weight(self) -> float:
        return exp(self.log_weight)

    def combine(self, other: "Support") -> "Support":
        return Support(
            self.log_weight + other.log_weight, self.evidence | other.evidence
        )


Alternatives: TypeAlias = Mapping[Patch, Support]


def _group(options: Iterable[tuple[Patch, Support]]) -> Alternatives:
    """Add exclusive paths, including paths made identical by projection."""
    grouped = defaultdict(list)
    for patch, support in options:
        grouped[patch].append(support)
    if not grouped:
        return MappingProxyType({})
    totals = {
        p: log_sum_exp(s.log_weight for s in paths) for p, paths in grouped.items()
    }
    scale = log_sum_exp(totals.values())
    return MappingProxyType(
        {
            p: Support(
                totals[p] - scale, frozenset(e for s in paths for e in s.evidence)
            )
            for p, paths in grouped.items()
        }
    )


def _keys(group: Alternatives) -> set[Attribute]:
    return {k for patch in group for k, _ in patch}


def _refs(group: Alternatives):
    for patch in group:
        for key, value in patch:
            yield key[0]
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


class _Pending:
    def __init__(self):
        self._groups: dict[int, Alternatives] = {}
        self._next = 0
        self._index: dict[Attribute, set[int]] = defaultdict(set)
        self._observations: dict[Address, set[int]] = defaultdict(set)
        self._roots: Counter[int] = Counter()
        self._view: tuple[Alternatives, ...] | None = ()

    @property
    def groups(self):
        if self._view is None:
            self._view = tuple(self._groups.values())
        return self._view

    def __bool__(self):
        return bool(self._groups)

    def _ids(self, keys):
        return {i for key in keys for i in self._index.get(key, ())}

    def relevant(self, keys: set[Attribute]) -> list[Alternatives]:
        return [self._groups[i] for i in sorted(self._ids(keys))]

    def observations(self, subjects: set[Address]):
        ids = {i for subject in subjects for i in self._observations.get(subject, ())}
        return {
            e
            for i in ids
            for s in self._groups[i].values()
            for e in s.evidence
            if e.turn
        }

    def connected(self, keys: set[Attribute]) -> set[Attribute]:
        result = set(keys)
        seen = set()
        todo = list(keys)
        while todo:
            for i in self._index.get(todo.pop(), ()):
                if i in seen:
                    continue
                seen.add(i)
                new = _keys(self._groups[i]) - result
                todo.extend(new)
                result.update(new)
        return result

    def commit(
        self,
        heap: ConceptHeap,
        changes,
        overwritten: set[Attribute],
        new: Alternatives | None,
        subjects: set[Address] | None,
    ):
        edits = {}
        for i in self._ids(overwritten):
            remaining = _group(
                (frozenset((k, v) for k, v in branch if k not in overwritten), scores)
                for branch, scores in self._groups[i].items()
            )
            edits[i] = remaining if any(remaining) else {}
        if new:
            edits[self._next] = new
        # Validate new references before changing either index. Old groups
        # can only lose references and need no further validation.
        delta = Counter()
        for i, group in edits.items():
            for ref in _refs(group):
                if i == self._next:
                    heap.meaning(ref)
                if isinstance(ref, int):
                    delta[ref] += 1
            delta.subtract(
                r for r in _refs(self._groups.get(i, {})) if isinstance(r, int)
            )
        roots = self._roots + delta if delta else self._roots
        heap.commit(changes, roots, subjects=subjects)
        self._roots = roots
        for i, group in edits.items():
            for subject in _observed(self._groups.get(i, {})):
                self._observations[subject].remove(i)
                if not self._observations[subject]:
                    del self._observations[subject]
            for subject in _observed(group):
                self._observations[subject].add(i)
            for key in _keys(self._groups.get(i, {})):
                ids = self._index[key]
                ids.remove(i)
                if not ids:
                    del self._index[key]
            if group:
                self._groups[i] = group
                for key in _keys(group):
                    self._index[key].add(i)
            else:
                del self._groups[i]
        if new:
            self._next += 1
        if edits:
            self._view = None
