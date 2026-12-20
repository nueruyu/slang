"""Index immutable alternatives by attribute and keep publication order."""

from collections import Counter, defaultdict

from .._heap import Address, Attribute, ConceptHeap
from .._storage import Alternatives, _keys, _observed, _refs, _remaining


class BranchIndex:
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
            edits[i] = _remaining(self._groups[i], overwritten)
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
