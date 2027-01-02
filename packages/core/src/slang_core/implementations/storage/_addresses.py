"""Dynamic address storage, indexes and lifetime management."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import copy

from slang_core.models.memory._values import (
    Address,
    Attribute,
    Axis,
    Calculation,
    Values,
    members,
)
from slang_core.models.semantic import Composition, SemanticVector


class ConceptAddresses:
    def __init__(self):
        self.dynamic: dict[int, SemanticVector] = {}
        self.edges: dict[Address, dict[Axis, Values]] = {}
        self.static_refs: Counter[int] = Counter()
        self.roots: frozenset[int] = frozenset()
        self.calculations: dict[int, Calculation] = {}
        self.conditional: set[int] = set()
        self.origins: dict[int, Composition] = {}
        self.instances: dict[str, dict[int, None]] = {}
        self.by_origin: dict[Composition, dict[int, None]] = {}
        self.subjects: set[int] = set()
        self.next = 0
        self.temporary_ids: set[int] | None = None

    def allocate(self, meaning, calculation=None):
        if self.temporary_ids is None:
            raise RuntimeError("Allocate inside a temporary scope")
        address = self.next
        self.next += 1
        self.dynamic[address] = meaning.sparse()
        self.temporary_ids.add(address)
        if calculation is not None:
            self.calculations[address] = calculation
        return address

    def snapshot(self):
        result = copy(self)
        for name in ("dynamic", "calculations", "origins", "static_refs"):
            setattr(result, name, getattr(self, name).copy())
        for name in ("edges", "instances", "by_origin"):
            setattr(
                result,
                name,
                {key: value.copy() for key, value in getattr(self, name).items()},
            )
        result.conditional = self.conditional.copy()
        result.subjects = self.subjects.copy()
        result.temporary_ids = None
        return result

    def _discard(self, address: int) -> None:
        self.conditional.discard(address)
        if origin := self.origins.pop(address, None):
            del self.by_origin[origin][address]
            if not self.by_origin[origin]:
                del self.by_origin[origin]
            for label in origin.labels:
                index = self.instances[label]
                del index[address]
                if not index:
                    del self.instances[label]
        self.calculations.pop(address, None)
        del self.dynamic[address]
        self.edges.pop(address, None)

    @contextmanager
    def temporary(self) -> Iterator[None]:
        if self.temporary_ids is not None:
            raise RuntimeError("Nested temporary scope")
        self.temporary_ids = set()
        try:
            yield
        finally:
            for address in self.temporary_ids:
                self._discard(address)
            self.temporary_ids = None

    def commit(
        self,
        changes: Mapping[Attribute, Values],
        roots: Iterable[Address] = (),
        *,
        subjects: set[Address] | None = None,
    ) -> None:
        """Validate a whole patch before publication. None removes a binding."""
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self.roots
        self.roots = external
        for (subject, key), value in changes.items():
            old = self.edges.get(subject, {}).get(key)
            clear = value is None
            previous = members(old)
            refs = members(value)
            if old == value and (old is None) == clear:
                continue
            edges = self.edges.setdefault(subject, {})
            if isinstance(subject, str):
                # Each static edge owns a reference to both its key and value.
                if isinstance(key, int) and (old is None or clear):
                    self._adjust(key, 1 if old is None else -1)
                    dirty = True
                for ref in previous ^ refs:
                    if isinstance(ref, int):
                        self._adjust(ref, 1 if ref in refs else -1)
                        dirty = True
            elif isinstance(key, int) or any(
                isinstance(ref, int) for ref in previous ^ refs
            ):
                dirty = True
            if clear:
                edges.pop(key, None)
                if not edges:
                    del self.edges[subject]
            else:
                edges[key] = value
            # A statement about a compound publishes that subject. Derived
            # values and temporary expressions do not own their lifetime.
            if subject in self.origins:
                if not edges:
                    self.subjects.discard(subject)
                elif subjects is None or subject in subjects:
                    self.subjects.add(subject)
                dirty = True
        if dirty and self.dynamic:
            self._collect()

    def _adjust(self, address: int, delta: int) -> None:
        self.static_refs[address] += delta
        if not self.static_refs[address]:
            del self.static_refs[address]

    def _collect(self) -> None:
        pending = list(self.static_refs)
        pending.extend(self.roots)
        pending.extend(self.subjects)
        live: set[int] = set()
        while pending:
            subject = pending.pop()
            if subject in live:
                continue
            live.add(subject)
            calculation = self.calculations.get(subject)
            if calculation and isinstance(calculation.operand, int):
                pending.append(calculation.operand)
            for key, value in self.edges.get(subject, {}).items():
                if isinstance(key, int):
                    pending.append(key)
                pending.extend(ref for ref in members(value) if isinstance(ref, int))
        if self.temporary_ids is not None:
            self.temporary_ids.difference_update(live)
            live.update(self.temporary_ids)
        for address in self.dynamic.keys() - live:
            self._discard(address)
