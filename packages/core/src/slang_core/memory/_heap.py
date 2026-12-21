"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TypeAlias

from slang_core.semantic import Composition, Concept, SemanticSpace, SemanticVector

Address: TypeAlias = str | int


@dataclass(frozen=True)
class Removals:
    """Branch-local record of explicit removals, never a concept or label."""

    axis: str


@dataclass(frozen=True)
class Calculation:
    """The operation and operand that produced a derived value."""

    kind: str
    operand: Address


Expected: TypeAlias = Address | Calculation | None


@dataclass(frozen=True)
class Presence:
    """Identity is interned once, but existence is branch-local."""


@dataclass(frozen=True)
class Confidence:
    """Evidence for an attribute member, or for an assignment to a whole axis."""

    axis: Address
    member: Address | None = None


@dataclass(frozen=True)
class SupportLevels:
    positive: float | None = None
    negative: float | None = None

    alternatives: frozenset[tuple[Address | None, float]] = frozenset()

    def assign(self, current, value, confidence):
        """Keep one strongest observation per competing value, including a clear."""
        alternatives = dict(self.alternatives)
        if self.positive is not None:
            for member in members(current) or (None,):
                alternatives[member] = self.positive
        alternatives[value] = max(alternatives.get(value, 0.0), confidence)
        strength = max(alternatives.values())
        return SupportLevels(
            strength, alternatives=frozenset(alternatives.items())
        ), confidence >= strength

    def observe(self, positive: bool, confidence: float):
        prior = self.positive if positive else self.negative
        strength = confidence if prior is None else max(prior, confidence)
        if positive:
            return SupportLevels(strength, self.negative)
        return SupportLevels(self.positive, strength)


Axis: TypeAlias = Address | Removals | Presence | Confidence
Attribute: TypeAlias = tuple[Address, Axis]


Values: TypeAlias = Address | frozenset[Address] | SupportLevels | None


def members(value: Values) -> frozenset[Address]:
    if isinstance(value, frozenset):
        return value
    return frozenset() if value is None else frozenset({value})


def pack(values: Iterable[Address]) -> Values:
    """Use the existing scalar representation for singleton patch entries."""
    values = frozenset(values)
    if len(values) == 1:
        return next(iter(values))
    return values or None


class ConceptHeap:
    def __init__(self, vocabulary: Mapping[str, Concept]):
        self._confidence = {}
        self._static = vocabulary

        self.active: set[Address] = set()
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Axis, frozenset[Address]]] = {}
        self._static_refs: Counter[int] = Counter()
        self._roots: frozenset[int] = frozenset()
        self._calculations: dict[int, Calculation] = {}
        self.conditional: set[int] = set()
        self._origins: dict[int, Composition] = {}
        self._instances: dict[str, dict[int, None]] = {}
        self._interned: dict[Composition, int] = {}
        self._subjects: set[int] = set()
        self._next = 0
        self._temporary: set[int] | None = None

    @cached_property
    def space(self):
        return SemanticSpace(tuple(self._static.values()))

    def uses(self, concepts: Mapping[str, Concept]) -> bool:
        return concepts is self._static

    def meaning(self, address: Address) -> SemanticVector:
        if isinstance(address, str):
            return self._static[address].vector
        return self._dynamic[address]

    def labels(self, subject: Address) -> frozenset[str]:
        if isinstance(subject, str):
            return self._static[subject].labels
        if subject in self._origins:
            return self._origins[subject].labels
        return frozenset()

    def local(self, subject: Address, attribute: Axis) -> Values:
        if isinstance(attribute, Confidence):
            return self._confidence.get((subject, attribute))
        values = self._edges.get(subject, {}).get(attribute)
        return pack(values) if values else values

    def _bindings(
        self,
        subject: Address,
        attribute: Axis,
        overrides: Mapping[Attribute, Values] | None,
    ) -> Iterator[frozenset[Address]]:
        """Yield present bindings, including empty declarations, through labels."""
        pending = [subject]
        seen = set()
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            key = source, attribute
            # A retained instance inherits vocabulary declarations. A dialogue
            # update to a different subject is not a change to its definition.
            local = (
                overrides[key] if overrides and key in overrides else self.local(*key)
            )
            if source != subject and subject in self._origins:
                local = None
            if local is not None:
                yield members(local)
                continue
            if isinstance(attribute, (Removals, Presence)):
                continue
            if isinstance(source, str):
                declared = self._static[source].attributes
                if attribute in declared:
                    yield declared[attribute]
            pending.extend(self.labels(source))

    def declares(self, subject: Address, axis: Axis) -> bool:
        """A static declaration stays present under any local override."""
        if isinstance(axis, Removals):
            return False
        todo = [subject]
        seen = set()
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            if isinstance(key, str) and axis in self._static[key].attributes:
                return True
            todo.extend(self.labels(key))
        return False

    def has_attribute(
        self,
        subject: Address,
        attribute: Axis,
        overrides: Mapping[Attribute, Values] | None = None,
    ) -> bool:
        return next(self._bindings(subject, attribute, overrides), None) is not None

    def initial_values(
        self, subject: Address, axis: Address, overrides: Mapping[Attribute, Values]
    ) -> Values:
        """An expression takes a snapshot of its operands before applying edits."""
        return pack(
            value
            for label in self.labels(subject)
            for value in members(self.read(label, axis, overrides))
        )

    def read(
        self,
        subject: Address,
        attribute: Axis,
        overrides: Mapping[Attribute, Values] | None = None,
    ) -> Values:
        return pack(
            value
            for binding in self._bindings(subject, attribute, overrides)
            for value in binding
        )

    def is_temporary(self, address: Address) -> bool:
        return self._temporary is not None and address in self._temporary

    def axes(self, subject: Address, local):
        """Visible attribute names, including locally introduced dimensions."""
        axes = set(self._edges.get(subject, ()))
        axes.update(k for s, k in local if s == subject)
        for label in self.origin(subject).labels:
            axes.update(k for k, _ in self.space.properties(label))
        return {
            k.axis if isinstance(k, Removals) else k
            for k in axes
            if isinstance(k, (str, Removals))
        }

    def has_facts(self, address: Address) -> bool:
        return any(
            not isinstance(key, Removals) for key in self._edges.get(address, {})
        )

    def allocate(
        self, meaning: SemanticVector, *, calculation: Calculation | None = None
    ) -> int:
        if self._temporary is None:
            raise RuntimeError("Allocate inside a temporary scope")
        address = self._next
        self._next += 1
        self._dynamic[address] = meaning.sparse()
        self._temporary.add(address)
        if calculation is not None:
            self.meaning(calculation.operand)
            self._calculations[address] = calculation
        return address

    def compose(self, expression: Composition) -> Address:
        """Intern exact construction values locally. The index is not a GC root."""
        known = self.lookup(expression)
        if known is not None:
            return known
        address = self.create(expression)
        self._interned[expression] = address
        return address

    def create(self, expression: Composition) -> int:
        """Allocate independently of any equal description already in memory."""
        address = self.allocate(expression.vector(self._static))
        self._origins[address] = expression
        for label in expression.labels:
            self._instances.setdefault(label, {})[address] = None
        return address

    def lookup(self, expression: Composition) -> int | None:
        return self._interned.get(expression)

    def origin(self, address: Address) -> Composition:
        return (
            Composition(frozenset({address}))
            if isinstance(address, str)
            else self._origins[address]
        )

    def candidates(self):
        """Addresses in the current dialogue, including conditional vocabulary uses."""
        return sorted(
            self.active
            | self.conditional
            | {k for k in self._origins if not self.is_temporary(k)},
            key=repr,
        )

    def instances(self, label: str) -> tuple[int, ...]:
        return tuple(self._instances.get(label, {}))

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._edges[address] = {k: members(v) for k, v in edges.items()}
        return address

    def materialize(self, value: Address | Composition) -> Address:
        return self.compose(value) if isinstance(value, Composition) else value

    def matches(self, actual: Values, expected: Expected) -> bool:
        if isinstance(expected, Calculation):
            return any(self._calculations.get(v) == expected for v in members(actual))
        return not members(actual) if expected is None else expected in members(actual)

    def matches_all(
        self,
        conditions: Iterable[tuple[Attribute, Expected]],
        local: Mapping[Attribute, Values],
    ) -> bool:
        return all(
            self.matches(self.read(*key, local), expected)
            for key, expected in conditions
        )

    def _discard(self, address: int) -> None:
        self.active.discard(address)
        for key in list(self._confidence):
            if address in (key[0], key[1].member):
                del self._confidence[key]
        self.conditional.discard(address)
        if origin := self._origins.pop(address, None):
            if self._interned.get(origin) == address:
                del self._interned[origin]
            for label in origin.labels:
                index = self._instances[label]
                del index[address]
                if not index:
                    del self._instances[label]
        self._calculations.pop(address, None)
        del self._dynamic[address]
        self._edges.pop(address, None)

    @contextmanager
    def temporary(self) -> Iterator[None]:
        if self._temporary is not None:
            raise RuntimeError("Nested temporary scope")
        self._temporary = set()
        try:
            yield
        finally:
            for address in self._temporary:
                self._discard(address)
            self._temporary = None

    def commit(
        self,
        changes: Mapping[Attribute, Values],
        roots: Iterable[Address] = (),
        *,
        subjects: set[Address] | None = None,
    ) -> None:
        """Validate a whole patch before publication. None removes a binding."""
        roots = tuple(roots)
        for root in roots:
            self.meaning(root)
        for (subject, key), value in changes.items():
            self.meaning(subject)
            if isinstance(key, Confidence):
                self.meaning(key.axis)
                if value is not None:
                    for address, _ in value.alternatives:
                        if address is not None:
                            self.meaning(address)
                continue
            self.meaning(key.axis if isinstance(key, Removals) else key)
            for ref in members(value):
                self.meaning(ref)
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self._roots
        self._roots = external
        for (subject, key), value in changes.items():
            if isinstance(key, Confidence):
                dirty = True
                if value is None:
                    self._confidence.pop((subject, key), None)
                else:
                    self._confidence[subject, key] = value
                continue
            old = self._edges.get(subject, {}).get(key)
            clear = value is None
            previous = members(old)
            value = members(value)
            if previous == value and (old is None) == clear:
                continue
            edges = self._edges.setdefault(subject, {})
            if isinstance(subject, str):
                # Each static edge owns a reference to both its key and value.
                if isinstance(key, int) and (old is None or clear):
                    self._adjust(key, 1 if old is None else -1)
                    dirty = True
                for ref in previous ^ value:
                    if isinstance(ref, int):
                        self._adjust(ref, 1 if ref in value else -1)
                        dirty = True
            elif isinstance(key, int) or any(
                isinstance(ref, int) for ref in previous ^ value
            ):
                dirty = True
            if clear:
                edges.pop(key, None)
                if not edges:
                    del self._edges[subject]
            else:
                edges[key] = value
            # A statement about a compound publishes that subject. Derived
            # values and temporary expressions do not own their lifetime.
            if subject in self._origins:
                if not edges:
                    self._subjects.discard(subject)
                elif subjects is None or subject in subjects:
                    self._subjects.add(subject)
                dirty = True
        if dirty and self._dynamic:
            self._collect()

    def _adjust(self, address: int, delta: int) -> None:
        self._static_refs[address] += delta
        if not self._static_refs[address]:
            del self._static_refs[address]

    def _collect(self) -> None:
        pending = list(self._static_refs)
        pending.extend(self._roots)
        pending.extend(self._subjects)
        retained = {}
        for (s, key), levels in self._confidence.items():
            refs = retained.setdefault(s, set())
            if isinstance(key.member, int):
                refs.add(key.member)
            refs.update(a for a, _ in levels.alternatives if isinstance(a, int))
        for s, refs in retained.items():
            if isinstance(s, str):
                pending.extend(refs)
        live: set[int] = set()
        while pending:
            subject = pending.pop()
            if subject in live:
                continue
            live.add(subject)
            pending.extend(retained.get(subject, ()))
            calculation = self._calculations.get(subject)
            if calculation and isinstance(calculation.operand, int):
                pending.append(calculation.operand)
            for key, value in self._edges.get(subject, {}).items():
                if isinstance(key, int):
                    pending.append(key)
                pending.extend(ref for ref in members(value) if isinstance(ref, int))
        if self._temporary is not None:
            self._temporary.difference_update(live)
            live.update(self._temporary)
        for address in self._dynamic.keys() - live:
            self._discard(address)
