"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TypeAlias

from slang_core.common import Formula
from slang_core.semantic import Composition, Concept, SemanticSpace, SemanticVector

Address: TypeAlias = str | int


@dataclass(frozen=True)
class NegativeValues:
    """Negative coordinates of a field in one memory branch."""

    axis: str


@dataclass(frozen=True)
class Calculation:
    """The operation and operand that produced a derived value."""

    kind: Formula
    operand: Address | None


Expected: TypeAlias = Address | Calculation | None


@dataclass(frozen=True)
class Presence:
    """Existence of a retained address is branch-local."""


Axis: TypeAlias = Address | NegativeValues | Presence
Attribute: TypeAlias = tuple[Address, Axis]


Values: TypeAlias = Address | frozenset[Address] | None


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
        self._static = vocabulary
        self._meanings: dict[str, SemanticVector] = {}
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Axis, frozenset[Address]]] = {}
        self._static_refs: Counter[int] = Counter()
        self._roots: frozenset[int] = frozenset()
        self._calculations: dict[int, Calculation] = {}
        self.conditional: set[int] = set()
        self._origins: dict[int, Composition] = {}
        self._instances: dict[str, dict[int, None]] = {}
        self._by_origin: dict[Composition, dict[int, None]] = {}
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
            if address not in self._meanings:
                self._meanings[address] = self._static[address].meaning(self._static)
            return self._meanings[address]
        return self._dynamic[address]

    def labels(self, subject: Address) -> frozenset[str]:
        if isinstance(subject, str):
            return self._static[subject].labels
        if subject in self._origins:
            return self._origins[subject].labels
        return frozenset()

    def local(self, subject: Address, attribute: Axis) -> Values:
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
            if isinstance(attribute, (NegativeValues, Presence)):
                continue
            if isinstance(source, str):
                declared = self._static[source].attributes
                if attribute in declared:
                    yield declared[attribute]
            pending.extend(self.labels(source))

    def declares(self, subject: Address, axis: Axis) -> bool:
        """A static declaration stays present under any local override."""
        if isinstance(axis, NegativeValues):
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

    def stored_subjects(self) -> set[Address]:
        """Addresses with published facts, excluding calculated vectors."""
        return {s for s in self._edges if isinstance(s, str) or s in self._origins}

    def references(self, subject: Address) -> Iterator[Address]:
        """Follow stored and declared links when finding snapshot dependencies."""
        for values in self._edges.get(subject, {}).values():
            yield from values
        if isinstance(subject, str):
            definition = self._static[subject]
            for values in definition.attributes.values():
                yield from values
            for _, value in definition.exclusions:
                yield value
        elif subject not in self._origins and subject in self._dynamic:
            for coordinate in self._dynamic[subject].coordinates:
                if isinstance(coordinate, tuple):
                    yield coordinate[1]

    def observed_attributes(self, subject: Address, local: Mapping[Attribute, Values]):
        """Current overrides of the construction, including cleared fields."""
        sources = {subject}
        if isinstance(subject, str):
            sources.update(self._static[subject].identities(self._static))
        axes = {k for s in sources for k in self._edges.get(s, ())}
        axes.update(k for (s, k), v in local.items() if s in sources and v is not None)
        fields = {k.axis if isinstance(k, NegativeValues) else k for k in axes}
        result = {}
        for axis in fields:
            if not isinstance(axis, str):
                continue
            positive = members(self.read(subject, axis, local))
            negative = members(self.read(subject, NegativeValues(axis), local))
            result[axis] = {value: value in positive for value in positive | negative}
        return result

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

    def has_facts(
        self, address: Address, local: Mapping[Attribute, Values] | None = None
    ) -> bool:
        """Negative coordinates are evidence too. Absent overrides mask stored facts."""
        if not local:
            return bool(self._edges.get(address))
        return any(
            s == address and v is not None for (s, _), v in local.items()
        ) or any((address, axis) not in local for axis in self._edges.get(address, ()))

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
            if calculation.operand is not None:
                self.meaning(calculation.operand)
            self._calculations[address] = calculation
        return address

    def compose(self, expression: Composition) -> Address:
        """Intern exact construction values locally. The index is not a GC root."""
        known = self.lookup(expression)
        if known is not None:
            return known
        return self.create(expression)

    def create(self, expression: Composition) -> int:
        """Allocate a distinct subject even for an already known description."""
        concept = expression.materialize(self._next)
        address = self.allocate(concept.meaning(self._static))
        self._origins[address] = expression
        self._by_origin.setdefault(expression, {})[address] = None
        for label in expression.labels:
            self._instances.setdefault(label, {})[address] = None
        return address

    def lookup(self, expression: Composition) -> int | None:
        return next(iter(self._by_origin.get(expression, ())), None)

    def origin(self, address: Address) -> Composition:
        return (
            Composition(frozenset({address}))
            if isinstance(address, str)
            else self._origins[address]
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
        self.conditional.discard(address)
        if origin := self._origins.pop(address, None):
            del self._by_origin[origin][address]
            if not self._by_origin[origin]:
                del self._by_origin[origin]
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
            self.meaning(key.axis if isinstance(key, NegativeValues) else key)
            for ref in members(value):
                self.meaning(ref)
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self._roots
        self._roots = external
        for (subject, key), value in changes.items():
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
        live: set[int] = set()
        while pending:
            subject = pending.pop()
            if subject in live:
                continue
            live.add(subject)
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
