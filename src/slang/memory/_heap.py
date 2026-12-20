"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import chain
from typing import TypeAlias

from slang.semantic import Composition, Concept, Exclusion, SemanticVector

Address: TypeAlias = str | int
Attribute: TypeAlias = tuple[Address, Address]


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
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Address, frozenset[Address]]] = {}
        self._exclusions: dict[int, frozenset[Attribute]] = {}
        self._negative_index: dict[frozenset[Attribute], int] = {}
        self._static_refs: Counter[int] = Counter()
        self._roots: frozenset[int] = frozenset()
        self._origins: dict[int, Composition] = {}
        self._instances: dict[str, dict[int, None]] = {}
        self._interned: dict[Composition, int] = {}
        self._subjects: set[int] = set()
        self._next = 0
        self._temporary: set[int] | None = None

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

    def local(self, subject: Address, attribute: Address) -> Values:
        return pack(self._edges.get(subject, {}).get(attribute, ()))

    def read(
        self,
        subject: Address,
        attribute: Address,
        overrides: Mapping[Attribute, Values] | None = None,
    ) -> Values:
        """An operator's result replaces the input it evaluated on this subject."""
        if subject in self._exclusions:
            return pack(v for role, v in self._exclusions[subject] if role == attribute)
        seen = set()
        pending = [subject]
        values = set()
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            key = (source, attribute)
            local = (
                overrides[key] if overrides and key in overrides else self.local(*key)
            )
            if local is not None:
                values.update(members(local))
                continue
            if isinstance(source, str):
                values.update(self._static[source].attributes.get(attribute, ()))
            pending.extend(self.labels(source))
        return pack(values)

    def is_temporary(self, address: Address) -> bool:
        return self._temporary is not None and address in self._temporary

    def has_facts(self, address: Address) -> bool:
        return bool(self._edges.get(address))

    def allocate(self, meaning: SemanticVector) -> int:
        if self._temporary is None:
            raise RuntimeError("Allocate inside a temporary scope")
        address = self._next
        self._next += 1
        self._dynamic[address] = meaning.sparse()
        self._temporary.add(address)
        return address

    def compose(self, expression: Composition) -> Address:
        """Intern exact construction values locally. The index is not a GC root."""
        known = self.lookup(expression)
        if known is not None:
            return known
        address = self.allocate(expression.vector(self._static))
        self._origins[address] = expression
        self._interned[expression] = address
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

    def instances(self, label: str) -> tuple[int, ...]:
        return tuple(self._instances.get(label, {}))

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._edges[address] = {k: members(v) for k, v in edges.items()}
        return address

    def materialize(self, value: Address | Composition | Exclusion) -> Address:
        if isinstance(value, Composition):
            return self.compose(value)
        if isinstance(value, Exclusion):
            return self.exclude(value.role, self.materialize(value.value))
        return value

    def exclusions(self, address: Values) -> frozenset[Attribute]:
        return frozenset(
            pair for a in members(address) for pair in self._exclusions.get(a, ())
        )

    def exclude(self, role: Address, value: Address, previous: Values = None) -> int:
        self.meaning(role)
        self.meaning(value)
        group = self.exclusions(previous) | {(role, value)}
        if group in self._negative_index:
            return self._negative_index[group]
        address = self.allocate(SemanticVector({}))
        self._exclusions[address] = group
        self._negative_index[group] = address
        return address

    def include(self, current: Values, additions: Values) -> Values:
        return pack(members(self.positive(current)) | members(additions))

    def without(self, current: Values, role: Address, value: Address) -> Values:
        """Remove just this value, retaining a constraint if no positive remains."""
        positive = members(self.positive(current))
        if positive and value not in positive and not self.exclusions(value):
            return current
        remaining = positive - {value}
        return pack(remaining) if remaining else self.exclude(role, value, current)

    def matches(self, actual: Values, expected: Address | Exclusion | None) -> bool:
        if not isinstance(expected, Exclusion):
            return actual is None if expected is None else expected in members(actual)
        if actual is None:
            return False
        if self.positive(actual) is not None:
            return isinstance(expected.value, str) and expected.value not in members(
                actual
            )
        operand = self._find_value(expected.value)
        return (expected.role, operand) in self.exclusions(actual)

    def _find_value(self, value: str | Composition | Exclusion) -> Address | None:
        """Nested exclusions require a structural match, without logical reduction."""
        if isinstance(value, Composition):
            return self.lookup(value)
        if isinstance(value, Exclusion):
            operand = self._find_value(value.value)
            if operand is None:
                return None
            return self._negative_index.get(frozenset({(value.role, operand)}))
        return value

    def positive(self, address: Values) -> Values:
        """An exclusion constrains a value but cannot supply it."""
        if not self._exclusions:
            return address
        return pack(a for a in members(address) if a not in self._exclusions)

    def _discard(self, address: int) -> None:
        if origin := self._origins.pop(address, None):
            del self._interned[origin]
            for label in origin.labels:
                index = self._instances[label]
                del index[address]
                if not index:
                    del self._instances[label]
        del self._dynamic[address]
        self._edges.pop(address, None)
        if group := self._exclusions.pop(address, None):
            del self._negative_index[group]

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
        self, changes: Mapping[Attribute, Values], roots: Iterable[Address] = ()
    ) -> None:
        """Validate a whole patch before publication. None removes a binding."""
        roots = tuple(roots)
        for root in roots:
            self.meaning(root)
        for (subject, key), value in changes.items():
            self.meaning(subject)
            self.meaning(key)
            for ref in members(value):
                self.meaning(ref)
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self._roots
        self._roots = external
        for (subject, key), value in changes.items():
            previous = self._edges.get(subject, {}).get(key, frozenset())
            value = members(value)
            if previous == value:
                continue
            edges = self._edges.setdefault(subject, {})
            if isinstance(subject, str):
                # Each static edge owns a reference to both its key and value.
                if isinstance(key, int) and (not previous or not value):
                    self._adjust(key, 1 if not previous else -1)
                    dirty = True
                for ref in previous ^ value:
                    if isinstance(ref, int):
                        self._adjust(ref, 1 if ref in value else -1)
                        dirty = True
            elif isinstance(key, int) or any(
                isinstance(ref, int) for ref in previous ^ value
            ):
                dirty = True
            if not value:
                edges.pop(key, None)
                if not edges:
                    del self._edges[subject]
            else:
                edges[key] = value
            # A statement about a compound publishes that subject. Derived
            # values and temporary expressions do not own their lifetime.
            if subject in self._origins:
                if edges:
                    self._subjects.add(subject)
                else:
                    self._subjects.discard(subject)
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
            for key, value in chain(
                self.exclusions(subject), self._edges.get(subject, {}).items()
            ):
                if isinstance(key, int):
                    pending.append(key)
                pending.extend(ref for ref in members(value) if isinstance(ref, int))
        if self._temporary is not None:
            self._temporary.difference_update(live)
            live.update(self._temporary)
        for address in self._dynamic.keys() - live:
            self._discard(address)
