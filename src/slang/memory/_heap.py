"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import chain
from typing import TypeAlias

from slang.semantic import Composition, Concept, Exclusion, SemanticVector

Address: TypeAlias = str | int
Attribute: TypeAlias = tuple[Address, Address]


class ConceptHeap:
    def __init__(self, vocabulary: Mapping[str, Concept]):
        self._static = vocabulary
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Address, Address]] = {}
        self._exclusions: dict[int, frozenset[Attribute]] = {}
        self._negative_index: dict[frozenset[Attribute], int] = {}
        self._static_refs: Counter[int] = Counter()
        self._roots: frozenset[int] = frozenset()
        self._origins: dict[int, Composition] = {}
        self._instances: dict[str, dict[Composition, int]] = {}
        self._subjects: set[int] = set()
        self._next = 0
        self._temporary: set[int] | None = None

    def meaning(self, address: Address) -> SemanticVector:
        if isinstance(address, str):
            return self._static[address].vector
        return self._dynamic[address]

    def read(self, subject: Address, attribute: Address) -> Address | None:
        if subject in self._exclusions:
            values = {v for role, v in self._exclusions[subject] if role == attribute}
            return values.pop() if len(values) == 1 else None
        return self._edges.get(subject, {}).get(attribute)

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
        if not expression.properties:
            self.meaning(expression.base)
            return expression.base
        known = self.lookup(expression)
        if known is not None:
            return known
        address = self.allocate(expression.vector(self._static))
        self._origins[address] = expression
        self._instances.setdefault(expression.base, {})[expression] = address
        return address

    def lookup(self, expression: Composition) -> int | None:
        return self._instances.get(expression.base, {}).get(expression)

    def origin(self, address: Address) -> Composition:
        return (
            Composition(address) if isinstance(address, str) else self._origins[address]
        )

    def instances(self, base: str) -> tuple[int, ...]:
        return tuple(self._instances.get(base, {}).values())

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._edges[address] = dict(edges)
        return address

    def materialize(self, value: Address | Composition | Exclusion) -> Address:
        if isinstance(value, Composition):
            return self.compose(value)
        if isinstance(value, Exclusion):
            return self.exclude(value.role, self.materialize(value.value))
        return value

    def exclusions(self, address: Address | None) -> frozenset[Attribute]:
        return self._exclusions.get(address, frozenset())

    def exclude(
        self, role: Address, value: Address, previous: Address | None = None
    ) -> int:
        self.meaning(role)
        self.meaning(value)
        group = self.exclusions(previous) | {(role, value)}
        if group in self._negative_index:
            return self._negative_index[group]
        address = self.allocate(SemanticVector({}))
        self._exclusions[address] = group
        self._negative_index[group] = address
        return address

    def matches(
        self, actual: Address | None, expected: Address | Exclusion | None
    ) -> bool:
        if not isinstance(expected, Exclusion):
            return actual == expected
        if actual is None:
            return False
        if self.positive(actual) is not None:
            return isinstance(expected.value, str) and actual != expected.value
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

    def positive(self, address: Address | None) -> Address | None:
        """An exclusion constrains a value but cannot supply it."""
        return None if address in self._exclusions else address

    def _discard(self, address: int) -> None:
        if origin := self._origins.pop(address, None):
            index = self._instances[origin.base]
            del index[origin]
            if not index:
                del self._instances[origin.base]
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
        self, changes: Mapping[Attribute, Address | None], roots: Iterable[Address] = ()
    ) -> None:
        """Validate a whole patch before publication. None removes a binding."""
        roots = tuple(roots)
        for root in roots:
            self.meaning(root)
        for (subject, key), value in changes.items():
            self.meaning(subject)
            self.meaning(key)
            if value is not None:
                self.meaning(value)
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self._roots
        self._roots = external
        for (subject, key), value in changes.items():
            previous = self.read(subject, key)
            if previous == value:
                continue
            edges = self._edges.setdefault(subject, {})
            if isinstance(subject, str):
                # Each static edge owns a reference to both its key and value.
                if isinstance(key, int) and (previous is None or value is None):
                    self._adjust(key, 1 if previous is None else -1)
                    dirty = True
                if isinstance(previous, int):
                    self._adjust(previous, -1)
                    dirty = True
                if isinstance(value, int):
                    self._adjust(value, 1)
                    dirty = True
            elif (
                isinstance(key, int)
                or isinstance(previous, int)
                or isinstance(value, int)
            ):
                dirty = True
            if value is None:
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
                if isinstance(value, int):
                    pending.append(value)
        if self._temporary is not None:
            self._temporary.difference_update(live)
            live.update(self._temporary)
        for address in self._dynamic.keys() - live:
            self._discard(address)
