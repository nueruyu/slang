"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TypeAlias

from slang.semantic import Concept, SemanticVector

Address: TypeAlias = str | int
Attribute: TypeAlias = tuple[Address, Address]


class ConceptHeap:
    def __init__(self, vocabulary: Mapping[str, Concept]):
        self._static = vocabulary
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Address, Address]] = {}
        self._exclusions: set[int] = set()
        self._next = 0
        self._temporary: set[int] | None = None

    def meaning(self, address: Address) -> SemanticVector:
        if isinstance(address, str):
            return self._static[address].vector
        return self._dynamic[address]

    def read(self, subject: Address, attribute: Address) -> Address | None:
        return self._edges.get(subject, {}).get(attribute)

    def allocate(self, meaning: SemanticVector) -> int:
        if self._temporary is None:
            raise RuntimeError("Allocate inside a temporary scope")
        address = self._next
        self._next += 1
        self._dynamic[address] = meaning.sparse()
        self._temporary.add(address)
        return address

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._edges[address] = dict(edges)
        return address

    def exclude(self, role: Address, value: Address) -> int:
        address = self.derive(SemanticVector({}), {role: value})
        self._exclusions.add(address)
        return address

    def positive(self, address: Address | None) -> Address | None:
        """An exclusion constrains a value but cannot supply it."""
        return None if address in self._exclusions else address

    def _discard(self, address: int) -> None:
        del self._dynamic[address]
        self._edges.pop(address, None)
        self._exclusions.discard(address)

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
        for (subject, key), value in changes.items():
            edges = self._edges.setdefault(subject, {})
            if value is None:
                edges.pop(key, None)
                if not edges:
                    del self._edges[subject]
            else:
                edges[key] = value
        if self._dynamic:
            self._collect(roots)

    def _collect(self, roots: Iterable[Address]) -> None:
        # Keys can themselves be dynamic references. Trace cycles only once.
        pending = [s for s in self._edges if isinstance(s, str)]
        pending.extend(roots)
        live: set[Address] = set()
        while pending:
            subject = pending.pop()
            if subject in live:
                continue
            live.add(subject)
            for key, value in self._edges.get(subject, {}).items():
                pending.extend((key, value))
        if self._temporary is not None:
            self._temporary.difference_update(live)
            live.update(self._temporary)
        for address in self._dynamic.keys() - live:
            self._discard(address)
